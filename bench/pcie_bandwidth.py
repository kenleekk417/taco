#!/usr/bin/env python
"""Host <-> GPU copy bandwidth over PCIe (R2, issue #9 step 3): each direction alone and both at once.

    python bench/pcie_bandwidth.py --out ~/r2-runs/pcie.csv           # laptop
    python bench/pcie_bandwidth.py --out results/<date>_r2_pcie.csv   # devbox

Needs only PyTorch with CUDA; HybriMoE is not loaded, so it runs in seconds. Run it on an idle
GPU (CUDA_VISIBLE_DEVICES) and note the machine load: other jobs on the same GPU or on the host
memory bus change the result.

Two sockets (devbox): pinned host memory is placed on the NUMA node the process runs on. If that
is not the node the GPU is attached to, every copy crosses the link between the sockets and the
result is worse than the PCIe link. Run it on the GPU's node:

    nvidia-smi topo -m                                  # column "CPU Affinity" of the GPU
    taskset -c <those CPUs> python bench/pcie_bandwidth.py --out ...

The script writes the process's CPUs, their NUMA node(s) and the GPU's NUMA node to the CSV and
prints a warning when they differ.

What is measured, for every chunk size:
    h2d     pinned host memory -> GPU, on its own stream
    d2h     GPU -> pinned host memory, on its own stream
    duplex  both of the above at the same time on two streams. If the link is full duplex, each
            direction keeps its own speed and the sum is about h2d + d2h.
and once, with the whole buffer as one chunk:
    h2d / d2h from pageable (not pinned) host memory, to show what pinning buys.

--total_mib is copied per direction per run, cut into chunks of --chunks_mib. Small chunks show
the cost of each copy call (a KV is 27 tensors per session, 0.2 to 40 MiB each).

Times: `event_s` is the time between two CUDA events on the copy's stream (start of the first
chunk, end of the last); `wall_s` is the Python time from the first call until the streams are
idle. gb_per_s = bytes / event_s (GB = 1e9 bytes, like scripts/check_hw.sh); for the row
direction=both it is 2 x bytes / wall_s.

The `pcie` column is the link nvidia-smi reports while the copies run. An idle GPU can report a
lower generation (R5's server: gen 1 at idle, to save power), so the link is read during the
warm-up run, which is not measured, and the fastest one seen is recorded.
"""
import argparse
import csv
import datetime
import os
import re
import socket
import statistics
import subprocess
import sys
import threading
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
COLUMNS = ["commit", "machine", "config", "run", "time", "gpu", "pcie", "torch", "cpu_affinity",
           "cpu_numa_nodes", "gpu_numa_node", "test", "direction", "pinned", "total_mib", "chunk_mib",
           "event_s", "wall_s", "gb_per_s"]
MIB = 2 ** 20


def parse_cpulist(text: str) -> set:
    """'0-11,24-35' -> {0, ..., 11, 24, ..., 35}"""
    cpus = set()
    for part in text.strip().split(","):
        if part:
            lo, _, hi = part.partition("-")
            cpus.update(range(int(lo), int(hi or lo) + 1))
    return cpus


def format_cpulist(cpus) -> str:
    """{0, ..., 11, 24, ..., 35} -> '0-11;24-35' (';' so the CSV cell needs no quotes)"""
    out, cpus = [], sorted(cpus)
    while cpus:
        end = 0
        while end + 1 < len(cpus) and cpus[end + 1] == cpus[end] + 1:
            end += 1
        out.append(str(cpus[0]) if end == 0 else f"{cpus[0]}-{cpus[end]}")
        cpus = cpus[end + 1:]
    return ";".join(out)


def process_cpus() -> set:
    try:
        return set(os.sched_getaffinity(0))
    except AttributeError:  # not Linux
        return set(range(os.cpu_count() or 1))


def numa_nodes_of(cpus: set) -> str:
    """NUMA node(s) that hold the given CPUs, e.g. '0' or '0;1'; 'unknown' without sysfs."""
    base, nodes = "/sys/devices/system/node", []
    try:
        for name in sorted(os.listdir(base)):
            if name.startswith("node") and name[4:].isdigit():
                with open(os.path.join(base, name, "cpulist")) as f:
                    if parse_cpulist(f.read()) & cpus:
                        nodes.append(int(name[4:]))
    except OSError:
        return "unknown"
    return ";".join(str(n) for n in sorted(nodes)) or "unknown"


def gpu_numa_node(index: int) -> str:
    """NUMA node the GPU is attached to, from sysfs; 'unknown' if it is not reported (-1, WSL)."""
    try:
        bus = subprocess.run(["nvidia-smi", "-i", str(index), "--format=csv,noheader", "--query-gpu=pci.bus_id"],
                             capture_output=True, text=True, check=True).stdout.strip().lower()
        domain, rest = bus.split(":", 1)                  # '00000000:3b:00.0' -> '0000:3b:00.0'
        with open(f"/sys/bus/pci/devices/{domain[-4:]}:{rest}/numa_node") as f:
            node = int(f.read().strip())
        return str(node) if node >= 0 else "unknown"
    except Exception:
        return "unknown"


def short_commit(path: str) -> str:
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def pcie_link(index: int) -> str:
    """Current PCIe generation and width from nvidia-smi, e.g. 'gen3 x16'."""
    try:
        out = subprocess.run(["nvidia-smi", "-i", str(index), "--format=csv,noheader",
                              "--query-gpu=pcie.link.gen.current,pcie.link.width.current"],
                             capture_output=True, text=True, check=True).stdout.strip()
        gen, width = [x.strip() for x in out.split(",")]
        return f"gen{gen} x{width}"
    except Exception:
        return "unknown"


class LinkSampler(threading.Thread):
    """Reads the PCIe link a few times per second while it runs. Used only during the warm-up
    run, so that calling nvidia-smi cannot disturb a measured copy."""

    def __init__(self, index: int):
        super().__init__(daemon=True)
        self.index, self.seen, self._halt = index, [], threading.Event()

    def run(self) -> None:
        while not self._halt.is_set():
            link = pcie_link(self.index)
            if link != "unknown" and link not in self.seen:
                self.seen.append(link)
            self._halt.wait(0.2)

    def stop(self) -> str:
        """Stop sampling; returns the fastest link seen ('unknown' if none)."""
        self._halt.set()
        self.join()
        return max(self.seen, key=lambda s: [int(n) for n in re.findall(r"\d+", s)], default="unknown")


class Bench:
    def __init__(self, total_bytes: int, device: str):
        import torch
        self.torch, self.n = torch, total_bytes
        self.s_h2d, self.s_d2h = torch.cuda.Stream(device), torch.cuda.Stream(device)
        self.host_a = torch.empty(total_bytes, dtype=torch.uint8, pin_memory=True)   # source of h2d
        self.host_b = torch.empty(total_bytes, dtype=torch.uint8, pin_memory=True)   # target of d2h
        self.page_a = torch.empty(total_bytes, dtype=torch.uint8)                    # pageable source
        self.page_b = torch.empty(total_bytes, dtype=torch.uint8)                    # pageable target
        self.gpu_a = torch.empty(total_bytes, dtype=torch.uint8, device=device)      # target of h2d
        self.gpu_b = torch.empty(total_bytes, dtype=torch.uint8, device=device)      # source of d2h
        for t in (self.host_a, self.host_b, self.page_a, self.page_b):
            t.fill_(1)                                    # touch every page before timing
        self.gpu_a.fill_(2), self.gpu_b.fill_(3)
        torch.cuda.synchronize()

    def _events(self):
        E = self.torch.cuda.Event
        return E(enable_timing=True), E(enable_timing=True)

    def one_way(self, dst, src, stream, chunk: int):
        """Copy src to dst in chunks on `stream`. Returns (event_s, wall_s)."""
        torch = self.torch
        start, end = self._events()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.cuda.stream(stream):
            start.record()
            for off in range(0, self.n, chunk):
                dst[off:off + chunk].copy_(src[off:off + chunk], non_blocking=True)
            end.record()
        stream.synchronize()
        wall = time.perf_counter() - t0
        return start.elapsed_time(end) / 1e3, wall

    def duplex(self, chunk: int):
        """h2d and d2h at once, chunks submitted alternately. Returns (h2d event_s, d2h event_s, wall_s)."""
        torch = self.torch
        (s1, e1), (s2, e2) = self._events(), self._events()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        s1.record(self.s_h2d), s2.record(self.s_d2h)
        for off in range(0, self.n, chunk):
            with torch.cuda.stream(self.s_h2d):
                self.gpu_a[off:off + chunk].copy_(self.host_a[off:off + chunk], non_blocking=True)
            with torch.cuda.stream(self.s_d2h):
                self.host_b[off:off + chunk].copy_(self.gpu_b[off:off + chunk], non_blocking=True)
        e1.record(self.s_h2d), e2.record(self.s_d2h)
        self.s_h2d.synchronize(), self.s_d2h.synchronize()
        wall = time.perf_counter() - t0
        return s1.elapsed_time(e1) / 1e3, s2.elapsed_time(e2) / 1e3, wall


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--total_mib", type=int, default=256, help="bytes copied per direction per run")
    p.add_argument("--chunks_mib", default="0.25,1,4,16,64,256", help="chunk sizes, comma separated")
    p.add_argument("--runs", type=int, default=5, help="measured runs (one extra warm-up run is dropped)")
    p.add_argument("--device", type=int, default=0, help="CUDA device index inside CUDA_VISIBLE_DEVICES")
    p.add_argument("--machine", default=os.environ.get("MACHINE") or socket.gethostname().split(".")[0])
    p.add_argument("--out", help="CSV to append to")
    args = p.parse_args()

    out = os.path.expanduser(args.out) if args.out else None
    if out and os.path.exists(out) and os.path.getsize(out):
        with open(out, encoding="utf-8") as f:
            if f.readline().strip() != ",".join(COLUMNS):
                sys.exit(f"{args.out} has other columns (an older version of this script?): use a new file")

    import torch
    if not torch.cuda.is_available():
        sys.exit("CUDA is not available")
    device = f"cuda:{args.device}"
    total = args.total_mib * MIB
    chunks = [(c, min(total, max(1, int(float(c) * MIB)))) for c in args.chunks_mib.split(",")]
    # Which GPU nvidia-smi should be asked about: --device counts inside CUDA_VISIBLE_DEVICES.
    visible = [v for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip().isdigit()]
    smi_index = int(visible[args.device]) if args.device < len(visible) else args.device
    cpus = process_cpus()
    cpu_nodes, gpu_node = numa_nodes_of(cpus), gpu_numa_node(smi_index)
    bench = Bench(total, device)
    gpu_name = torch.cuda.get_device_name(args.device)
    idle_link = link = pcie_link(smi_index)   # `link` is replaced after the warm-up run, see LinkSampler
    sampler = LinkSampler(smi_index)
    sampler.start()
    common = dict(commit=short_commit(REPO), machine=args.machine, config="none", gpu=gpu_name, pcie=link,
                  torch=torch.__version__, cpu_affinity=format_cpulist(cpus), cpu_numa_nodes=cpu_nodes,
                  gpu_numa_node=gpu_node, total_mib=args.total_mib)
    rows = []

    def add(run, test, direction, pinned, chunk_label, nbytes, event_s, wall_s):
        secs = wall_s if direction == "both" else event_s
        rows.append(dict(common, run=run, time=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                         test=test, direction=direction, pinned=pinned, chunk_mib=chunk_label,
                         event_s=f"{event_s:.6f}", wall_s=f"{wall_s:.6f}", gb_per_s=f"{nbytes / secs / 1e9:.3f}"))

    for run in range(0, args.runs + 1):                 # run 0 is the warm-up
        for label, chunk in chunks:
            h = bench.one_way(bench.gpu_a, bench.host_a, bench.s_h2d, chunk)
            d = bench.one_way(bench.host_b, bench.gpu_b, bench.s_d2h, chunk)
            x = bench.duplex(chunk)
            if run:
                add(run, "single", "h2d", "yes", label, total, *h)
                add(run, "single", "d2h", "yes", label, total, *d)
                add(run, "duplex", "h2d", "yes", label, total, x[0], x[2])
                add(run, "duplex", "d2h", "yes", label, total, x[1], x[2])
                add(run, "duplex", "both", "yes", label, 2 * total, max(x[0], x[1]), x[2])
        h = bench.one_way(bench.gpu_a, bench.page_a, bench.s_h2d, total)
        d = bench.one_way(bench.page_b, bench.gpu_b, bench.s_d2h, total)
        if run:
            add(run, "single", "h2d", "no", str(args.total_mib), total, *h)
            add(run, "single", "d2h", "no", str(args.total_mib), total, *d)
        else:  # the warm-up run is over: no nvidia-smi calls during the measured runs
            busy_link = sampler.stop()
            link = common["pcie"] = busy_link if busy_link != "unknown" else idle_link

    if out:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        new = not os.path.exists(out) or os.path.getsize(out) == 0
        with open(out, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            if new:
                w.writeheader()
            w.writerows(rows)

    def med(test, direction, pinned, label):
        v = [float(r["gb_per_s"]) for r in rows if (r["test"], r["direction"], r["pinned"], r["chunk_mib"])
             == (test, direction, pinned, label)]
        return statistics.median(v) if v else float("nan")

    print(f"{gpu_name}, PCIe {link}" + (f" (idle: {idle_link})" if idle_link != link else "")
          + f", torch {torch.__version__}, {args.total_mib} MiB per direction, "
          f"median of {args.runs} runs, GB/s (1e9 bytes)")
    print(f"process CPUs {format_cpulist(cpus)} on NUMA node(s) {cpu_nodes}; GPU on NUMA node {gpu_node}")
    if gpu_node != "unknown" and cpu_nodes != gpu_node:
        print(f"WARNING: the process is not confined to the GPU's NUMA node {gpu_node}; host buffers may be "
              f"on another socket. Rerun under `taskset -c <CPUs of node {gpu_node}>`.")
    print(f"{'chunk MiB':>9} | {'h2d':>6} {'d2h':>6} | {'duplex h2d':>10} {'duplex d2h':>10} {'duplex sum':>10} | "
          f"{'sum / (h2d + d2h)':>17}")
    for label, _ in chunks:
        h, d = med("single", "h2d", "yes", label), med("single", "d2h", "yes", label)
        xh, xd, xs = (med("duplex", k, "yes", label) for k in ("h2d", "d2h", "both"))
        print(f"{label:>9} | {h:6.2f} {d:6.2f} | {xh:10.2f} {xd:10.2f} {xs:10.2f} | {xs / (h + d):17.2f}")
    print(f"pageable (not pinned), one {args.total_mib} MiB chunk: h2d "
          f"{med('single', 'h2d', 'no', str(args.total_mib)):.2f}, d2h {med('single', 'd2h', 'no', str(args.total_mib)):.2f}")
    if args.out:
        print(f"{len(rows)} rows appended to {args.out}")


if __name__ == "__main__":
    main()
