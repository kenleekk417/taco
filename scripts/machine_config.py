"""Per-machine settings (configs/machines/<name>.yaml, issue #50).

One experiment config (configs/sweep_cores.yaml, ...) works on every machine; what differs between
machines (NUMA node, CPUs, GPU, CPU quota, expert threads, sweep points) lives in one file per machine.

    python scripts/machine_config.py env r5                 # export lines for the shell (eval them)
    python scripts/machine_config.py config r5 configs/sweep_cores.yaml -o $JOB_DIR/sweep_cores.yaml
    python scripts/machine_config.py check r5               # every experiment config on that machine

`r5` means configs/machines/r5.yaml; a path works too. `config` prints the merged experiment config,
or writes it to -o and prints the path, so a queue line can be
    python scripts/machine_config.py config r5 configs/sweep_cores.yaml -o $JOB_DIR/cfg.yaml \
        && bash bench/sweep_cores.sh --config $JOB_DIR/cfg.yaml --machine r5
`check` fails when a setting cannot work on that machine: a CPU list that is not a list, a
cpu_infer or tool size above the physical cores, or expert threads + tool threads above the CPU
quota (devbox: 16; going over it throttles the run and distorts latency).
"""
import argparse
import copy
import os
import re
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
MACHINES = REPO / "configs" / "machines"
REQUIRED = ("machine", "numa_node", "cores", "physical_cores")
CPU_LIST = re.compile(r"^\d+(-\d+)?(,\d+(-\d+)?)*$")


def machine_path(name: str) -> Path:
    p = Path(name)
    if p.suffix in (".yaml", ".yml") or p.exists():
        return p
    return MACHINES / f"{name}.yaml"


def load_machine(name: str) -> dict:
    p = machine_path(name)
    if not p.exists():
        known = ", ".join(sorted(x.stem for x in MACHINES.glob("*.yaml")))
        sys.exit(f"no machine file {p} (known: {known})")
    m = yaml.safe_load(p.read_text()) or {}
    missing = [k for k in REQUIRED if m.get(k) in (None, "")]
    if missing:
        sys.exit(f"{p}: missing {', '.join(missing)}")
    if not CPU_LIST.match(str(m["cores"])):
        sys.exit(f"{p}: cores '{m['cores']}' is not a CPU list like 0-9,20-29")
    m.setdefault("all_experiments", {})
    m.setdefault("experiments", {})
    return m


def cpu_count(spec: str) -> int:
    n = 0
    for part in str(spec).split(","):
        a, _, b = part.partition("-")
        n += int(b or a) - int(a) + 1
    return n


def merge(base, over):
    """Dicts merged key by key, everything else (lists too) replaced."""
    if isinstance(base, dict) and isinstance(over, dict):
        out = dict(base)
        for k, v in over.items():
            out[k] = merge(base.get(k), v) if k in base else copy.deepcopy(v)
        return out
    return copy.deepcopy(over)


def experiment_config(m: dict, exp_path: Path) -> dict:
    cfg = yaml.safe_load(Path(exp_path).read_text()) or {}
    for k, v in (m.get("all_experiments") or {}).items():
        if k in cfg:
            cfg[k] = copy.deepcopy(v)
    return merge(cfg, (m.get("experiments") or {}).get(Path(exp_path).stem) or {})


def env_lines(m: dict) -> list:
    out = {"MACHINE": m["machine"], "NUMA_NODE": m["numa_node"], "CORES": m["cores"]}
    if m.get("cuda_device_order"):
        out["CUDA_DEVICE_ORDER"] = m["cuda_device_order"]
    if m.get("cuda_visible_devices") not in (None, ""):
        out["CUDA_VISIBLE_DEVICES"] = m["cuda_visible_devices"]
    if m.get("torch_cuda_arch_list"):
        out["TORCH_CUDA_ARCH_LIST"] = m["torch_cuda_arch_list"]
    if m.get("work"):
        out["WORK"] = os.path.expandvars(str(m["work"]))
    return [f"export {k}={_quote(v)}" for k, v in out.items()]


def _quote(v) -> str:
    s = str(v)
    return s if re.fullmatch(r"[A-Za-z0-9_./,:=@+-]+", s) else "'" + s.replace("'", "'\\''") + "'"


def _n(v, phys: int, what: str) -> int:
    s = str(v).lower()
    if s == "all":
        return phys
    if s == "auto" and what == "cpu_infer":
        return min(10, phys)        # same rule as bench/sweep.py and bench/tool_slowdown.py
    return int(v)


def problems(m: dict, name: str, cfg: dict) -> list:
    """What cannot work for this experiment on this machine (empty list: fine)."""
    phys, quota = int(m["physical_cores"]), m.get("cpu_quota")
    out = []
    if "sweep" in cfg and cfg["sweep"].get("param") == "cpu_infer":
        experts = [_n(v, phys, "cpu_infer") for v in cfg["sweep"]["values"]]
    elif "cpu_infer" in cfg:
        experts = [_n(cfg["cpu_infer"], phys, "cpu_infer")]
    else:
        return out
    tools = [_n(c.get("threads", "all"), phys, "threads") for c in cfg.get("conditions", []) if c.get("tool") != "none"]
    tools += [_n(v, phys, "threads") for v in cfg.get("levels", [])]
    tools = tools or [0]
    for e in experts:
        if e > phys:
            out.append(f"{name}: cpu_infer {e} is more than the {phys} physical cores of node {m['numa_node']}")
    for t in tools:
        if t > phys:
            out.append(f"{name}: tool size {t} is more than the {phys} physical cores of node {m['numa_node']}")
    if quota:
        worst = max(experts) + max(tools)
        if worst > int(quota):
            out.append(f"{name}: up to {max(experts)} expert threads + {max(tools)} tool threads = {worst}, "
                       f"above the CPU quota of {quota} (the run would be throttled)")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("env", help="export lines: MACHINE, NUMA_NODE, CORES, CUDA_DEVICE_ORDER, CUDA_VISIBLE_DEVICES, ...")
    e.add_argument("machine")
    c = sub.add_parser("config", help="experiment config with this machine's settings")
    c.add_argument("machine")
    c.add_argument("experiment", help="configs/<name>.yaml")
    c.add_argument("-o", "--out", help="write here and print the path")
    k = sub.add_parser("check", help="check every configs/*.yaml (or the ones given) on this machine")
    k.add_argument("machine")
    k.add_argument("experiments", nargs="*")
    args = ap.parse_args(argv)

    m = load_machine(args.machine)
    if args.cmd == "env":
        if m.get("cuda_visible_devices") in (None, ""):
            print(f"# {m['machine']}: cuda_visible_devices not set; scripts pick a GPU themselves", file=sys.stderr)
        print("\n".join(env_lines(m)))
        return 0
    if args.cmd == "config":
        cfg = experiment_config(m, Path(args.experiment))
        bad = problems(m, Path(args.experiment).stem, cfg)
        if bad:
            print("\n".join(bad), file=sys.stderr)
            return 1
        text = (f"# {args.experiment} with configs/machines/{m['machine']}.yaml "
                f"(scripts/machine_config.py); do not edit, regenerate\n") + yaml.safe_dump(cfg, sort_keys=False)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(text)
            print(args.out)
        else:
            sys.stdout.write(text)
        return 0
    exps = [Path(x) for x in args.experiments] or sorted((REPO / "configs").glob("*.yaml"))
    bad = []
    for x in exps:
        bad += problems(m, x.stem, experiment_config(m, x))
    unknown = set(m["experiments"]) - {x.stem for x in sorted((REPO / "configs").glob("*.yaml"))}
    bad += [f"experiments.{u}: there is no configs/{u}.yaml" for u in sorted(unknown)]
    if cpu_count(m["cores"]) < int(m["physical_cores"]):
        bad.append(f"cores {m['cores']} has fewer CPUs than physical_cores {m['physical_cores']}")
    for line in bad:
        print(line, file=sys.stderr)
    print(f"{m['machine']}: {len(exps)} experiment configs, {'OK' if not bad else f'{len(bad)} problems'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
