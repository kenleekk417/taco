"""Where the main thread spends a decode token, measured from outside HybriMoE (R2, #105).

    from src.gpu.decode_phases import DecodePhases
    phases = DecodePhases()            # after the model is loaded, and after all_experts_on_gpu
    phases.reset()
    ...                                # one generation
    ms = phases.per_token(decode_s, decode_steps)     # {"gate": 41.2, "hss": 1.3, ...} in ms
    phases.undo()

Why. A memory-bound tool slows decode by 18 to 24 ms per token even when no expert runs on the
CPU (#91). That it "slows the main thread" was inferred, not measured. This times the main decode
thread's wall time per phase, so a run with the tool and a run without show which phase grows.
`bench/sweep.py` writes the result into its CSV for variants with `phase_times: true`.

The phases of one MoE layer (KExpertsMarlin.forward, decode steps only), in the order they happen:
- gate        from the layer's entry to HybriMoE's split: reading the selected expert ids from the
              GPU. This waits for everything queued on the GPU before (attention, the router), so
              GPU time of the previous work shows up here;
- hss         the split itself (KExpertsCache.calc_experts);
- cpu_submit  handing the CPU experts their input (KExpertsCPU.submit_for_one_decode);
- load        looking up the GPU experts and starting the copies of the misses
              (KExpertsCache.get_experts_weights; the copies themselves run on their own stream);
- cpu_wait    waiting for the CPU experts' result (KExpertsCPU.sync_for_one_decode): above zero
              means the layer waits for the CPU. 0 by construction when no expert is on the CPU;
- gpu         the rest of the layer: queueing the GPU experts' kernels and adding the outputs.
And outside the MoE layers:
- rest        everything else of the token: attention, sampling, the engine's loop, and its
              synchronize at the end of every token.

What it is not. It is the main thread's wall clock, with no `torch.cuda.synchronize()` added: GPU
kernels run asynchronously, and their time is charged to the phase that next waits for the GPU
(mostly `gate` and `rest`), not to the phase that queued them. It does not show single GPU kernels;
that needs Nsight Systems. The cost is a few `perf_counter` calls per layer.

How. Wrappers on two KExpertsCache methods (on the object) and on three methods of the layer
classes; nothing in our HybriMoE fork changes, and every wrapper calls what it replaces. Install it
last, so that it times the other wrappers too (all_experts_on_gpu, the hit counters).
"""
from __future__ import annotations

import time
from typing import Callable, Dict, Optional

PHASES = ("gate", "hss", "cpu_submit", "load", "cpu_wait", "gpu")     # inside a MoE layer
ALL = PHASES + ("rest",)


class DecodePhases:
    def __init__(self, cache=None, layer_cls=None, cpu_cls=None, clock: Callable[[], float] = time.perf_counter):
        """`cache`: the KExpertsCache (default: HybriMoE's singleton); `layer_cls`, `cpu_cls`: the
        MoE layer class and the CPU expert class (default: KExpertsMarlin, KExpertsCPU)."""
        if cache is None or layer_cls is None or cpu_cls is None:
            from ktransformers.operators.experts import KExpertsCache, KExpertsCPU, KExpertsMarlin
            cache = cache if cache is not None else KExpertsCache._instance
            layer_cls, cpu_cls = layer_cls or KExpertsMarlin, cpu_cls or KExpertsCPU
            if cache is None:
                raise RuntimeError("KExpertsCache does not exist yet: load the model first")
        if getattr(cache, "_taco_decode_phases", False):
            raise RuntimeError("DecodePhases is already installed on this cache")
        self.cache, self.layer_cls, self.cpu_cls, self.clock = cache, layer_cls, cpu_cls, clock
        self.totals: Dict[str, float] = {}
        self.layers = 0                              # decode layer-steps since reset()
        self.samples: Dict[str, list] = {}           # per decode layer, seconds (percentiles())
        self._open: Optional[dict] = None            # the MoE layer that is running now
        self.reset()

        self._before = {"calc_experts": vars(cache).get("calc_experts"),          # None = the class's own
                        "get_experts_weights": vars(cache).get("get_experts_weights")}
        calc, get = cache.calc_experts, cache.get_experts_weights
        self._cls_before = {"forward": layer_cls.forward, "submit": cpu_cls.submit_for_one_decode,
                            "sync": cpu_cls.sync_for_one_decode}
        fwd, submit, sync = layer_cls.forward, cpu_cls.submit_for_one_decode, cpu_cls.sync_for_one_decode
        me = self

        def forward(layer, *args, **kwargs):
            st = me._open = {"t0": clock(), "decode": False, "calc_start": 0.0,
                             "hss": 0.0, "cpu_submit": 0.0, "load": 0.0, "cpu_wait": 0.0}
            try:
                return fwd(layer, *args, **kwargs)
            finally:
                end = clock()
                me._open = None
                if st["decode"]:                     # prefill layers are not counted
                    gate = st["calc_start"] - st["t0"]
                    inner = gate + st["hss"] + st["cpu_submit"] + st["load"] + st["cpu_wait"]
                    t = me.totals
                    t["gate"] += gate
                    for name in ("hss", "cpu_submit", "load", "cpu_wait"):
                        t[name] += st[name]
                    t["gpu"] += (end - st["t0"]) - inner
                    me.layers += 1
                    me.samples["layer"].append(end - st["t0"])
                    if st["cpu_submit"] > 0:         # the layer had CPU experts
                        me.samples["cpu_wait"].append(st["cpu_wait"])

        def calc_experts(load_idxs, unload_idxs, org_indexes, generate, id_counts):
            st, t0 = me._open, clock()
            try:
                return calc(load_idxs, unload_idxs, org_indexes, generate, id_counts)
            finally:
                if st is not None and generate:
                    st["decode"], st["calc_start"] = True, t0
                    st["hss"] += clock() - t0

        def timed(orig, name):
            def wrapper(*args, **kwargs):
                st, t0 = me._open, clock()
                try:
                    return orig(*args, **kwargs)
                finally:
                    if st is not None:
                        st[name] += clock() - t0
            return wrapper

        cache.calc_experts = calc_experts
        cache.get_experts_weights = timed(get, "load")
        layer_cls.forward = forward
        cpu_cls.submit_for_one_decode = timed(submit, "cpu_submit")
        cpu_cls.sync_for_one_decode = timed(sync, "cpu_wait")
        cache._taco_decode_phases = True

    def reset(self) -> None:
        self.totals = {name: 0.0 for name in PHASES}
        self.layers = 0
        self.samples = {"layer": [], "cpu_wait": []}

    def percentiles(self, qs=(0.5, 0.75, 0.9, 0.99)) -> Dict[str, float]:
        """Per decode layer since reset(), in milliseconds: the MoE layer's time (`layer_p..`) and the
        wait for the CPU experts in the layers that had any (`cw_p..`), with their counts. Nearest
        rank, as src/scheduler/summarize.py. The wait is not the CPU experts' compute time: they run
        while the GPU works, and the main thread waits only for what is left."""
        out: Dict[str, float] = {}
        for key, name in (("layer", "layer"), ("cpu_wait", "cw")):
            xs = sorted(self.samples[key])
            out[f"{name}_n"] = len(xs)
            for q in qs:
                v = xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))] * 1000 if xs else float("nan")
                out[f"{name}_p{int(round(q * 100))}"] = v
        return out

    def per_token(self, decode_s: float, decode_steps: int) -> Dict[str, float]:
        """Milliseconds per decode step for every phase of ALL. `decode_s` is the wall time of the
        decode loop and `decode_steps` its steps (generated tokens minus the first, which comes
        from the prefill); `rest` is what the MoE layers do not account for."""
        if decode_steps <= 0:
            return {name: float("nan") for name in ALL}
        out = {name: 1000 * self.totals[name] / decode_steps for name in PHASES}
        out["rest"] = 1000 * decode_s / decode_steps - sum(out.values())
        return out

    def undo(self) -> None:
        for name, old in self._before.items():
            if old is None:
                if name in vars(self.cache):
                    delattr(self.cache, name)
            else:
                setattr(self.cache, name, old)
        self.layer_cls.forward = self._cls_before["forward"]
        self.cpu_cls.submit_for_one_decode = self._cls_before["submit"]
        self.cpu_cls.sync_for_one_decode = self._cls_before["sync"]
        self.cache._taco_decode_phases = False


def format_phases(ms: Dict[str, float]) -> str:
    """{"gate": 41.23, ...} -> "gate=41.23;hss=1.30;..." (one CSV cell, in the order of ALL)."""
    return ";".join(f"{name}={ms[name]:.2f}" for name in ALL)


def format_percentiles(pct: Dict[str, float]) -> str:
    """percentiles() -> "layer_n=..;layer_p50=..;...;cw_p99=.." (appended to the phase_ms cell)."""
    return ";".join(f"{k}={v:.0f}" if k.endswith("_n") else f"{k}={v:.3f}" for k, v in pct.items())


def parse_phases(cell: str) -> Dict[str, float]:
    """The inverse of format_phases; {} for an empty cell or "-"."""
    if not cell or cell == "-":
        return {}
    return {k: float(v) for k, v in (item.split("=") for item in cell.split(";"))}
