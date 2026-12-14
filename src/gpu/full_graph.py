"""Make ktransformers' --use_cuda_graph capture work with HybriMoE's rule file (R3; queue
2026-12-03_r9_r3_fixes job 10_graph_on failed without it).

With --use_cuda_graph, prefill_and_generate captures one decode step into a CUDA graph and replays
it for every later token. ktransformers meant the MoE to take its capture branch there
(KDeepseekV2MoE.forward: every routed expert to the CPU, submitted on the CUDA stream, no host
sync). Under DeepSeek-V2-Chat-gpu.yaml two things stop that:

1. The gate calls KScoreAwareCache.update_priority_scores every layer. It indexes with a bool mask
   (a host sync), which a capture refuses ("operation not permitted when stream is capturing").
   The scores only feed HSS's cache eviction and prefetch, which the graph never uses, so during a
   capture the update is skipped.
2. The capture branch checks `hasattr(generate_experts, "submit_for_one_decode")`. The rule file's
   generate_op is KExpertsMarlin, which has no such method (its CPU half is `.cpu_experts`, a
   KExpertsCPU), so the capture fell into HSS's eager path (`.tolist()`, `torch.where`: syncs).
   During a capture the MoE now runs the capture branch with `.cpu_experts`.

So a graph run decodes with every routed expert on the CPU, HSS and the expert cache unused (as
ktransformers itself with DeepSeek-V2-Lite-Chat.yaml), attention, norms, gate and shared expert in
the graph. Eager steps (prefill, the steps before the capture) are unchanged. Nothing in the
HybriMoE checkout is edited: install() patches the two methods at run time.

The driver cannot use it: its KV offload replaces the cache tensors a graph holds (engine.py
refuses use_cuda_graph). tool_slowdown's cpu_experts/gpu_experts counts stop at the capture,
since a replay runs no Python.
"""
from __future__ import annotations

from typing import Callable, Optional

_installed = False


def _capturing() -> bool:
    import torch
    return torch.cuda.is_current_stream_capturing()


def cpu_half(experts):
    """The KExpertsCPU that can run a whole decode step's routed experts, or None."""
    gen = getattr(experts, "generate_experts", None)
    if gen is None:
        return None
    if hasattr(gen, "submit_for_one_decode"):
        return gen                              # KExpertsCPU itself (ktransformers' own rules)
    cpu = getattr(gen, "cpu_experts", None)     # KExpertsMarlin: HybriMoE's GPU experts
    return cpu if hasattr(cpu, "submit_for_one_decode") else None


def moe_capture_step(moe, hidden_states, cpu) -> "object":
    """ktransformers' capture branch of KDeepseekV2MoE.forward, with `cpu` as the CPU experts."""
    identity, orig_shape = hidden_states, hidden_states.shape
    topk_idx, topk_weight, _ = moe.gate(hidden_states)
    hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
    cpu.submit_for_one_decode(hidden_states[0], topk_idx[0], topk_weight[0])
    y = cpu.sync_for_one_decode().unsqueeze(0)
    if moe.config.n_shared_experts is not None:
        y = y + moe.shared_experts(identity).squeeze(0)
    return y.view(*orig_shape)


def install(capturing: Optional[Callable[[], bool]] = None, moe_cls=None, score_cls=None) -> bool:
    """Patch once; True if this call patched. Tests pass fakes for the three arguments."""
    global _installed
    real = moe_cls is None and score_cls is None
    if real and _installed:
        return False
    capturing = capturing or _capturing
    if moe_cls is None or score_cls is None:
        from ktransformers.operators.experts import KDeepseekV2MoE, KScoreAwareCache
        moe_cls, score_cls = moe_cls or KDeepseekV2MoE, score_cls or KScoreAwareCache
    orig_update, orig_forward = score_cls.update_priority_scores, moe_cls.forward

    def update_priority_scores(self, layer_idx, routing_scores):
        if capturing():
            return None
        return orig_update(self, layer_idx, routing_scores)

    def forward(self, hidden_states):
        if hidden_states.shape[1] == 1 and capturing():
            cpu = cpu_half(self.experts)
            if cpu is None:
                raise RuntimeError("--use_cuda_graph: this rule file has no CPU experts to capture")
            return moe_capture_step(self, hidden_states, cpu)
        return orig_forward(self, hidden_states)

    score_cls.update_priority_scores = update_priority_scores
    moe_cls.forward = forward
    if real:
        _installed = True
    return True
