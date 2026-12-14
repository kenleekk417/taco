# HybriMoE with TACO's changes

TACO runs on top of HybriMoE. Every number in the paper was measured with HybriMoE at upstream commit
`508a85b` plus the changes in the two patches in this folder:

- `hybrimoe-expert-fixes.patch`: four fixes of the expert cache and the decode attention kernel
  (changes 3 to 6 below);
- `hybrimoe-taco-changes.patch`: the `--cpu_infer` flag, core pinning, the runtime thread cap and core
  set that TACO's CPU side uses, and two `KLinearMarlin` fixes (changes 1, 2 and 7 to 9).

Applied in that order (the other order gives the same files), they are the complete diff from
`508a85b` to the commit of our HybriMoE fork that the experiments ran (`f41c006`). Comments in `src/`,
`bench/` and `tests/` that mention "our HybriMoE fork" refer to that fork. Branch names and commit ids
in those comments (`main`, `feat/thread-cap`, `feat/cpu-pinning`, `f485e64`, `f41c006`) are from the
fork's history. The patches hold the final state of all of them.

| Item | Value |
|---|---|
| Upstream | https://github.com/PKU-SEC-Lab/HybriMoE |
| Base commit | `508a85b9a43dff37124370d8816e411e74827803` ("Change optimize rule path to DeepSeek-V2-Chat-gpu.yaml") |
| Our commit | `f41c00664c9de8665f730ff805b0ea5356e73f00`; `git apply` of both patches on the base gives the same files |
| llama.cpp submodule | `a94e6ff8774b7c9f950d9545baf0ce35e8d1ed2f` (2024-06-17), not upstream's `2189fd3b`. The patches leave submodule pointers out; `scripts/setup_hybrimoe.sh` checks this commit out (`scripts/setup_hybrimoe.md` item 9) |
| pybind11 submodule | unchanged (`c125cc78`) |
| Licence | Apache License 2.0, upstream's licence; `LICENSE` here is upstream's file. The patches are under the same licence |
| Applied by | `scripts/setup_hybrimoe.sh` (step `hybrimoe`; `HYBRIMOE_PATCHES=0` skips them) |

Manually:

```bash
git clone https://github.com/PKU-SEC-Lab/HybriMoE.git hybrimoe
cd hybrimoe
git checkout 508a85b9a43dff37124370d8816e411e74827803
git submodule update --init third_party/pybind11 third_party/llama.cpp
git -C third_party/llama.cpp fetch origin a94e6ff8774b7c9f950d9545baf0ce35e8d1ed2f
git -C third_party/llama.cpp checkout a94e6ff8774b7c9f950d9545baf0ce35e8d1ed2f
git apply /path/to/this/repo/third_party/hybrimoe/hybrimoe-expert-fixes.patch
git apply /path/to/this/repo/third_party/hybrimoe/hybrimoe-taco-changes.patch
```

The second `git apply` warns about a new blank line at the end of `operators/cpuinfer.py`; the patch
still applies. Keep the patches' line endings: `triton_attention.py` uses CRLF, so
`hybrimoe-expert-fixes.patch` has CRLF lines in that file. `.gitattributes` marks `*.patch -text` so
that Git does not convert them; download the raw files rather than copying them from a browser.

## What the patches change

The changes are listed in the order they were made, each with the files it touches:

1. `ktransformers/local_chat.py`: a `--cpu_infer` flag (CPU threads of the expert pool; values below 2 are
   rejected, because the pool would have no worker thread). In `hybrimoe-taco-changes.patch`.
2. `ktransformers_ext/cpu_backend/backend.cpp`, `backend.h`: optional pinning of the CPU expert pool to a
   core list, `EXPERT_CORES=0-11`. `EXPERT_PIN_MODE=set` lets every thread run anywhere in the list
   instead of one core per thread. Unset means upstream behaviour. In `hybrimoe-taco-changes.patch`.
3. `ktransformers/operators/experts.py`: `KExpertsCache.HSS` looked up a CPU expert's routing weight by
   its position in the cached/uncached list instead of the top-k list, so CPU experts used other
   experts' weights. In `hybrimoe-expert-fixes.patch`.
4. `ktransformers/operators/experts.py`: `KExpertsCache.reset_buffer` prefetched layer L+2 instead of
   L+1 into the shared prefill buffer, so the next layer evicted experts it was still using. The
   prefetch is off; each layer loads its own experts. In `hybrimoe-expert-fixes.patch`.
5. `ktransformers/operators/experts.py`: `KExpertsCache.load_expert_weights` could evict a cached expert
   that the same decode step was still reading. Experts in use are no longer evicted. In
   `hybrimoe-expert-fixes.patch`.
6. `ktransformers/operators/triton_attention.py`: the decode attention kernel uses `num_stages=1`. With
   2, Triton 3.0.0 reported "operation scheduled before its operands" and runs of the same prompt gave
   different tokens. In `hybrimoe-expert-fixes.patch`.
7. `cpu_backend/backend.cpp`, `backend.h`, `cpuinfer.h`, `ktransformers_ext/ext_bindings.cpp`,
   `ktransformers/operators/cpuinfer.py`: a runtime thread cap and core set for the CPU expert pool,
   `set_active_threads(n)`, `set_cores(list)`, `active_threads()`, `max_threads()`, all without
   rebuilding the pool. TACO's CPU side (`src/cpu/`) and `bench/expert_under_tools.py` need these. In
   `hybrimoe-taco-changes.patch`.
8. `ktransformers/operators/linear.py`: `KLinearMarlin.forward` fills its padded input with zeros
   (it used uninitialised memory). In `hybrimoe-taco-changes.patch`.
9. `ktransformers/operators/linear.py`: `KLinearMarlin.move` also drops its `weight` reference, so an
   expert moved off the GPU frees its GPU memory. In `hybrimoe-taco-changes.patch`.

Changes 3 to 6 are the four "expert fixes" that `tests/golden/README.md` and `scripts/setup_hybrimoe.md`
(items 11 and 14) describe. The golden outputs in `tests/golden/` were made with upstream plus these
four fixes only, that is with `hybrimoe-expert-fixes.patch` alone.
