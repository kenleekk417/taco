#!/usr/bin/env python
"""Greedy token ids from HybriMoE, for the golden test (tests/golden/README.md).

    python scripts/generate_tokens.py < tests/golden/prompts.jsonl > tests/golden/outputs.jsonl
    GENERATE_CMD="python scripts/generate_tokens.py" pytest tests/test_golden.py

stdin:  one prompt per line, either {"id", "prompt": "..."} (one user turn) or
        {"id", "messages": [{"role", "content"}, ...]} (the format in issue #21). The two give the
        same tokens for a single user turn. Every line is checked before the model loads.
stdout: one {"id", "token_ids"} per line, nothing else. Everything the library prints (including
        C++ output on file descriptor 1) is sent to stderr, so stdout stays valid JSON lines.

Loading mirrors ktransformers/local_chat.py at HybriMoE 508a85b, with three differences:
- decoding is greedy: prefill_and_generate hard-codes do_sample=True (util/utils.py:182), so we
  force do_sample=False through model._prepare_generation_config;
- cpu_infer is a flag (local_chat's argparse block does not expose it);
- the default rule file is DeepSeek-V2-Chat-gpu.yaml, the one HybriMoE's README uses. It turns on
  the hybrid CPU/GPU experts (KExpertsMarlin + expert cache). DeepSeek-V2-Lite-Chat.yaml runs all
  decode experts on the CPU (KExpertsCPU) and ignores --cache_size.

Also importable: bench/tool_slowdown.py uses load_model() and generate().
"""
import argparse
import json
import os
import platform
import sys
import time

DEFAULT_MODEL_ID = "deepseek-ai/DeepSeek-V2-Lite-Chat"
RULE = "ktransformers/optimize/optimize_rules/DeepSeek-V2-Chat-gpu.yaml"


def usable_cores() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # not Linux
        return os.cpu_count() or 1


def add_model_args(p: argparse.ArgumentParser) -> None:
    hyb = os.environ.get("HYBRIMOE_DIR", "")
    p.add_argument("--model_path", default=os.environ.get("HF_MODEL_ID", DEFAULT_MODEL_ID),
                   help="HF id or local dir with config.json + tokenizer (weights come from the GGUF)")
    p.add_argument("--gguf_path", default=os.environ.get("GGUF_PATH"),
                   help="directory holding only this model's .gguf file(s)")
    p.add_argument("--optimize_config_path", default=os.path.join(hyb, RULE) if hyb else None)
    p.add_argument("--cache_size", type=int, default=16, help="experts per layer kept on the GPU")
    p.add_argument("--prefetch_size", type=int, default=0)
    p.add_argument("--cpu_infer", type=int, default=min(10, usable_cores()),
                   help="HybriMoE CPU threads; N gives N-1 expert threads (default: min(10, usable cores))")
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--chunk_prefill_size", type=int, default=8192)
    p.add_argument("--use_cuda_graph", action="store_true")


def check_args(args: argparse.Namespace) -> None:
    missing = [n for n in ("gguf_path", "optimize_config_path") if not getattr(args, n)]
    if missing:
        sys.exit(f"missing {', '.join('--' + m for m in missing)} "
                 "(or source $WORK/hybrimoe_env.sh to set GGUF_PATH and HYBRIMOE_DIR)")
    for n in ("gguf_path", "optimize_config_path"):
        if not os.path.exists(getattr(args, n)):
            sys.exit(f"--{n} does not exist: {getattr(args, n)}")


def force_greedy(model) -> None:
    orig = model._prepare_generation_config

    def greedy(generation_config, **kwargs):
        kwargs["do_sample"] = False
        return orig(generation_config, **kwargs)

    model._prepare_generation_config = greedy


def load_model(args: argparse.Namespace):
    """Build the model like local_chat.py does. Returns (model, tokenizer, config)."""
    import torch
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig
    from ktransformers.server.config.config import Config

    Config().cpu_infer = args.cpu_infer  # read when the first KExpertsCPU is built
    from ktransformers.local_chat import custom_models
    from ktransformers.optimize.optimize import optimize_and_load_gguf

    torch.set_grad_enabled(False)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    torch.set_default_dtype(config.torch_dtype)
    arch = config.architectures[0]
    with torch.device("meta"):
        if "Qwen2Moe" in arch or "Mixtral" in arch:
            config._attn_implementation = "flash_attention_2"
        if "Llama" in arch:
            config._attn_implementation = "eager"
        model = custom_models[arch](config)
    config.load_size = [args.cache_size] * config.num_hidden_layers
    config.prefetch_size = args.prefetch_size
    optimize_and_load_gguf(model, args.optimize_config_path, args.gguf_path, config)
    try:
        model.generation_config = GenerationConfig.from_pretrained(args.model_path)
    except Exception as e:  # same fallback as local_chat.py
        print(f"no generation config ({e}); using defaults", file=sys.stderr)
        model.generation_config = GenerationConfig()
    if model.generation_config.pad_token_id is None:
        model.generation_config.pad_token_id = model.generation_config.eos_token_id
    model.eval()
    force_greedy(model)
    if getattr(args, "use_cuda_graph", False):
        # the capture fails under the -gpu rule file without this (src/gpu/full_graph.py)
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from src.gpu.full_graph import install
        install()
    return model, tokenizer, config


def read_prompts(lines) -> list:
    """Parse stdin lines into [(id, messages)]. Exits with the line number on a bad line, so a
    typo fails at once instead of after the model has loaded."""
    out, seen = [], set()
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as e:
            sys.exit(f"stdin line {n}: not valid JSON ({e})")
        pid = rec.get("id") if isinstance(rec, dict) else None
        if not isinstance(pid, str) or not pid:
            sys.exit(f"stdin line {n}: missing \"id\"")
        if pid in seen:
            sys.exit(f"stdin line {n}: duplicate id {pid!r}")
        seen.add(pid)
        if "messages" in rec:
            msgs = rec["messages"]
            if (not isinstance(msgs, list) or not msgs
                    or not all(isinstance(m, dict) and isinstance(m.get("role"), str)
                               and isinstance(m.get("content"), str) for m in msgs)):
                sys.exit(f"stdin line {n} ({pid}): \"messages\" must be a non-empty list of "
                         "{\"role\", \"content\"} objects")
            msgs = [{"role": m["role"], "content": m["content"]} for m in msgs]
        elif isinstance(rec.get("prompt"), str):
            msgs = [{"role": "user", "content": rec["prompt"]}]
        else:
            sys.exit(f"stdin line {n} ({pid}): needs \"prompt\" (a string) or \"messages\"")
        out.append((pid, msgs))
    return out


def generate(model, tokenizer, config, prompt, args: argparse.Namespace):
    """One chat turn. `prompt` is a string (one user turn) or a list of {"role", "content"}
    messages. Returns (token_ids, prefill_s, decode_s)."""
    from ktransformers.operators.flashinfer_wrapper import flashinfer_enabled
    from ktransformers.util.utils import get_compute_capability, prefill_and_generate
    from ktransformers.util.vendors import GPUVendor, device_manager

    messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
    input_tensor = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
    kw = dict(mode="normal", force_think=False, chunk_prefill_size=args.chunk_prefill_size)
    if (platform.system() != "Windows"
            and config.architectures[0] in ("DeepseekV2ForCausalLM", "DeepseekV3ForCausalLM")
            and flashinfer_enabled and get_compute_capability() >= 8
            and device_manager.gpu_vendor == GPUVendor.NVIDIA):
        kw.update(use_flashinfer_mla=True, num_heads=config.num_attention_heads,
                  head_dim_ckv=config.kv_lora_rank, head_dim_kpe=config.qk_rope_head_dim,
                  q_head_dim=config.qk_rope_head_dim + config.qk_nope_head_dim)
    tokens, prefill_s, _, decode_s = prefill_and_generate(
        model, tokenizer, input_tensor.cuda(), args.max_new_tokens, args.use_cuda_graph, **kw)
    return [int(t) for t in tokens], float(prefill_s), float(decode_s)


def json_stdout():
    """Keep a private handle on the real stdout; point fd 1 (Python and C++) at stderr."""
    sys.stdout.flush()
    out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_model_args(p)
    p.add_argument("--experts", choices=["hss", "cpu"], default="hss",
                   help="decode experts: HybriMoE's split, or every routed expert on the CPU "
                        "(src/gpu/expert_place.py). With --use_cuda_graph, give cpu so that the eager steps "
                        "before the capture place experts as the graph does")
    p.add_argument("--layer_graphs", action="store_true",
                   help="CUDA graphs for each layer's attention and norms, HSS and the MoE eager "
                        "(src/gpu/layer_graphs.py): check its tokens against the plain run")
    args = p.parse_args()
    check_args(args)
    prompts = read_prompts(sys.stdin)
    out = json_stdout()
    t0 = time.time()
    model, tokenizer, config = load_model(args)
    print(f"[generate_tokens] model loaded in {time.time() - t0:.0f}s, cpu_infer={args.cpu_infer}, "
          f"cache_size={args.cache_size}, {len(prompts)} prompts", file=sys.stderr)
    if args.experts != "hss":
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from ktransformers.operators.experts import KExpertsCache
        from src.gpu.expert_place import install as place_experts
        place_experts(KExpertsCache._instance, args.experts)
    graphs = None
    if args.layer_graphs:
        if args.use_cuda_graph:
            sys.exit("--layer_graphs and --use_cuda_graph exclude each other")
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from src.gpu.layer_graphs import LayerGraphs
        graphs = LayerGraphs(model)
    for pid, messages in prompts:
        ids, prefill_s, decode_s = generate(model, tokenizer, config, messages, args)
        out.write(json.dumps({"id": pid, "token_ids": ids}) + "\n")
        # the first token comes from prefill; decode_s covers the other len(ids) - 1
        tps = (len(ids) - 1) / decode_s if decode_s > 0 and len(ids) > 1 else float("nan")
        print(f"[generate_tokens] {pid}: {len(ids)} tokens, prefill {prefill_s:.2f}s, "
              f"decode {tps:.2f} tok/s", file=sys.stderr)
        if graphs is not None:
            print(f"[generate_tokens] {pid}: layer graphs {graphs.stats.summary()}", file=sys.stderr)
            graphs.stats.reset()
    out.close()


if __name__ == "__main__":
    main()
