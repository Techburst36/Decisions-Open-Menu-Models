#!/usr/bin/env python3
"""Offline sandboxed pre-flight smoke test for Check H3 Backbone #2 and Check H2 Instruct model.

Tests:
  1. Qwen/Qwen2.5-0.5B-Instruct loads cleanly offline.
  2. Candidate Backbone #2 (default HuggingFaceTB/SmolLM3-3B-Base; fallback HuggingFaceTB/SmolLM2-1.7B)
     loads cleanly in BF16 and passes a 10-step smoke test with:
     microbatch=1, grad_accum=8, seq_len=256, gradient_checkpointing=True,
     frozen W_vocab, LoRA r=16/alpha=32 on all 7 projections, chunked float32 ChunkedS2BCELoss,
     verifying peak VRAM <= 9.2 GiB (9420.8 MiB) and 0 NaNs.
"""
import argparse
import importlib.util
import json
import math
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_m11b = _load_mod("_m11b_pf", REPO_ROOT / "experiments" / "11b_pretrained_s2" / "model.py")
inject_lora = _m11b.inject_lora
chunked_s2_bce_loss = _m11b.chunked_s2_bce_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone2", default="HuggingFaceTB/SmolLM3-3B-Base")
    ap.add_argument("--check-instruct", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--vram-limit-gib", type=float, default=9.2)
    args = ap.parse_args()

    device = torch.device("cuda")
    print(f"transformers={transformers.__version__}  torch={torch.__version__}  gpu={torch.cuda.get_device_name(0)}")

    # 1) Verify Qwen2.5-0.5B-Instruct loads cleanly
    if args.check_instruct:
        t0 = time.time()
        tok_ins = AutoTokenizer.from_pretrained(args.check_instruct, local_files_only=True)
        m_ins = AutoModelForCausalLM.from_pretrained(args.check_instruct, local_files_only=True, dtype=torch.bfloat16)
        n_ins = sum(p.numel() for p in m_ins.parameters())
        print(f"[H2 Instruct OK] {args.check_instruct}: {n_ins/1e6:.2f}M params, vocab={len(tok_ins)} ({time.time()-t0:.1f}s)")
        del m_ins
        torch.cuda.empty_cache()

    # 2) Test Backbone #2 10-step BF16 S2 smoke test (microbatch=1, grad_accum=8, grad_ckpt=True)
    print(f"\n[H3 Pre-Flight] Testing {args.backbone2} ...")
    t0 = time.time()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    tok = AutoTokenizer.from_pretrained(args.backbone2, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(args.backbone2, local_files_only=True, dtype=torch.bfloat16)
    base.config.use_cache = False
    n_base = sum(p.numel() for p in base.parameters())
    d = int(base.config.hidden_size)
    n_layers = int(base.config.num_hidden_layers)
    V = int(base.lm_head.weight.shape[0])
    tied = base.lm_head.weight.data_ptr() == base.model.embed_tokens.weight.data_ptr()
    print(f"  Loaded {args.backbone2}: {n_base/1e6:.2f}M params, L={n_layers}, d={d}, V={V}, tied={tied}, arch={type(base).__name__}")

    # Inject LoRA r=16 on all 7 projections (plus simulate top-6 Option-LoRA memory budget ~+150MB)
    lora_mods = inject_lora(base.model, r=16, alpha=32.0, dropout=0.05)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    b_head = torch.nn.Linear(d, 1, bias=True, dtype=torch.float32)
    torch.nn.init.zeros_(b_head.weight)
    torch.nn.init.constant_(b_head.bias, -math.log(float(V)))

    base.to(device=device, dtype=torch.bfloat16)
    for m in lora_mods:
        m.lora_A.data = m.lora_A.data.float()
        m.lora_B.data = m.lora_B.data.float()
    b_head.to(device=device, dtype=torch.float32)

    params = [p for p in base.parameters() if p.requires_grad] + list(b_head.parameters())
    n_tr = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=2e-4, betas=(0.9, 0.95))
    print(f"  Trainable LoRA+b_head: {n_tr/1e6:.3f}M params across {len(lora_mods)} Linear modules")

    g = torch.Generator(device=device).manual_seed(42)
    t_train = time.time()
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(args.grad_accum):
            c = torch.randint(10, min(V, 30000), (1, 257), device=device, generator=g)
            x, y = c[:, :-1], c[:, 1:]
            q = base.model(input_ids=x, use_cache=False).last_hidden_state
            b = b_head(q.float()).squeeze(-1)
            loss = chunked_s2_bce_loss(q, b, y, base.lm_head.weight, chunk_size=args.chunk_size)
            assert torch.isfinite(loss), f"Non-finite loss at step {step}"
            loss_acc += float(loss.item()) / args.grad_accum
            (loss / args.grad_accum).backward()
        assert base.lm_head.weight.grad is None, "Frozen W_vocab received grad!"
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step in (0, 4, args.steps - 1):
            alloc_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            resv_gb = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
            print(f"  step {step:2d}/{args.steps}  loss={loss_acc:.4f}  alloc={alloc_gb:.2f} GiB  resv={resv_gb:.2f} GiB  ({time.time()-t_train:.1f}s)")

    peak_alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    peak_resv = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
    step_s = (time.time() - t_train) / args.steps
    ok = peak_alloc <= args.vram_limit_gib
    res = {
        "backbone2": args.backbone2,
        "arch": type(base).__name__,
        "n_base_params": n_base,
        "n_layers": n_layers,
        "d": d,
        "vocab_size": V,
        "tied_embeddings": tied,
        "n_trainable_lora": n_tr,
        "peak_alloc_gib": round(peak_alloc, 3),
        "peak_reserved_gib": round(peak_resv, 3),
        "sec_per_step_mb1_ga8": round(step_s, 3),
        "est_2000_steps_min": round(step_s * 2000 / 60.0, 1),
        "vram_limit_gib": args.vram_limit_gib,
        "passes_vram_limit": ok,
    }
    print(f"\n[PRE-FLIGHT RESULT] {json.dumps(res, indent=2)}")
    out_p = HERE / "data" / f"preflight_{args.backbone2.replace('/', '_')}.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n")
    if not ok:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
