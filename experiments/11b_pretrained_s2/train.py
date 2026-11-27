#!/usr/bin/env python3
"""Train P1 (p1_s2_convert) or P2 (p2_s2_unified) on Qwen/Qwen2.5-0.5B + wikitext-103 for Experiment 11b.

Usage:
  .venv/bin/python experiments/11b_pretrained_s2/train.py --arm p1_s2_convert --name p1_s2_convert --steps 2000
  .venv/bin/python experiments/11b_pretrained_s2/train.py --arm p2_s2_unified --name p2_s2_unified --steps 2000
"""
import argparse
import functools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DATA_DIR_DEFAULT = HERE / "data"
sys.path.insert(0, str(HERE))

from data import WikiSpanIndex, sample_valid_cuts_gpu  # noqa: E402
from model import PretrainedS2LM, chunked_s2_bce_loss  # noqa: E402

print = functools.partial(print, flush=True)

TRAIN_SPAN_LS = (2, 4, 8, 16)


def verify_chunked_bce_exactness(model: PretrainedS2LM, device: torch.device):
    """Assert ChunkedS2BCELoss forward, grad_q, and grad_b match naive float32 autograd BCE."""
    N = 12
    g = torch.Generator(device=device).manual_seed(7)
    q0 = torch.randn((N, model.d), device=device, dtype=torch.bfloat16, generator=g)
    b0 = torch.full((N,), -12.0, device=device, dtype=torch.float32)
    y0 = torch.randint(0, model.vocab_size, (N,), device=device, generator=g)
    w = model.w_vocab  # frozen bf16

    # Naive unchunked autograd reference
    q_ref = q0.clone().detach().requires_grad_(True)
    b_ref = b0.clone().detach().requires_grad_(True)
    lg_ref = F.linear(q_ref, w).float() + b_ref.unsqueeze(1)
    loss_ref = (F.softplus(lg_ref).sum(dim=-1) - lg_ref.gather(1, y0.unsqueeze(1)).squeeze(1)).mean()
    loss_ref.backward()

    # Chunked custom autograd (chunk_size=4 to exercise multi-chunk accumulation)
    q_chk = q0.clone().detach().requires_grad_(True)
    b_chk = b0.clone().detach().requires_grad_(True)
    loss_chk = chunked_s2_bce_loss(q_chk, b_chk, y0, w, chunk_size=4)
    loss_chk.backward()

    diff_loss = abs(float(loss_ref.item()) - float(loss_chk.item()))
    diff_gb = float((b_ref.grad - b_chk.grad).abs().max().item())
    diff_gq = float((q_ref.grad.float() - q_chk.grad.float()).abs().max().item())
    print(f"[CHECK ChunkedS2BCE] loss_diff={diff_loss:.2e}  grad_b_diff={diff_gb:.2e}  grad_q_diff={diff_gq:.2e}")
    assert diff_loss < 1e-4, f"Chunked BCE loss diff too large: {diff_loss}"
    assert diff_gb < 1e-4, f"Chunked BCE grad_b diff too large: {diff_gb}"
    assert diff_gq < 5e-3, f"Chunked BCE grad_q diff too large: {diff_gq}"


@torch.no_grad()
def eval_val_lm(
    model: PretrainedS2LM,
    vchunks: torch.Tensor,
    device: torch.device,
    max_chunks: int = 128,
    batch_size: int = 4,
    chunk_size: int = 128,
    use_p0_frozen: bool = False,
) -> dict:
    """Fast chunked val eval returning P0 softmax NLL or S2 normalized NLL + sum_p."""
    model.eval()
    n_c = min(len(vchunks), max_chunks)
    w = model.w_vocab
    sm_nll_sum = 0.0
    norm_nll_sum = 0.0
    ps_sum = 0.0
    ps_sum2 = 0.0
    n_tok = 0

    was_gc = model._grad_ckpt_enabled and model.base.is_gradient_checkpointing
    if was_gc:
        model.base.gradient_checkpointing_disable()
    try:
        ctx = model.disable_adapter() if use_p0_frozen else torch.no_grad()
        with ctx:
            for s in range(0, n_c, batch_size):
                c = vchunks[s : s + batch_size].to(device, dtype=torch.long)
                x, y = c[:, :-1], c[:, 1:]
                q = model.hidden(x).reshape(-1, model.d)
                y_f = y.reshape(-1)
                b_f = model.context_bias(q).float()
                N_b = q.shape[0]
                for i in range(0, N_b, chunk_size):
                    j = min(N_b, i + chunk_size)
                    lg_raw = F.linear(q[i:j], w).float()
                    yc = y_f[i:j]
                    # Softmax NLL
                    tgt_raw = lg_raw.gather(1, yc.unsqueeze(1)).squeeze(1)
                    sm_nll_sum += (torch.logsumexp(lg_raw, dim=-1) - tgt_raw).double().sum().item()
                    # S2 normalized NLL + sum_p
                    s_lg = lg_raw + b_f[i:j].unsqueeze(1)
                    log_py = F.logsigmoid(s_lg.gather(1, yc.unsqueeze(1)).squeeze(1)).double()
                    p_sum = torch.sigmoid(s_lg).double().sum(dim=-1)
                    norm_nll_sum += (torch.log(p_sum + 1e-12) - log_py).sum().item()
                    ps_sum += p_sum.sum().item()
                    ps_sum2 += (p_sum ** 2).sum().item()
                    n_tok += yc.numel()
    finally:
        if was_gc:
            model.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.base.enable_input_require_grads()
    model.train()
    mean_ps = ps_sum / n_tok
    std_ps = math.sqrt(max(0.0, ps_sum2 / n_tok - mean_ps ** 2))
    return {
        "n_tok": n_tok,
        "softmax_nll": sm_nll_sum / n_tok,
        "norm_nll": norm_nll_sum / n_tok,
        "mean_prob_sum": mean_ps,
        "std_prob_sum": std_ps,
    }


def compute_p2_span_loss(
    model: PretrainedS2LM,
    c: torch.Tensor,
    y: torch.Tensor,
    q: torch.Tensor,
    train_index: WikiSpanIndex,
    n_cuts: int,
    eos_id: int,
    gpu_rng: torch.Generator,
    check_alignment: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Compute P2 multi-granularity hard-decoy BCE across L in {2, 4, 8, 16}."""
    B = c.shape[0]
    device = c.device
    t_pos = sample_valid_cuts_gpu(c, n_cuts, max(TRAIN_SPAN_LS), eos_id, gpu_rng)  # (B, P)
    N = B * n_cuts
    q_cut = q.gather(1, t_pos.unsqueeze(-1).expand(B, n_cuts, model.d)).reshape(N, model.d)
    b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, n_cuts).reshape(N)
    t_flat = t_pos.reshape(N)
    y_cut = y[b_idx, t_flat]

    losses = []
    lg_stats = []
    valid_fracs = []
    for L in TRAIN_SPAN_LS:
        off = torch.arange(1, L + 1, device=device).unsqueeze(0)
        true_L = c[b_idx.unsqueeze(1), t_flat.unsqueeze(1) + off]  # (N, L)
        if check_alignment:
            assert (true_L[:, 0] == y_cut).all().item(), f"First-token misalignment at L={L}!"
        cands, labels, vmask = train_index.sample_train_menus_gpu(true_L, L, gen=gpu_rng)  # (N, 16, L)
        K = cands.shape[1]
        # Deduplicate identical spans within this micro-batch for faster frozen self-encoding
        flat_c = cands.reshape(N * K, L)
        uniq_c, inv = torch.unique(flat_c, dim=0, return_inverse=True)
        uniq_vecs = model.encode_options_self(uniq_c, opt_mask=None, batch_size=512)  # (U, d)
        vecs = uniq_vecs[inv].view(N, K, model.d)
        lg = model.score_option_vecs(q_cut, vecs)  # (N, 16) float32
        bce = F.binary_cross_entropy_with_logits(lg, labels, reduction="none")
        v_f = vmask.float()
        losses.append((bce * v_f).sum() / v_f.sum().clamp(min=1.0))
        if check_alignment:
            lg_stats.append(lg.detach())
            valid_fracs.append(v_f.mean().item())

    l_opt = sum(losses) / len(losses)
    info = {}
    if check_alignment:
        info["opt_logit_std"] = float(torch.cat(lg_stats, dim=0).std().item())
        info["valid_opt_frac"] = float(np.mean(valid_fracs))
    return l_opt, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["p1_s2_convert", "p2_s2_unified"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--data-dir", default=str(DATA_DIR_DEFAULT))
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--cuts", type=int, default=4)
    ap.add_argument("--opt-weight", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3, help="LR for randomly initialized P_opt + b_opt head")
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--chunk-size", type=int, default=128)
    ap.add_argument("--ridge-batches", type=int, default=128)
    ap.add_argument("--ridge-lambda", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    data_dir = Path(args.data_dir)
    meta = json.loads((data_dir / "meta.json").read_text())
    eos_id = int(meta["eos_token_id"])
    V_model = int(meta["vocab_size_model"])

    z = np.load(data_dir / "wikitext103_qwen25.npz")
    train_chunks_np = z["train_chunks"].astype(np.int32)
    val_chunks_np = z["val_chunks"].astype(np.int32)
    train_chunks = torch.from_numpy(train_chunks_np)
    val_chunks = torch.from_numpy(val_chunks_np)

    train_index = None
    if args.arm == "p2_s2_unified":
        t_idx = time.time()
        train_index = WikiSpanIndex(
            train_chunks_np, V_model, max_len=16, cap_per_tok=256, rand_pool_size=400_000,
            eos_id=eos_id, seed=1234, device=device,
        )
        print(f"Built wikitext-103 train span index in {time.time() - t_idx:.2f}s: {train_index.stats_str()}")

    # Deterministic init (identical LoRA + b_head init for P1 and P2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = PretrainedS2LM(
        model_id=args.model,
        arm=args.arm,
        lora_r=16,
        lora_alpha=32.0,
        lora_dropout=0.05,
        opt_dropout=0.1,
        grad_ckpt=(not args.no_grad_ckpt),
        device=device,
    )
    opt_groups, pcounts = model.optimizer_param_groups(base_lr=args.lr, head_lr=args.head_lr)
    all_trainable = [p for g in opt_groups for p in g["params"]]
    print(
        f"arm={args.arm}  name={args.name}  base={pcounts['total_base']/1e6:.2f}M (frozen)  "
        f"trainable={pcounts['total_trainable']/1e6:.3f}M "
        f"(lora={pcounts['lora']/1e6:.3f}M @ {args.lr:.1e}, b_head={pcounts['b_head']}, "
        f"opt_proj+b={pcounts['opt_proj_and_b']/1e6:.3f}M @ {args.head_lr:.1e}; "
        f"wd0.01={pcounts['decay_params']/1e6:.3f}M, wd0.0={pcounts['nodecay_params']/1e3:.2f}k)"
    )

    # Verify ChunkedS2BCELoss exactness before step 0
    verify_chunked_bce_exactness(model, device)

    # Mandatory Step-0 Ridge Calibration of b(q_t) on frozen P0 (128 wikitext-103 train batches)
    t_r = time.time()
    ridge_stats = model.ridge_calibrate_b_head(
        train_chunks, device, n_batches=args.ridge_batches, batch_size=args.micro_batch,
        ridge_lambda=args.ridge_lambda, chunk_size=args.chunk_size, seed=42,
    )
    print(
        f"[STEP-0 RIDGE CALIB] {ridge_stats['n_positions']:,} pos in {time.time() - t_r:.1f}s | "
        f"mean(-logZ)={ridge_stats['target_b_mean']:.3f}  b0={ridge_stats['b0_fitted']:.3f}  "
        f"||w_b||={ridge_stats['wb_l2_norm']:.4f}  RMSE={ridge_stats['ridge_rmse']:.4f}  R2={ridge_stats['ridge_r2']:.4f}"
    )

    # Step-0 Val Assertions BEFORE step 1
    step0_val = eval_val_lm(model, val_chunks, device, max_chunks=128, batch_size=args.micro_batch, chunk_size=args.chunk_size)
    p0_nll = step0_val["softmax_nll"]
    s2_nll0 = step0_val["norm_nll"]
    ps0 = step0_val["mean_prob_sum"]
    print(
        f"[STEP-0 VAL CHECK] P0_softmax_NLL={p0_nll:.4f}  S2_norm_NLL={s2_nll0:.4f} "
        f"(delta={s2_nll0 - p0_nll:+.4f} <= +0.15)  E[sum p]={ps0:.4f}±{step0_val['std_prob_sum']:.4f} (in [0.75, 1.30])"
    )
    assert 0.75 <= ps0 <= 1.30, f"Step-0 E[sum sigmoid]={ps0:.4f} outside [0.75, 1.30]!"
    assert s2_nll0 <= p0_nll + 0.15, f"Step-0 S2 NLL {s2_nll0:.4f} exceeds P0 {p0_nll:.4f} + 0.15!"

    # P2 step-0 assertions: padded-vs-unpadded exactness, logit std balance, frozen W_vocab check
    p2_step0 = {}
    if args.arm == "p2_s2_unified":
        model.eval()
        with torch.no_grad():
            s4 = torch.tensor([[100, 200, 300, 400], [50, 150, 250, 350]], dtype=torch.long, device=device)
            s8 = torch.full((2, 8), eos_id, dtype=torch.long, device=device)
            s8[:, :4] = s4
            m8 = torch.zeros((2, 8), dtype=torch.bool, device=device)
            m8[:, :4] = True
            v_unp = model.encode_options_self(s4, opt_mask=None)
            v_pad = model.encode_options_self(s8, opt_mask=m8)
            pad_diff = float((v_unp - v_pad).abs().max().item())
            assert pad_diff < 5e-3, f"Padded vs unpadded E_self mismatch: {pad_diff}"

            c_chk = train_chunks[: args.micro_batch].to(device, dtype=torch.long)
            q_chk = model.hidden(c_chk[:, :-1])
            # Estimate static token logit std on a sample of 128 positions
            q_s = q_chk.reshape(-1, model.d)[:128]
            tok_lg_std = float(F.linear(q_s, model.w_vocab).float().std().item())
            probe_rng = torch.Generator(device=device).manual_seed(args.seed + 7000)
            l_opt0, oinfo = compute_p2_span_loss(
                model, c_chk, c_chk[:, 1:], q_chk, train_index, args.cuts, eos_id, probe_rng, check_alignment=True
            )
            opt_lg_std = oinfo["opt_logit_std"]
            std_ratio = opt_lg_std / max(tok_lg_std, 1e-8)
            p2_step0 = {
                "step0_l_opt": float(l_opt0.item()),
                "step0_tok_logit_std": tok_lg_std,
                "step0_opt_logit_std": opt_lg_std,
                "step0_std_ratio": std_ratio,
                "step0_valid_opt_frac": oinfo["valid_opt_frac"],
                "step0_pad_unpad_diff": pad_diff,
            }
            print(
                f"[STEP-0 P2 CHECK] L_opt={l_opt0.item():.4f}  valid_frac={oinfo['valid_opt_frac']:.4f}  "
                f"std(opt/tok)={opt_lg_std:.4f}/{tok_lg_std:.4f}={std_ratio:.3f}x (in [0.5, 2.0])  "
                f"pad_diff={pad_diff:.2e}  W_vocab.requires_grad={model.w_vocab.requires_grad}"
            )
            assert 0.5 <= std_ratio <= 2.0, f"Step-0 opt/tok logit std ratio {std_ratio:.3f} outside [0.5, 2.0]!"
            assert not model.w_vocab.requires_grad, "W_vocab must stay frozen!"
        model.train()

    warmup_steps = max(1, int(round(args.steps * args.warmup_frac)))
    opt = torch.optim.AdamW(opt_groups, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warmup_steps)
        * 0.5
        * (1.0 + math.cos(math.pi * min(1.0, s / max(1, args.steps)))),
    )

    data_rng = torch.Generator().manual_seed(args.seed + 100)
    gpu_rng = torch.Generator(device=device).manual_seed(args.seed + 7000)

    run_dir = HERE / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    history = [{"step": 0, **step0_val}]

    torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None
    t0 = time.time()

    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        tok_loss_acc = 0.0
        opt_loss_acc = 0.0

        for micro in range(args.grad_accum):
            idx = torch.randint(0, len(train_chunks), (args.micro_batch,), generator=data_rng)
            c = train_chunks[idx].to(device, dtype=torch.long, non_blocking=True)
            x, y = c[:, :-1], c[:, 1:]

            q = model.hidden(x)  # (B, T, d) bf16
            b_q = model.context_bias(q)  # (B, T) fp32
            l_tok = chunked_s2_bce_loss(q, b_q, y, model.w_vocab, chunk_size=args.chunk_size)

            if args.arm == "p2_s2_unified":
                l_opt, _ = compute_p2_span_loss(
                    model, c, y, q, train_index, args.cuts, eos_id, gpu_rng,
                    check_alignment=(step < 3 and micro == 0),
                )
                loss = l_tok + args.opt_weight * l_opt
                opt_loss_acc += float(l_opt.item()) / args.grad_accum
            else:
                loss = l_tok

            tok_loss_acc += float(l_tok.item()) / args.grad_accum
            assert torch.isfinite(loss), f"Non-finite loss at step {step} micro {micro}: {loss.item()}"
            (loss / args.grad_accum).backward()

        assert model.w_vocab.grad is None, "Frozen W_vocab received a gradient!"
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt.step()
        sched.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            el = time.time() - t0
            vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
            opt_s = f"  opt {opt_loss_acc:.4f}  b_opt {model.b_opt.item():.3f}" if args.arm == "p2_s2_unified" else ""
            print(
                f"step {step:>5}/{args.steps}  tok {tok_loss_acc:.4f}{opt_s}  "
                f"b0 {model.b_head.bias.item():.3f}  lr {sched.get_last_lr()[0]:.2e}  "
                f"vram {vram_mb:.0f}MiB  ({el:.0f}s)"
            )

        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            ev = eval_val_lm(model, val_chunks, device, max_chunks=128, batch_size=args.micro_batch, chunk_size=args.chunk_size)
            ev["step"] = step + 1
            ev["elapsed_s"] = round(time.time() - t0, 1)
            history.append(ev)
            print(
                f"  [VAL step {step + 1}] norm_nll={ev['norm_nll']:.4f} (sm={ev['softmax_nll']:.4f})  "
                f"sum_p={ev['mean_prob_sum']:.4f}±{ev['std_prob_sum']:.4f}"
            )

    total_s = time.time() - t0
    peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    learned_scalars = {
        "b0": float(model.b_head.bias.item()),
        "wb_l2_norm": float(model.b_head.weight.detach().float().norm().item()),
    }
    if args.arm == "p2_s2_unified":
        learned_scalars["b_opt"] = float(model.b_opt.item())
        learned_scalars["out_gain_rms"] = float(model.opt_proj.out_gain.detach().float().pow(2).mean().sqrt().item())

    ckpt = {
        "trainable_state": model.trainable_state_dict(),
        "args": vars(args),
        "param_counts": pcounts,
        "ridge_stats": ridge_stats,
        "step0_val": step0_val,
        "p2_step0": p2_step0,
        "learned_scalars": learned_scalars,
        "history": history,
        "train_seconds": total_s,
        "peak_vram_mb": peak_mem_mb,
    }
    torch.save(ckpt, run_dir / "model.pt")
    summary = {k: v for k, v in ckpt.items() if k != "trainable_state"}
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Done {args.name} in {total_s:.1f}s (peak VRAM {peak_mem_mb:.0f} MiB). Saved {run_dir / 'model.pt'}")


if __name__ == "__main__":
    main()
