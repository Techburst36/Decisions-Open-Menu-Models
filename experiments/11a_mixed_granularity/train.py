#!/usr/bin/env python3
"""Train M0 (detached control) or M1 (unified shared-trunk S2) for Experiment 11a.

Usage:
  python train.py --arm m0_iso_s2     --name m0_iso_s2     --steps 20000
  python train.py --arm m1_unified_s2 --name m1_unified_s2 --steps 20000

Reuses experiments/01_unified_menu/data/tinystories/{data.npz,meta.json,vocab.json}.
Bitwise-identical 5.322M trunk init and identical chunk batch order to 09 Arm A & 10 Arm S2.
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
DATA_DIR_DEFAULT = HERE.parent / "01_unified_menu" / "data" / "tinystories"
sys.path.insert(0, str(HERE))
from model import MixedGranularityS2LM  # noqa: E402
from spans import SpanIndex, sample_valid_cut_positions  # noqa: E402

print = functools.partial(print, flush=True)

TRAIN_SPAN_LENGTHS = (2, 4, 8)


def autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


def binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(scores, kind="mergesort")
    y = labels[order].astype(np.float64)
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    s_sorted = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    n = len(scores)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j + 1)
        i = j
    return float((ranks[y == 1.0].sum() - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


@torch.no_grad()
def quick_val_eval(
    model: MixedGranularityS2LM,
    vchunks: torch.Tensor,
    val_index: SpanIndex,
    device: torch.device,
    batch: int = 64,
    max_batches: int = 20,
) -> dict:
    """Fast periodic val check: full-vocab S2 normalized NLL, sum_p, and L=4,8 hard-decoy stats."""
    model.eval()
    n_chunks = min(len(vchunks), batch * max_batches)
    nll_sum, n_tok = 0.0, 0
    ps_sum, ps_sum2 = 0.0, 0.0

    val_rng = torch.Generator(device=device).manual_seed(9999)
    span_top1 = {4: [], 8: []}
    span_tail_sc = {4: [], 8: []}
    span_tail_lb = {4: [], 8: []}

    for i in range(0, n_chunks, batch):
        c = vchunks[i : i + batch].to(device)
        x, y = c[:, :-1], c[:, 1:]
        with autocast(device):
            q = model.hidden(x)
            v_lg = model.raw_vocab_logits(q)
        s_f = v_lg.float() + model.b_tok.float()
        log_py = F.logsigmoid(s_f.gather(-1, y.unsqueeze(-1)).squeeze(-1)).double()
        p_sum = torch.sigmoid(s_f).double().sum(dim=-1)
        nll_sum += (torch.log(p_sum + 1e-12) - log_py).sum().item()
        ps_sum += p_sum.sum().item()
        ps_sum2 += (p_sum ** 2).sum().item()
        n_tok += y.numel()

        # Quick span hard-decoy probe on 4 cuts/chunk
        t_pos = sample_valid_cut_positions(c, 4, 8, val_rng)  # (B, 4)
        B = c.shape[0]
        q_cut = q.gather(1, t_pos.unsqueeze(-1).expand(B, 4, model.d)).reshape(B * 4, model.d)
        b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, 4).reshape(-1)
        t_flat = t_pos.reshape(-1)
        for L in (4, 8):
            off = torch.arange(1, L + 1, device=device).unsqueeze(0)
            true_L = c[b_idx.unsqueeze(1), t_flat.unsqueeze(1) + off]
            cands, _, vmask = val_index.sample_train_menus_gpu(true_L, L, gen=val_rng)
            with autocast(device):
                lg = model.score_spans(q_cut, cands, respect_arm_detach=False)
            lg_masked = lg.masked_fill(~vmask, float("-inf"))
            span_top1[L].append((lg_masked.argmax(dim=-1) == 0).float().cpu().numpy())
            # Tail-only AUROC: slot 0 vs slots 6..10 (valid only)
            pos_s = lg[:, 0].cpu().numpy()
            tail_s = lg[:, 6:11].cpu().numpy()
            tail_v = vmask[:, 6:11].cpu().numpy()
            span_tail_sc[L].append(np.concatenate([pos_s, tail_s[tail_v]]))
            span_tail_lb[L].append(
                np.concatenate([np.ones(len(pos_s), dtype=np.int64), np.zeros(int(tail_v.sum()), dtype=np.int64)])
            )

    model.train()
    mean_ps = ps_sum / n_tok
    std_ps = math.sqrt(max(0.0, ps_sum2 / n_tok - mean_ps ** 2))
    out = {
        "val_norm_nll": nll_sum / n_tok,
        "mean_prob_sum": mean_ps,
        "std_prob_sum": std_ps,
        "b_tok": float(model.b_tok.item()),
        "b_span": float(model.b_span.item()),
    }
    for L in (4, 8):
        out[f"val_top1_L{L}"] = float(np.concatenate(span_top1[L]).mean())
        out[f"val_tail_auc_L{L}"] = binary_auroc(
            np.concatenate(span_tail_sc[L]), np.concatenate(span_tail_lb[L])
        )
    return out


def compute_span_loss(
    model: MixedGranularityS2LM,
    c: torch.Tensor,
    y: torch.Tensor,
    q: torch.Tensor,
    train_index: SpanIndex,
    n_cuts: int,
    gpu_rng: torch.Generator,
    check_alignment: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Sample P cuts/seq and compute mean valid BCE across L in {2, 4, 8}."""
    B = c.shape[0]
    device = c.device
    t_pos = sample_valid_cut_positions(c, n_cuts, max(TRAIN_SPAN_LENGTHS), gpu_rng)  # (B, P)
    N = B * n_cuts
    q_cut = q.gather(1, t_pos.unsqueeze(-1).expand(B, n_cuts, model.d)).reshape(N, model.d)
    b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, n_cuts).reshape(N)
    t_flat = t_pos.reshape(N)
    y_cut = y[b_idx, t_flat]  # (N,)

    losses = []
    span_logits_for_stats = []
    valid_fracs = []
    for L in TRAIN_SPAN_LENGTHS:
        off = torch.arange(1, L + 1, device=device).unsqueeze(0)  # (1, L)
        true_L = c[b_idx.unsqueeze(1), t_flat.unsqueeze(1) + off]  # (N, L)
        if check_alignment:
            assert (true_L[:, 0] == y_cut).all().item(), f"First-token misalignment at L={L}!"
        cands, labels, vmask = train_index.sample_train_menus_gpu(true_L, L, gen=gpu_rng)
        lg = model.score_spans(q_cut, cands, respect_arm_detach=True)  # (N, 16) float32
        bce = F.binary_cross_entropy_with_logits(lg, labels, reduction="none")
        v_f = vmask.float()
        l_L = (bce * v_f).sum() / v_f.sum().clamp(min=1.0)
        losses.append(l_L)
        if check_alignment:
            span_logits_for_stats.append(lg.detach())
            valid_fracs.append(v_f.mean().item())

    l_span = sum(losses) / len(losses)
    info = {}
    if check_alignment:
        all_lg = torch.cat(span_logits_for_stats, dim=0)
        info["span_logit_std"] = float(all_lg.std().item())
        info["valid_opt_frac"] = float(np.mean(valid_fracs))
    return l_span, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["m0_iso_s2", "m1_unified_s2"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default=str(DATA_DIR_DEFAULT))
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--cuts", type=int, default=8)
    ap.add_argument("--span-weight", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    data_dir = Path(args.data)
    meta = json.loads((data_dir / "meta.json").read_text())
    seq = int(meta["seq"])
    V = int(meta["vocab"])

    t_idx0 = time.time()
    z = np.load(data_dir / "data.npz")
    chunks_np = z["chunks"].astype(np.int16)
    vchunks_np = z["val_chunks"].astype(np.int16)
    chunks = torch.from_numpy(chunks_np.astype(np.int64))
    vchunks = torch.from_numpy(vchunks_np.astype(np.int64))

    train_index = SpanIndex(chunks_np, V, max_len=8, cap_per_tok=512, rand_pool_size=500_000, seed=1234, device=device)
    val_index = SpanIndex(vchunks_np, V, max_len=8, cap_per_tok=512, rand_pool_size=100_000, seed=5678, device=device)
    print(f"Built span indexes in {time.time() - t_idx0:.2f}s:")
    print(f"  train: {train_index.stats_str()}")
    print(f"  val  : {val_index.stats_str()}")

    # Bitwise-identical 5.322M trunk init to 09 Arm A & 10 Arm S2
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = MixedGranularityS2LM(
        vocab=V,
        arm=args.arm,
        d=args.d,
        layers=args.layers,
        heads=args.heads,
        ctx=seq,
        max_span_len=16,
        span_dropout=0.1,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    n_span_params = sum(p.numel() for n, p in model.named_parameters() if n.startswith("span_enc") or n == "b_span")
    decay_p = [p for p in model.parameters() if p.ndim >= 2]
    nodecay_p = [p for p in model.parameters() if p.ndim < 2]
    print(
        f"arm={args.arm}  name={args.name}  params={n_params / 1e6:.3f}M "
        f"(trunk+tok={(n_params - n_span_params)/1e6:.3f}M, E_span+b={n_span_params/1e3:.1f}k; "
        f"wd0.1={sum(p.numel() for p in decay_p)/1e6:.3f}M, wd0.0={sum(p.numel() for p in nodecay_p)/1e3:.2f}k)"
    )

    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
    )
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / max(1, args.warmup))
        * 0.5
        * (1.0 + math.cos(math.pi * min(1.0, s / max(1, args.steps)))),
    )

    # Identical chunk batch order to 09 Arm A & 10 Arm S2
    data_rng = torch.Generator().manual_seed(args.seed)
    gpu_rng = torch.Generator(device=device).manual_seed(args.seed + 7000)

    run_dir = HERE / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)

    history = []
    step0_stats = {}
    t0 = time.time()

    for step in range(args.steps):
        idx = torch.randint(0, len(chunks), (args.batch,), generator=data_rng)
        c = chunks[idx].to(device, non_blocking=True)
        x, y = c[:, :-1], c[:, 1:]

        # Step-0 isolation & balance verification BEFORE step-0 optimizer update
        if step == 0:
            probe_rng = torch.Generator(device=device).manual_seed(args.seed + 7000)
            with autocast(device):
                q_p = model.hidden(x)
                v_lg_p = model.raw_vocab_logits(q_p)
            # Check 1: E_span lookup MUST send exact 0.00e+00 gradient into W_vocab (detach q_p to isolate E_span path)
            probe_rng_e = torch.Generator(device=device).manual_seed(args.seed + 7000)
            with autocast(device):
                l_span_det, _ = compute_span_loss(
                    model, c, y, q_p.detach(), train_index, args.cuts, probe_rng_e, check_alignment=False
                )
            opt.zero_grad(set_to_none=True)
            l_span_det.backward()
            emb_grad_from_espan = (
                0.0 if model.emb.weight.grad is None else float(model.emb.weight.grad.abs().max().item())
            )
            opt.zero_grad(set_to_none=True)

            # Check 2: Full L_span path (verifies M0 trunk grad == 0, M1 trunk grad > 0, and logit std balance)
            with autocast(device):
                l_span_p, pinfo = compute_span_loss(
                    model, c, y, q_p, train_index, args.cuts, probe_rng, check_alignment=True
                )
            l_span_p.backward()
            emb_grad_total = (
                0.0 if model.emb.weight.grad is None else float(model.emb.weight.grad.abs().max().item())
            )
            trunk_grads = [
                p.grad.abs().max().item()
                for n, p in model.named_parameters()
                if (n.startswith("blocks.") or n.startswith("pos.") or n.startswith("ln.")) and p.grad is not None
            ]
            trunk_grad_max = max(trunk_grads) if trunk_grads else 0.0
            span_grads = [
                p.grad.abs().max().item()
                for n, p in model.named_parameters()
                if (n.startswith("span_enc.") or n == "b_span") and p.grad is not None
            ]
            span_grad_max = max(span_grads) if span_grads else 0.0

            tok_std = float(v_lg_p.float().std().item())
            span_std = pinfo["span_logit_std"]
            std_ratio = span_std / max(tok_std, 1e-8)

            logits_f32_p = v_lg_p.float() + model.b_tok.float()
            tgt_lg_p = logits_f32_p.gather(-1, y.unsqueeze(-1)).squeeze(-1)
            l_tok_p = float((F.softplus(logits_f32_p).sum(dim=-1) - tgt_lg_p).mean().item())
            p_sum0 = float(torch.sigmoid(logits_f32_p).sum(dim=-1).mean().item())
            l_span0 = float(l_span_p.item())

            step0_stats = {
                "step0_l_tok": l_tok_p,
                "step0_l_span": l_span0,
                "step0_mean_prob_sum": p_sum0,
                "step0_tok_logit_std": tok_std,
                "step0_span_logit_std": span_std,
                "step0_std_ratio": std_ratio,
                "step0_valid_opt_frac": pinfo["valid_opt_frac"],
                "step0_espan_max_grad_W_vocab": emb_grad_from_espan,
                "step0_l_span_total_grad_W_vocab": emb_grad_total,
                "step0_l_span_max_grad_trunk": trunk_grad_max,
                "step0_l_span_max_grad_E_span": span_grad_max,
            }
            print(
                f"[STEP-0 CHECK {args.arm}] L_tok={l_tok_p:.4f} E[sum p]={p_sum0:.4f} | "
                f"L_span={l_span0:.4f} valid_frac={pinfo['valid_opt_frac']:.4f} | "
                f"std(span/tok)={span_std:.4f}/{tok_std:.4f}={std_ratio:.3f}x | "
                f"grad(E_span->W_vocab)={emb_grad_from_espan:.2e} "
                f"grad(L_span->trunk)={trunk_grad_max:.2e} "
                f"grad(L_span->E_span)={span_grad_max:.2e}"
            )
            assert 9.0 <= l_tok_p <= 11.5, f"Step-0 L_tok {l_tok_p} out of [9.0, 11.5]"
            assert 0.7 <= p_sum0 <= 1.4, f"Step-0 sum_p {p_sum0} out of [0.7, 1.4]"
            assert 0.15 <= l_span0 <= 0.55, f"Step-0 L_span {l_span0} out of [0.15, 0.55]"
            assert 0.5 <= std_ratio <= 2.0, f"Step-0 std ratio {std_ratio} out of [0.5, 2.0]"
            assert emb_grad_from_espan == 0.0, f"E_span leaked gradient into W_vocab: {emb_grad_from_espan}"
            assert span_grad_max > 0.0, "E_span received zero gradient!"
            if args.arm == "m0_iso_s2":
                assert trunk_grad_max == 0.0 and emb_grad_total == 0.0, (
                    f"M0 detached control leaked L_span grad: trunk={trunk_grad_max}, emb={emb_grad_total}"
                )
            else:
                assert trunk_grad_max > 0.0, "M1 unified arm did not propagate L_span grad into trunk!"
            opt.zero_grad(set_to_none=True)

        # Normal forward + backward
        with autocast(device):
            q = model.hidden(x)
            v_lg = model.raw_vocab_logits(q)
            l_span, _ = compute_span_loss(
                model, c, y, q, train_index, args.cuts, gpu_rng, check_alignment=(step < 5)
            )

        logits_f32 = v_lg.float() + model.b_tok.float()
        target_logits = logits_f32.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        l_tok = (F.softplus(logits_f32).sum(dim=-1) - target_logits).mean()

        loss = l_tok + args.span_weight * l_span
        assert torch.isfinite(loss), f"Non-finite loss at step {step}: {loss.item()}"

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            el = time.time() - t0
            print(
                f"step {step:>6}/{args.steps}  tot {loss.item():.4f}  tok {l_tok.item():.4f}  "
                f"span {l_span.item():.4f}  b_tok {model.b_tok.item():.3f}  b_span {model.b_span.item():.3f}  "
                f"lr {sched.get_last_lr()[0]:.2e}  ({el:.0f}s)"
            )

        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            ev = quick_val_eval(model, vchunks, val_index, device)
            ev["step"] = step + 1
            ev["elapsed_s"] = round(time.time() - t0, 1)
            history.append(ev)
            print(
                f"  [VAL step {step + 1}] norm_nll={ev['val_norm_nll']:.4f}  "
                f"sum_p={ev['mean_prob_sum']:.4f}±{ev['std_prob_sum']:.4f}  "
                f"L4 top1={ev['val_top1_L4']:.3f}/tailAUC={ev['val_tail_auc_L4']:.3f}  "
                f"L8 top1={ev['val_top1_L8']:.3f}/tailAUC={ev['val_tail_auc_L8']:.3f}"
            )

    total_s = time.time() - t0
    peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    ckpt = {
        "model": model.state_dict(),
        "args": vars(args),
        "seq": seq,
        "vocab": V,
        "params": n_params,
        "span_params": n_span_params,
        "step0_stats": step0_stats,
        "learned_scalars": {
            "b_tok": float(model.b_tok.item()),
            "b_span": float(model.b_span.item()),
            "out_gain_mean": float(model.span_enc.out_gain.detach().float().mean().item()),
            "out_gain_rms": float(model.span_enc.out_gain.detach().float().pow(2).mean().sqrt().item()),
        },
        "history": history,
        "train_seconds": total_s,
        "peak_vram_mb": peak_mem_mb,
    }
    torch.save(ckpt, run_dir / "model.pt")
    summary = {k: v for k, v in ckpt.items() if k != "model"}
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Done {args.name} in {total_s:.1f}s (peak VRAM {peak_mem_mb:.0f} MiB). Saved {run_dir / 'model.pt'}")


if __name__ == "__main__":
    main()
