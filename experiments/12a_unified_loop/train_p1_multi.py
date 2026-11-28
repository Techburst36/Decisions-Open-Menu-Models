#!/usr/bin/env python3
"""Stage 1 of Experiment 12a_unified_loop: Train P1_multi (4-Domain Balanced S2 Backbone, 2,000 steps)
and run the exact 12c M1 + M3 OOD calibration & Hard-Ban audit BEFORE Stage 2.

Usage:
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python experiments/12a_unified_loop/train_p1_multi.py --name p1_multi --steps 2000
"""
import argparse
import functools
import importlib.util
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EXP11B_DIR = REPO_ROOT / "experiments" / "11b_pretrained_s2"
EXP12C_DIR = REPO_ROOT / "experiments" / "12c_hardening"

print = functools.partial(print, flush=True)


def _load_module(mod_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_m11b = _load_module("_exp11b_model_p1m", EXP11B_DIR / "model.py")
PretrainedS2LM = _m11b.PretrainedS2LM
chunked_s2_bce_loss = _m11b.chunked_s2_bce_loss

_e11b = _load_module("_exp11b_eval_p1m", EXP11B_DIR / "eval.py")
binary_auroc = _e11b.binary_auroc


def get_git_info() -> dict:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip())
    except Exception:
        sha, dirty = "unknown", True
    return {"git_sha": sha, "git_dirty": dirty}


def sample_balanced_4domain_batch(
    domains: list[torch.Tensor],
    rng: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Draw exact 1 chunk from each of the 4 domains -> (4, 257) exact 25/25/25/25 balance every micro-batch."""
    rows = []
    for d_chunks in domains:
        idx = int(torch.randint(0, len(d_chunks), (1,), generator=rng).item())
        rows.append(d_chunks[idx])
    return torch.stack(rows, dim=0).to(device, dtype=torch.long, non_blocking=True)


@torch.no_grad()
def ridge_calibrate_4domain(
    model: PretrainedS2LM,
    domains: list[torch.Tensor],
    device: torch.device,
    chunks_per_domain: int = 8,
    ridge_lambda: float = 1.0,
    chunk_size: int = 128,
    seed: int = 42,
) -> dict:
    """Balanced 4-domain float64 ridge fit of b(q_t) = w_b · q_t + b_0 on frozen P0 (8,192 pos = 2,048/domain)."""
    model.eval()
    rng = torch.Generator().manual_seed(seed)
    d = model.d
    XtX = torch.zeros((d + 1, d + 1), dtype=torch.float64, device=device)
    Xty = torch.zeros((d + 1,), dtype=torch.float64, device=device)
    y_sum = y_sum2 = 0.0
    n_pos = 0

    with model.disable_adapter():
        for _ in range(chunks_per_domain):
            c = sample_balanced_4domain_batch(domains, rng, device)  # (4, 257) = 1,024 pos (256/domain)
            q = model.hidden(c[:, :-1]).reshape(-1, d)
            N_b = q.shape[0]
            target_b = torch.empty((N_b,), dtype=torch.float64, device=device)
            for i in range(0, N_b, chunk_size):
                j = min(N_b, i + chunk_size)
                lg = F.linear(q[i:j], model.w_vocab).float()
                target_b[i:j] = -torch.logsumexp(lg, dim=-1).double()
            phi = torch.cat([q.double(), torch.ones((N_b, 1), dtype=torch.float64, device=device)], dim=1)
            XtX += phi.T @ phi
            Xty += phi.T @ target_b
            y_sum += target_b.sum().item()
            y_sum2 += (target_b ** 2).sum().item()
            n_pos += N_b

    reg = torch.eye(d + 1, dtype=torch.float64, device=device) * ridge_lambda
    reg[d, d] = 0.0
    theta = torch.linalg.solve(XtX + reg, Xty)
    w_b = theta[:d].float()
    b_0 = theta[d].float()
    model.b_head.weight.copy_(w_b.unsqueeze(0))
    model.b_head.bias.copy_(b_0.unsqueeze(0))

    y_mean = y_sum / n_pos
    ss_tot = max(1e-12, y_sum2 - n_pos * (y_mean ** 2))
    ss_res = max(0.0, y_sum2 - 2.0 * (theta @ Xty).item() + (theta @ (XtX @ theta)).item())
    r2 = 1.0 - ss_res / ss_tot
    rmse = math.sqrt(ss_res / n_pos)
    model.train()
    return {
        "n_positions": n_pos,
        "chunks_per_domain": chunks_per_domain,
        "target_b_mean": y_mean,
        "b0_fitted": float(b_0.item()),
        "wb_l2_norm": float(w_b.norm().item()),
        "ridge_rmse": rmse,
        "ridge_r2": r2,
    }


@torch.no_grad()
def eval_corpus_s2_and_ban(
    model: PretrainedS2LM,
    chunks: torch.Tensor,
    ban_flat_idx: np.ndarray,
    p0_py_ban: np.ndarray | None,
    device: torch.device,
    is_p0: bool = False,
    batch_size: int = 8,
    chunk_size: int = 128,
) -> dict:
    """Exact 12c M1/M3 corpus audit: NLL, E[sum p], and Hard-Ban (P_P0 >= 0.50)."""
    model.eval()
    N_chunks, Tp1 = chunks.shape
    T = Tp1 - 1
    total_pos = N_chunks * T
    w = model.w_vocab

    need_ban = np.full(total_pos, -1, dtype=np.int64)
    need_ban[ban_flat_idx] = np.arange(len(ban_flat_idx), dtype=np.int64)

    p0_py = np.empty(len(ban_flat_idx), dtype=np.float64)
    s2_py = np.empty(len(ban_flat_idx), dtype=np.float64)
    s2_sum = np.empty(len(ban_flat_idx), dtype=np.float64)

    sm_nll_sum = norm_nll_sum = ps_sum = ps_sum2 = 0.0
    n_tok = 0

    ctx = model.disable_adapter() if is_p0 else torch.no_grad()
    with ctx:
        for s in range(0, N_chunks, batch_size):
            c = chunks[s : s + batch_size].to(device, dtype=torch.long)
            x, y = c[:, :-1], c[:, 1:]
            q = model.hidden(x).reshape(-1, model.d)
            y_f = y.reshape(-1)
            b_f = None if is_p0 else model.context_bias(q).float()
            N_b = q.shape[0]
            base_flat = s * T
            for i in range(0, N_b, chunk_size):
                j = min(N_b, i + chunk_size)
                qc, yc = q[i:j], y_f[i:j]
                lg_raw = F.linear(qc, w).float()
                tgt_raw = lg_raw.gather(1, yc.unsqueeze(1)).squeeze(1)
                lse = torch.logsumexp(lg_raw, dim=-1)
                sm_nll_sum += (lse - tgt_raw).double().sum().item()

                slots = need_ban[base_flat + i : base_flat + j]
                has_b = slots >= 0
                if not is_p0:
                    s_lg = lg_raw + b_f[i:j].unsqueeze(1)
                    tgt_s = s_lg.gather(1, yc.unsqueeze(1)).squeeze(1)
                    log_py = F.logsigmoid(tgt_s).double()
                    p_sum = torch.sigmoid(s_lg).double().sum(dim=-1)
                    norm_nll_sum += (torch.log(p_sum + 1e-12) - log_py).sum().item()
                    ps_sum += p_sum.sum().item()
                    ps_sum2 += (p_sum ** 2).sum().item()
                    if has_b.any():
                        loc = np.nonzero(has_b)[0]
                        sl = slots[loc]
                        lt = torch.from_numpy(loc).to(device)
                        s2_py[sl] = torch.sigmoid(tgt_s[lt]).double().cpu().numpy()
                        s2_sum[sl] = p_sum[lt].cpu().numpy()
                else:
                    if has_b.any():
                        loc = np.nonzero(has_b)[0]
                        sl = slots[loc]
                        lt = torch.from_numpy(loc).to(device)
                        p0_py[sl] = torch.exp(tgt_raw[lt] - lse[lt]).double().cpu().numpy()
                n_tok += yc.numel()

    model.train()
    out = {
        "n_positions": n_tok,
        "softmax_nll": sm_nll_sum / n_tok,
        "softmax_ppl": math.exp(sm_nll_sum / n_tok),
    }
    if is_p0:
        out["p0_py"] = p0_py
        return out

    mean_ps = ps_sum / n_tok
    std_ps = math.sqrt(max(0.0, ps_sum2 / n_tok - mean_ps ** 2))
    out.update({
        "norm_nll": norm_nll_sum / n_tok,
        "norm_ppl": math.exp(norm_nll_sum / n_tok),
        "mean_prob_sum": mean_ps,
        "std_prob_sum": std_ps,
    })

    if p0_py_ban is not None:
        def _slice(mask):
            idx = np.nonzero(mask)[0]
            raw_u = 1.0 - s2_sum[idx]
            raw_b = 1.0 - (s2_sum[idx] - s2_py[idx])
            pu = np.clip(raw_u, 0.0, 1.0)
            pb = np.clip(raw_b, 0.0, 1.0)
            sc = np.concatenate([raw_u, raw_b])
            lb = np.concatenate([np.zeros(len(idx), dtype=np.int64), np.ones(len(idx), dtype=np.int64)])
            return {
                "n": int(len(idx)),
                "auroc": binary_auroc(sc, lb),
                "mean_p_null_unbanned": float(pu.mean()),
                "mean_p_null_banned": float(pb.mean()),
                "delta_p_null": float(pb.mean() - pu.mean()),
            }

        out["hard_ban_high_conf_ge_050"] = _slice(p0_py_ban >= 0.50)
        out["hard_ban_low_conf_lt_020_sanity"] = _slice(p0_py_ban < 0.20)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="p1_multi")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--chunk-size", type=int, default=128)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    git_info = get_git_info()

    z_multi = np.load(HERE / "data" / "p1_multi_qwen25.npz")
    domains = [
        torch.from_numpy(z_multi["wt103_chunks"].astype(np.int32)),
        torch.from_numpy(z_multi["ts_chunks"].astype(np.int32)),
        torch.from_numpy(z_multi["code_chunks"].astype(np.int32)),
        torch.from_numpy(z_multi["math_sci_chunks"].astype(np.int32)),
    ]
    z_wt = np.load(EXP11B_DIR / "data" / "wikitext103_qwen25.npz")
    wt_val = torch.from_numpy(z_wt["val_chunks"].astype(np.int32))
    z_ood = np.load(EXP12C_DIR / "data" / "ood_qwen25.npz")
    ood1_ts = torch.from_numpy(z_ood["ood1_tinystories"].astype(np.int32))
    ood2_ha = torch.from_numpy(z_ood["ood2_hs_arc"].astype(np.int32))

    # Deterministic Hard-Ban eval positions matching 11b/12c exact seeds!
    wt_ban_idx = np.random.default_rng(2026).choice(wt_val.shape[0] * 256, size=10000, replace=False)
    o1_ban_idx = np.random.default_rng(2027).choice(ood1_ts.shape[0] * 256, size=5000, replace=False)
    o2_ban_idx = np.random.default_rng(2028).choice(ood2_ha.shape[0] * 256, size=5000, replace=False)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = PretrainedS2LM(
        model_id=args.model,
        arm="p1_s2_convert",
        lora_r=16,
        lora_alpha=32.0,
        lora_dropout=0.05,
        grad_ckpt=False,
        device=device,
    )
    opt_groups, pcounts = model.optimizer_param_groups(base_lr=args.lr)
    all_trainable = [p for g in opt_groups for p in g["params"]]
    print(
        f"[P1_multi] name={args.name}  seed={args.seed}  git={git_info['git_sha'][:7]}  "
        f"trainable={pcounts['total_trainable']/1e6:.3f}M (lora={pcounts['lora']/1e6:.3f}M, b_head={pcounts['b_head']})"
    )

    # Frozen P0 references on all 3 corpora (also gives exact P_P0 >= 0.50 masks!)
    p0_wt = eval_corpus_s2_and_ban(model, wt_val, wt_ban_idx, None, device, is_p0=True)
    p0_o1 = eval_corpus_s2_and_ban(model, ood1_ts, o1_ban_idx, None, device, is_p0=True)
    p0_o2 = eval_corpus_s2_and_ban(model, ood2_ha, o2_ban_idx, None, device, is_p0=True)
    print(
        f"[P0 REF] WT103={p0_wt['softmax_nll']:.4f} | OOD1_TS={p0_o1['softmax_nll']:.4f} | OOD2_HS_ARC={p0_o2['softmax_nll']:.4f}"
    )

    # Step-0 Balanced 4-Domain Ridge Calibration (8,192 pos = 2,048/domain)
    t_r = time.time()
    ridge_stats = ridge_calibrate_4domain(
        model, domains, device, chunks_per_domain=8, ridge_lambda=1.0, chunk_size=args.chunk_size, seed=args.seed
    )
    print(
        f"[STEP-0 4-DOMAIN RIDGE] {ridge_stats['n_positions']:,} pos in {time.time() - t_r:.1f}s | "
        f"mean(-logZ)={ridge_stats['target_b_mean']:.3f}  b0={ridge_stats['b0_fitted']:.3f}  "
        f"||w_b||={ridge_stats['wb_l2_norm']:.4f}  R2={ridge_stats['ridge_r2']:.4f}"
    )

    # Step-0 sanity check across all 3 corpora
    empty_idx = np.array([], dtype=np.int64)
    s0_wt = eval_corpus_s2_and_ban(model, wt_val[:128], empty_idx, None, device, is_p0=False)
    s0_o1 = eval_corpus_s2_and_ban(model, ood1_ts, o1_ban_idx, p0_o1["p0_py"], device, is_p0=False)
    print(
        f"[STEP-0 CHECK] WT128 norm={s0_wt['norm_nll']:.4f} sum_p={s0_wt['mean_prob_sum']:.4f} | "
        f"OOD1_TS norm={s0_o1['norm_nll']:.4f} sum_p={s0_o1['mean_prob_sum']:.4f}"
    )

    warmup_steps = max(1, int(round(args.steps * args.warmup_frac)))
    opt = torch.optim.AdamW(opt_groups, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warmup_steps)
        * 0.5
        * (1.0 + math.cos(math.pi * min(1.0, s / max(1, args.steps)))),
    )

    data_rng = torch.Generator().manual_seed(args.seed + 100)
    run_dir = HERE / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    history = []

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()

    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        tok_acc = 0.0
        for _ in range(args.grad_accum):
            c = sample_balanced_4domain_batch(domains, data_rng, device)
            x, y = c[:, :-1], c[:, 1:]
            q = model.hidden(x)
            b_q = model.context_bias(q)
            l_tok = chunked_s2_bce_loss(q, b_q, y, model.w_vocab, chunk_size=args.chunk_size)
            assert torch.isfinite(l_tok), f"Non-finite loss at step {step}"
            tok_acc += float(l_tok.item()) / args.grad_accum
            (l_tok / args.grad_accum).backward()

        assert model.w_vocab.grad is None, "Frozen W_vocab received a gradient!"
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt.step()
        sched.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            el = time.time() - t0
            vram = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
            print(
                f"step {step:>5}/{args.steps}  tok {tok_acc:.4f}  b0 {model.b_head.bias.item():.3f}  "
                f"lr {sched.get_last_lr()[0]:.2e}  vram {vram:.0f}MiB  ({el:.0f}s)"
            )

        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            ev_wt = eval_corpus_s2_and_ban(model, wt_val[:128], empty_idx, None, device, is_p0=False)
            ev_ts = eval_corpus_s2_and_ban(model, ood1_ts, empty_idx, None, device, is_p0=False)
            row = {
                "step": step + 1,
                "wt128_norm_nll": ev_wt["norm_nll"],
                "wt128_sum_p": ev_wt["mean_prob_sum"],
                "ts_norm_nll": ev_ts["norm_nll"],
                "ts_sum_p": ev_ts["mean_prob_sum"],
                "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(row)
            print(
                f"  [VAL step {step + 1}] WT128={row['wt128_norm_nll']:.4f} (sp={row['wt128_sum_p']:.4f}) | "
                f"TS={row['ts_norm_nll']:.4f} (sp={row['ts_sum_p']:.4f})"
            )

    total_s = time.time() - t0
    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0

    # Full Completion Audit across WT103, OOD-1 TinyStories, and OOD-2 HellaSwag+ARC!
    print("\nRunning full 3-corpus P1_multi completion audit ...")
    aud_wt = eval_corpus_s2_and_ban(model, wt_val, wt_ban_idx, p0_wt["p0_py"], device, is_p0=False)
    aud_o1 = eval_corpus_s2_and_ban(model, ood1_ts, o1_ban_idx, p0_o1["p0_py"], device, is_p0=False)
    aud_o2 = eval_corpus_s2_and_ban(model, ood2_ha, o2_ban_idx, p0_o2["p0_py"], device, is_p0=False)

    # Check Metric 1 Stage-1 pre-registered pass lines
    hb_wt = aud_wt["hard_ban_high_conf_ge_050"]
    hb_o1 = aud_o1["hard_ban_high_conf_ge_050"]
    hb_o2 = aud_o2["hard_ban_high_conf_ge_050"]
    ts_delta_vs_12c = aud_o1["norm_nll"] - 2.7795396482836465

    p1m_pass = bool(
        (0.95 <= aud_wt["mean_prob_sum"] <= 1.05)
        and (0.95 <= aud_o1["mean_prob_sum"] <= 1.05)
        and (0.90 <= aud_o2["mean_prob_sum"] <= 1.10)
        and (hb_wt["auroc"] >= 0.96 and hb_wt["delta_p_null"] >= 0.65)
        and (hb_o1["auroc"] >= 0.95 and hb_o1["delta_p_null"] >= 0.60)
        and (hb_o2["auroc"] >= 0.95 and hb_o2["delta_p_null"] >= 0.60)
        and (ts_delta_vs_12c <= -0.50)
    )

    audit = {
        "git_sha": git_info["git_sha"],
        "seed": args.seed,
        "p0_ref": {
            "wt103_nll": p0_wt["softmax_nll"],
            "ood1_ts_nll": p0_o1["softmax_nll"],
            "ood2_hs_arc_nll": p0_o2["softmax_nll"],
        },
        "wt103": aud_wt,
        "ood1_tinystories": aud_o1,
        "ood2_hs_arc": aud_o2,
        "ts_delta_vs_12c_p1": ts_delta_vs_12c,
        "p1_multi_closes_12c_m3_pass": p1m_pass,
    }

    ckpt = {
        "trainable_state": model.trainable_state_dict(),
        "git_info": git_info,
        "args": vars(args),
        "param_counts": pcounts,
        "ridge_stats": ridge_stats,
        "learned_scalars": {
            "b0": float(model.b_head.bias.item()),
            "wb_l2_norm": float(model.b_head.weight.detach().float().norm().item()),
        },
        "history": history,
        "audit": audit,
        "train_seconds": total_s,
        "peak_vram_mb": peak_vram,
    }
    torch.save(ckpt, run_dir / "model.pt")
    (run_dir / "p1_multi_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    (run_dir / "train_summary.json").write_text(
        json.dumps({k: v for k, v in ckpt.items() if k != "trainable_state"}, indent=2) + "\n"
    )

    print("\n" + "=" * 104)
    print(f"P1_MULTI COMPLETION AUDIT ({total_s:.0f}s, {peak_vram:.0f} MiB)  ->  {'PASS' if p1m_pass else 'FAIL'}")
    print("=" * 104)
    print(f"  WT103       : norm_NLL={aud_wt['norm_nll']:.4f} (P0 {p0_wt['softmax_nll']:.4f})  E[sum p]={aud_wt['mean_prob_sum']:.4f}  HardBan AUC={hb_wt['auroc']:.4f} dP={hb_wt['delta_p_null']:+.4f}")
    print(f"  OOD1 TinySt : norm_NLL={aud_o1['norm_nll']:.4f} (P0 {p0_o1['softmax_nll']:.4f}, vs 12c P1: {ts_delta_vs_12c:+.4f} <= -0.50)  E[sum p]={aud_o1['mean_prob_sum']:.4f}  HardBan AUC={hb_o1['auroc']:.4f} dP={hb_o1['delta_p_null']:+.4f}")
    print(f"  OOD2 HS+ARC : norm_NLL={aud_o2['norm_nll']:.4f} (P0 {p0_o2['softmax_nll']:.4f})  E[sum p]={aud_o2['mean_prob_sum']:.4f}  HardBan AUC={hb_o2['auroc']:.4f} dP={hb_o2['delta_p_null']:+.4f}")


if __name__ == "__main__":
    main()
