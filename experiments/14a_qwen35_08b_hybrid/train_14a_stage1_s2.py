#!/usr/bin/env python3
"""Stage 1 of Experiment 14a_qwen35_08b_hybrid: Zero-Softmax S2 Alignment on Qwen/Qwen3.5-0.8B.

Pipeline:
  1. Assert clean git tree (`git status --porcelain == ""`, except `/tmp/` <=100-step smoke runs).
  2. Load `Qwen/Qwen3.5-0.8B` (6 x [3 x Gated DeltaNet -> 1 x Gated Attention], d=1024, V=248,320)
     and wrap ALL 186 `nn.Linear` projections in `model.language_model.layers[0..23]` (0 vision!).
  3. Measure exact Stock BF16 Softmax NLL baseline (`adapter_mode="base"`) on:
       - WT103 val (1,016 chunks = 260,096 positions)
       - TinyStories val[:196] (196 chunks = 50,176 positions)
       - Chat/Think dev (64 chunks = 16,384 positions = 32 non-thinking + 32 `<think>` CoT)
  4. Closed-Form Exact-S2-Root Newton + Ridge Init of `b(q_t)` (1,025 params on 4,096 balanced train pos).
  5. Step-0 strict gradient-isolation assertions (`visual`, `embed_tokens`, `lm_head`, `opt_lora`,
     `conv1d`, `norms`, `A_log`, `dt_bias` all == 0.0).
  6. 400-step Stage-1 S2 alignment (`ctx-LoRA` r=32 alpha=64 `lr=6e-5` + `b_head` `b_lr=5e-4`, cosine schedule,
     4-domain mix [WT103, TinyStories, Instruct Chat, `<think>` Reasoning], `grad_accum=2`, `chunk_size=32`).
  7. Evaluate P1 across all 3 corpora + WT103 Uniform Menu Drift + Hard-Ban AUROC, verify P1 clears
     `<= 1.02x` stock BF16 on WT103 & TinyStories and `E[sum p] in [0.95, 1.05]`, and save
     `model.pt` + `p1_audit.json`.

Also exports canonical Qwen3.5 M1 evaluation helpers reused identically by `eval_14a_qwen35_08b_hybrid.py`.
"""
import argparse
import contextlib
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
REPO_ROOT = HERE.parents[1]
DATA_DIR = HERE / "data"
CORPORA_NPZ = DATA_DIR / "qwen35_corpora_14a.npz"

sys.path.insert(0, str(HERE))
from hybrid_omm_model import (  # noqa: E402
    QWEN35_MODEL_ID,
    HybridOMM35LM,
    check_clean_git,
    chunked_s2_bce_loss,
    fit_b_head_ridge_exact_s2,
)

print = functools.partial(print, flush=True)

EVAL_KS = (2, 8, 32, 128, 1024)
M1_SEEDS = {
    "wt103_ban": 2026,
    "ts_ban": 2027,
    "wt103_fixed_menus": 7777,
    "b_ridge_init": 1410,
}


# ==============================================================================
# CANONICAL M1 METRICS (EXACT 11b/12a/12f/13d DEFINITIONS ON QWEN3.5 V=248,320)
# ==============================================================================

def binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact rank-based tie-safe binary AUROC."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    n = len(s_sorted)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_r
        i = j
    sum_pos_ranks = float(ranks[y_sorted == 1].sum())
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def balanced_accuracy(preds: np.ndarray, labels: np.ndarray) -> float:
    p = np.asarray(preds, dtype=bool)
    y = np.asarray(labels, dtype=bool)
    pos = y
    neg = ~y
    tpr = float(p[pos].mean()) if pos.any() else 0.0
    tnr = float((~p[neg]).mean()) if neg.any() else 0.0
    return 0.5 * (tpr + tnr)


@torch.no_grad()
def build_empirical_unigram_probs_14a(train_chunks_np: np.ndarray, V: int, device: torch.device) -> torch.Tensor:
    counts = np.bincount(train_chunks_np.reshape(-1).astype(np.int64), minlength=V).astype(np.float64)
    counts = counts + 1.0  # Laplace smoothing so every vocab entry has strictly positive probability
    probs = counts / counts.sum()
    return torch.from_numpy(probs.astype(np.float32)).to(device)


@torch.no_grad()
def build_fixed_m2_menus_14a(
    y_m2_np: np.ndarray,
    V: int,
    p_uni: torch.Tensor,
    p_emp: torch.Tensor,
    device: torch.device,
    seed: int = 7777,
    batch: int = 128,
) -> dict:
    """Exact without-replacement variable-K menus (Uniform & Hard, 50/50 Present/Absent) on GPU."""
    N = len(y_m2_np)
    y_all = torch.from_numpy(y_m2_np).to(device, dtype=torch.long)
    gen = torch.Generator(device=device).manual_seed(seed)
    out = {"uniform": {}, "hard": {}}

    for regime, probs in (("uniform", p_uni), ("hard", p_emp)):
        for k in EVAL_KS:
            menus_cpu = np.empty((N, k), dtype=np.int32)
            is_pres_cpu = np.empty(N, dtype=bool)
            for i in range(0, N, batch):
                j = min(N, i + batch)
                nb = j - i
                yb = y_all[i:j]
                cand = torch.multinomial(probs.expand(nb, V), k + 1, replacement=False, generator=gen)
                eq = cand == yb[:, None]
                has_y = eq.any(dim=1)
                drop = eq.clone()
                drop[~has_y, k] = True
                m_b = cand[~drop].view(nb, k)
                pres = torch.rand(nb, device=device, generator=gen) < 0.5
                if pres.any():
                    pi = torch.nonzero(pres, as_tuple=False).squeeze(1)
                    slots = torch.randint(0, k, (pi.numel(),), device=device, generator=gen)
                    m_b[pi, slots] = yb[pi]
                menus_cpu[i:j] = m_b.to(torch.int32).cpu().numpy()
                is_pres_cpu[i:j] = pres.cpu().numpy()
            out[regime][k] = {"menus": menus_cpu, "is_present": is_pres_cpu}
    return out


@torch.no_grad()
def eval_corpus_s2_and_ban_14a(
    model,
    chunks: torch.Tensor,
    ban_idx: np.ndarray | None,
    p0_py: np.ndarray | None,
    device: torch.device,
    is_p0: bool = False,
    adapter_mode: str | None = "ctx",
    batch_size: int = 4,
    chunk_size: int = 32,
) -> dict:
    """Evaluate exact Softmax NLL (is_p0=True) or Normalized S2 NLL + E[sum p] + Hard-Ban AUROC."""
    was_train = model.training
    model.eval()
    N_chunks, Tp1 = chunks.shape
    T = Tp1 - 1
    total_pos = N_chunks * T
    w = model.w_vocab

    has_ban = ban_idx is not None and len(ban_idx) > 0
    if has_ban:
        need = np.full(total_pos, -1, dtype=np.int64)
        need[ban_idx] = np.arange(len(ban_idx), dtype=np.int64)
        q_m2 = torch.empty((len(ban_idx), model.d), dtype=torch.bfloat16) if not is_p0 else None
        p0_out = np.empty(len(ban_idx), dtype=np.float64) if is_p0 else None
        s2_py = np.empty(len(ban_idx), dtype=np.float64) if not is_p0 else None
        s2_sum = np.empty(len(ban_idx), dtype=np.float64) if not is_p0 else None
    else:
        need = None
        q_m2 = p0_out = s2_py = s2_sum = None

    mode_to_use = "base" if is_p0 else adapter_mode
    cm = model.use_adapter_mode(mode_to_use) if (mode_to_use is not None and hasattr(model, "use_adapter_mode")) else contextlib.nullcontext()

    sm_sum = norm_sum = ps_sum = ps_sum2 = 0.0
    n_tok = 0

    with cm:
        for s in range(0, N_chunks, batch_size):
            c = chunks[s : s + batch_size].to(device=device, dtype=torch.long)
            x, y = c[:, :-1], c[:, 1:]
            q = model.hidden(x).reshape(-1, model.d)
            y_f = y.reshape(-1)
            b_f = None if is_p0 else model.context_bias(q).float()
            N_b = int(q.shape[0])
            base_flat = s * T

            for i in range(0, N_b, chunk_size):
                j = min(N_b, i + chunk_size)
                qc, yc = q[i:j], y_f[i:j]
                lg_raw = F.linear(qc, w).float()
                tgt_raw = lg_raw.gather(1, yc.unsqueeze(1)).squeeze(1)
                lse = torch.logsumexp(lg_raw, dim=-1)
                sm_sum += float((lse - tgt_raw).double().sum().item())

                slots = need[base_flat + i : base_flat + j] if has_ban else None
                has_b = (slots >= 0) if slots is not None else None

                if is_p0:
                    if has_b is not None and has_b.any():
                        loc = np.nonzero(has_b)[0]
                        sl = slots[loc]
                        lt = torch.from_numpy(loc).to(device)
                        p0_out[sl] = torch.exp(tgt_raw[lt] - lse[lt]).double().cpu().numpy()
                else:
                    s_lg = lg_raw + b_f[i:j].unsqueeze(1)
                    tgt_s = s_lg.gather(1, yc.unsqueeze(1)).squeeze(1)
                    log_py = F.logsigmoid(tgt_s).double()
                    p_sum = torch.sigmoid(s_lg).double().sum(dim=-1)
                    norm_sum += float((torch.log(p_sum + 1e-12) - log_py).sum().item())
                    ps_sum += float(p_sum.sum().item())
                    ps_sum2 += float((p_sum ** 2).sum().item())
                    if has_b is not None and has_b.any():
                        loc = np.nonzero(has_b)[0]
                        sl = slots[loc]
                        lt = torch.from_numpy(loc).to(device)
                        q_m2[sl] = qc[lt].cpu()
                        s2_py[sl] = torch.sigmoid(tgt_s[lt]).double().cpu().numpy()
                        s2_sum[sl] = p_sum[lt].cpu().numpy()

                n_tok += int(yc.numel())

    if was_train:
        model.train()

    out = {
        "n_positions": n_tok,
        "softmax_nll": sm_sum / n_tok,
        "softmax_ppl": math.exp(sm_sum / n_tok),
    }
    if is_p0:
        if has_ban:
            out["p0_py"] = p0_out
        return out

    mean_ps = ps_sum / n_tok
    std_ps = math.sqrt(max(0.0, ps_sum2 / n_tok - mean_ps ** 2))
    out.update({
        "norm_nll": norm_sum / n_tok,
        "norm_ppl": math.exp(norm_sum / n_tok),
        "mean_prob_sum": mean_ps,
        "std_prob_sum": std_ps,
    })

    if has_ban and p0_py is not None:
        def ban_slice(mask: np.ndarray) -> dict:
            idx = np.nonzero(mask)[0]
            if len(idx) == 0:
                return {"n": 0, "auroc": 0.5, "mean_p_null_unban": 0.0, "mean_p_null_ban": 0.0, "delta": 0.0}
            raw_unban = 1.0 - s2_sum[idx]
            raw_ban = 1.0 - (s2_sum[idx] - s2_py[idx])
            p_unban = np.clip(raw_unban, 0.0, 1.0)
            p_ban = np.clip(raw_ban, 0.0, 1.0)
            auc = binary_auroc(
                np.concatenate([raw_unban, raw_ban]),
                np.concatenate([np.zeros(len(idx), dtype=np.int64), np.ones(len(idx), dtype=np.int64)]),
            )
            return {
                "n": int(len(idx)),
                "auroc": float(auc),
                "mean_p_null_unban": float(p_unban.mean()),
                "mean_p_null_ban": float(p_ban.mean()),
                "delta": float((p_ban - p_unban).mean()),
            }

        out["hard_ban_all"] = ban_slice(np.ones(len(p0_py), dtype=bool))
        out["hard_ban_high_conf_ge_050"] = ban_slice(p0_py >= 0.50)
        out["q_m2"] = q_m2
    return out


@torch.no_grad()
def eval_wt103_uniform_drift_14a(
    model,
    q_m2: torch.Tensor,
    fixed_menus: dict,
    device: torch.device,
    adapter_mode: str | None = "ctx",
) -> dict:
    """Strictly menu-local variable-K NULL evaluation (`1 - sum p > 0.50`) across K in {2,8,32,128,1024}."""
    was_train = model.training
    model.eval()
    N = int(q_m2.shape[0])
    res = {"uniform": {}, "hard": {}}
    cm = model.use_adapter_mode(adapter_mode) if (adapter_mode is not None and hasattr(model, "use_adapter_mode")) else contextlib.nullcontext()

    with cm:
        for regime in ("uniform", "hard"):
            bas, aucs = [], []
            for k in EVAL_KS:
                menus_np = fixed_menus[regime][k]["menus"]
                is_pres = fixed_menus[regime][k]["is_present"]
                absent_y = (~is_pres).astype(np.int64)
                raw_null = np.empty(N, dtype=np.float64)
                p_sum_arr = np.empty(N, dtype=np.float64)

                bs = 32 if k >= 512 else 128
                for i in range(0, N, bs):
                    j = min(N, i + bs)
                    qb = q_m2[i:j].to(device)
                    mb = torch.from_numpy(menus_np[i:j].astype(np.int64)).to(device)
                    s_m = model.menu_local_token_logits(qb, mb)
                    p_m = torch.sigmoid(s_m).double()
                    rn = (1.0 - p_m.sum(dim=-1)).cpu().numpy()
                    raw_null[i:j] = rn
                    p_sum_arr[i:j] = np.clip(rn, 0.0, 1.0)

                ba_nat = balanced_accuracy(p_sum_arr > 0.50, absent_y)
                auc_sum = binary_auroc(raw_null, absent_y)
                bas.append(ba_nat)
                aucs.append(auc_sum)
                res[regime][str(k)] = {
                    "nat_bal_acc_sum": round(ba_nat, 5),
                    "auroc_sum": round(auc_sum, 5),
                    "mean_p_null_present": round(float(p_sum_arr[is_pres].mean()), 5),
                    "mean_p_null_absent": round(float(p_sum_arr[~is_pres].mean()), 5),
                }
            res[f"{regime}_min_bal_acc"] = round(float(min(bas)), 5)
            res[f"{regime}_max_bal_acc"] = round(float(max(bas)), 5)
            res[f"{regime}_drift_pp"] = round(float((max(bas) - min(bas)) * 100.0), 4)
            res[f"{regime}_mean_auroc"] = round(float(np.mean(aucs)), 5)

    if was_train:
        model.train()
    return res


def sample_4domain_micro_14a(domains: list[torch.Tensor], gen: torch.Generator, device: torch.device) -> torch.Tensor:
    rows = []
    for d in domains:
        idx = int(torch.randint(0, len(d), (1,), generator=gen).item())
        rows.append(d[idx])
    return torch.stack(rows, dim=0).to(device=device, dtype=torch.long)


# ==============================================================================
# MAIN STAGE-1 TRAINING PIPELINE
# ==============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="p1_qwen35_08b_s2")
    ap.add_argument("--output-dir", default="")
    ap.add_argument("--model", default=QWEN35_MODEL_ID)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--b-lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--chunk-size", type=int, default=32)
    ap.add_argument("--ctx-grad-ckpt", action="store_true")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-dirty-smoke", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    run_dir = Path(args.output_dir) if args.output_dir else (HERE / "runs" / args.name)
    git_info = check_clean_git(
        allow_dirty_smoke=args.allow_dirty_smoke, out_path=run_dir, steps=args.steps, mode="train"
    )
    device = torch.device(args.device)
    is_smoke = args.steps <= 100 and str(run_dir.resolve()).startswith("/tmp/")

    assert CORPORA_NPZ.exists(), f"Missing {CORPORA_NPZ}; run prep_data_14a.py first"
    z = np.load(CORPORA_NPZ)
    domains = [
        torch.from_numpy(z["wt103_train_chunks"].astype(np.int32)),
        torch.from_numpy(z["ts_train_chunks"].astype(np.int32)),
        torch.from_numpy(z["chat_train_chunks"].astype(np.int32)),
        torch.from_numpy(z["think_train_chunks"].astype(np.int32)),
    ]
    wt_train_np = z["wt103_train_chunks"].astype(np.int32)
    wt_val_full = torch.from_numpy(z["wt103_val_chunks"].astype(np.int32))
    ts_val_full = torch.from_numpy(z["ts_val_chunks"][:196].astype(np.int32))
    ct_dev_full = torch.from_numpy(z["chat_think_dev_chunks"].astype(np.int32))

    wt_val = wt_val_full[:64] if is_smoke else wt_val_full
    ts_val = ts_val_full[:32] if is_smoke else ts_val_full
    ct_dev = ct_dev_full[:32] if is_smoke else ct_dev_full

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model = HybridOMM35LM(
        model_id=args.model,
        opt_split_layer=16,
        ctx_lora_r=32,
        ctx_lora_alpha=64.0,
        opt_lora_r=16,
        opt_lora_alpha=32.0,
        ctx_dropout=0.05,
        opt_dropout=0.08,
        head_dropout=0.10,
        opt_grad_ckpt=True,
        ctx_grad_ckpt=args.ctx_grad_ckpt,
        device=device,
    )

    # Stage 1: train ONLY `ctx-LoRA` (186 text linears, r=32) + `b_head` (1,025 params)
    for n, p in model.named_parameters():
        is_s1 = (
            (n.endswith(".lora_A") or n.endswith(".lora_B")) and ("opt_lora_" not in n)
        ) or n.startswith("b_head.")
        p.requires_grad = bool(is_s1)

    s1_decay, s1_nodecay = [], []
    n_ctx_p = n_b_p = 0
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("b_head."):
            s1_nodecay.append(p)
            n_b_p += p.numel()
        else:
            s1_decay.append(p)
            n_ctx_p += p.numel()
    assert n_b_p == model.d + 1, f"Expected b_head params={model.d+1}, got {n_b_p}"

    print(
        f"[14a Stage-1 S2] name={args.name} steps={args.steps} git={git_info['git_sha_short']} "
        f"clean={not git_info['git_dirty']} wrapped={model.wrap_counts['total_wrapped']} "
        f"(DN={model.wrap_counts['deltanet_wrapped']}, Attn={model.wrap_counts['attn_wrapped']}, "
        f"MLP={model.wrap_counts['mlp_wrapped']}, vis={model.wrap_counts['visual_wrapped']}) | "
        f"trainable: ctx_lora={n_ctx_p/1e6:.3f}M + b_head={n_b_p} | ctx_grad_ckpt={args.ctx_grad_ckpt}"
    )

    # 1) Stock BF16 Softmax Baseline (`adapter_mode="base"`)
    t_b0 = time.time()
    n_wt_ban = min(1000 if is_smoke else 10000, wt_val.shape[0] * 256)
    n_ts_ban = min(1000 if is_smoke else 5000, ts_val.shape[0] * 256)
    wt_ban_idx = np.random.default_rng(M1_SEEDS["wt103_ban"]).choice(wt_val.shape[0] * 256, size=n_wt_ban, replace=False)
    ts_ban_idx = np.random.default_rng(M1_SEEDS["ts_ban"]).choice(ts_val.shape[0] * 256, size=n_ts_ban, replace=False)

    print(f"[Stage-1 Baseline] Evaluating Stock BF16 Softmax on WT103 ({len(wt_val)} ch), TS ({len(ts_val)} ch), Chat/Think dev ({len(ct_dev)} ch) ...")
    p0_wt = eval_corpus_s2_and_ban_14a(model, wt_val, wt_ban_idx, None, device, is_p0=True, batch_size=4, chunk_size=args.chunk_size)
    p0_ts = eval_corpus_s2_and_ban_14a(model, ts_val, ts_ban_idx, None, device, is_p0=True, batch_size=4, chunk_size=args.chunk_size)
    p0_ct = eval_corpus_s2_and_ban_14a(model, ct_dev, None, None, device, is_p0=True, batch_size=4, chunk_size=args.chunk_size)
    stock_baseline = {
        "wt103": {"n_positions": p0_wt["n_positions"], "softmax_nll": round(p0_wt["softmax_nll"], 5), "softmax_ppl": round(p0_wt["softmax_ppl"], 4)},
        "tinystories": {"n_positions": p0_ts["n_positions"], "softmax_nll": round(p0_ts["softmax_nll"], 5), "softmax_ppl": round(p0_ts["softmax_ppl"], 4)},
        "chat_think_dev": {"n_positions": p0_ct["n_positions"], "softmax_nll": round(p0_ct["softmax_nll"], 5), "softmax_ppl": round(p0_ct["softmax_ppl"], 4)},
        "seconds": round(time.time() - t_b0, 1),
    }
    print(
        f"  Stock BF16 Softmax ({stock_baseline['seconds']}s): "
        f"WT103={p0_wt['softmax_nll']:.4f} (ppl {p0_wt['softmax_ppl']:.2f}) | "
        f"TS={p0_ts['softmax_nll']:.4f} (ppl {p0_ts['softmax_ppl']:.2f}) | "
        f"Chat/Think={p0_ct['softmax_nll']:.4f} (ppl {p0_ct['softmax_ppl']:.2f})"
    )

    # 2) Closed-Form Exact-S2-Root Ridge Init of `b(q_t)` on balanced 4-domain train positions
    rng_cal = np.random.default_rng(M1_SEEDS["b_ridge_init"])
    n_per_dom = 1 if is_smoke else 4  # 4 x 4 x 256 = 4,096 positions in full run!
    cal_chunks = torch.cat([
        d[rng_cal.choice(len(d), size=n_per_dom, replace=False)] for d in domains
    ], dim=0)
    print(f"[Stage-1 Init] Closed-form exact-S2-root Newton + Ridge init of b(q_t) on {len(cal_chunks)*256} positions ...")
    ridge_info = fit_b_head_ridge_exact_s2(model, cal_chunks, device, adapter_mode="base", batch_size=4)
    print(f"  Ridge init: {ridge_info}")
    assert ridge_info["newton_max_abs_residual"] < 1e-4, f"Newton root residual too high: {ridge_info}"
    assert 0.85 <= ridge_info["cal_post_sum_p"] <= 1.15, f"Ridge post E[sum p] out of range: {ridge_info}"

    # 3) Step-0 strict gradient-isolation assertion
    model.train()
    model.zero_grad(set_to_none=True)
    data_rng = torch.Generator().manual_seed(args.seed + 100)
    c0 = sample_4domain_micro_14a(domains, data_rng, device)
    with model.use_adapter_mode("ctx"):
        q0 = model.hidden(c0[:, :-1])
        b0 = model.context_bias(q0)
        l0 = chunked_s2_bce_loss(q0, b0, c0[:, 1:], model.w_vocab, chunk_size=args.chunk_size)
    l0.backward()

    def max_grad(pred) -> float:
        m = 0.0
        for n, p in model.named_parameters():
            if pred(n) and p.grad is not None:
                m = max(m, float(p.grad.detach().abs().max().item()))
        return m

    def norm_grad(pred) -> float:
        s = 0.0
        for n, p in model.named_parameters():
            if pred(n) and p.grad is not None:
                s += float(p.grad.detach().float().pow(2).sum().item())
        return math.sqrt(s)

    assert max_grad(lambda n: "model.visual." in n) == 0.0, "model.visual received grad!"
    assert max_grad(lambda n: "embed_tokens" in n or "lm_head" in n) == 0.0, "embed_tokens/lm_head received grad!"
    assert max_grad(lambda n: "opt_lora_" in n or n.startswith("opt_") or n.startswith("reinj_")) == 0.0, "opt/reinj received grad in Stage 1!"
    assert max_grad(lambda n: "conv1d" in n or "norm" in n or "A_log" in n or "dt_bias" in n) == 0.0, "Frozen DeltaNet/norm param received grad!"
    assert norm_grad(lambda n: n.endswith(".lora_A") or n.endswith(".lora_B")) > 0.0, "ctx-LoRA grad is zero!"
    assert norm_grad(lambda n: n.startswith("b_head.")) > 0.0, "b_head grad is zero!"
    print(f"[STEP-0 Stage-1 PASS] l0={l0.item():.4f} | visual=0 embed=0 lm_head=0 opt=0 conv1d/norms/A_log=0 | ctx_g={norm_grad(lambda n: '.lora_' in n):.3f}")
    model.zero_grad(set_to_none=True)

    # 4) Stage-1 Optimization Loop
    opt_groups = [
        {"params": s1_decay, "lr": args.lr, "weight_decay": args.wd},
        {"params": s1_nodecay, "lr": args.b_lr, "weight_decay": 0.0},
    ]
    all_trainable = s1_decay + s1_nodecay
    opt = torch.optim.AdamW(opt_groups, betas=(0.9, 0.95))
    warmup_steps = max(1, int(round(args.steps * args.warmup_frac)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warmup_steps) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / max(1, args.steps)))),
    )

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    t_tr0 = time.time()
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for _ in range(args.grad_accum):
            c = sample_4domain_micro_14a(domains, data_rng, device)
            with model.use_adapter_mode("ctx"):
                q = model.hidden(c[:, :-1])
                b_q = model.context_bias(q)
                lt = chunked_s2_bce_loss(q, b_q, c[:, 1:], model.w_vocab, chunk_size=args.chunk_size)
            assert torch.isfinite(lt), f"Non-finite Stage-1 loss at step {step}"
            loss_val += float(lt.item()) / args.grad_accum
            (lt / args.grad_accum).backward()

        assert model.w_vocab.grad is None
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt.step()
        sched.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            el = time.time() - t_tr0
            vram = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
            print(
                f"  step {step:>4}/{args.steps}  s2_bce={loss_val:.4f}  "
                f"b0={model.b_head.bias.item():.3f}  |wb|={model.b_head.weight.detach().float().norm().item():.3f}  "
                f"lr={sched.get_last_lr()[0]:.2e}  vram={vram:.0f}MiB  ({el:.1f}s, {el/max(1,step+1):.2f}s/step)"
            )

    train_s = time.time() - t_tr0
    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    assert peak_vram <= 8704.0, f"Stage-1 Peak VRAM {peak_vram:.0f} MiB exceeded 8.5 GiB ceiling!"

    # 5) Evaluate P1 across WT103, TinyStories, Chat/Think dev + Uniform Menu Drift + Hard-Ban AUROC
    print("\n[Stage-1 Audit] Evaluating P1 S2 alignment across WT103, TinyStories, Chat/Think dev ...")
    t_ev0 = time.time()
    p1_wt = eval_corpus_s2_and_ban_14a(model, wt_val, wt_ban_idx, p0_wt["p0_py"], device, is_p0=False, adapter_mode="ctx", batch_size=4, chunk_size=args.chunk_size)
    p1_ts = eval_corpus_s2_and_ban_14a(model, ts_val, ts_ban_idx, p0_ts["p0_py"], device, is_p0=False, adapter_mode="ctx", batch_size=4, chunk_size=args.chunk_size)
    p1_ct = eval_corpus_s2_and_ban_14a(model, ct_dev, None, None, device, is_p0=False, adapter_mode="ctx", batch_size=4, chunk_size=args.chunk_size)

    y_wt_m2 = wt_val[:, 1:].reshape(-1).numpy()[wt_ban_idx]
    V_model = model.vocab_size
    p_uni = torch.full((V_model,), 1.0 / V_model, dtype=torch.float32, device=device)
    p_emp = build_empirical_unigram_probs_14a(wt_train_np, V_model, device)
    fixed_menus = build_fixed_m2_menus_14a(y_wt_m2, V_model, p_uni, p_emp, device, seed=M1_SEEDS["wt103_fixed_menus"])
    wt_drift = eval_wt103_uniform_drift_14a(model, p1_wt.pop("q_m2"), fixed_menus, device, adapter_mode="ctx")
    p1_ts.pop("q_m2", None)

    wt_ratio = p1_wt["norm_nll"] / p0_wt["softmax_nll"]
    ts_ratio = p1_ts["norm_nll"] / p0_ts["softmax_nll"]
    ct_ratio = p1_ct["norm_nll"] / p0_ct["softmax_nll"]

    print(
        f"  P1 WT103      : norm_nll={p1_wt['norm_nll']:.4f} ({wt_ratio:.4f}x stock), E[sum p]={p1_wt['mean_prob_sum']:.4f}, "
        f"UnifDrift={wt_drift['uniform_drift_pp']:.2f} pp, BanAUROC={p1_wt['hard_ban_high_conf_ge_050']['auroc']:.4f}"
    )
    print(
        f"  P1 TinyStories: norm_nll={p1_ts['norm_nll']:.4f} ({ts_ratio:.4f}x stock), E[sum p]={p1_ts['mean_prob_sum']:.4f}, "
        f"BanAUROC={p1_ts['hard_ban_high_conf_ge_050']['auroc']:.4f}"
    )
    print(
        f"  P1 Chat/Think : norm_nll={p1_ct['norm_nll']:.4f} ({ct_ratio:.4f}x stock), E[sum p]={p1_ct['mean_prob_sum']:.4f}  "
        f"(eval {time.time() - t_ev0:.1f}s)"
    )

    p1_checks = {
        "wt103_le_102x_stock": wt_ratio <= 1.02,
        "ts_le_102x_stock": ts_ratio <= 1.02,
        "ct_le_102x_stock": ct_ratio <= 1.02,
        "wt103_sum_p_in_095_105": 0.95 <= p1_wt["mean_prob_sum"] <= 1.05,
        "ts_sum_p_in_095_105": 0.95 <= p1_ts["mean_prob_sum"] <= 1.05,
        "wt103_drift_le_2pp": wt_drift["uniform_drift_pp"] <= 2.0,
        "wt103_ban_auroc_ge_95": p1_wt["hard_ban_high_conf_ge_050"]["auroc"] >= 0.95,
        "ts_ban_auroc_ge_95": p1_ts["hard_ban_high_conf_ge_050"]["auroc"] >= 0.95,
    }
    if not is_smoke:
        assert p1_checks["wt103_le_102x_stock"] and p1_checks["ts_le_102x_stock"], f"P1 failed <=1.02x stock gate: {p1_checks}"
        assert p1_checks["wt103_sum_p_in_095_105"] and p1_checks["ts_sum_p_in_095_105"], f"P1 failed E[sum p] gate: {p1_checks}"

    p1_audit = {
        "git_info": git_info,
        "model_id": args.model,
        "is_smoke": is_smoke,
        "args": vars(args),
        "wrap_counts": model.wrap_counts,
        "trainable_params": {"ctx_lora": n_ctx_p, "b_head": n_b_p, "total": n_ctx_p + n_b_p},
        "b_ridge_init": ridge_info,
        "stock_baseline": stock_baseline,
        "p1_s2": {
            "wt103": p1_wt,
            "wt103_null_drift": wt_drift,
            "tinystories": p1_ts,
            "chat_think_dev": p1_ct,
        },
        "ratios_vs_stock": {
            "wt103": round(wt_ratio, 5),
            "tinystories": round(ts_ratio, 5),
            "chat_think_dev": round(ct_ratio, 5),
        },
        "p1_checks": p1_checks,
        "train_seconds": round(train_s, 1),
        "sec_per_step": round(train_s / max(1, args.steps), 3),
        "peak_vram_mb": round(peak_vram, 1),
    }

    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "trainable_state": model.trainable_state_dict(),
            "p1_audit": p1_audit,
        },
        run_dir / "model.pt",
    )
    (run_dir / "p1_audit.json").write_text(json.dumps(p1_audit, indent=2) + "\n", encoding="utf-8")
    print(
        f"[14a Stage-1 DONE] {train_s:.1f}s ({train_s/max(1,args.steps):.2f}s/step), "
        f"peak VRAM {peak_vram:.0f} MiB | checks={p1_checks} | Saved -> {run_dir / 'model.pt'}"
    )


if __name__ == "__main__":
    main()
