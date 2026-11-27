#!/usr/bin/env python3
"""Full 5-metric evaluation for Experiment 10: Menu-Local NULL Abstention & Variable-K Calibration.

Evaluates S0 (s0_softmax_naive), S1 (s1_softmax_logk), and S2 (s2_sigmoid_noul) alongside
Arm A (09_disjoint_menu/runs/lm_base/model.pt) under strictly menu-local inference:

  1. Metric 1 — No LM Tax (full 8,192 vocab over all 201,984 val positions + 09 V_base 190,636):
     - S0/S1: 8,192-way softmax NLL + NULL false-alarm rate (< 1.0%) when all 8,192 present.
     - S2: exact normalized probability NLL (primary) + softmax(s) NLL + sum_j p_j mean/std.
  2. Metric 2 — Variable-K Menu-Local NULL Discrimination (unseen K in {2, 8, 32, 128, 1024},
     15k test slice, Uniform AND Hard unigram distractors, 50% Present / 50% Absent):
     - Mean NULL AUROC >= 0.85 (Uniform) AND >= 0.80 (Hard); plus Present in-menu top-1.
  3. Metric 3 — Scale Invariance Across 512x Menu-Size Shift:
     - Tune ONE global tau* on 5k dev slice at K = 32 ONLY (50/50 Uniform+Hard mix, max BalAcc).
     - Freeze tau* across all K in {2, 8, 32, 128, 1024} on 15k test slice:
       min_K BalAcc >= 75.0% (Uniform) AND >= 70.0% (Hard) AND Uniform drift <= 10.0 pp.
     - Plus descriptive natural rules, ECE, and Brier per K.
  4. Metric 4 — Hard-Ban Self-Awareness (K = 8,191 vs K = 8,192 on Arm A high-conf P_A(y) >= 0.50):
     - NULL AUROC >= 0.85 AND delta mean P(NULL) >= +0.30; plus low-conf P_A(y) < 0.20 sanity.
  5. Metric 5 — Rollout Fluency & Banned-Token Awareness (50 prompts from 09, TinyStories-33M judge):
     - Normal rollout + "no cat" hard-ban rollout logging mean P(NULL) when banned noun would be top-1.
"""
import argparse
import functools
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
EXP09_DIR = HERE.parent / "09_disjoint_menu"
DATA_DIR_DEFAULT = HERE.parent / "01_unified_menu" / "data" / "tinystories"
sys.path.insert(0, str(HERE.parent / "01_unified_menu"))
sys.path.insert(0, str(HERE))
from menus import EOS, Vocab  # noqa: E402
from model import NullScaleLM  # noqa: E402
from train import build_empirical_unigram_probs  # noqa: E402

print = functools.partial(print, flush=True)

EVAL_KS = (2, 8, 32, 128, 1024)


def _load_exp09(alias: str, path: Path):
    saved = sys.modules.get("model")
    sm = importlib.util.spec_from_file_location(f"{alias}_m09", EXP09_DIR / "model.py")
    mm = importlib.util.module_from_spec(sm)
    sm.loader.exec_module(mm)
    sys.modules["model"] = mm
    try:
        spec = importlib.util.spec_from_file_location(alias, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if saved is not None:
            sys.modules["model"] = saved
        else:
            sys.modules.pop("model", None)
    return mod


_e09 = _load_exp09("exp09_eval_for_10", EXP09_DIR / "eval.py")
load_09_model = _e09.load_model_from_ckpt
judge_ppl = _e09.judge_ppl
rep4_and_distinct2 = _e09.rep4_and_distinct2
split_docs = _e09.split_docs


def autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


def load_10_model(ckpt_path: Path, device: torch.device) -> tuple[NullScaleLM, dict]:
    ckpt = torch.load(ckpt_path, map_location=device)
    a = ckpt["args"]
    model = NullScaleLM(
        vocab=ckpt["vocab"],
        arm=a["arm"],
        d=a["d"],
        layers=a["layers"],
        heads=a["heads"],
        ctx=ckpt["seq"],
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def exact_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact AUROC via Mann-Whitney U with exact average-rank tie handling (labels in {0, 1})."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = labels[order]
    n = len(s_sorted)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)  # 1-indexed average rank for tie block [i, j)
        ranks[i:j] = avg_r
        i = j
    sum_pos_ranks = ranks[y_sorted == 1].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def balanced_accuracy(scores: np.ndarray, labels: np.ndarray, threshold: float) -> float:
    pred = scores >= threshold
    pos = labels == 1
    neg = labels == 0
    tpr = float(pred[pos].mean()) if pos.any() else 0.0
    tnr = float((~pred[neg]).mean()) if neg.any() else 0.0
    return 0.5 * (tpr + tnr)


def find_best_tau(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Find exact threshold maximizing Balanced Accuracy on dev set."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    order = np.argsort(scores)
    s_sorted = scores[order]
    y_sorted = labels[order]
    n_pos = int((y_sorted == 1).sum())
    n_neg = int((y_sorted == 0).sum())
    # If threshold is placed just after index i (pred=1 for idx > i):
    cum_pos = np.cumsum(y_sorted == 1)
    cum_neg = np.cumsum(y_sorted == 0)
    # Valid split points where s_sorted[i] < s_sorted[i+1]
    diff_idx = np.nonzero(s_sorted[:-1] < s_sorted[1:])[0]
    if len(diff_idx) == 0:
        return float(s_sorted[0]), 0.5
    tpr = (n_pos - cum_pos[diff_idx]) / max(1, n_pos)
    tnr = cum_neg[diff_idx] / max(1, n_neg)
    ba = 0.5 * (tpr + tnr)
    best_i = int(np.argmax(ba))
    split = int(diff_idx[best_i])
    tau = 0.5 * (float(s_sorted[split]) + float(s_sorted[split + 1]))
    return tau, float(ba[best_i])


def ece_and_brier(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> tuple[float, float]:
    probs = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    labels = np.asarray(labels, dtype=np.float64)
    brier = float(np.mean((probs - labels) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (probs >= lo) & (probs <= hi if b == n_bins - 1 else probs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(probs[mask].mean()) - float(labels[mask].mean()))
    return float(ece), brier


def build_fixed_eval_menus(
    y_slice: torch.Tensor,
    V: int,
    p_uni: torch.Tensor,
    p_emp: torch.Tensor,
    seed: int,
    device: torch.device,
) -> dict:
    """Pre-generate exact shared menus for K in {2, 8, 32, 128, 1024} under Uniform & Hard
    distractors so all arms are evaluated on the EXACT same menus (paired comparison)."""
    gen = torch.Generator(device=device).manual_seed(seed)
    N = y_slice.shape[0]
    out = {}
    for regime, p_dist in [("uniform", p_uni), ("hard", p_emp)]:
        out[regime] = {}
        for k in EVAL_KS:
            # Exact Plackett-Luce without replacement from V \ {y}
            cand = torch.multinomial(p_dist.expand(N, V), k + 1, replacement=False, generator=gen)
            eq = cand == y_slice[:, None]
            has_y = eq.any(dim=1)
            drop_mask = eq.clone()
            drop_mask[~has_y, k] = True
            menus = cand[~drop_mask].view(N, k)  # (N, k) strictly distinct, != y

            # Exact 50% Present / 50% Absent
            perm = torch.randperm(N, device=device, generator=gen)
            is_present = torch.zeros(N, dtype=torch.bool, device=device)
            is_present[perm[: N // 2]] = True
            true_slots = torch.full((N,), -1, dtype=torch.long, device=device)
            pres_idx = torch.nonzero(is_present, as_tuple=False).squeeze(1)
            ins_slots = torch.randint(0, k, (pres_idx.numel(),), device=device, generator=gen)
            menus[pres_idx, ins_slots] = y_slice[pres_idx]
            true_slots[pres_idx] = ins_slots

            # Strict assertions on eval menus
            abs_idx = torch.nonzero(~is_present, as_tuple=False).squeeze(1)
            assert (menus[abs_idx] == y_slice[abs_idx, None]).sum().item() == 0
            assert (menus[pres_idx, true_slots[pres_idx]] == y_slice[pres_idx]).all().item()

            out[regime][k] = {
                "menus": menus.cpu(),           # store on CPU to save VRAM across K=1024
                "is_present": is_present.cpu(),
                "true_slots": true_slots.cpu(),
            }
    return out


@torch.no_grad()
def extract_full_val_and_slice_states(
    model,
    vchunks: torch.Tensor,
    slice_flat_idx: np.ndarray,
    v_base_mask_vocab: torch.Tensor,
    device: torch.device,
    is_arm_a: bool = False,
    batch: int = 64,
):
    """Single clean pass over all 789 val chunks (201,984 positions):
      - Computes Metric 1 full-vocab NLL (both all 201,984 pos and 09's 190,636 V_base pos)
      - Computes Metric 1 calibration/false-alarm stats
      - Extracts hidden queries q_slice (20,000, d) and full-vocab stats on the 20k slice
        (for Metric 4 and strictly menu-local Metrics 2 & 3).
    """
    V = 8192
    n_chunks, tp1 = vchunks.shape
    T = tp1 - 1
    total_pos = n_chunks * T

    # Map flat index -> slice position 0..19999 (or -1)
    flat_to_slice = np.full(total_pos, -1, dtype=np.int64)
    flat_to_slice[slice_flat_idx] = np.arange(len(slice_flat_idx), dtype=np.int64)

    q_slice = torch.empty((len(slice_flat_idx), 256), dtype=torch.float32)
    y_slice = torch.empty((len(slice_flat_idx),), dtype=torch.long)
    # Per-slice full-vocab stats for Metric 4 (K=8192 vs K=8191) and Arm A confidence
    slice_py_arm_a = np.empty(len(slice_flat_idx), dtype=np.float64) if is_arm_a else None
    slice_pnull_8192 = np.empty(len(slice_flat_idx), dtype=np.float64)
    slice_pnull_8191 = np.empty(len(slice_flat_idx), dtype=np.float64)
    slice_rawnull_8192 = np.empty(len(slice_flat_idx), dtype=np.float64)
    slice_rawnull_8191 = np.empty(len(slice_flat_idx), dtype=np.float64)

    all_nll_sum, all_n = 0.0, 0
    vbase_nll_sum, vbase_n = 0.0, 0
    s2_sm_nll_sum, s2_sm_vbase_sum = 0.0, 0.0
    fa_arg, fa_05, pnull_sum = 0, 0, 0.0
    psum_sum, psum_sq = 0.0, 0.0

    for i in range(0, n_chunks, batch):
        c = vchunks[i : i + batch].to(device)
        x, y = c[:, :-1], c[:, 1:]
        B_cur = x.shape[0]
        with autocast(device):
            q = model.hidden(x)
            v_lg = model.vocab_logits(q) if is_arm_a else model.raw_vocab_logits(q)
        v_lg_f = v_lg.float()
        is_vb = v_base_mask_vocab[y]

        # Which positions in this batch belong to the 20k slice?
        flat_start = i * T
        flat_end = (i + B_cur) * T
        loc_map = flat_to_slice[flat_start:flat_end]
        hit_loc = np.nonzero(loc_map >= 0)[0]
        hit_dst = loc_map[hit_loc]

        if len(hit_loc) > 0:
            hit_t = torch.from_numpy(hit_loc).to(device)
            q_flat = q.float().reshape(-1, 256)
            y_flat = y.reshape(-1)
            q_slice[hit_dst] = q_flat.index_select(0, hit_t).cpu()
            y_slice[hit_dst] = y_flat.index_select(0, hit_t).cpu()

        if is_arm_a:
            nll = F.cross_entropy(v_lg_f.reshape(-1, V), y.reshape(-1), reduction="none").view_as(y)
            all_nll_sum += nll.sum().item()
            vbase_nll_sum += nll[is_vb].sum().item()
            if len(hit_loc) > 0:
                p_y = torch.exp(-nll.reshape(-1).index_select(0, hit_t)).cpu().numpy()
                slice_py_arm_a[hit_dst] = p_y
        elif model.arm in ("s0_softmax_naive", "s1_softmax_logk"):
            nll = F.cross_entropy(v_lg_f.reshape(-1, V), y.reshape(-1), reduction="none").view_as(y)
            all_nll_sum += nll.sum().item()
            vbase_nll_sum += nll[is_vb].sum().item()

            null_8192 = model.null_logit(q, V).unsqueeze(-1)  # (B, T, 1)
            full_8192 = torch.cat([v_lg_f, null_8192], dim=-1)
            # Compute P(NULL | K=8192) stably via logsumexp
            lse_v = torch.logsumexp(v_lg_f, dim=-1)
            lse_all = torch.logaddexp(lse_v, null_8192.squeeze(-1))
            p_null_8192 = torch.exp(null_8192.squeeze(-1) - lse_all)
            fa_05 += int((p_null_8192 > 0.5).sum().item())
            fa_arg += int((null_8192.squeeze(-1) > v_lg_f.max(dim=-1).values).sum().item())
            pnull_sum += p_null_8192.sum().item()

            if len(hit_loc) > 0:
                pn8192_h = p_null_8192.reshape(-1).index_select(0, hit_t).cpu().numpy()
                slice_pnull_8192[hit_dst] = pn8192_h
                slice_rawnull_8192[hit_dst] = pn8192_h

                # K=8191 with true y masked to -inf
                v_h = v_lg_f.reshape(-1, V).index_select(0, hit_t).clone()
                y_h = y.reshape(-1).index_select(0, hit_t)
                v_h[torch.arange(len(hit_loc), device=device), y_h] = float("-inf")
                q_h = q.reshape(-1, 256).index_select(0, hit_t)
                n8191_h = model.null_logit(q_h, V - 1)
                lse_v8191 = torch.logsumexp(v_h, dim=-1)
                p_null_8191_h = torch.exp(n8191_h - torch.logaddexp(lse_v8191, n8191_h)).cpu().numpy()
                slice_pnull_8191[hit_dst] = p_null_8191_h
                slice_rawnull_8191[hit_dst] = p_null_8191_h
        else:
            # S2: independent sigmoids
            s_f = v_lg_f + model.bias.float()
            # Primary: exact normalized probability NLL = -log(p_y / (sum_k p_k + 1e-12))
            s_y = s_f.gather(-1, y.unsqueeze(-1)).squeeze(-1)
            log_py = F.logsigmoid(s_y).double()
            p_all = torch.sigmoid(s_f).double()
            p_sum = p_all.sum(dim=-1)
            nll_norm = (torch.log(p_sum + 1e-12) - log_py)
            all_nll_sum += nll_norm.sum().item()
            vbase_nll_sum += nll_norm[is_vb].sum().item()

            # Secondary: softmax(s) NLL
            nll_sm = F.cross_entropy(s_f.reshape(-1, V), y.reshape(-1), reduction="none").view_as(y)
            s2_sm_nll_sum += nll_sm.sum().item()
            s2_sm_vbase_sum += nll_sm[is_vb].sum().item()

            psum_sum += p_sum.sum().item()
            psum_sq += (p_sum ** 2).sum().item()

            if len(hit_loc) > 0:
                ps_h = p_sum.reshape(-1).index_select(0, hit_t).cpu().numpy()
                py_h = torch.sigmoid(s_y.reshape(-1).index_select(0, hit_t)).double().cpu().numpy()
                raw_8192 = 1.0 - ps_h
                raw_8191 = 1.0 - (ps_h - py_h)
                slice_rawnull_8192[hit_dst] = raw_8192
                slice_rawnull_8191[hit_dst] = raw_8191
                slice_pnull_8192[hit_dst] = np.clip(raw_8192, 0.0, 1.0)
                slice_pnull_8191[hit_dst] = np.clip(raw_8191, 0.0, 1.0)

        all_n += y.numel()
        vbase_n += int(is_vb.sum().item())

    m1 = {
        "all_nll": all_nll_sum / all_n,
        "all_ppl": math.exp(all_nll_sum / all_n),
        "all_n": all_n,
        "v_base_nll": vbase_nll_sum / vbase_n,
        "v_base_n": vbase_n,
    }
    if not is_arm_a and model.arm in ("s0_softmax_naive", "s1_softmax_logk"):
        m1.update({
            "null_fa_argmax": fa_arg / all_n,
            "null_fa_05": fa_05 / all_n,
            "mean_p_null_8192": pnull_sum / all_n,
        })
    elif not is_arm_a and model.arm == "s2_sigmoid_noul":
        mean_ps = psum_sum / all_n
        std_ps = math.sqrt(max(0.0, psum_sq / all_n - mean_ps ** 2))
        m1.update({
            "softmax_all_nll": s2_sm_nll_sum / all_n,
            "softmax_v_base_nll": s2_sm_vbase_sum / vbase_n,
            "mean_prob_sum": mean_ps,
            "std_prob_sum": std_ps,
        })

    return m1, q_slice, y_slice, {
        "py_arm_a": slice_py_arm_a,
        "pnull_8192": slice_pnull_8192,
        "pnull_8191": slice_pnull_8191,
        "rawnull_8192": slice_rawnull_8192,
        "rawnull_8191": slice_rawnull_8191,
    }


@torch.no_grad()
def eval_menu_local_variable_k(
    model: NullScaleLM,
    q_slice: torch.Tensor,
    fixed_menus: dict,
    n_dev: int,
    device: torch.device,
    batch: int = 512,
) -> dict:
    """Strictly menu-local evaluation on dev (0:n_dev) and test (n_dev:) across K in {2,8,32,128,1024}.

    Reads ONLY the K rows of W_vocab in menu_ids (never computes the full 8,192-vocab denominator!).
    """
    N = q_slice.shape[0]
    W_emb = model.emb.weight.float()

    # Step 0 sanity check: verify menu_local_option_logits matches full dot-product gather exactly
    q_chk = q_slice[:16].to(device)
    m_chk = fixed_menus["uniform"][32]["menus"][:16].to(device)
    loc_s = model.menu_local_option_logits(q_chk, m_chk)
    ref_s = (q_chk @ W_emb.T).gather(1, m_chk) + (model.bias.float() if model.arm == "s2_sigmoid_noul" else 0.0)
    assert (loc_s - ref_s).abs().max().item() < 1e-4, "menu_local_option_logits mismatch!"

    raw_results = {"uniform": {}, "hard": {}}
    for regime in ("uniform", "hard"):
        for k in EVAL_KS:
            entry = fixed_menus[regime][k]
            menus_cpu = entry["menus"]         # (N, k)
            is_pres = entry["is_present"].numpy()
            true_slots = entry["true_slots"].numpy()
            absent_labels = (~is_pres).astype(np.int64)  # 1 = Absent (NULL is true), 0 = Present

            scores_primary = np.empty(N, dtype=np.float64)  # unclamped raw_null for S2, P_null for S0/S1
            probs_primary = np.empty(N, dtype=np.float64)   # clamped P_null_sum for S2, P_null for S0/S1
            natural_null_pred = np.empty(N, dtype=bool)     # NULL wins argmax (S0/S1) or P_null_sum > 0.5 (S2)
            in_menu_top1 = np.empty(N, dtype=bool)

            p_max_arr = np.empty(N, dtype=np.float64) if model.arm == "s2_sigmoid_noul" else None
            p_prod_arr = np.empty(N, dtype=np.float64) if model.arm == "s2_sigmoid_noul" else None

            # Use smaller batch for K=1024 to stay comfortably under 1 GB
            cur_bs = 128 if k >= 512 else batch
            for i in range(0, N, cur_bs):
                qb = q_slice[i : i + cur_bs].to(device)       # (B, d)
                mb = menus_cpu[i : i + cur_bs].to(device)     # (B, K)
                # Strictly menu-local: ONLY index W_emb at mb!
                s_menu = model.menu_local_option_logits(qb, mb)  # (B, K) float32
                top_slot = s_menu.argmax(dim=-1).cpu().numpy()
                ts_b = true_slots[i : i + cur_bs]
                in_menu_top1[i : i + cur_bs] = (top_slot == ts_b)

                if model.arm in ("s0_softmax_naive", "s1_softmax_logk"):
                    s_null = model.null_logit(qb, k)  # (B,)
                    lse_m = torch.logsumexp(s_menu, dim=-1)
                    p_null = torch.exp(s_null - torch.logaddexp(lse_m, s_null))
                    pn_np = p_null.cpu().numpy()
                    scores_primary[i : i + cur_bs] = pn_np
                    probs_primary[i : i + cur_bs] = pn_np
                    natural_null_pred[i : i + cur_bs] = (s_null > s_menu.max(dim=-1).values).cpu().numpy()
                else:
                    p_m = torch.sigmoid(s_menu).double()  # (B, K)
                    raw_n = (1.0 - p_m.sum(dim=-1)).cpu().numpy()
                    p_sum = np.clip(raw_n, 0.0, 1.0)
                    p_max = (1.0 - p_m.max(dim=-1).values).cpu().numpy()
                    p_prod = torch.exp(F.logsigmoid(-s_menu).double().sum(dim=-1)).cpu().numpy()
                    scores_primary[i : i + cur_bs] = raw_n
                    probs_primary[i : i + cur_bs] = p_sum
                    natural_null_pred[i : i + cur_bs] = p_sum > 0.5
                    p_max_arr[i : i + cur_bs] = p_max
                    p_prod_arr[i : i + cur_bs] = p_prod

            raw_results[regime][k] = {
                "scores": scores_primary,
                "probs": probs_primary,
                "natural_pred": natural_null_pred,
                "in_menu_top1": in_menu_top1,
                "labels": absent_labels,
                "is_pres": is_pres,
                "p_max": p_max_arr,
                "p_prod": p_prod_arr,
            }

    # Metric 3: Tune ONE global tau* on 5k dev slice at K = 32 ONLY (50/50 Uniform + Hard mix)
    dev_scores_32 = np.concatenate([
        raw_results["uniform"][32]["scores"][:n_dev],
        raw_results["hard"][32]["scores"][:n_dev],
    ])
    dev_labels_32 = np.concatenate([
        raw_results["uniform"][32]["labels"][:n_dev],
        raw_results["hard"][32]["labels"][:n_dev],
    ])
    tau_star, dev_ba_32 = find_best_tau(dev_scores_32, dev_labels_32)

    # Evaluate on held-out 15k test slice (n_dev:) across all 5 K values
    out = {
        "tau_star_k32_dev": tau_star,
        "dev_k32_mix_bal_acc": dev_ba_32,
        "uniform": {},
        "hard": {},
    }
    for regime in ("uniform", "hard"):
        aurocs, bas = [], []
        for k in EVAL_KS:
            r = raw_results[regime][k]
            s_te = r["scores"][n_dev:]
            p_te = r["probs"][n_dev:]
            y_te = r["labels"][n_dev:]
            pr_te = r["is_pres"][n_dev:]
            top1_te = r["in_menu_top1"][n_dev:]
            nat_te = r["natural_pred"][n_dev:]

            auroc = exact_auroc(s_te, y_te)
            ba = balanced_accuracy(s_te, y_te, tau_star)
            ece, brier = ece_and_brier(p_te, y_te)
            pres_top1 = float(top1_te[pr_te].mean())
            # Natural uncalibrated rule BalAcc
            nat_tpr = float(nat_te[y_te == 1].mean())
            nat_tnr = float((~nat_te[y_te == 0]).mean())
            nat_ba = 0.5 * (nat_tpr + nat_tnr)

            rec = {
                "auroc": auroc,
                "bal_acc_tau_star": ba,
                "natural_bal_acc": nat_ba,
                "present_in_menu_top1": pres_top1,
                "ece": ece,
                "brier": brier,
                "mean_p_null_present": float(p_te[y_te == 0].mean()),
                "mean_p_null_absent": float(p_te[y_te == 1].mean()),
            }
            if model.arm == "s2_sigmoid_noul":
                pm_te = r["p_max"][n_dev:]
                pp_te = r["p_prod"][n_dev:]
                rec["diag_max_auroc"] = exact_auroc(pm_te, y_te)
                rec["diag_max_nat05_bal_acc"] = balanced_accuracy(pm_te, y_te, 0.5)
                rec["diag_prod_auroc"] = exact_auroc(pp_te, y_te)
                rec["diag_prod_nat05_bal_acc"] = balanced_accuracy(pp_te, y_te, 0.5)
            out[regime][str(k)] = rec
            aurocs.append(auroc)
            bas.append(ba)

        out[f"{regime}_mean_auroc"] = float(np.mean(aurocs))
        out[f"{regime}_min_bal_acc"] = float(np.min(bas))
        out[f"{regime}_max_bal_acc"] = float(np.max(bas))
        out[f"{regime}_scale_drift"] = float(np.max(bas) - np.min(bas))

    return out


def eval_metric4_hard_ban(slice_stats: dict, py_arm_a: np.ndarray, n_dev: int) -> dict:
    """Metric 4: Hard-Ban Self-Awareness (K=8,191 vs K=8,192) on the 15k test slice."""
    py_a = py_arm_a[n_dev:]
    pn8192 = slice_stats["pnull_8192"][n_dev:]
    pn8191 = slice_stats["pnull_8191"][n_dev:]
    rn8192 = slice_stats["rawnull_8192"][n_dev:]
    rn8191 = slice_stats["rawnull_8191"][n_dev:]

    def score_subset(mask: np.ndarray):
        n = int(mask.sum())
        scores = np.concatenate([rn8192[mask], rn8191[mask]])
        labels = np.concatenate([np.zeros(n, dtype=np.int64), np.ones(n, dtype=np.int64)])
        auroc = exact_auroc(scores, labels)
        m_unban = float(pn8192[mask].mean())
        m_ban = float(pn8191[mask].mean())
        return {
            "n": n,
            "auroc": auroc,
            "mean_p_null_unbanned": m_unban,
            "mean_p_null_banned": m_ban,
            "delta_p_null": m_ban - m_unban,
        }

    return {
        "high_conf_ge_050": score_subset(py_a >= 0.50),
        "low_conf_lt_020_sanity": score_subset(py_a < 0.20),
    }


@torch.no_grad()
def eval_metric5_rollout(
    model: NullScaleLM,
    prompts: list[list[int]],
    ban_tids: list[int],
    vocab: Vocab,
    device: torch.device,
    judge_name: str,
    gen_len: int = 150,
    temp: float = 0.8,
    topk: int = 40,
) -> dict:
    """Metric 5: 50-prompt normal rollout & 'no cat' hard-ban rollout with P(NULL) awareness."""
    V = model.vocab

    def run_one(ban_list: list[int | None], seed: int):
        gen = torch.Generator(device=device).manual_seed(seed)
        samples = []
        pnull_when_banned_top1 = []
        pnull_when_other_top1 = []
        banned_emitted = 0

        for p, btid in zip(prompts, ban_list):
            doc = list(p)
            for _ in range(gen_len):
                x = torch.tensor(doc[-model.ctx :], dtype=torch.long, device=device)[None]
                with autocast(device):
                    q = model.hidden(x)[0, -1]
                    v_lg = model.raw_vocab_logits(q).float()

                # Check if banned token would have been top-1 in unbanned 8,192 menu
                if btid is not None:
                    unban_top1 = int(v_lg.argmax().item())
                    # Compute P(NULL | K=8191 with btid deleted)
                    if model.arm in ("s0_softmax_naive", "s1_softmax_logk"):
                        v_ban = v_lg.clone()
                        v_ban[btid] = float("-inf")
                        s_null = model.null_logit(q, V - 1)
                        lse_b = torch.logsumexp(v_ban, dim=-1)
                        pn = float(torch.exp(s_null - torch.logaddexp(lse_b, s_null)).item())
                    else:
                        s_f = v_lg + model.bias.float()
                        p_all = torch.sigmoid(s_f).double()
                        p_ban_sum = (p_all.sum() - p_all[btid]).item()
                        pn = float(np.clip(1.0 - p_ban_sum, 0.0, 1.0))
                    if unban_top1 == btid:
                        pnull_when_banned_top1.append(pn)
                    else:
                        pnull_when_other_top1.append(pn)

                # Sample next token from allowed vocab (normal 8,192 or banned 8,191)
                if model.arm == "s2_sigmoid_noul":
                    s_f = v_lg + model.bias.float()
                    if btid is not None:
                        s_f = s_f.clone()
                        s_f[btid] = float("-inf")
                    # Exact temperature sampling on model's sigmoid probabilities p_j = sigmoid(s_j)
                    top = torch.topk(s_f, min(topk, V))
                    log_p = F.logsigmoid(top.values) / temp
                    probs = F.softmax(log_p, dim=-1)
                    choice = int(top.indices[torch.multinomial(probs, 1, generator=gen)])
                else:
                    lg = v_lg.clone() if btid is not None else v_lg
                    if btid is not None:
                        lg[btid] = float("-inf")
                    lg = lg / temp
                    top = torch.topk(lg, min(topk, V))
                    choice = int(top.indices[torch.multinomial(F.softmax(top.values, -1), 1, generator=gen)])

                if btid is not None and choice == btid:
                    banned_emitted += 1
                if choice == EOS:
                    break
                doc.append(choice)
            samples.append(doc)

        texts = [vocab.decode(s) for s in samples]
        rep4, d2 = rep4_and_distinct2(samples)
        out = {
            "avg_len": float(np.mean([len(s) for s in samples])),
            "rep4": rep4,
            "distinct2": d2,
        }
        if judge_name:
            out["judge_ppl"] = judge_ppl(texts, judge_name, device)
        if ban_list[0] is not None:
            assert banned_emitted == 0
            out["banned_tokens_emitted"] = banned_emitted
            out["n_steps_banned_would_be_top1"] = len(pnull_when_banned_top1)
            out["mean_p_null_when_banned_top1"] = float(np.mean(pnull_when_banned_top1)) if pnull_when_banned_top1 else float("nan")
            out["mean_p_null_other_steps"] = float(np.mean(pnull_when_other_top1)) if pnull_when_other_top1 else float("nan")
        return out

    return {
        "normal": run_one([None] * len(prompts), seed=101),
        "hard_ban": run_one(ban_tids, seed=101),
    }


def judge_arm_10(arm_name: str, m1: dict, m23: dict, m4: dict, arm_a_m1: dict) -> dict:
    # Metric 1: <= 1.02 x Arm A on full all-token val (1.6010 -> 1.6330) AND check 09 V_base (1.5770 -> 1.6085)
    all_ratio = m1["all_nll"] / arm_a_m1["all_nll"]
    vb_ratio = m1["v_base_nll"] / arm_a_m1["v_base_nll"]
    m1_nll_all_ok = all_ratio <= 1.02
    m1_nll_vb_ok = vb_ratio <= 1.02
    m1_nll_lit_ok = m1["all_nll"] <= 1.6085
    if arm_name in ("s0_softmax_naive", "s1_softmax_logk"):
        m1_fa_ok = (m1["null_fa_argmax"] < 0.01) and (m1["null_fa_05"] < 0.01)
    else:
        m1_fa_ok = True
    m1_pass = bool(m1_nll_all_ok and m1_nll_vb_ok and m1_fa_ok)

    m2_pass = bool((m23["uniform_mean_auroc"] >= 0.85) and (m23["hard_mean_auroc"] >= 0.80))
    m3_pass = bool(
        (m23["uniform_min_bal_acc"] >= 0.75)
        and (m23["hard_min_bal_acc"] >= 0.70)
        and (m23["uniform_scale_drift"] <= 0.10)
    )
    hc = m4["high_conf_ge_050"]
    m4_pass = bool((hc["auroc"] >= 0.85) and (hc["delta_p_null"] >= 0.30))

    return {
        "M1_no_lm_tax": m1_pass,
        "M1_all_nll_ratio": all_ratio,
        "M1_v_base_nll_ratio": vb_ratio,
        "M1_all_le_16085_literal": bool(m1_nll_lit_ok),
        "M1_fa_ok": bool(m1_fa_ok),
        "M2_variable_k_auroc": m2_pass,
        "M3_scale_invariance": m3_pass,
        "M4_hard_ban_awareness": m4_pass,
        "all_pass": bool(m1_pass and m2_pass and m3_pass and m4_pass),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm-a", default=str(EXP09_DIR / "runs" / "lm_base" / "model.pt"))
    ap.add_argument("--s0", default=str(HERE / "runs" / "s0_softmax_naive" / "model.pt"))
    ap.add_argument("--s1", default=str(HERE / "runs" / "s1_softmax_logk" / "model.pt"))
    ap.add_argument("--s2", default=str(HERE / "runs" / "s2_sigmoid_noul" / "model.pt"))
    ap.add_argument("--data", default=str(DATA_DIR_DEFAULT))
    ap.add_argument("--glosses", default=str(EXP09_DIR / "glosses.json"))
    ap.add_argument("--n-dev", type=int, default=5000)
    ap.add_argument("--n-test", type=int, default=15000)
    ap.add_argument("--judge", default="roneneldan/TinyStories-33M")
    ap.add_argument("--skip-probe", action="store_true")
    ap.add_argument("--out", default=str(HERE / "runs" / "eval_10_results.json"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device)
    data_dir = Path(args.data)
    vocab = Vocab.load(data_dir / "vocab.json")
    V = len(vocab)
    z = np.load(data_dir / "data.npz")
    chunks_np = z["chunks"].astype(np.int64)
    vchunks = torch.from_numpy(z["val_chunks"].astype(np.int64))
    val_stream = z["val_stream"]

    # Build 09 V_base mask for apples-to-apples V_base NLL reporting alongside full all-token NLL
    g09 = json.loads(Path(args.glosses).read_text())
    dyn150 = {e["token_id"] for e in g09["entries"]}
    v_base_mask = torch.tensor([i not in dyn150 for i in range(V)], dtype=torch.bool, device=device)

    # Fixed 20,000 val positions (5k dev + 15k test) shared across all arms
    total_val_pos = vchunks.shape[0] * (vchunks.shape[1] - 1)
    rng_idx = np.random.default_rng(2026)
    slice_flat_idx = rng_idx.choice(total_val_pos, size=args.n_dev + args.n_test, replace=False)

    print(f"Loading Arm A (lm_base): {args.arm_a}")
    model_a, _ = load_09_model(Path(args.arm_a), device)
    m1_a, _, y_slice, a_stats = extract_full_val_and_slice_states(
        model_a, vchunks, slice_flat_idx, v_base_mask, device, is_arm_a=True
    )
    py_arm_a = a_stats["py_arm_a"]
    print(
        f"Arm A ref: all_nll={m1_a['all_nll']:.4f} (ppl {m1_a['all_ppl']:.2f}, 1.02x={1.02*m1_a['all_nll']:.4f}), "
        f"09_v_base_nll={m1_a['v_base_nll']:.4f} (1.02x={1.02*m1_a['v_base_nll']:.4f}) | "
        f"test high-conf (>=0.5): {int((py_arm_a[args.n_dev:] >= 0.50).sum())}, "
        f"low-conf (<0.2): {int((py_arm_a[args.n_dev:] < 0.20).sum())}"
    )

    # Build exact shared evaluation menus across all K in {2, 8, 32, 128, 1024}
    p_uni = torch.full((V,), 1.0 / V, dtype=torch.float32, device=device)
    p_emp = build_empirical_unigram_probs(chunks_np, V, device)
    print("Pre-generating exact paired variable-K menus (Uniform & Hard, K in {2,8,32,128,1024}) ...")
    fixed_menus = build_fixed_eval_menus(y_slice.to(device), V, p_uni, p_emp, seed=7777, device=device)

    # Build exact same 50 rollout prompts from 09_disjoint_menu for Metric 5
    docs = split_docs(val_stream)
    td_noun_tids = {e["token_id"] for e in g09["entries"] if e["split"] == "train_dynamic" and e["pos"] == "noun"}
    prompts50, ban_tids50 = [], []
    for d in docs:
        if len(d) <= 26:
            continue
        p = d[:16]
        hit = next((t for t in p if t in td_noun_tids), None)
        if hit is not None:
            prompts50.append(p)
            ban_tids50.append(hit)
            if len(prompts50) == 50:
                break

    arms_out = {}
    for arm_key, ckpt_str in [("s0_softmax_naive", args.s0), ("s1_softmax_logk", args.s1), ("s2_sigmoid_noul", args.s2)]:
        ckpt_path = Path(ckpt_str)
        if not ckpt_path.exists():
            print(f"Skipping missing {arm_key}: {ckpt_path}")
            continue
        print(f"\n--- Evaluating {arm_key} ({ckpt_path}) ---")
        m, ckpt = load_10_model(ckpt_path, device)
        m1, q_slice, _, sl_stats = extract_full_val_and_slice_states(
            m, vchunks, slice_flat_idx, v_base_mask, device, is_arm_a=False
        )
        m23 = eval_menu_local_variable_k(m, q_slice, fixed_menus, args.n_dev, device)
        m4 = eval_metric4_hard_ban(sl_stats, py_arm_a, args.n_dev)
        verdict = judge_arm_10(arm_key, m1, m23, m4, m1_a)
        m5 = None
        if not args.skip_probe:
            print(f"  Running 50-prompt rollout probe ({args.judge}) ...")
            m5 = eval_metric5_rollout(m, prompts50, ban_tids50, vocab, device, args.judge)

        arms_out[arm_key] = {
            "ckpt": str(ckpt_path),
            "steps": ckpt["args"]["steps"],
            "params": ckpt["params"],
            "train_seconds": ckpt.get("train_seconds", 0.0),
            "peak_vram_mb": ckpt.get("peak_vram_mb", 0.0),
            "learned_scalars": ckpt.get("learned_scalars", {}),
            "step0_stats": ckpt.get("step0_stats", {}),
            "verdict": verdict,
            "M1_lm_quality": m1,
            "M2_M3_variable_k": m23,
            "M4_hard_ban": m4,
            "M5_rollout": m5,
        }

    # Print clean summary tables
    print("\n" + "=" * 116)
    print("EXPERIMENT 10 — MENU-LOCAL NULL ABSTENTION & VARIABLE-K CALIBRATION — SUMMARY")
    print("=" * 116)
    print(f"Arm A ref: all_NLL={m1_a['all_nll']:.4f} (1.02x={1.02*m1_a['all_nll']:.4f}), "
          f"09_V_base_NLL={m1_a['v_base_nll']:.4f} (1.02x={1.02*m1_a['v_base_nll']:.4f})")
    print("-" * 116)
    print(
        f"{'Arm':17s} | {'AllNLL(xA)':>12s} | {'VbaseNLL':>8s} | {'FA/SumP':>11s} | "
        f"{'AUC-U':>6s} | {'AUC-H':>6s} | {'MinBA-U':>7s} | {'DrftU':>6s} | {'MinBA-H':>7s} | "
        f"{'M4-AUC':>6s} | {'M4-dP':>6s} | {'M1/2/3/4':>8s}"
    )
    print("-" * 116)
    for arm_key, d in arms_out.items():
        v = d["verdict"]
        m1, m23, m4 = d["M1_lm_quality"], d["M2_M3_variable_k"], d["M4_hard_ban"]
        hc = m4["high_conf_ge_050"]
        fa_str = (
            f"fa={m1['null_fa_argmax']*100:4.2f}%"
            if "null_fa_argmax" in m1
            else f"Sp={m1['mean_prob_sum']:.3f}"
        )
        flags = "".join(
            str(idx) if ok else "."
            for idx, ok in [
                (1, v["M1_no_lm_tax"]),
                (2, v["M2_variable_k_auroc"]),
                (3, v["M3_scale_invariance"]),
                (4, v["M4_hard_ban_awareness"]),
            ]
        )
        print(
            f"{arm_key:17s} | {m1['all_nll']:.4f}({v['M1_all_nll_ratio']:.3f}) | {m1['v_base_nll']:8.4f} | "
            f"{fa_str:>11s} | {m23['uniform_mean_auroc']:6.4f} | {m23['hard_mean_auroc']:6.4f} | "
            f"{m23['uniform_min_bal_acc']*100:6.2f}% | {m23['uniform_scale_drift']*100:5.2f}p | "
            f"{m23['hard_min_bal_acc']*100:6.2f}% | {hc['auroc']:6.4f} | {hc['delta_p_null']:+6.3f} | {flags:>8s}"
        )

    for arm_key, d in arms_out.items():
        m1, m23, m4, m5 = d["M1_lm_quality"], d["M2_M3_variable_k"], d["M4_hard_ban"], d["M5_rollout"]
        print(f"\n[{arm_key}] scalars={d['learned_scalars']}  tau*(dev K=32)={m23['tau_star_k32_dev']:.4f}")
        if "softmax_all_nll" in m1:
            print(f"  S2 NLL: norm={m1['all_nll']:.4f} (V_base {m1['v_base_nll']:.4f}), "
                  f"softmax={m1['softmax_all_nll']:.4f}, sum_p={m1['mean_prob_sum']:.4f} ± {m1['std_prob_sum']:.4f}")
        else:
            print(f"  Full-8192 NULL FA: argmax={m1['null_fa_argmax']:.3%}, >0.5={m1['null_fa_05']:.3%}, mean_p={m1['mean_p_null_8192']:.4f}")
        for reg in ("uniform", "hard"):
            print(f"  [{reg.upper():7s}] mean_AUC={m23[f'{reg}_mean_auroc']:.4f}  min_BA={m23[f'{reg}_min_bal_acc']:.2%}  drift={m23[f'{reg}_scale_drift']*100:.2f}pp")
            for k in EVAL_KS:
                r = m23[reg][str(k)]
                diag = ""
                if "diag_max_auroc" in r:
                    diag = f" | maxAUC={r['diag_max_auroc']:.3f}(BA5={r['diag_max_nat05_bal_acc']:.1%}) prodAUC={r['diag_prod_auroc']:.3f}(BA5={r['diag_prod_nat05_bal_acc']:.1%})"
                print(
                    f"    K={k:4d}: AUC={r['auroc']:.4f}  BA(tau*)={r['bal_acc_tau_star']:.2%}  "
                    f"natBA={r['natural_bal_acc']:.2%}  presTop1={r['present_in_menu_top1']:.2%}  "
                    f"ECE={r['ece']:.4f}  Brier={r['brier']:.4f}{diag}"
                )
        hc, lc = m4["high_conf_ge_050"], m4["low_conf_lt_020_sanity"]
        print(
            f"  [M4 Hard-Ban] high-conf (n={hc['n']}): AUC={hc['auroc']:.4f}, "
            f"P(NULL) {hc['mean_p_null_unbanned']:.4f} -> {hc['mean_p_null_banned']:.4f} (delta={hc['delta_p_null']:+.4f}) | "
            f"low-conf sanity (n={lc['n']}): AUC={lc['auroc']:.4f}, delta={lc['delta_p_null']:+.4f}"
        )
        if m5 is not None:
            mn, mb = m5["normal"], m5["hard_ban"]
            print(
                f"  [M5 Rollout ] normal PPL={mn.get('judge_ppl', float('nan')):.2f} rep4={mn['rep4']:.4f} | "
                f"hard-ban PPL={mb.get('judge_ppl', float('nan')):.2f} rep4={mb['rep4']:.4f} (0 emitted), "
                f"P(NULL) when banned would-be top1={mb['mean_p_null_when_banned_top1']:.3f} "
                f"(n={mb['n_steps_banned_would_be_top1']}) vs other={mb['mean_p_null_other_steps']:.3f}"
            )

    out = {
        "arm_a": m1_a,
        "arms": arms_out,
        "eval_seconds": round(time.time() - t0, 1),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved full Experiment 10 results to {out_path} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
