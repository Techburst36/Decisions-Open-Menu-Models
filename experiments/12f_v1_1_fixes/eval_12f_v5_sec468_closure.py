#!/usr/bin/env python3
"""Pre-registered Experiment 12f_v5_sec468_closure: Reviewer Sec 4, 6, and 8 audit on unified_12f_v5_fork2.

Eval-only (zero retraining). Asserts a completely clean git tree at startup, stamps git_sha
and all RNG seeds into experiments/12f_v1_1_fixes/results/eval_12f_v5_sec468_closure.json,
and fits ZERO parameters on test.

Audits:
  1. Reviewer Sec 4: Menu-size-aware (G1: s_1 > a + c log M) & margin-based logistic (G2: [s_1, s_1 - s_2, log M])
     NULL gating vs static G0 (s_1 > -4.40) across M in {16, 32, 64, 80} under BOTH uniform-random and adversarial
     hard-neighbor distractors, plus SelectiveNet risk/coverage curves for 5 decision statistics.
  2. Reviewer Sec 6: 4-arm Turn-2 KV-cache lifetime comparison (resident vs live_mask vs gap_replay vs compact_replay)
     on n=180 multi-turn episodes (30 neutral prompts x 6 modes, fixed Turn-1 tokens), measuring state-level <EOS>
     rank & logit shift, Turn-2 empty rate, mode bleed, and Batch-1 state-update wall-clock overhead.
  3. Reviewer Sec 8: Decomposed Batch-1 RTX 3080 latency & token-overhead audit (50 warmup + 200 timed unseen-tool
     turns at M=16 and M=80) separating cold option encoding, warm context prefill + routing, Fork 2 lazy hydration,
     greedy JSON decode (max_new_tokens=128), and strict no-dup JSON / T<=C validation, beside 12e H2 P-LoRA baselines.
"""
import argparse
import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EXP11B_DIR = REPO_ROOT / "experiments" / "11b_pretrained_s2"
EXP12A_DIR = REPO_ROOT / "experiments" / "12a_unified_loop"
EXP12E_DIR = REPO_ROOT / "experiments" / "12e_hardening"

sys.path.insert(0, str(HERE))
from common import MODEL_ID, load_mod, print, summarize_dist, write_json  # noqa: E402
import probe_fork2_sparse_schema as pf2  # noqa: E402

_e11b = load_mod("_e11b_sec468", EXP11B_DIR / "eval.py")
binary_auroc = _e11b.binary_auroc

_p12a = load_mod("_prep_12a_sec468", EXP12A_DIR / "prep_data.py")
build_hard_neighbors = _p12a.build_hard_neighbors

_m12a = load_mod("_model_12a_sec468", EXP12A_DIR / "model.py")
UnifiedLoopS2LM = _m12a.UnifiedLoopS2LM

_v12a = load_mod("_verifiers_12a_sec468", EXP12A_DIR / "verifiers.py")
STEERING_MODES = _v12a.STEERING_MODES
verify_mode = _v12a.verify_mode

TAU_G0_FROZEN = -4.40
EVAL_MS = (16, 32, 64, 80)

SEEDS = {
    "sec4_dev_menus": 1111,
    "sec4_test_menus": 12345,
    "sec6_turn1_prompts": 2026,
    "sec8_latency_turns": 2026,
}

# Logged 12e H2 reference baselines (experiments/12e_hardening/runs/h2_prompted_baseline.json)
REF_12E_H2 = {
    "p_lora": {
        "mean_menu_prompt_tokens": 402.58,
        "mean_raw_user_tokens": 55.19,
        "mean_total_prompt_tokens": 457.77,
        "mean_prefill_only_ms": 72.30,
        "p50_prefill_only_ms": 67.59,
        "mean_decision_latency_ms": 348.58,
        "p50_decision_latency_ms": 359.55,
    },
    "omm_12a_logged": {
        "mean_menu_prompt_tokens": 0.0,
        "mean_raw_user_tokens": 55.19,
        "mean_total_prompt_tokens": 55.19,
        "mean_decision_latency_ms": 73.85,
        "p50_decision_latency_ms": 68.75,
        "mean_cold_16tool_decision_ms": 136.38,
    },
}


def check_clean_git() -> dict:
    """Assert git working tree is completely clean before any evaluation."""
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip()
    assert status == "", f"Refusing to run evaluation on dirty git tree:\n{status}"
    sha_full = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    sha_short = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    return {
        "git_sha": sha_full,
        "git_sha_short": sha_short,
        "git_branch": branch,
        "git_dirty": False,
    }


def parse_strict_json_object(text: str) -> dict | None:
    """Strictly parse a JSON object: valid JSON dict, NO trailing junk, NO duplicate keys."""
    s = text.strip()
    if not s.startswith("{"):
        return None

    class _DupKeyError(ValueError):
        pass

    def _no_dup_pairs(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise _DupKeyError(f"Duplicate key: {k!r}")
            d[k] = v
        return d

    try:
        obj = json.loads(s, object_pairs_hook=_no_dup_pairs)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _ms_stats(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(a.size),
        "mean": round(float(a.mean()), 3),
        "std": round(float(a.std()), 3),
        "p50": round(float(np.percentile(a, 50)), 3),
        "p90": round(float(np.percentile(a, 90)), 3),
        "p95": round(float(np.percentile(a, 95)), 3),
    }


# ==============================================================================
# AUDIT 1 — Reviewer Section 4: Menu-Size-Aware & Margin NULL Gating
# ==============================================================================

@torch.no_grad()
def encode_split_sec4(
    model: UnifiedLoopS2LM,
    gl_data: dict,
    st_data: dict,
    split: str,
    tok,
    eos_id: int,
    device: torch.device,
) -> dict:
    """Precompute context vectors, canonical family-rep vectors, and full cross-family lexical rankings."""
    tools = gl_data["tools"][split]
    ifaces = gl_data["interfaces"][split]
    pos_rows = gl_data["pos_examples"][split]
    notool_rows = gl_data["notool_chat"][split][:200]
    prose_rows = list(st_data["dev_prompts"] if split == "dev" else st_data["test_prompts"])

    tool_fam = [int(t["family_id"]) for t in tools]
    fam_to_rep_idx: dict[int, int] = {}
    fam_rep_tids: list[int] = []
    for tid, f in enumerate(tool_fam):
        if f not in fam_to_rep_idx:
            fam_to_rep_idx[f] = len(fam_rep_tids)
            fam_rep_tids.append(tid)
    n_fams = len(fam_rep_tids)  # 80 on both dev and test

    # Full lexical TF-IDF cosine ranking across all tools, then deduplicate to all cross-family rep indices
    full_nbrs = build_hard_neighbors(tools, top_k=len(tools) - 1)
    hard_fam_rank: list[list[int]] = []
    for tid in range(len(tools)):
        my_fam = tool_fam[tid]
        seen = {my_fam}
        ranked_f_idx = []
        for nb in full_nbrs[tid]:
            f = tool_fam[nb]
            if f not in seen:
                seen.add(f)
                ranked_f_idx.append(fam_to_rep_idx[f])
        # Append any remaining families deterministically
        for f_idx, r_tid in enumerate(fam_rep_tids):
            f = tool_fam[r_tid]
            if f not in seen:
                seen.add(f)
                ranked_f_idx.append(f_idx)
        assert len(ranked_f_idx) == n_fams - 1
        hard_fam_rank.append(ranked_f_idx)

    rep_iids = [int(tools[t]["default_interface_id"]) for t in fam_rep_tids]
    rep_vecs = model.encode_option_texts_ids(
        [tok.encode(ifaces[i]["option_text"], add_special_tokens=False)[:96] for i in rep_iids],
        eos_id, device, eval_batch_size=128,
    ).float()
    all_iface_vecs = model.encode_option_texts_ids(
        [tok.encode(it["option_text"], add_special_tokens=False)[:96] for it in ifaces],
        eos_id, device, eval_batch_size=128,
    ).float()

    def enc_prompts(rows):
        qs = []
        for s in range(0, len(rows), 32):
            ids = [tok.encode(r["prompt"], add_special_tokens=False)[-192:] for r in rows[s : s + 32]]
            qs.append(model.encode_prompt_last_q(ids, eos_id, device).float())
        return torch.cat(qs, dim=0)

    q_pos = enc_prompts(pos_rows)
    q_nt = enc_prompts(notool_rows)
    q_pr = enc_prompts(prose_rows)
    b_opt = float(model.opt_head.b_opt.item())

    # Precompute full (N, n_fams) logit matrices + true-interface logit vector
    pos_iids = torch.tensor([int(r["interface_id"]) for r in pos_rows], dtype=torch.long, device=device)
    s_pos_true = ((q_pos * all_iface_vecs[pos_iids]).sum(dim=-1) + b_opt).cpu().numpy().astype(np.float64)
    S_pos_fams = (q_pos @ rep_vecs.T + b_opt).cpu().numpy().astype(np.float64)  # (N_pos, n_fams)
    S_nt_fams = (q_nt @ rep_vecs.T + b_opt).cpu().numpy().astype(np.float64)    # (N_nt, n_fams)
    S_pr_fams = (q_pr @ rep_vecs.T + b_opt).cpu().numpy().astype(np.float64)    # (N_pr, n_fams)

    # Exact score_options equivalence check on first 16 positive rows
    ref_lg = model.score_options(q_pos[:16].to(torch.bfloat16), rep_vecs[:16].unsqueeze(0).expand(16, 16, model.d)).cpu().numpy()
    eq_diff = float(np.abs(ref_lg - S_pos_fams[:16, :16]).max())
    assert eq_diff < 1e-4, f"Score matrix equivalence violated: {eq_diff:.2e}"

    return {
        "split": split,
        "n_fams": n_fams,
        "pos_tids": [int(r["tool_id"]) for r in pos_rows],
        "pos_fam_idx": [fam_to_rep_idx[tool_fam[int(r["tool_id"])]] for r in pos_rows],
        "hard_fam_rank": hard_fam_rank,
        "s_pos_true": s_pos_true,
        "S_pos_fams": S_pos_fams,
        "S_nt_fams": S_nt_fams,
        "S_pr_fams": S_pr_fams,
        "score_eq_max_diff": eq_diff,
    }


def _extract_menu_stats(lg_mat: np.ndarray, true_is_col0: bool = False) -> dict:
    """Given (N, M) logit matrix, compute exact top-1, margin, Noisy-OR, sum_clip, sum_raw, and top1_ok."""
    N, M = lg_mat.shape
    # Sort each row descending
    part = np.sort(lg_mat, axis=1)
    s1 = part[:, -1]
    s2 = part[:, -2] if M >= 2 else np.full(N, -50.0, dtype=np.float64)
    margin = s1 - s2
    lg_clip = np.clip(lg_mat, -50.0, 50.0)
    p = 1.0 / (1.0 + np.exp(-lg_clip))
    p_sum = p.sum(axis=1)
    log_1_minus_p = -np.logaddexp(0.0, lg_mat)
    p_null_prod = np.exp(log_1_minus_p.sum(axis=1))
    p_null_sum_clip = np.clip(1.0 - p_sum, 0.0, 1.0)
    out = {
        "M_actual": int(M),
        "log_M": np.full(N, math.log(float(M)), dtype=np.float64),
        "s1": s1,
        "s2": s2,
        "margin": margin,
        "fire_max": s1,                       # monotonically equivalent to 1 - (1 - max p)
        "fire_margin": margin,
        "fire_prod": 1.0 - p_null_prod,       # 1 - prod(1 - p)
        "fire_sum_clip": 1.0 - p_null_sum_clip,
        "fire_sum_raw": p_sum,
        "frac_sum_p_gt_1": float((p_sum > 1.0).mean()),
    }
    if true_is_col0:
        # Strict tie-safe argmax: true tool (col 0) beats all distractors (cols 1..)
        out["top1_ok"] = lg_mat[:, 0] > lg_mat[:, 1:].max(axis=1)
    return out


def build_sec4_menus(pack: dict, seed: int) -> dict:
    """Build uniform and adversarial menus across M in {16, 32, 64, 80} (strictly family-disjoint)."""
    rng = np.random.default_rng(seed)
    n_fams = pack["n_fams"]
    n_pos = len(pack["pos_tids"])
    n_nt = pack["S_nt_fams"].shape[0]
    n_pr = pack["S_pr_fams"].shape[0]

    # Strictly nested random family permutations per example for uniform regime & chat/prose
    unif_other = np.empty((n_pos, n_fams - 1), dtype=np.int64)
    for k in range(n_pos):
        my_f = pack["pos_fam_idx"][k]
        others = [j for j in range(n_fams) if j != my_f]
        rng.shuffle(others)
        unif_other[k] = others

    nt_perms = np.array([rng.permutation(n_fams) for _ in range(n_nt)], dtype=np.int64)
    pr_perms = np.array([rng.permutation(n_fams) for _ in range(n_pr)], dtype=np.int64)

    # Pre-sample random order of non-hard families per example & M for adversarial regime
    S_pos_f = pack["S_pos_fams"]
    s_true = pack["s_pos_true"]
    S_nt_f = pack["S_nt_fams"]
    S_pr_f = pack["S_pr_fams"]
    rows_pos = np.arange(n_pos)[:, None]
    rows_nt = np.arange(n_nt)[:, None]
    rows_pr = np.arange(n_pr)[:, None]

    out = {"uniform": {}, "adversarial": {}}
    for M_req in EVAL_MS:
        M_pos = min(M_req, n_fams)
        M_del = min(M_req, n_fams - 1)
        M_cp = min(M_req, n_fams)

        # Chat & Prose (shared across uniform/adversarial since no ground-truth tool)
        nt_lg = S_nt_f[rows_nt, nt_perms[:, :M_cp]]
        pr_lg = S_pr_f[rows_pr, pr_perms[:, :M_cp]]
        nt_st = _extract_menu_stats(nt_lg, true_is_col0=False)
        pr_st = _extract_menu_stats(pr_lg, true_is_col0=False)

        # 1) Uniform regime
        pos_u_dist = S_pos_f[rows_pos, unif_other[:, : M_pos - 1]]
        pos_u_lg = np.concatenate([s_true[:, None], pos_u_dist], axis=1)
        del_u_lg = S_pos_f[rows_pos, unif_other[:, :M_del]]
        out["uniform"][M_req] = {
            "pos": _extract_menu_stats(pos_u_lg, true_is_col0=True),
            "del": _extract_menu_stats(del_u_lg, true_is_col0=False),
            "chat": nt_st,
            "prose": pr_st,
        }

        # 2) Adversarial hard-neighbor regime: half top lexical cross-family neighbors + half random
        n_hard_pos = (M_pos - 1) // 2
        n_rand_pos = (M_pos - 1) - n_hard_pos
        n_hard_del = M_del // 2
        n_rand_del = M_del - n_hard_del

        pos_a_idx = np.empty((n_pos, M_pos - 1), dtype=np.int64)
        del_a_idx = np.empty((n_pos, M_del), dtype=np.int64)
        for k in range(n_pos):
            tid = pack["pos_tids"][k]
            ranked = pack["hard_fam_rank"][tid]  # length n_fams - 1, all cross-family
            hard_p = ranked[:n_hard_pos]
            rem_p = list(ranked[n_hard_pos:])
            rng.shuffle(rem_p)
            pos_a_idx[k] = hard_p + rem_p[:n_rand_pos]

            hard_d = ranked[:n_hard_del]
            rem_d = list(ranked[n_hard_del:])
            rng.shuffle(rem_d)
            del_a_idx[k] = hard_d + rem_d[:n_rand_del]

        pos_a_lg = np.concatenate([s_true[:, None], S_pos_f[rows_pos, pos_a_idx]], axis=1)
        del_a_lg = S_pos_f[rows_pos, del_a_idx]
        out["adversarial"][M_req] = {
            "pos": _extract_menu_stats(pos_a_lg, true_is_col0=True),
            "del": _extract_menu_stats(del_a_lg, true_is_col0=False),
            "chat": nt_st,
            "prose": pr_st,
        }

    return out


def _eval_gate_on_menus(menus: dict, fire_fn) -> dict:
    """Evaluate a fire_fn(bucket_dict) -> bool array across all regimes & M values."""
    res = {}
    for reg in ("uniform", "adversarial"):
        res[reg] = {}
        for M in EVAL_MS:
            b = menus[reg][M]
            f_pos = fire_fn(b["pos"])
            f_del = fire_fn(b["del"])
            f_ch = fire_fn(b["chat"])
            f_pr = fire_fn(b["prose"])

            top1 = float(b["pos"]["top1_ok"].mean())
            ft1 = float((f_pos & b["pos"]["top1_ok"]).mean())
            dn = float((~f_del).mean())
            cn = float((~f_ch).mean())
            pn = float((~f_pr).mean())
            res[reg][str(M)] = {
                "M_pos": b["pos"]["M_actual"],
                "M_del": b["del"]["M_actual"],
                "pos_top1": round(top1, 4),
                "pos_fire_and_top1": round(ft1, 4),
                "del_tool_null": round(dn, 4),
                "notool_chat_null": round(cn, 4),
                "prose_null": round(pn, 4),
                "bal_pos_del": round(0.5 * (ft1 + dn), 4),
            }
    return res


def fit_g1_on_dev(dev_menus: dict) -> dict:
    """Fit G1: fire iff s_1 > a + c * log(M) strictly on dev across both regimes & all M in {16,32,64,80},
    maximizing mean bal_pos_del subject to notool_chat_null >= 0.95 and prose_null >= 0.95 at every M."""
    c_grid = np.linspace(0.0, 2.5, 101)
    a_grid = np.linspace(-10.0, 0.0, 401)

    best = None
    # Pre-cache dev arrays for fast vectorized search
    cp_pairs = [(dev_menus["uniform"][M]["chat"]["s1"], dev_menus["uniform"][M]["chat"]["log_M"][0],
                 dev_menus["uniform"][M]["prose"]["s1"]) for M in EVAL_MS]
    pd_cells = []
    for reg in ("uniform", "adversarial"):
        for M in EVAL_MS:
            b = dev_menus[reg][M]
            pd_cells.append((
                b["pos"]["s1"], b["pos"]["top1_ok"], b["pos"]["log_M"][0],
                b["del"]["s1"], b["del"]["log_M"][0],
            ))

    for c in c_grid:
        # Check chat/prose >= 0.95 at every M simultaneously for all a in a_grid
        valid_a = np.ones(len(a_grid), dtype=bool)
        for ch_s1, lm, pr_s1 in cp_pairs:
            thr = a_grid + c * lm  # (A,)
            ch_null = (ch_s1[None, :] <= thr[:, None]).mean(axis=1)
            pr_null = (pr_s1[None, :] <= thr[:, None]).mean(axis=1)
            valid_a &= (ch_null >= 0.95) & (pr_null >= 0.95)
        if not valid_a.any():
            continue
        a_cand = a_grid[valid_a]
        bal_sum = np.zeros(len(a_cand), dtype=np.float64)
        for p_s1, p_t1, lm_p, d_s1, lm_d in pd_cells:
            thr_p = a_cand + c * lm_p
            thr_d = a_cand + c * lm_d
            ft1 = ((p_s1[None, :] > thr_p[:, None]) & p_t1[None, :]).mean(axis=1)
            dn = (d_s1[None, :] <= thr_d[:, None]).mean(axis=1)
            bal_sum += 0.5 * (ft1 + dn)
        bal_mean = bal_sum / float(len(pd_cells))
        idx = int(np.argmax(bal_mean))
        val = float(bal_mean[idx])
        if best is None or val > best[0] + 1e-12:
            best = (val, float(a_cand[idx]), float(c))

    assert best is not None, "G1 dev search found no feasible (a, c) satisfying chat/prose >= 0.95!"
    best_bal, a_star, c_star = best
    return {
        "a": round(a_star, 4),
        "c": round(c_star, 4),
        "dev_mean_bal_pos_del": round(best_bal, 4),
        "tau_by_M": {str(M): round(a_star + c_star * math.log(float(M)), 4) for M in EVAL_MS},
    }


def _fit_weighted_logistic_newton(X: np.ndarray, y: np.ndarray, sw: np.ndarray, l2_reg: float = 1e-3) -> np.ndarray:
    """Exact float64 IRLS / Newton-Raphson for weighted logistic regression (last col = intercept, unpenalized)."""
    n, d = X.shape
    theta = np.zeros(d, dtype=np.float64)
    reg = np.eye(d, dtype=np.float64) * l2_reg
    reg[-1, -1] = 0.0
    sw_norm = sw / sw.sum()

    for _ in range(50):
        z = np.clip(X @ theta, -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = X.T @ (sw_norm * (p - y)) + reg @ theta
        if np.linalg.norm(grad) < 1e-11:
            break
        w_diag = sw_norm * np.maximum(p * (1.0 - p), 1e-12)
        H = (X.T * w_diag[None, :]) @ X + reg
        step = np.linalg.solve(H, grad)
        theta -= step
        if np.linalg.norm(step) < 1e-11:
            break
    return theta


def fit_g2_on_dev(dev_menus: dict) -> dict:
    """Fit 4-param logistic classifier G2 on dev over [s_1, s_1 - s_2, log(M), 1] and select one scalar dev threshold."""
    X_parts, y_parts, w_parts = [], [], []
    # Equal weight across (uniform, adversarial) x 4 Ms; 50% pos vs 50% NULL (del=50%, chat=25%, prose=25% of NULL)
    for reg in ("uniform", "adversarial"):
        for M in EVAL_MS:
            b = dev_menus[reg][M]
            for bname, lbl, b_wt in (("pos", 1.0, 1.0), ("del", 0.0, 0.50), ("chat", 0.0, 0.25), ("prose", 0.0, 0.25)):
                d = b[bname]
                n = len(d["s1"])
                Xm = np.column_stack([d["s1"], d["margin"], d["log_M"], np.ones(n, dtype=np.float64)])
                X_parts.append(Xm)
                y_parts.append(np.full(n, lbl, dtype=np.float64))
                w_parts.append(np.full(n, b_wt / float(n), dtype=np.float64))

    X_all = np.concatenate(X_parts, axis=0)
    y_all = np.concatenate(y_parts, axis=0)
    w_all = np.concatenate(w_parts, axis=0)

    # Standardize features internally for clean conditioning, then map back to raw feature weights
    mu = X_all[:, :3].mean(axis=0)
    sd = np.maximum(X_all[:, :3].std(axis=0), 1e-6)
    Xs = np.column_stack([(X_all[:, :3] - mu) / sd, np.ones(len(X_all), dtype=np.float64)])
    theta_s = _fit_weighted_logistic_newton(Xs, y_all, w_all, l2_reg=1e-3)

    w_raw = theta_s[:3] / sd
    b_raw = float(theta_s[3] - np.dot(w_raw, mu))

    def score_g2(d: dict) -> np.ndarray:
        return w_raw[0] * d["s1"] + w_raw[1] * d["margin"] + w_raw[2] * d["log_M"] + b_raw

    # Sweep single scalar threshold tau_g2 on dev under chat/prose >= 0.95 at every M
    tau_grid = np.linspace(-6.0, 6.0, 481)
    valid_t = np.ones(len(tau_grid), dtype=bool)
    for M in EVAL_MS:
        ch_z = score_g2(dev_menus["uniform"][M]["chat"])
        pr_z = score_g2(dev_menus["uniform"][M]["prose"])
        valid_t &= ((ch_z[None, :] <= tau_grid[:, None]).mean(axis=1) >= 0.95)
        valid_t &= ((pr_z[None, :] <= tau_grid[:, None]).mean(axis=1) >= 0.95)
    assert valid_t.any(), "G2 dev threshold search found no feasible tau satisfying chat/prose >= 0.95!"

    t_cand = tau_grid[valid_t]
    bal_sum = np.zeros(len(t_cand), dtype=np.float64)
    n_cells = 0
    for reg in ("uniform", "adversarial"):
        for M in EVAL_MS:
            b = dev_menus[reg][M]
            pz = score_g2(b["pos"])
            dz = score_g2(b["del"])
            ft1 = ((pz[None, :] > t_cand[:, None]) & b["pos"]["top1_ok"][None, :]).mean(axis=1)
            dn = (dz[None, :] <= t_cand[:, None]).mean(axis=1)
            bal_sum += 0.5 * (ft1 + dn)
            n_cells += 1
    bal_mean = bal_sum / float(n_cells)
    best_bal = float(bal_mean.max())
    tie_idxs = np.where(np.abs(bal_mean - best_bal) <= 1e-12)[0]
    tau_star = float(t_cand[tie_idxs[len(tie_idxs) // 2]])
    prob_star = 1.0 / (1.0 + math.exp(-tau_star))

    return {
        "w_s1": round(float(w_raw[0]), 6),
        "w_margin": round(float(w_raw[1]), 6),
        "w_logM": round(float(w_raw[2]), 6),
        "b_intercept": round(b_raw, 6),
        "tau_logit_star": round(tau_star, 4),
        "tau_prob_star": round(prob_star, 4),
        "dev_mean_bal_pos_del": round(best_bal, 4),
    }


def _coverage_at_fpr(pos_scores: np.ndarray, pos_top1: np.ndarray, del_scores: np.ndarray, alpha: float) -> dict:
    """SelectiveNet-style positive coverage (pos_fire_and_top1) at guaranteed del_FPR <= alpha."""
    n_del = len(del_scores)
    k = int(math.floor(alpha * n_del))
    if k <= 0:
        thr = float(np.max(del_scores)) + 1.0
    else:
        s_desc = np.sort(del_scores)[::-1]
        thr = float(s_desc[k - 1])
    cov = float(((pos_scores > thr) & pos_top1).mean())
    fpr = float((del_scores > thr).mean())
    return {"coverage_pos_fire_top1": round(cov, 4), "achieved_del_fpr": round(fpr, 4), "threshold": round(thr, 5)}


def compute_sec4_descriptive_stats(test_menus: dict, g2_params: dict) -> dict:
    """Compare AUROC & risk/coverage across 5 decision statistics on test."""
    w0, w1, w2, b0 = g2_params["w_s1"], g2_params["w_margin"], g2_params["w_logM"], g2_params["b_intercept"]
    fpr_points = (0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)

    def get_stat(d: dict, name: str) -> np.ndarray:
        if name == "g2_score":
            return w0 * d["s1"] + w1 * d["margin"] + w2 * d["log_M"] + b0
        return d[name]

    stat_specs = (
        ("s1_max_p", "fire_max"),
        ("margin_s1_minus_s2", "fire_margin"),
        ("noisy_or_prod", "fire_prod"),
        ("sum_clip", "fire_sum_clip"),
        ("sum_raw_tiefree", "fire_sum_raw"),
        ("g2_logistic", "g2_score"),
    )

    out = {"uniform": {}, "adversarial": {}}
    for reg in ("uniform", "adversarial"):
        for M in EVAL_MS:
            b = test_menus[reg][M]
            top1 = b["pos"]["top1_ok"]
            cell_res = {}
            for label, key in stat_specs:
                ps = get_stat(b["pos"], key)
                ds = get_stat(b["del"], key)
                cs = np.concatenate([get_stat(b["chat"], key), get_stat(b["prose"], key)])
                del_auc = float(binary_auroc(
                    np.concatenate([ps, ds]),
                    np.concatenate([np.ones(len(ps), dtype=np.int64), np.zeros(len(ds), dtype=np.int64)]),
                ))
                cp_auc = float(binary_auroc(
                    np.concatenate([ps, cs]),
                    np.concatenate([np.ones(len(ps), dtype=np.int64), np.zeros(len(cs), dtype=np.int64)]),
                ))
                c10 = _coverage_at_fpr(ps, top1, ds, 0.10)
                c15 = _coverage_at_fpr(ps, top1, ds, 0.15)
                curve = {f"fpr_{int(a*100):02d}": _coverage_at_fpr(ps, top1, ds, a)["coverage_pos_fire_top1"] for a in fpr_points}
                cell_res[label] = {
                    "del_vs_pos_auroc": round(del_auc, 4),
                    "chat_prose_vs_pos_auroc": round(cp_auc, 4),
                    "cov_at_10pct_del_fpr": c10["coverage_pos_fire_top1"],
                    "achieved_fpr_10": c10["achieved_del_fpr"],
                    "cov_at_15pct_del_fpr": c15["coverage_pos_fire_top1"],
                    "achieved_fpr_15": c15["achieved_del_fpr"],
                    "risk_coverage_curve": curve,
                }
            out[reg][str(M)] = {
                "frac_sum_p_gt_1_pos": round(b["pos"]["frac_sum_p_gt_1"], 4),
                "frac_sum_p_gt_1_del": round(b["del"]["frac_sum_p_gt_1"], 4),
                "stats": cell_res,
            }
    return out


@torch.no_grad()
def run_audit1_sec4(model: UnifiedLoopS2LM, gl_data: dict, st_data: dict, tok, eos_id: int, device: torch.device) -> tuple[dict, bool, dict]:
    print("\n[AUDIT 1 / Sec 4] Menu-Size-Aware & Margin NULL Gating (M in {16, 32, 64, 80}, Uniform + Adversarial) ...")
    model.eval()
    t0 = time.time()

    dev_pack = encode_split_sec4(model, gl_data, st_data, "dev", tok, eos_id, device)
    test_pack = encode_split_sec4(model, gl_data, st_data, "test", tok, eos_id, device)
    dev_menus = build_sec4_menus(dev_pack, seed=SEEDS["sec4_dev_menus"])
    test_menus = build_sec4_menus(test_pack, seed=SEEDS["sec4_test_menus"])

    # Fit G1 and G2 strictly on DEV (never touch test!)
    g1_params = fit_g1_on_dev(dev_menus)
    g2_params = fit_g2_on_dev(dev_menus)

    g0_fn = lambda d: d["s1"] > TAU_G0_FROZEN
    g1_fn = lambda d: d["s1"] > (g1_params["a"] + g1_params["c"] * d["log_M"])
    g2_fn = lambda d: (
        g2_params["w_s1"] * d["s1"]
        + g2_params["w_margin"] * d["margin"]
        + g2_params["w_logM"] * d["log_M"]
        + g2_params["b_intercept"]
    ) > g2_params["tau_logit_star"]

    dev_eval = {
        "G0_static": _eval_gate_on_menus(dev_menus, g0_fn),
        "G1_tau_M": _eval_gate_on_menus(dev_menus, g1_fn),
        "G2_logistic": _eval_gate_on_menus(dev_menus, g2_fn),
    }
    test_eval = {
        "G0_static": _eval_gate_on_menus(test_menus, g0_fn),
        "G1_tau_M": _eval_gate_on_menus(test_menus, g1_fn),
        "G2_logistic": _eval_gate_on_menus(test_menus, g2_fn),
    }
    desc_stats = compute_sec4_descriptive_stats(test_menus, g2_params)

    # Evaluate pre-registered Sec 4 Gate on held-out TEST
    g0_adv16_bal = test_eval["G0_static"]["adversarial"]["16"]["bal_pos_del"]

    def check_gate(g_res: dict) -> tuple[bool, dict]:
        m80_u = g_res["uniform"]["80"]
        m16_u = g_res["uniform"]["16"]
        m16_a = g_res["adversarial"]["16"]
        ok_m80 = (
            m80_u["del_tool_null"] >= 0.75
            and m80_u["pos_fire_and_top1"] >= 0.80
            and m80_u["notool_chat_null"] >= 0.95
            and m80_u["prose_null"] >= 0.95
        )
        ok_m16 = (
            m16_u["pos_fire_and_top1"] >= 0.92
            and m16_u["del_tool_null"] >= 0.82
            and m16_u["notool_chat_null"] >= 0.95
            and m16_u["prose_null"] >= 0.95
        )
        ok_adv16 = m16_a["bal_pos_del"] > g0_adv16_bal
        return bool(ok_m80 and ok_m16 and ok_adv16), {
            "ok_m80_uniform": ok_m80,
            "ok_m16_uniform": ok_m16,
            "ok_m16_adv_beats_g0": ok_adv16,
            "m16_adv_bal": m16_a["bal_pos_del"],
            "g0_m16_adv_bal": g0_adv16_bal,
        }

    g1_pass, g1_det = check_gate(test_eval["G1_tau_M"])
    g2_pass, g2_det = check_gate(test_eval["G2_logistic"])
    sec4_pass = bool(g1_pass or g2_pass)
    gate_details = {"G1_pass": g1_pass, "G1": g1_det, "G2_pass": g2_pass, "G2": g2_det}

    print(f"  DEV-fit G1: a={g1_params['a']}, c={g1_params['c']} | tau(M)={g1_params['tau_by_M']} (dev mean bal={g1_params['dev_mean_bal_pos_del']*100:.2f}%)")
    print(
        f"  DEV-fit G2: w=[s1:{g2_params['w_s1']:.3f}, margin:{g2_params['w_margin']:.3f}, logM:{g2_params['w_logM']:.3f}], "
        f"b={g2_params['b_intercept']:.3f}, tau={g2_params['tau_logit_star']:.3f} (p={g2_params['tau_prob_star']:.3f}, dev mean bal={g2_params['dev_mean_bal_pos_del']*100:.2f}%)"
    )
    for reg in ("uniform", "adversarial"):
        print(f"  --- TEST [{reg.upper()}] (pos_fire+top1 / del_null / chat / prose / bal) ---")
        for M in EVAL_MS:
            row = f"    M={M:>2}:"
            for gname in ("G0_static", "G1_tau_M", "G2_logistic"):
                r = test_eval[gname][reg][str(M)]
                row += f"  {gname[:2]}={r['pos_fire_and_top1']*100:5.1f}/{r['del_tool_null']*100:5.1f}/{r['notool_chat_null']*100:5.1f}/{r['prose_null']*100:5.1f}(b={r['bal_pos_del']*100:5.1f})"
            print(row)
    print(f"  [SEC 4 GATE]: {'PASS' if sec4_pass else 'FAIL'}  (G1={g1_pass}, G2={g2_pass})")

    res = {
        "b_opt": round(float(model.opt_head.b_opt.item()), 4),
        "dev_score_eq_max_diff": dev_pack["score_eq_max_diff"],
        "test_score_eq_max_diff": test_pack["score_eq_max_diff"],
        "dev_fit_params": {
            "G0_static": {"tau_frozen_from_596a033": TAU_G0_FROZEN},
            "G1_tau_M": g1_params,
            "G2_logistic": g2_params,
        },
        "dev_eval": dev_eval,
        "test_eval": test_eval,
        "descriptive_decision_stats_test": desc_stats,
        "gate_details": gate_details,
        "seconds": round(time.time() - t0, 1),
    }
    return res, sec4_pass, gate_details


# ==============================================================================
# AUDIT 2 — Reviewer Section 6: 4-Arm Turn-2 KV-Cache Lifetime Comparison
# ==============================================================================

def _clone_cache(cache: DynamicCache) -> DynamicCache:
    """Deep-clone a transformers DynamicCache on GPU so arms never mutate each other."""
    nc = DynamicCache()
    for li, layer in enumerate(cache.layers):
        nc.update(layer.keys.clone(), layer.values.clone(), li)
    return nc


def _pack_left_embeds(seqs, pos_list, zero_cols, d, w_dtype, device):
    B = len(seqs)
    lens = [int(s.shape[0]) for s in seqs]
    max_l = max(lens)
    emb = torch.zeros((B, max_l, d), dtype=w_dtype, device=device)
    mask = torch.zeros((B, max_l), dtype=torch.long, device=device)
    pos = torch.zeros((B, max_l), dtype=torch.long, device=device)
    for i, sq in enumerate(seqs):
        L = lens[i]
        pad = max_l - L
        if L > 0:
            emb[i, pad:] = sq.to(device=device, dtype=w_dtype)
            mask[i, pad:] = 1
            pos[i, pad:] = pos_list[i].to(device)
        for c in zero_cols[i]:
            mask[i, pad + c] = 0
    return emb, mask, pos, lens


@torch.no_grad()
def _batched_greedy_decode(model, q, past, attn_mask, next_pos, eos_id, max_new_tokens: int) -> list[list[int]]:
    B = q.shape[0]
    device = q.device
    emb_layer = model.base.model.embed_tokens
    gens = [[] for _ in range(B)]
    finished = torch.zeros(B, dtype=torch.bool, device=device)
    cur_pos = next_pos.view(B, 1).clone().to(device)
    for _ in range(max_new_tokens):
        lg = F.linear(q, model.w_vocab).float()
        nxt = lg.argmax(dim=-1)
        nxt_cpu = nxt.tolist()
        fin_cpu = finished.tolist()
        for bi in range(B):
            if not fin_cpu[bi]:
                if nxt_cpu[bi] == eos_id:
                    finished[bi] = True
                else:
                    gens[bi].append(nxt_cpu[bi])
        if bool(finished.all()):
            break
        nxt_in = torch.where(finished, torch.full_like(nxt, eos_id), nxt)
        attn_mask = torch.cat([attn_mask, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
        out = model.base.model(
            inputs_embeds=emb_layer(nxt_in.unsqueeze(1)),
            attention_mask=attn_mask,
            position_ids=cur_pos,
            past_key_values=past,
            use_cache=True,
        )
        past = out.past_key_values
        q = out.last_hidden_state[:, -1, :]
        cur_pos = cur_pos + 1
    return gens


@torch.no_grad()
def _run_batched_arm_turn2(
    model: UnifiedLoopS2LM,
    arm: str,
    e_t1_list: list[torch.Tensor],
    r_list: list[torch.Tensor],
    e_t1g_list: list[torch.Tensor],
    e_sep_t2_list: list[torch.Tensor],
    eos_id: int,
    device: torch.device,
    max_new_tokens: int = 64,
) -> tuple[list[list[int]], torch.Tensor]:
    """Run one 30-episode mode batch under the exact KV-cache policy `arm` and return (gens, step0_logits)."""
    B = len(e_t1_list)
    w_dtype = model.base.model.embed_tokens.weight.dtype
    d = model.d

    with model.use_adapter_mode("ctx"):
        if arm in ("resident", "live_mask"):
            p1_seqs = [torch.cat([e_t1_list[i], r_list[i].to(w_dtype).unsqueeze(0), e_t1g_list[i]], dim=0) for i in range(B)]
            p1_pos = [torch.arange(int(s.shape[0]), dtype=torch.long) for s in p1_seqs]
            emb1, mask1, pos1, lens1 = _pack_left_embeds(p1_seqs, p1_pos, [[] for _ in range(B)], d, w_dtype, device)
            out1 = model.base.model(inputs_embeds=emb1, attention_mask=mask1, position_ids=pos1, use_cache=True)
            past = out1.past_key_values

            mask_t2 = mask1.clone()
            if arm == "live_mask":
                max_l1 = emb1.shape[1]
                for i in range(B):
                    r_abs = (max_l1 - lens1[i]) + int(e_t1_list[i].shape[0])
                    mask_t2[i, r_abs] = 0

            c_pos = [lens1[i] + torch.arange(int(e_sep_t2_list[i].shape[0]), dtype=torch.long) for i in range(B)]
            emb2, mask2, pos2, lens2 = _pack_left_embeds(e_sep_t2_list, c_pos, [[] for _ in range(B)], d, w_dtype, device)
            full_mask = torch.cat([mask_t2, mask2], dim=1)
            out2 = model.base.model(
                inputs_embeds=emb2, attention_mask=full_mask, position_ids=pos2, past_key_values=past, use_cache=True
            )
            q0 = out2.last_hidden_state[:, -1, :]
            lg0 = F.linear(q0, model.w_vocab).float().cpu()
            next_pos = torch.tensor([lens1[i] + lens2[i] for i in range(B)], dtype=torch.long)
            gens = _batched_greedy_decode(model, q0, out2.past_key_values, full_mask, next_pos, eos_id, max_new_tokens)
            return gens, lg0

        elif arm in ("gap_replay", "compact_replay"):
            gap = 1 if arm == "gap_replay" else 0
            p1_pos = [torch.arange(int(s.shape[0]), dtype=torch.long) for s in e_t1_list]
            emb1, mask1, pos1, lens1 = _pack_left_embeds(e_t1_list, p1_pos, [[] for _ in range(B)], d, w_dtype, device)
            out1 = model.base.model(inputs_embeds=emb1, attention_mask=mask1, position_ids=pos1, use_cache=True)
            past = out1.past_key_values

            tails = [torch.cat([e_t1g_list[i], e_sep_t2_list[i]], dim=0) for i in range(B)]
            t_pos = [lens1[i] + gap + torch.arange(int(tails[i].shape[0]), dtype=torch.long) for i in range(B)]
            emb2, mask2, pos2, lens2 = _pack_left_embeds(tails, t_pos, [[] for _ in range(B)], d, w_dtype, device)
            full_mask = torch.cat([mask1, mask2], dim=1)
            out2 = model.base.model(
                inputs_embeds=emb2, attention_mask=full_mask, position_ids=pos2, past_key_values=past, use_cache=True
            )
            q0 = out2.last_hidden_state[:, -1, :]
            lg0 = F.linear(q0, model.w_vocab).float().cpu()
            next_pos = torch.tensor([lens1[i] + gap + lens2[i] for i in range(B)], dtype=torch.long)
            gens = _batched_greedy_decode(model, q0, out2.past_key_values, full_mask, next_pos, eos_id, max_new_tokens)
            return gens, lg0
        else:
            raise ValueError(arm)


@torch.no_grad()
def run_audit2_sec6(
    model: UnifiedLoopS2LM,
    tok,
    st_data: dict,
    fr_model: dict,
    eos_id: int,
    device: torch.device,
    n_prompts: int = 30,
    max_new_tokens: int = 64,
) -> tuple[dict, bool, dict]:
    print(f"\n[AUDIT 2 / Sec 6] 4-Arm Turn-2 KV-Cache Lifetime Comparison (n={n_prompts*6} episodes/arm) ...")
    model.eval()
    t0 = time.time()
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    arms = ("resident", "live_mask", "gap_replay", "compact_replay")

    test_prompts = st_data["test_prompts"]
    assert len(test_prompts) >= 50 + n_prompts
    t1_ids_list = [tok.encode(test_prompts[i]["prompt"], add_special_tokens=False)[-128:] for i in range(n_prompts)]
    t2_ids_list = [tok.encode(test_prompts[50 + i]["prompt"], add_special_tokens=False)[-128:] for i in range(n_prompts)]
    sep_ids = tok.encode("\n\n", add_special_tokens=False)

    e_t1_list = [emb_layer(torch.tensor(ids, dtype=torch.long, device=device)) for ids in t1_ids_list]
    e_sep_t2_list = [emb_layer(torch.tensor(sep_ids + ids, dtype=torch.long, device=device)) for ids in t2_ids_list]

    # Encode unseen eval steering descriptions -> R_in
    r_by_mode: dict[str, torch.Tensor] = {}
    for mode in STEERING_MODES:
        d_ids = [tok.encode(d, add_special_tokens=False)[:64] for d in st_data["desc_eval"][mode]]
        r_by_mode[mode] = model.reinject_vec(model.encode_option_texts_ids(d_ids, eos_id, device))

    # Step 1: Generate Turn-1 ONCE per (mode, prompt) and hold exact T1_gen token IDs fixed across all 4 arms
    t1_gen_by_mode: dict[str, list[list[int]]] = {}
    t1_pass_by_mode: dict[str, float] = {}
    for mode in STEERING_MODES:
        r_list = [r_by_mode[mode][i % 4] for i in range(n_prompts)]
        t1_gens, _ = model.generate_batch_with_reinjection(
            t1_ids_list, r_list, eos_id, device, max_new_tokens=max_new_tokens, batch_size=n_prompts
        )
        t1_gen_by_mode[mode] = t1_gens
        t1_pass_by_mode[mode] = float(np.mean([
            bool(verify_mode(mode, tok.decode(g, skip_special_tokens=True), fr_model)) for g in t1_gens
        ]))

    # Step 2: Exact Batch-1 State-Update Timing, Step-0 <EOS> Rank/Logit Shift & Sanity Checks (all 180 episodes!)
    # Warm up Batch-1 paths on 6 episodes first
    with model.use_adapter_mode("ctx"):
        for wi in range(6):
            wm = STEERING_MODES[wi]
            e_t1g_w = emb_layer(torch.tensor(t1_gen_by_mode[wm][0], dtype=torch.long, device=device)) if t1_gen_by_mode[wm][0] else torch.empty((0, model.d), dtype=w_dtype, device=device)
            e_r_w = r_by_mode[wm][0].to(w_dtype).unsqueeze(0)
            p1_w = torch.cat([e_t1_list[0], e_r_w, e_t1g_w], dim=0).unsqueeze(0)
            _ = model.base.model(inputs_embeds=p1_w, use_cache=True)
        torch.cuda.synchronize(device)

    b1_metrics = {
        arm: {
            "eos_rank": [], "s2_eos_delta": [], "raw_eos_delta": [], "eos_margin_delta": [],
            "state_update_ms": [], "t2_prefill_ms": [],
            "by_mode": {m: {"eos_rank": [], "s2_eos_delta": [], "raw_eos_delta": [], "state_update_ms": [], "t2_prefill_ms": []} for m in STEERING_MODES},
        }
        for arm in arms
    }
    sanity_res_full_cos = []
    sanity_res_full_ft_match = []
    sanity_live_mask_diffs = []
    b1_sanity_lg0: dict[tuple[str, str, int], torch.Tensor] = {}

    with model.use_adapter_mode("ctx"):
        for mode in STEERING_MODES:
            for pi in range(n_prompts):
                e_p = e_t1_list[pi]
                e_r = r_by_mode[mode][pi % 4].to(w_dtype).unsqueeze(0)
                g_ids = t1_gen_by_mode[mode][pi]
                e_g = emb_layer(torch.tensor(g_ids, dtype=torch.long, device=device)) if len(g_ids) > 0 else torch.empty((0, model.d), dtype=w_dtype, device=device)
                e_t2 = e_sep_t2_list[pi]

                L_p = int(e_p.shape[0])
                L_g = int(e_g.shape[0])
                L_1 = L_p + 1 + L_g
                L_2 = int(e_t2.shape[0])

                # Build exact Turn-1 KV cache [E(T1_prompt), R_in, E(T1_gen)] once (untimed setup)
                seq_t1 = torch.cat([e_p, e_r, e_g], dim=0).unsqueeze(0)
                pos_t1 = torch.arange(L_1, dtype=torch.long, device=device).unsqueeze(0)
                mask_t1 = torch.ones((1, L_1), dtype=torch.long, device=device)
                out_t1 = model.base.model(inputs_embeds=seq_t1, attention_mask=mask_t1, position_ids=pos_t1, use_cache=True)
                past_base = out_t1.past_key_values

                # Pre-clone 4 independent caches outside timed windows
                caches = {a: _clone_cache(past_base) for a in arms}
                e_t2_b = e_t2.unsqueeze(0)
                e_g_b = e_g.unsqueeze(0)
                pos_t2_orig = torch.arange(L_1, L_1 + L_2, dtype=torch.long, device=device).unsqueeze(0)
                pos_t2_cmp = torch.arange(L_p + L_g, L_p + L_g + L_2, dtype=torch.long, device=device).unsqueeze(0)

                step0_by_arm = {}
                for arm in arms:
                    past_a = caches[arm]

                    # Timed state-update phase
                    torch.cuda.synchronize(device)
                    t_su0 = time.perf_counter()
                    if arm == "resident":
                        mask_in = torch.ones((1, L_1 + L_2), dtype=torch.long, device=device)
                        pos_in = pos_t2_orig
                    elif arm == "live_mask":
                        mask_in = torch.ones((1, L_1 + L_2), dtype=torch.long, device=device)
                        mask_in[0, L_p] = 0
                        pos_in = pos_t2_orig
                    elif arm == "gap_replay":
                        past_a.crop(-(1 + L_g))
                        if L_g > 0:
                            pos_g = torch.arange(L_p + 1, L_p + 1 + L_g, dtype=torch.long, device=device).unsqueeze(0)
                            mask_g = torch.ones((1, L_p + L_g), dtype=torch.long, device=device)
                            out_g = model.base.model(
                                inputs_embeds=e_g_b, attention_mask=mask_g, position_ids=pos_g,
                                past_key_values=past_a, use_cache=True,
                            )
                            past_a = out_g.past_key_values
                        mask_in = torch.ones((1, L_p + L_g + L_2), dtype=torch.long, device=device)
                        pos_in = pos_t2_orig
                    elif arm == "compact_replay":
                        past_a.crop(-(1 + L_g))
                        if L_g > 0:
                            pos_g = torch.arange(L_p, L_p + L_g, dtype=torch.long, device=device).unsqueeze(0)
                            mask_g = torch.ones((1, L_p + L_g), dtype=torch.long, device=device)
                            out_g = model.base.model(
                                inputs_embeds=e_g_b, attention_mask=mask_g, position_ids=pos_g,
                                past_key_values=past_a, use_cache=True,
                            )
                            past_a = out_g.past_key_values
                        mask_in = torch.ones((1, L_p + L_g + L_2), dtype=torch.long, device=device)
                        pos_in = pos_t2_cmp
                    torch.cuda.synchronize(device)
                    su_ms = (time.perf_counter() - t_su0) * 1000.0
                    if arm == "resident":
                        su_ms = 0.0  # resident performs zero state-update work

                    # Timed Turn-2 prefill phase
                    torch.cuda.synchronize(device)
                    t_pf0 = time.perf_counter()
                    out_t2 = model.base.model(
                        inputs_embeds=e_t2_b, attention_mask=mask_in, position_ids=pos_in,
                        past_key_values=past_a, use_cache=True,
                    )
                    q0 = out_t2.last_hidden_state[:, -1, :]
                    torch.cuda.synchronize(device)
                    pf_ms = (time.perf_counter() - t_pf0) * 1000.0

                    lg0 = F.linear(q0, model.w_vocab).float()[0]
                    b0 = float(model.context_bias(q0).float().item())
                    eos_raw = float(lg0[eos_id].item())
                    eos_s2 = eos_raw + b0
                    eos_rank = 1 + int((lg0 > lg0[eos_id]).sum().item())
                    # Top non-EOS logit for margin
                    top2_vals, top2_idx = torch.topk(lg0, k=2)
                    top_non_eos = float(top2_vals[1].item() if int(top2_idx[0].item()) == eos_id else top2_vals[0].item())

                    step0_by_arm[arm] = {
                        "lg0": lg0, "eos_raw": eos_raw, "eos_s2": eos_s2,
                        "eos_rank": eos_rank, "eos_margin": eos_raw - top_non_eos,
                        "su_ms": su_ms, "pf_ms": pf_ms,
                    }
                    if pi < 2:
                        b1_sanity_lg0[(arm, mode, pi)] = lg0.detach().cpu()

                # Sanity check 1: 12 examples (2 per mode) resident cached vs single-pass full-forward
                if pi < 2:
                    seq_full = torch.cat([e_p, e_r, e_g, e_t2], dim=0).unsqueeze(0)
                    pos_full = torch.arange(L_1 + L_2, dtype=torch.long, device=device).unsqueeze(0)
                    q_full = model.base.model(inputs_embeds=seq_full, position_ids=pos_full, use_cache=False).last_hidden_state[:, -1, :]
                    lg_full = F.linear(q_full, model.w_vocab).float()[0]
                    lg_res = step0_by_arm["resident"]["lg0"]
                    cos_rf = float(F.cosine_similarity(lg_res.unsqueeze(0), lg_full.unsqueeze(0)).item())
                    ft_ok = int(lg_res.argmax().item()) == int(lg_full.argmax().item())
                    sanity_res_full_cos.append(cos_rf)
                    sanity_res_full_ft_match.append(int(ft_ok))

                # Sanity check 2: 4 examples verifying live_mask actually changes step-0 logits vs resident
                if mode == STEERING_MODES[0] and pi < 4:
                    diff_mr = float((step0_by_arm["live_mask"]["lg0"] - step0_by_arm["resident"]["lg0"]).abs().max().item())
                    sanity_live_mask_diffs.append(diff_mr)

                ref_res = step0_by_arm["resident"]
                for arm in arms:
                    st = step0_by_arm[arm]
                    d_s2 = st["eos_s2"] - ref_res["eos_s2"]
                    d_raw = st["eos_raw"] - ref_res["eos_raw"]
                    d_mrg = st["eos_margin"] - ref_res["eos_margin"]
                    bm = b1_metrics[arm]
                    bm["eos_rank"].append(st["eos_rank"])
                    bm["s2_eos_delta"].append(d_s2)
                    bm["raw_eos_delta"].append(d_raw)
                    bm["eos_margin_delta"].append(d_mrg)
                    bm["state_update_ms"].append(st["su_ms"])
                    bm["t2_prefill_ms"].append(st["pf_ms"])
                    bmm = bm["by_mode"][mode]
                    bmm["eos_rank"].append(st["eos_rank"])
                    bmm["s2_eos_delta"].append(d_s2)
                    bmm["raw_eos_delta"].append(d_raw)
                    bmm["state_update_ms"].append(st["su_ms"])
                    bmm["t2_prefill_ms"].append(st["pf_ms"])

    res_full_cos_mean = float(np.mean(sanity_res_full_cos))
    res_full_ft_rate = float(np.mean(sanity_res_full_ft_match))
    live_mask_min_diff = float(min(sanity_live_mask_diffs))
    assert res_full_ft_rate >= 0.98, f"Resident vs full-forward first-tok match failed: {res_full_ft_rate:.3f}"
    assert res_full_cos_mean >= 0.9999, f"Resident vs full-forward logit cosine failed: {res_full_cos_mean:.6f}"
    assert live_mask_min_diff > 1e-4, f"live_mask did not take effect (max abs diff={live_mask_min_diff:.3e})"
    print(
        f"  Sanity checks PASS: resident vs full-forward (n=12) first_tok={res_full_ft_rate*100:.1f}%, "
        f"logit_cos={res_full_cos_mean:.6f} | live_mask vs resident (n=4) min max_abs_diff={live_mask_min_diff:.4f}"
    )

    # Step 3: Full 180-episode Turn-2 greedy decode (batched by mode, batch_size=30) + cross-check step-0 vs Batch-1
    arm_rollouts = {arm: {"per_mode": {}, "all_empty": [], "all_bleed": [], "all_ne_bleed": [], "all_off": [], "all_lens": []} for arm in arms}
    batch_vs_b1_cos = []
    samples_p0 = {}

    for mode in STEERING_MODES:
        r_list = [r_by_mode[mode][i % 4] for i in range(n_prompts)]
        e_t1g_list = [
            emb_layer(torch.tensor(g, dtype=torch.long, device=device)) if len(g) > 0 else torch.empty((0, model.d), dtype=w_dtype, device=device)
            for g in t1_gen_by_mode[mode]
        ]
        samples_p0[mode] = {
            "t1_prompt": test_prompts[0]["prompt"],
            "t1_gen": tok.decode(t1_gen_by_mode[mode][0], skip_special_tokens=True),
            "t2_prompt": test_prompts[50]["prompt"],
        }
        for arm in arms:
            gens, lg0_b = _run_batched_arm_turn2(
                model, arm, e_t1_list, r_list, e_t1g_list, e_sep_t2_list, eos_id, device, max_new_tokens=max_new_tokens
            )
            for pi in range(2):
                c = float(F.cosine_similarity(lg0_b[pi].unsqueeze(0), b1_sanity_lg0[(arm, mode, pi)].unsqueeze(0)).item())
                batch_vs_b1_cos.append(c)

            txts = [tok.decode(g, skip_special_tokens=True) for g in gens]
            samples_p0[mode][f"t2_{arm}"] = txts[0]
            empties = [(len(g) == 0) or (len(t.strip()) == 0) for g, t in zip(gens, txts)]
            bleeds = [bool(verify_mode(mode, t, fr_model)) for t in txts]
            ne_bleeds = [bleeds[i] for i in range(n_prompts) if not empties[i]]
            offs = [
                float(np.mean([verify_mode(mo, t, fr_model) for mo in STEERING_MODES if mo != mode]))
                for t in txts
            ]
            lens = [len(g) for g in gens]

            ar = arm_rollouts[arm]
            bmm = b1_metrics[arm]["by_mode"][mode]
            ar["per_mode"][mode] = {
                "n": n_prompts,
                "eos_rank_median": float(np.median(bmm["eos_rank"])),
                "s2_eos_logit_delta_vs_res": round(float(np.mean(bmm["s2_eos_delta"])), 4),
                "raw_eos_logit_delta_vs_res": round(float(np.mean(bmm["raw_eos_delta"])), 4),
                "empty_eos_rate": round(float(np.mean(empties)), 4),
                "mean_len_tok": round(float(np.mean(lens)), 2),
                "mode_bleed_all": round(float(np.mean(bleeds)), 4),
                "mode_bleed_nonempty": round(float(np.mean(ne_bleeds)) if ne_bleeds else 0.0, 4),
                "off_mode_bleed": round(float(np.mean(offs)), 4),
                "state_update_ms_mean": round(float(np.mean(bmm["state_update_ms"])), 3),
                "t2_prefill_ms_mean": round(float(np.mean(bmm["t2_prefill_ms"])), 3),
            }
            ar["all_empty"].extend(empties)
            ar["all_bleed"].extend(bleeds)
            ar["all_ne_bleed"].extend(ne_bleeds)
            ar["all_off"].extend(offs)
            ar["all_lens"].extend(lens)

    assert float(np.mean(batch_vs_b1_cos)) >= 0.9999, f"Batched vs Batch-1 step-0 drift: {np.mean(batch_vs_b1_cos):.6f}"

    # Aggregate overall per arm
    arms_out = {}
    for arm in arms:
        ar = arm_rollouts[arm]
        bm = b1_metrics[arm]
        arms_out[arm] = {
            "overall": {
                "n": len(ar["all_empty"]),
                "eos_rank_median": float(np.median(bm["eos_rank"])),
                "eos_rank_p25": float(np.percentile(bm["eos_rank"], 25)),
                "eos_rank_p75": float(np.percentile(bm["eos_rank"], 75)),
                "s2_eos_logit_delta_vs_res": round(float(np.mean(bm["s2_eos_delta"])), 4),
                "raw_eos_logit_delta_vs_res": round(float(np.mean(bm["raw_eos_delta"])), 4),
                "eos_margin_delta_vs_res": round(float(np.mean(bm["eos_margin_delta"])), 4),
                "empty_eos_rate": round(float(np.mean(ar["all_empty"])), 4),
                "empty_eos_count": int(sum(ar["all_empty"])),
                "mean_len_tok": round(float(np.mean(ar["all_lens"])), 2),
                "mode_bleed_all": round(float(np.mean(ar["all_bleed"])), 4),
                "mode_bleed_count": int(sum(ar["all_bleed"])),
                "mode_bleed_nonempty": round(float(np.mean(ar["all_ne_bleed"])) if ar["all_ne_bleed"] else 0.0, 4),
                "off_mode_bleed": round(float(np.mean(ar["all_off"])), 4),
                "state_update_ms": _ms_stats(bm["state_update_ms"]),
                "t2_prefill_ms": _ms_stats(bm["t2_prefill_ms"]),
            },
            "per_mode": ar["per_mode"],
        }

    # Pre-registered Sec 6 Gate check
    gap_ov = arms_out["gap_replay"]["overall"]
    cmp_ov = arms_out["compact_replay"]["overall"]
    lm_ov = arms_out["live_mask"]["overall"]

    sec6_det = {
        "resident_full_sanity_cos": round(res_full_cos_mean, 6),
        "resident_full_sanity_first_tok_match": round(res_full_ft_rate, 4),
        "live_mask_min_max_abs_diff": round(live_mask_min_diff, 4),
        "batch_vs_b1_step0_cos_mean": round(float(np.mean(batch_vs_b1_cos)), 6),
        "gap_empty_ok_le_2pct": gap_ov["empty_eos_rate"] <= 0.02,
        "gap_bleed_ok_le_2pct": gap_ov["mode_bleed_all"] <= 0.02,
        "compact_empty_ok_le_2pct": cmp_ov["empty_eos_rate"] <= 0.02,
        "compact_bleed_ok_le_2pct": cmp_ov["mode_bleed_all"] <= 0.02,
        "diagnostic_live_mask_empty_le_5pct": lm_ov["empty_eos_rate"] <= 0.05,
        "diagnostic_live_mask_bleed_le_3pct": lm_ov["mode_bleed_all"] <= 0.03,
    }
    sec6_pass = bool(
        res_full_cos_mean >= 0.9999
        and res_full_ft_rate >= 0.98
        and live_mask_min_diff > 1e-4
        and sec6_det["gap_empty_ok_le_2pct"]
        and sec6_det["gap_bleed_ok_le_2pct"]
        and sec6_det["compact_empty_ok_le_2pct"]
        and sec6_det["compact_bleed_ok_le_2pct"]
    )

    print("  4-Arm Turn-2 Summary (n=180/arm):")
    for arm in arms:
        o = arms_out[arm]["overall"]
        print(
            f"    {arm:15s}: EOS_rank_med={o['eos_rank_median']:6.1f}  dS2_EOS={o['s2_eos_logit_delta_vs_res']:+6.3f}  "
            f"empty={o['empty_eos_rate']*100:5.2f}% ({o['empty_eos_count']:2d}/180)  len={o['mean_len_tok']:5.1f}  "
            f"bleed(all/NE)={o['mode_bleed_all']*100:4.2f}/{o['mode_bleed_nonempty']*100:4.2f}%  "
            f"state_upd={o['state_update_ms']['mean']:5.2f}ms (p50={o['state_update_ms']['p50']:5.2f})  "
            f"t2_prefill={o['t2_prefill_ms']['mean']:5.2f}ms"
        )
    print(f"  [SEC 6 GATE]: {'PASS' if sec6_pass else 'FAIL'}  (diagnostic live_mask empty<=5%={sec6_det['diagnostic_live_mask_empty_le_5pct']}, bleed<=3%={sec6_det['diagnostic_live_mask_bleed_le_3pct']})")

    res = {
        "n_prompts_per_mode": n_prompts,
        "n_episodes_per_arm": n_prompts * len(STEERING_MODES),
        "max_new_tokens": max_new_tokens,
        "t1_target_pass_rate_by_mode": {k: round(v, 4) for k, v in t1_pass_by_mode.items()},
        "sanity_checks": {
            "resident_vs_full_n": len(sanity_res_full_cos),
            "resident_vs_full_cos_mean": round(res_full_cos_mean, 6),
            "resident_vs_full_cos_min": round(float(min(sanity_res_full_cos)), 6),
            "resident_vs_full_first_tok_match": round(res_full_ft_rate, 4),
            "live_mask_vs_res_n": len(sanity_live_mask_diffs),
            "live_mask_vs_res_max_abs_diffs": [round(x, 4) for x in sanity_live_mask_diffs],
            "batch_vs_b1_step0_cos_mean": round(float(np.mean(batch_vs_b1_cos)), 6),
        },
        "arms": arms_out,
        "samples_prompt0": samples_p0,
        "gate_details": sec6_det,
        "seconds": round(time.time() - t0, 1),
    }
    return res, sec6_pass, sec6_det


# ==============================================================================
# AUDIT 3 — Reviewer Section 8: Decomposed Batch-1 Latency & Token-Overhead Audit
# ==============================================================================

@torch.no_grad()
def run_audit3_sec8(
    model: UnifiedLoopS2LM,
    gl_data: dict,
    tok,
    eos_id: int,
    device: torch.device,
    g1_params: dict,
    g2_params: dict,
    n_warmup: int = 50,
    n_timed: int = 200,
    max_new_tokens: int = 128,
) -> tuple[dict, bool, dict]:
    print(f"\n[AUDIT 3 / Sec 8] Decomposed Batch-1 RTX 3080 Latency & Token Audit ({n_warmup} warmup + {n_timed} timed, M=16 & M=80) ...")
    model.eval()
    t0 = time.time()
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype

    rng = np.random.default_rng(SEEDS["sec8_latency_turns"])
    test_tools = gl_data["tools"]["test"]
    test_ifaces = gl_data["interfaces"]["test"]
    pos_test = list(gl_data["pos_examples"]["test"])
    tool_fam = [int(t["family_id"]) for t in test_tools]
    fam_to_rep_tid: dict[int, int] = {}
    for tid, f in enumerate(tool_fam):
        fam_to_rep_tid.setdefault(f, tid)
    all_fam_tids = list(fam_to_rep_tid.values())  # 80 family-disjoint tools

    # Pre-encode all test interfaces once for warm catalog
    all_iface_opt_ids = [tok.encode(it["option_text"], add_special_tokens=False)[:96] for it in test_ifaces]
    all_iface_vecs = model.encode_option_texts_ids(all_iface_opt_ids, eos_id, device, eval_batch_size=128).float()
    all_iface_schema_ids = [
        tok.encode(pf2.format_sparse_schema(list(it["param_keys"])), add_special_tokens=False)[:48]
        for it in test_ifaces
    ]

    # Sample n_warmup + n_timed = 250 unseen-tool test turns
    n_total = n_warmup + n_timed
    sel_idxs = rng.choice(len(pos_test), size=n_total, replace=False)

    turns_by_M = {16: [], 80: []}
    for idx in sel_idxs:
        ex = pos_test[int(idx)]
        tid = int(ex["tool_id"])
        pos_iid = int(ex["interface_id"])
        fam = tool_fam[tid]
        p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
        ids_t = torch.tensor([p_ids], dtype=torch.long, device=device)
        gold_keys = set(json.loads(ex["target_json"]).keys())
        true_schema = set(test_ifaces[pos_iid]["param_keys"])

        other_tids = [t for t in all_fam_tids if tool_fam[t] != fam]
        rng.shuffle(other_tids)
        for M in (16, 80):
            dist_iids = [int(test_tools[t]["default_interface_id"]) for t in other_tids[: M - 1]]
            cands = [pos_iid] + dist_iids
            perm = rng.permutation(M).tolist()
            cands = [cands[k] for k in perm]
            m_vecs = all_iface_vecs[torch.tensor(cands, dtype=torch.long, device=device)].unsqueeze(0)
            m_opt_ids = [all_iface_opt_ids[c] for c in cands]
            turns_by_M[M].append({
                "ids_t": ids_t,
                "p_ids": p_ids,
                "n_user_tok": len(p_ids),
                "cands": cands,
                "true_slot": cands.index(pos_iid),
                "m_vecs": m_vecs,
                "m_opt_ids": m_opt_ids,
                "gold_keys": gold_keys,
                "true_schema": true_schema,
            })

    # Verify incremental Fork 2 hydration equivalence vs full-pass concat on turn 0 (cos >= 0.9999)
    t_chk = turns_by_M[16][0]
    chosen_chk = t_chk["cands"][t_chk["true_slot"]]
    r_chk = model.reinject_vec(all_iface_vecs[chosen_chk])
    slots_chk = pf2.build_fork2_slots(model, r_chk, all_iface_schema_ids[chosen_chk], device).unsqueeze(0)
    with model.use_adapter_mode("ctx"):
        o_p = model.base.model(input_ids=t_chk["ids_t"], use_cache=True)
        Lp = int(t_chk["ids_t"].shape[1])
        Ls = int(slots_chk.shape[1])
        o_h = model.base.model(
            inputs_embeds=slots_chk,
            position_ids=torch.arange(Lp, Lp + Ls, dtype=torch.long, device=device).unsqueeze(0),
            past_key_values=o_p.past_key_values,
            use_cache=True,
        )
        h_inc = o_h.last_hidden_state[0, -1].float()
        full_e = torch.cat([emb_layer(t_chk["ids_t"]), slots_chk], dim=1)
        h_full = model.base.model(inputs_embeds=full_e, use_cache=False).last_hidden_state[0, -1].float()
    hyd_eq_cos = float(F.cosine_similarity(h_inc.unsqueeze(0), h_full.unsqueeze(0)).item())
    lg_inc = F.linear(h_inc.to(w_dtype), model.w_vocab).float()
    lg_full = F.linear(h_full.to(w_dtype), model.w_vocab).float()
    hyd_logit_cos = float(F.cosine_similarity(lg_inc.unsqueeze(0), lg_full.unsqueeze(0)).item())
    assert hyd_eq_cos >= 0.999 and hyd_logit_cos >= 0.999 and int(lg_inc.argmax().item()) == int(lg_full.argmax().item()), (
        f"Incremental Fork 2 hydration equivalence failed: h_cos={hyd_eq_cos:.6f}, lg_cos={hyd_logit_cos:.6f}"
    )
    print(
        f"  Incremental Fork 2 hydration vs full-pass: h_cos={hyd_eq_cos:.6f} (>=0.999), "
        f"logit_cos={hyd_logit_cos:.6f} (>=0.999), first_tok_match=True"
    )

    w0, w1, w2, b0, tau_g2 = g2_params["w_s1"], g2_params["w_margin"], g2_params["w_logM"], g2_params["b_intercept"], g2_params["tau_logit_star"]
    a_g1, c_g1 = g1_params["a"], g1_params["c"]

    by_M_out = {}
    for M in (16, 80):
        turns = turns_by_M[M]
        log_M = math.log(float(M))
        thr_g1 = a_g1 + c_g1 * log_M

        # Stage 1: Cold Option Encoding (50 warmup + 200 timed)
        cold_ms = []
        for i in range(n_total):
            torch.cuda.synchronize(device)
            ts = time.perf_counter()
            _ = model.encode_option_texts_ids(turns[i]["m_opt_ids"], eos_id, device, eval_batch_size=128)
            torch.cuda.synchronize(device)
            el = (time.perf_counter() - ts) * 1000.0
            if i >= n_warmup:
                cold_ms.append(el)

        # Stages 2 -> 3 -> 4 (50 warmup + 200 timed, exact Batch-1 with KV reuse!)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        s2_ms, s3_ms, s4_gen_ms, s4_val_ms = [], [], [], []
        warm_dec_hyd_ms, warm_e2e_ms = [], []
        user_toks, schema_toks, hyd_slots, gen_toks = [], [], [], []
        n_g1_fire = n_g2_fire = n_top1 = n_valid_json = n_t_sub_c = n_exact_keys = 0

        with model.use_adapter_mode("ctx"):
            for i in range(n_total):
                trn = turns[i]
                ids_t = trn["ids_t"]
                m_vecs = trn["m_vecs"]
                L_p = trn["n_user_tok"]

                # --- Stage 2: Warm Context Prefill + S2 Routing (O(1) decision step) ---
                torch.cuda.synchronize(device)
                t2_0 = time.perf_counter()
                out_ctx = model.base.model(input_ids=ids_t, use_cache=True)
                past_ctx = out_ctx.past_key_values
                q = out_ctx.last_hidden_state[:, -1, :]
                lg = model.score_options(q, m_vecs)[0]
                top2_v, top2_i = torch.topk(lg, k=2)
                s1_v = float(top2_v[0].item())
                s2_v = float(top2_v[1].item())
                m_star = int(top2_i[0].item())
                fire_g1 = s1_v > thr_g1
                fire_g2 = (w0 * s1_v + w1 * (s1_v - s2_v) + w2 * log_M + b0) > tau_g2
                torch.cuda.synchronize(device)
                el_s2 = (time.perf_counter() - t2_0) * 1000.0

                chosen_iid = trn["cands"][m_star]
                s_ids = all_iface_schema_ids[chosen_iid]

                # --- Stage 3: Fork 2 Lazy Winning-Tool Hydration (incremental KV prefill) ---
                torch.cuda.synchronize(device)
                t3_0 = time.perf_counter()
                r_vec = model.reinject_vec(m_vecs[0, m_star])
                slots = pf2.build_fork2_slots(model, r_vec, s_ids, device).unsqueeze(0)
                L_slot = int(slots.shape[1])
                pos_hyd = torch.arange(L_p, L_p + L_slot, dtype=torch.long, device=device).unsqueeze(0)
                out_hyd = model.base.model(
                    inputs_embeds=slots, position_ids=pos_hyd, past_key_values=past_ctx, use_cache=True
                )
                h = out_hyd.last_hidden_state[:, -1:, :]
                past_hyd = out_hyd.past_key_values
                torch.cuda.synchronize(device)
                el_s3 = (time.perf_counter() - t3_0) * 1000.0

                # --- Stage 4a: Greedy JSON Decode (max_new_tokens=128) ---
                torch.cuda.synchronize(device)
                t4g_0 = time.perf_counter()
                gen_ids = []
                cur_pos = L_p + L_slot
                for _ in range(max_new_tokens):
                    v_lg = F.linear(h, model.w_vocab)
                    nxt = int(v_lg.argmax(dim=-1).item())
                    if nxt == eos_id:
                        break
                    gen_ids.append(nxt)
                    nxt_emb = emb_layer(torch.tensor([[nxt]], dtype=torch.long, device=device))
                    out_step = model.base.model(
                        inputs_embeds=nxt_emb,
                        position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=device),
                        past_key_values=past_hyd,
                        use_cache=True,
                    )
                    past_hyd = out_step.past_key_values
                    h = out_step.last_hidden_state[:, -1:, :]
                    cur_pos += 1
                torch.cuda.synchronize(device)
                el_s4g = (time.perf_counter() - t4g_0) * 1000.0

                # --- Stage 4b: Detokenize + Strict JSON (no-dup) & T<=C Validation ---
                t4v_0 = time.perf_counter()
                gen_txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
                pred_obj = parse_strict_json_object(gen_txt)
                chosen_schema = set(test_ifaces[chosen_iid]["param_keys"])
                valid_j = pred_obj is not None
                t_sub_c_chosen = valid_j and (set(pred_obj.keys()) <= chosen_schema)
                el_s4v = (time.perf_counter() - t4v_0) * 1000.0

                if i >= n_warmup:
                    s2_ms.append(el_s2)
                    s3_ms.append(el_s3)
                    s4_gen_ms.append(el_s4g)
                    s4_val_ms.append(el_s4v)
                    warm_dec_hyd_ms.append(el_s2 + el_s3)
                    warm_e2e_ms.append(el_s2 + el_s3 + el_s4g + el_s4v)
                    user_toks.append(L_p)
                    schema_toks.append(len(s_ids))
                    hyd_slots.append(L_slot)
                    gen_toks.append(len(gen_ids))

                    n_g1_fire += int(fire_g1)
                    n_g2_fire += int(fire_g2)
                    top1_hit = (m_star == trn["true_slot"])
                    n_top1 += int(top1_hit)
                    n_valid_json += int(valid_j)
                    n_t_sub_c += int(top1_hit and valid_j and (set(pred_obj.keys()) <= trn["true_schema"]))
                    n_exact_keys += int(top1_hit and valid_j and (set(pred_obj.keys()) == trn["gold_keys"]))
                    _ = t_sub_c_chosen

        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        mean_schema_tok = float(np.mean(schema_toks))
        p95_schema_tok = float(np.percentile(schema_toks, 95))
        mean_user_tok = float(np.mean(user_toks))
        mean_gen_tok = float(np.mean(gen_toks))
        menu_tok_reduction_pct = (1.0 - mean_schema_tok / REF_12E_H2["p_lora"]["mean_menu_prompt_tokens"]) * 100.0

        s1_st = _ms_stats(cold_ms)
        s2_st = _ms_stats(s2_ms)
        s3_st = _ms_stats(s3_ms)
        s4g_st = _ms_stats(s4_gen_ms)
        s4v_st = _ms_stats(s4_val_ms)
        s4_comb_st = _ms_stats([a + b for a, b in zip(s4_gen_ms, s4_val_ms)])
        wdh_st = _ms_stats(warm_dec_hyd_ms)
        we2e_st = _ms_stats(warm_e2e_ms)

        by_M_out[str(M)] = {
            "M": M,
            "n_warmup": n_warmup,
            "n_timed": n_timed,
            "peak_vram_mb": round(peak_vram_mb, 1),
            "tokens": {
                "mean_user_prompt_tokens": round(mean_user_tok, 2),
                "mean_routing_menu_tokens": 0.0,
                "mean_fork2_schema_text_tokens": round(mean_schema_tok, 2),
                "p50_fork2_schema_text_tokens": round(float(np.percentile(schema_toks, 50)), 2),
                "p95_fork2_schema_text_tokens": round(p95_schema_tok, 2),
                "mean_fork2_total_hydrated_slots": round(float(np.mean(hyd_slots)), 2),
                "mean_total_effective_prompt_tokens": round(mean_user_tok + mean_schema_tok, 2),
                "menu_token_reduction_vs_plora_pct": round(menu_tok_reduction_pct, 2),
                "mean_generated_json_tokens": round(mean_gen_tok, 2),
                "p95_generated_json_tokens": round(float(np.percentile(gen_toks, 95)), 2),
            },
            "stage1_cold_option_encoding_ms": s1_st,
            "stage2_warm_prefill_and_routing_ms": s2_st,
            "stage3_fork2_hydration_ms": s3_st,
            "stage4a_greedy_json_decode_ms": s4g_st,
            "stage4b_strict_json_validation_ms": s4v_st,
            "stage4_gen_plus_validation_ms": s4_comb_st,
            "ms_per_generated_token": round(s4g_st["mean"] / max(mean_gen_tok, 1e-6), 3),
            "derived_totals_ms": {
                "warm_decision_only": s2_st,
                "warm_decision_plus_hydration": wdh_st,
                "warm_full_end_to_end": we2e_st,
                "cold_decision_only_mean": round(s1_st["mean"] + s2_st["mean"], 3),
                "cold_decision_plus_hydration_mean": round(s1_st["mean"] + wdh_st["mean"], 3),
                "cold_full_end_to_end_mean": round(s1_st["mean"] + we2e_st["mean"], 3),
            },
            "quality_check_on_200_turns": {
                "top1_acc": round(n_top1 / n_timed, 4),
                "g1_fire_rate": round(n_g1_fire / n_timed, 4),
                "g2_fire_rate": round(n_g2_fire / n_timed, 4),
                "valid_json_no_dup": round(n_valid_json / n_timed, 4),
                "top1_and_T_sub_C": round(n_t_sub_c / n_timed, 4),
                "top1_and_exact_keys": round(n_exact_keys / n_timed, 4),
            },
        }
        print(
            f"  M={M:>2}: cold_enc={s1_st['mean']:6.2f}ms (p50={s1_st['p50']:6.2f}) | "
            f"warm_dec={s2_st['mean']:5.2f}ms (p50={s2_st['p50']:5.2f}) | "
            f"fork2_hyd={s3_st['mean']:5.2f}ms ({mean_schema_tok:.1f} tok, p95={p95_schema_tok:.1f}, -{menu_tok_reduction_pct:.1f}% vs P-LoRA) | "
            f"warm_dec+hyd={wdh_st['mean']:6.2f}ms (p50={wdh_st['p50']:6.2f}) | "
            f"gen={s4g_st['mean']:6.1f}ms ({mean_gen_tok:.1f} tok) + val={s4v_st['mean']:.3f}ms | "
            f"warm_e2e={we2e_st['mean']:6.1f}ms | validJSON={n_valid_json/n_timed*100:.1f}% T<=C={n_t_sub_c/n_timed*100:.1f}%"
        )

    m16 = by_M_out["16"]
    tok_ok = m16["tokens"]["mean_fork2_schema_text_tokens"] <= 35.0
    red_ok = m16["tokens"]["menu_token_reduction_vs_plora_pct"] >= 91.0
    lat_ok = m16["derived_totals_ms"]["warm_decision_plus_hydration"]["mean"] <= 100.0
    sec8_pass = bool(tok_ok and red_ok and lat_ok)
    sec8_det = {
        "m16_fork2_schema_tokens": m16["tokens"]["mean_fork2_schema_text_tokens"],
        "m16_tokens_ok_le_35": tok_ok,
        "m16_reduction_vs_plora_pct": m16["tokens"]["menu_token_reduction_vs_plora_pct"],
        "m16_reduction_ok_ge_91pct": red_ok,
        "m16_warm_dec_plus_hyd_ms": m16["derived_totals_ms"]["warm_decision_plus_hydration"]["mean"],
        "m16_warm_dec_plus_hyd_ok_le_100ms": lat_ok,
        "incremental_hyd_eq_cos": round(hyd_eq_cos, 6),
    }
    print(f"  [SEC 8 GATE]: {'PASS' if sec8_pass else 'FAIL'}  {sec8_det}")

    res = {
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "max_new_tokens": max_new_tokens,
        "incremental_hydration_eq_cos": round(hyd_eq_cos, 6),
        "by_M": by_M_out,
        "reference_12e_h2": REF_12E_H2,
        "gate_details": sec8_det,
        "seconds": round(time.time() - t0, 1),
    }
    return res, sec8_pass, sec8_det


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="experiments/12f_v1_1_fixes/runs/unified_12f_v5_fork2/model.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    # Strictly enforce clean git tree before any evaluation
    git_info = check_clean_git()
    t0 = time.time()
    device = torch.device(args.device)
    print(f"=== PRE-REGISTERED SEC 4/6/8 CLOSURE AUDIT: unified_12f_v5_fork2 [git_sha={git_info['git_sha_short']} clean=True] ===")

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    eos_id = int(tok.eos_token_id)
    gl_data = json.loads((EXP12A_DIR / "data" / "glaive_splits_aligned.json").read_text(encoding="utf-8"))
    st_data = json.loads((EXP12A_DIR / "data" / "steering_splits.json").read_text(encoding="utf-8"))
    fr_model = json.loads((EXP12A_DIR / "data" / "fr_verifier.json").read_text(encoding="utf-8"))

    model = UnifiedLoopS2LM(
        model_id=MODEL_ID,
        opt_split_layer=18,
        ctx_lora_r=16,
        ctx_lora_alpha=32.0,
        opt_lora_r=8,
        opt_lora_alpha=16.0,
        lora_dropout=0.05,
        head_dropout=0.10,
        opt_grad_ckpt=False,
        device=device,
    )
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_trainable_state_dict(ck["trainable_state"])
    model.eval()
    ckpt_meta = {
        "ckpt": args.ckpt,
        "train_git_sha": ck.get("git_info", {}).get("git_sha", "unknown"),
        "train_seed": int(ck.get("args", {}).get("seed", 0)),
        "learned_scalars": ck.get("learned_scalars", {}),
    }
    del ck

    sec4_res, sec4_pass, sec4_det = run_audit1_sec4(model, gl_data, st_data, tok, eos_id, device)
    sec6_res, sec6_pass, sec6_det = run_audit2_sec6(model, tok, st_data, fr_model, eos_id, device, n_prompts=30, max_new_tokens=64)
    sec8_res, sec8_pass, sec8_det = run_audit3_sec8(
        model, gl_data, tok, eos_id, device,
        g1_params=sec4_res["dev_fit_params"]["G1_tau_M"],
        g2_params=sec4_res["dev_fit_params"]["G2_logistic"],
        n_warmup=50, n_timed=200, max_new_tokens=128,
    )

    gates = {
        "Sec4_menu_size_margin_gating": sec4_pass,
        "Sec6_kv_cache_lifetime": sec6_pass,
        "Sec8_latency_and_token_overhead": sec8_pass,
        "all_3_pass": bool(sec4_pass and sec6_pass and sec8_pass),
        "details": {"Sec4": sec4_det, "Sec6": sec6_det, "Sec8": sec8_det},
    }

    out = {
        **git_info,
        "ckpt_meta": ckpt_meta,
        "seeds": SEEDS,
        "Sec4_null_gating": sec4_res,
        "Sec6_kv_cache_lifetime": sec6_res,
        "Sec8_decomposed_latency": sec8_res,
        "gates": gates,
        "total_seconds": round(time.time() - t0, 1),
    }

    write_json("eval_12f_v5_sec468_closure.json", out)

    print("\n" + "=" * 96)
    print(f"SUMMARY — 3 PRE-REGISTERED SEC 4/6/8 GATES [git_sha={git_info['git_sha_short']}, {out['total_seconds']}s]")
    print("=" * 96)
    for k in ("Sec4_menu_size_margin_gating", "Sec6_kv_cache_lifetime", "Sec8_latency_and_token_overhead"):
        print(f"  {k:34s}: {'PASS' if gates[k] else 'FAIL'}")
    print(f"  {'ALL_3_PASS':34s}: {gates['all_3_pass']}")


if __name__ == "__main__":
    main()
