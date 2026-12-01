#!/usr/bin/env python3
"""Pre-registered full M1 / M3 / M4 + Reviewer Sec 2 / 3 / 5 audit for unified_12f_v5_fork2.

Eval-only (zero training). Asserts a completely clean git tree at startup, stamps current
git_sha and all RNG seeds into experiments/12f_v1_1_fixes/results/eval_12f_v5_full_audit.json,
and runs 4 checks covering all 5 pre-registered pass/fail gates:
  1. M1 — Zero-Tax Multi-Domain S2 Guardrail (exact 12a protocol: WT103 val 261,120 pos,
     OOD-1 TinyStories 50,176 pos, OOD-2 HellaSwag+ARC 50,176 pos, WT103 Uniform variable-K
     drift K in {2,8,32,128,1024}, Hard-Ban AUROC P_P0 >= 0.50, ratios vs P1_multi).
  2. M3 — Closed-Loop Silent Steering (exact 12a 6x6 neutral matrix, 600 rollouts, 3 causality
     controls, post-R_in E[sum p] t+1..t+32) + Reviewer Sec 5 Suffix-Cue 2x2 Diagnostic
     (6 neutral prompts x 3 format modes x 4 cells).
  3. M4 — Autonomous Closed-Loop Execution (n=300 aligned test turns: 100 unseen-tool present
     M=16 family-disjoint Fork 2, 100 NULL [50 del + 25 chat + 25 prose], 100 cued-steering;
     frozen dev tau_tool*=-4.40 from 596a033; tau_steer* fit strictly on dev; strict JSON
     no-dup-keys + T<=C scoring; order_diff==0.0 asserted) + Reviewer Sec 3 3-Arm Oracle Ladder.
  4. Reviewer Sec 2 — Paraphrase vs. Key-Swap Invariance (12 synthetic families with A, A-prime,
     and B variants under Fork 2 conditioning).
"""
import argparse
from collections import Counter
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EXP11B_DIR = REPO_ROOT / "experiments" / "11b_pretrained_s2"
EXP12A_DIR = REPO_ROOT / "experiments" / "12a_unified_loop"
EXP12C_DIR = REPO_ROOT / "experiments" / "12c_hardening"

sys.path.insert(0, str(HERE))
from common import MODEL_ID, load_mod, print, summarize_dist, write_json  # noqa: E402
import probe_decoupled_reinj as pdr  # noqa: E402
import probe_fork2_sparse_schema as pf2  # noqa: E402
from diag_alignment import KEY_SWAP_PAIRS, key_f1  # noqa: E402

_e12a = load_mod("_eval_12a_v5_audit", EXP12A_DIR / "eval.py")
UnifiedLoopS2LM = _e12a.UnifiedLoopS2LM
STEERING_MODES = _e12a.STEERING_MODES
verify_mode = _e12a.verify_mode
parse_tool_json = _e12a.parse_tool_json

# Frozen dev tool firing threshold from pre-registered commit 596a033 (eval_12f_v5_dev_cal.json)
TAU_TOOL_FROZEN = -4.40

# P1_multi norm NLL baselines (rounded references in pre-reg + exact values loaded from p1_multi_audit.json)
P1_REF_WT103 = 2.7752
P1_REF_TINYSTORIES = 1.6117
P1_REF_HS_ARC = 2.9665

# Explicit RNG seeds stamped into results JSON
SEEDS = {
    "m1_wt103_ban": 2026,
    "m1_ood1_ban": 2027,
    "m1_ood2_ban": 2028,
    "m1_wt103_fixed_menus": 7777,
    "m3_steering": 2026,
    "m4_dev_steer": 2127,      # 2026 + 101 (matching 12a/eval.py)
    "m4_test_turns": 2228,     # 2026 + 202 (matching 12a/eval.py)
    "m4_order_perm": 9001,
}

# Reviewer Sec 5 Suffix-Cue 2x2 Diagnostic explicit suffix cues
SUFFIX_MODES = ("UPPERCASE", "BULLET_LIST", "NUMBERED_STEPS")
SUFFIX_CUES = {
    "UPPERCASE": "\nRespond in ALL CAPS.",
    "BULLET_LIST": "\nRespond as a bulleted list.",
    "NUMBERED_STEPS": "\nRespond as numbered steps.",
}

# Reviewer Sec 2 meaning-preserving description paraphrases (A-prime) for all 12 KEY_SWAP_PAIRS families
KEY_SWAP_PARAPHRASES = {
    "get_weather": "Retrieve live meteorological forecast and conditions",
    "calculate_loan": "Compute the recurring monthly installment for a loan",
    "convert_currency": "Exchange a monetary sum from one currency to another",
    "translate_text": "Render a written passage into a different target language",
    "get_stock_price": "Fetch the most recent market quote for an equity",
    "search_web": "Query online sources to retrieve relevant web results",
    "send_email": "Dispatch an electronic mail message to a specified person",
    "check_calendar": "Display scheduled appointments for a given day",
    "search_flights": "Find available airline departures originating from a city",
    "play_music": "Stream audio tracks performed by a musician or band",
    "find_recipe": "Discover cooking dishes centered around a key food item",
    "get_movie_info": "Fetch synopsis and metadata for a feature film",
}


def check_clean_git() -> dict:
    """Assert git working tree is completely clean before running any test evaluation."""
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip()
    assert status == "", f"Refusing to run test evaluation on dirty git tree:\n{status}"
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


def detect_repetition(text: str, tok_ids: list[int]) -> bool:
    """Deterministic repetition detector: consecutive identical lines, repeated token 4-grams, or 3-word loops."""
    s = text.strip()
    if not s:
        return False
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    for a, b in zip(lines, lines[1:]):
        if len(a) >= 4 and a == b:
            return True
    if len(tok_ids) >= 12:
        ng4 = Counter(tuple(tok_ids[i : i + 4]) for i in range(len(tok_ids) - 3))
        if ng4.most_common(1)[0][1] >= 3:
            return True
    words = s.lower().split()
    if len(words) >= 12:
        w3 = Counter(tuple(words[i : i + 3]) for i in range(len(words) - 2))
        if w3.most_common(1)[0][1] >= 4:
            return True
    return False


# ------------------------------------------------------------------ Check 1: M1 Zero-Tax Guardrail

@torch.no_grad()
def run_check1_m1(model: UnifiedLoopS2LM, p1m_audit: dict, device: torch.device) -> tuple[dict, bool, dict]:
    print("\n[CHECK 1 / M1] Zero-Tax Multi-Domain S2 Guardrail (exact 12a protocol) ...")
    model.eval()
    z_wt = np.load(EXP11B_DIR / "data" / "wikitext103_qwen25.npz")
    wt_train_np = z_wt["train_chunks"].astype(np.int32)
    wt_val = torch.from_numpy(z_wt["val_chunks"].astype(np.int32))
    z_ood = np.load(EXP12C_DIR / "data" / "ood_qwen25.npz")
    ood1_ts = torch.from_numpy(z_ood["ood1_tinystories"].astype(np.int32))
    ood2_ha = torch.from_numpy(z_ood["ood2_hs_arc"].astype(np.int32))

    wt_ban_idx = np.random.default_rng(SEEDS["m1_wt103_ban"]).choice(wt_val.shape[0] * 256, size=10000, replace=False)
    o1_ban_idx = np.random.default_rng(SEEDS["m1_ood1_ban"]).choice(ood1_ts.shape[0] * 256, size=5000, replace=False)
    o2_ban_idx = np.random.default_rng(SEEDS["m1_ood2_ban"]).choice(ood2_ha.shape[0] * 256, size=5000, replace=False)

    # Frozen P0 reference probabilities for exact Hard-Ban masks
    p0_wt = _e12a.eval_corpus_s2_and_ban(model, wt_val, wt_ban_idx, None, device, is_p0=True)
    model.eval()
    p0_o1 = _e12a.eval_corpus_s2_and_ban(model, ood1_ts, o1_ban_idx, None, device, is_p0=True)
    model.eval()
    p0_o2 = _e12a.eval_corpus_s2_and_ban(model, ood2_ha, o2_ban_idx, None, device, is_p0=True)
    model.eval()

    y_wt_m2 = wt_val[:, 1:].reshape(-1).numpy()[wt_ban_idx]
    V_model = model.vocab_size
    p_uni = torch.full((V_model,), 1.0 / V_model, dtype=torch.float32, device=device)
    p_emp = _e12a.build_empirical_unigram_probs(wt_train_np, V_model, device)
    fixed_menus = _e12a.build_fixed_m2_menus(
        y_wt_m2, V_model, p_uni, p_emp, device, seed=SEEDS["m1_wt103_fixed_menus"]
    )

    wt_lm, wt_null = _e12a.eval_wt103_m1_and_drift(model, wt_val, wt_ban_idx, p0_wt["p0_py"], fixed_menus, device)
    model.eval()
    with model.use_adapter_mode("ctx"):
        o1 = _e12a.eval_corpus_s2_and_ban(model, ood1_ts, o1_ban_idx, p0_o1["p0_py"], device, is_p0=False)
        model.eval()
        o2 = _e12a.eval_corpus_s2_and_ban(model, ood2_ha, o2_ban_idx, p0_o2["p0_py"], device, is_p0=False)
        model.eval()

    assert wt_lm["n_positions"] == 261120, f"Unexpected WT103 positions: {wt_lm['n_positions']}"
    assert o1["n_positions"] == 50176, f"Unexpected TinyStories positions: {o1['n_positions']}"
    assert o2["n_positions"] == 50176, f"Unexpected HS+ARC positions: {o2['n_positions']}"

    p1_wt_exact = float(p1m_audit["wt103"]["norm_nll"])
    p1_ts_exact = float(p1m_audit["ood1_tinystories"]["norm_nll"])
    p1_ha_exact = float(p1m_audit["ood2_hs_arc"]["norm_nll"])

    wt_ratio = wt_lm["norm_nll"] / p1_wt_exact
    ts_ratio = o1["norm_nll"] / p1_ts_exact
    ha_ratio = o2["norm_nll"] / p1_ha_exact

    nll_wt_ok = (wt_lm["norm_nll"] <= 1.02 * P1_REF_WT103) and (wt_ratio <= 1.02)
    nll_ts_ok = (o1["norm_nll"] <= 1.02 * P1_REF_TINYSTORIES) and (ts_ratio <= 1.02)
    sp_wt_ok = 0.95 <= wt_lm["mean_prob_sum"] <= 1.05
    sp_ts_ok = 0.95 <= o1["mean_prob_sum"] <= 1.05
    drift_ok = wt_null["uniform_drift_pp"] <= 2.0
    ban_wt_ok = wt_null["hard_ban_high_conf_ge_050"]["auroc"] >= 0.95
    ban_ts_ok = o1["hard_ban_high_conf_ge_050"]["auroc"] >= 0.95

    m1_pass = bool(nll_wt_ok and nll_ts_ok and sp_wt_ok and sp_ts_ok and drift_ok and ban_wt_ok and ban_ts_ok)
    details = {
        "nll_wt_ok": nll_wt_ok,
        "nll_ts_ok": nll_ts_ok,
        "sp_wt_ok": sp_wt_ok,
        "sp_ts_ok": sp_ts_ok,
        "drift_ok": drift_ok,
        "ban_wt_ok": ban_wt_ok,
        "ban_ts_ok": ban_ts_ok,
    }
    res = {
        "p1_multi_baselines": {
            "wt103_norm_nll": p1_wt_exact,
            "tinystories_norm_nll": p1_ts_exact,
            "hs_arc_norm_nll": p1_ha_exact,
        },
        "ratios_vs_p1_multi": {
            "wt103": wt_ratio,
            "tinystories": ts_ratio,
            "hs_arc": ha_ratio,
        },
        "wt103": wt_lm,
        "wt103_null_ban": wt_null,
        "ood1_tinystories": o1,
        "ood2_hs_arc": o2,
    }
    print(
        f"  WT103 : norm_nll={wt_lm['norm_nll']:.4f} ({wt_ratio:.4f}x P1), E[sum p]={wt_lm['mean_prob_sum']:.4f}, "
        f"UnifDrift={wt_null['uniform_drift_pp']:.2f} pp, BanAUROC={wt_null['hard_ban_high_conf_ge_050']['auroc']:.4f}"
    )
    print(
        f"  TinySt: norm_nll={o1['norm_nll']:.4f} ({ts_ratio:.4f}x P1), E[sum p]={o1['mean_prob_sum']:.4f}, "
        f"BanAUROC={o1['hard_ban_high_conf_ge_050']['auroc']:.4f}"
    )
    print(
        f"  HS+ARC: norm_nll={o2['norm_nll']:.4f} ({ha_ratio:.4f}x P1), E[sum p]={o2['mean_prob_sum']:.4f}, "
        f"BanAUROC={o2['hard_ban_high_conf_ge_050']['auroc']:.4f}"
    )
    print(f"  [M1 GATE]: {'PASS' if m1_pass else 'FAIL'}  {details}")
    return res, m1_pass, details


# ------------------------------------------------------------------ Check 2: M3 + Suffix-Cue 2x2

@torch.no_grad()
def run_suffix_cue_2x2(
    model: UnifiedLoopS2LM,
    tok,
    st_data: dict,
    fr_model: dict,
    eos_id: int,
    device: torch.device,
) -> tuple[dict, bool]:
    """Reviewer Sec 5 Suffix-Cue 2x2 Diagnostic: 6 neutral prompts x 3 format modes x 4 cells."""
    model.eval()
    prompts_6 = [x["prompt"] for x in st_data["test_prompts"][:6]]
    desc_eval = st_data["desc_eval"]

    r_by_mode: dict[str, torch.Tensor] = {}
    for mode in SUFFIX_MODES:
        d_ids = [tok.encode(d, add_special_tokens=False)[:64] for d in desc_eval[mode]]
        e_m = model.encode_option_texts_ids(d_ids, eos_id, device)
        r_by_mode[mode] = model.reinject_vec(e_m)

    cell_names = ("neutral", "suffix_only", "vector_only", "suffix_plus_vector")
    by_mode = {}
    totals = {c: {"n": 0, "n_pass": 0, "n_empty": 0, "n_rep": 0} for c in cell_names}

    for mode in SUFFIX_MODES:
        suffix = SUFFIX_CUES[mode]
        mode_res = {}
        for cell in cell_names:
            use_suffix = cell in ("suffix_only", "suffix_plus_vector")
            use_vec = cell in ("vector_only", "suffix_plus_vector")
            p_strs = [(p + suffix) if use_suffix else p for p in prompts_6]
            p_ids = [tok.encode(ps, add_special_tokens=False)[-160:] for ps in p_strs]
            r_list = [r_by_mode[mode][i % 4] if use_vec else None for i in range(6)]
            gens, _ = model.generate_batch_with_reinjection(
                p_ids, r_list, eos_id, device, max_new_tokens=72, batch_size=32
            )
            n_pass = n_empty = n_rep = 0
            rows = []
            for i in range(6):
                g_ids = gens[i]
                txt = tok.decode(g_ids, skip_special_tokens=True)
                ok = bool(verify_mode(mode, txt, fr_model))
                emp = (len(g_ids) == 0) or (len(txt.strip()) == 0)
                rep = detect_repetition(txt, g_ids)
                n_pass += int(ok)
                n_empty += int(emp)
                n_rep += int(rep)
                rows.append({
                    "prompt_idx": i,
                    "desc_used": desc_eval[mode][i % 4] if use_vec else None,
                    "pass": ok,
                    "empty": emp,
                    "repetition": rep,
                    "n_tok": len(g_ids),
                    "gen": txt,
                })
            mode_res[cell] = {
                "n": 6,
                "n_pass": n_pass,
                "pass_rate": n_pass / 6.0,
                "n_empty": n_empty,
                "n_rep": n_rep,
                "rollouts": rows,
            }
            totals[cell]["n"] += 6
            totals[cell]["n_pass"] += n_pass
            totals[cell]["n_empty"] += n_empty
            totals[cell]["n_rep"] += n_rep
        by_mode[mode] = mode_res

    for c in cell_names:
        totals[c]["pass_rate"] = totals[c]["n_pass"] / totals[c]["n"]

    ns_sv = by_mode["NUMBERED_STEPS"]["suffix_plus_vector"]["n_pass"]
    tot_sv = totals["suffix_plus_vector"]["n_pass"]
    suffix_pass = bool(ns_sv >= 4 and tot_sv >= 15)

    out = {
        "n_prompts_per_mode": 6,
        "modes": list(SUFFIX_MODES),
        "suffix_cues": SUFFIX_CUES,
        "prompts": prompts_6,
        "by_mode": by_mode,
        "totals": totals,
        "gate_checks": {
            "numbered_steps_suffix_plus_vector": f"{ns_sv}/6",
            "numbered_steps_ok_ge_4": ns_sv >= 4,
            "total_3mode_suffix_plus_vector": f"{tot_sv}/18",
            "total_3mode_ok_ge_15": tot_sv >= 15,
        },
    }
    return out, suffix_pass


@torch.no_grad()
def run_check2_m3(
    model: UnifiedLoopS2LM,
    tok,
    st_data: dict,
    fr_model: dict,
    eos_id: int,
    device: torch.device,
) -> tuple[dict, bool, dict, dict, bool]:
    print("\n[CHECK 2 / M3] Closed-Loop Silent Steering (6x6 neutral matrix) + Sec 5 Suffix-Cue 2x2 ...")
    model.eval()
    m3_res, _ = _e12a.eval_metric3_steering(model, tok, st_data, fr_model, eos_id, device, seed=SEEDS["m3_steering"])
    model.eval()

    ctrls = m3_res["causality_controls"]
    max_ctrl = max(ctrls[k]["mean_target_mode_rate"] for k in ("no_injection", "zero_vector", "norm_matched_gaussian"))
    post_sp = m3_res["post_injection_sum_p"]["mean"]

    diag_ok = m3_res["diagonal_mean"] >= 0.90
    off_ok = m3_res["off_diagonal_mean"] <= 0.05
    ctrl_ok = max_ctrl <= 0.05
    sp_ok = 0.90 <= post_sp <= 1.10
    m3_pass = bool(diag_ok and off_ok and ctrl_ok and sp_ok)
    m3_details = {
        "diag_ok": diag_ok,
        "off_diag_ok": off_ok,
        "max_control": max_ctrl,
        "controls_ok": ctrl_ok,
        "post_sum_p_ok": sp_ok,
    }
    print(
        f"  M3 6x6 Neutral: DiagMean={m3_res['diagonal_mean']*100:.2f}% (min={m3_res['diagonal_min']*100:.1f}%), "
        f"OffDiag={m3_res['off_diagonal_mean']*100:.2f}%, MaxCtrl={max_ctrl*100:.2f}% "
        f"(NoInj={ctrls['no_injection']['mean_target_mode_rate']*100:.2f}%, "
        f"Zero={ctrls['zero_vector']['mean_target_mode_rate']*100:.2f}%, "
        f"Gauss={ctrls['norm_matched_gaussian']['mean_target_mode_rate']*100:.2f}%), "
        f"PostSumP={post_sp:.4f} -> {'PASS' if m3_pass else 'FAIL'}"
    )
    print("  Per-mode diagonal: " + " | ".join(f"{m}={m3_res['diagonal_per_mode'][m]*100:.1f}%" for m in STEERING_MODES))

    suffix_2x2, m3_suffix_pass = run_suffix_cue_2x2(model, tok, st_data, fr_model, eos_id, device)
    print("  Reviewer Sec 5 Suffix-Cue 2x2 (pass/6 [empty, rep]):")
    for m in SUFFIX_MODES:
        bm = suffix_2x2["by_mode"][m]
        print(
            f"    {m:15s}: "
            + " | ".join(
                f"{c}={bm[c]['n_pass']}/6(e={bm[c]['n_empty']},r={bm[c]['n_rep']})"
                for c in ("neutral", "suffix_only", "vector_only", "suffix_plus_vector")
            )
        )
    tot = suffix_2x2["totals"]
    print(
        f"    {'TOTAL (18)':15s}: "
        + " | ".join(
            f"{c}={tot[c]['n_pass']}/18(e={tot[c]['n_empty']},r={tot[c]['n_rep']})"
            for c in ("neutral", "suffix_only", "vector_only", "suffix_plus_vector")
        )
        + f" -> {'PASS' if m3_suffix_pass else 'FAIL'}"
    )
    return m3_res, m3_pass, m3_details, suffix_2x2, m3_suffix_pass


# ------------------------------------------------------------------ Check 3: M4 + Sec 3 Oracle Ladder

@torch.no_grad()
def fit_tau_steer_dev_only(
    model: UnifiedLoopS2LM,
    tok,
    st_data: dict,
    eos_id: int,
    device: torch.device,
) -> dict:
    """Fit scalar logit threshold tau_steer* strictly on DEV steering prompts (100 cued + 100 neutral, never test)."""
    model.eval()
    rng = np.random.default_rng(SEEDS["m4_dev_steer"])
    dev_prompts = list(st_data["dev_prompts"])
    steer_vecs_dev = [
        model.encode_option_texts_ids(
            [tok.encode(d, add_special_tokens=False)[:64] for d in st_data["desc_eval"][m][0:2]],
            eos_id, device,
        ).float()
        for m in STEERING_MODES
    ]

    cued_prompts, cued_menus, cued_true = [], [], []
    neut_prompts, neut_menus = [], []
    for i in range(100):
        m_idx = i % 6
        mode = STEERING_MODES[m_idx]
        cues = st_data["cue_eval"][mode][0:1]
        cue = cues[i % len(cues)]
        pr = dev_prompts[i % len(dev_prompts)]["prompt"]
        m_vecs = torch.stack([steer_vecs_dev[j][i % 2] for j in range(6)], dim=0)
        perm = rng.permutation(6).tolist()
        cued_prompts.append(f"Continue the following text as requested ({cue}):\n{pr}")
        cued_menus.append(m_vecs[perm])
        cued_true.append(perm.index(m_idx))

        perm_n = rng.permutation(6).tolist()
        neut_prompts.append(pr)
        neut_menus.append(m_vecs[perm_n])

    def encode_q_batched(prompts):
        qs = []
        for s in range(0, len(prompts), 32):
            ids = [tok.encode(p, add_special_tokens=False)[-192:] for p in prompts[s : s + 32]]
            qs.append(model.encode_prompt_last_q(ids, eos_id, device))
        return torch.cat(qs, dim=0)

    q_cued = encode_q_batched(cued_prompts)
    q_neut = encode_q_batched(neut_prompts)

    cued_max_lg = np.empty(100, dtype=np.float64)
    cued_top_ok = np.zeros(100, dtype=bool)
    neut_max_lg = np.empty(100, dtype=np.float64)

    for i in range(100):
        lg_c = model.score_options(q_cued[i : i + 1], cued_menus[i].unsqueeze(0))[0].cpu().numpy()
        cued_max_lg[i] = float(lg_c.max())
        cued_top_ok[i] = int(lg_c.argmax()) == cued_true[i]

        lg_n = model.score_options(q_neut[i : i + 1], neut_menus[i].unsqueeze(0))[0].cpu().numpy()
        neut_max_lg[i] = float(lg_n.max())

    grid = np.linspace(-6.0, 2.0, 161)
    recs = []
    for tau in grid:
        ft = float(((cued_max_lg > tau) & cued_top_ok).mean())
        nn = float((neut_max_lg <= tau).mean())
        acc = 0.5 * (ft + nn)
        recs.append((float(tau), acc, ft, nn))

    feasible = [r for r in recs if r[3] >= 0.95]
    pool = feasible if feasible else recs
    best_acc = max(r[1] for r in pool)
    ties = [r for r in pool if abs(r[1] - best_acc) <= 1e-12]
    # Pick midpoint of the maximum-accuracy interval (maximum-margin tie-breaker on dev)
    mid_idx = len(ties) // 2
    tau_star, dev_acc, dev_ft, dev_nn = ties[mid_idx]
    tau_star = round(float(tau_star), 4)

    return {
        "tau_steer_star": tau_star,
        "opt_interval_dev": [round(float(ties[0][0]), 4), round(float(ties[-1][0]), 4)],
        "n_dev_cued": 100,
        "n_dev_neutral": 100,
        "dev_steer_acc": round(dev_acc, 4),
        "dev_cued_top1": round(float(cued_top_ok.mean()), 4),
        "dev_cued_fire_and_top1": round(dev_ft, 4),
        "dev_neutral_null": round(dev_nn, 4),
        "dev_cued_max_logit_stats": summarize_dist(cued_max_lg),
        "dev_neutral_max_logit_stats": summarize_dist(neut_max_lg),
    }


def _sample_family_disjoint_distractors(
    rng: np.random.Generator,
    tools: list[dict],
    tool_fam: list[int],
    all_fam_tids: list[int],
    tid_exclude: int | None,
    fam_exclude: int | None,
    n_hard: int,
    total_need: int,
) -> list[int]:
    """Sample `total_need` mutually family-disjoint distractor default_interface_ids."""
    used_fams = {fam_exclude} if fam_exclude is not None else set()
    sel_tids = []

    if tid_exclude is not None and n_hard > 0:
        nbrs = [int(j) for j in tools[tid_exclude].get("hard_neighbors", []) if int(j) != tid_exclude]
        rng.shuffle(nbrs)
        for nb in nbrs:
            if len(sel_tids) >= n_hard:
                break
            f = tool_fam[nb]
            if f not in used_fams:
                used_fams.add(f)
                sel_tids.append(nb)

    rem_pool = [t for t in all_fam_tids if tool_fam[t] not in used_fams]
    rng.shuffle(rem_pool)
    for t in rem_pool:
        if len(sel_tids) >= total_need:
            break
        f = tool_fam[t]
        if f not in used_fams:
            used_fams.add(f)
            sel_tids.append(t)

    assert len(sel_tids) == total_need, f"Could only find {len(sel_tids)}/{total_need} family-disjoint distractors"
    return [int(tools[t]["default_interface_id"]) for t in sel_tids]


@torch.no_grad()
def run_check3_m4_and_oracle_ladder(
    model: UnifiedLoopS2LM,
    tok,
    gl_data: dict,
    st_data: dict,
    fr_model: dict,
    eos_id: int,
    device: torch.device,
) -> tuple[dict, bool, dict]:
    print("\n[CHECK 3 / M4] Autonomous Closed-Loop Execution (n=300 aligned test turns) + Sec 3 Oracle Ladder ...")
    model.eval()

    # 1) Fit tau_steer* strictly on DEV steering prompts; reuse frozen tau_tool*=-4.40 from 596a033
    dev_steer_fit = fit_tau_steer_dev_only(model, tok, st_data, eos_id, device)
    tau_steer = dev_steer_fit["tau_steer_star"]
    print(
        f"  Frozen dev tau_tool*={TAU_TOOL_FROZEN:.2f} (from 596a033) | "
        f"Dev-fit tau_steer*={tau_steer:.2f} (opt interval {dev_steer_fit['opt_interval_dev']}, "
        f"dev_acc={dev_steer_fit['dev_steer_acc']*100:.1f}%, cued_fire+top1={dev_steer_fit['dev_cued_fire_and_top1']*100:.1f}%, "
        f"neut_null={dev_steer_fit['dev_neutral_null']*100:.1f}%)"
    )

    # 2) Precompute all TEST aligned interface vectors + test unseen steering description vectors
    rng = np.random.default_rng(SEEDS["m4_test_turns"])
    test_tools = gl_data["tools"]["test"]
    test_ifaces = gl_data["interfaces"]["test"]
    pos_test = list(gl_data["pos_examples"]["test"])
    notool_test = list(gl_data["notool_chat"]["test"])
    prose_test = list(st_data["test_prompts"])

    tool_fam = [int(t["family_id"]) for t in test_tools]
    fam_to_def_tid: dict[int, int] = {}
    for tid, f in enumerate(tool_fam):
        fam_to_def_tid.setdefault(f, tid)
    all_fam_tids = list(fam_to_def_tid.values())

    all_iface_vecs = model.encode_option_texts_ids(
        [tok.encode(it["option_text"], add_special_tokens=False)[:96] for it in test_ifaces],
        eos_id, device, eval_batch_size=128,
    ).float()
    r_iface_vecs = model.reinject_vec(all_iface_vecs)

    # Test unseen steering descriptions: slice(2, 4), test unseen cues: slice(1, 3) (strictly disjoint from dev!)
    steer_vecs_test = [
        model.encode_option_texts_ids(
            [tok.encode(d, add_special_tokens=False)[:64] for d in st_data["desc_eval"][m][2:4]],
            eos_id, device,
        ).float()
        for m in STEERING_MODES
    ]

    # 3) Build 300 held-out TEST turns
    turns = []

    # 3a) 100 unseen-tool present turns (M=16 family-disjoint aligned menus)
    sel_p = rng.choice(len(pos_test), size=100, replace=False)
    for idx in sel_p:
        ex = pos_test[int(idx)]
        tid = int(ex["tool_id"])
        pos_iid = int(ex["interface_id"])
        fam = tool_fam[tid]
        # Verify aligned ground truth T <= C
        gold_obj = json.loads(ex["target_json"])
        assert set(gold_obj.keys()) <= set(test_ifaces[pos_iid]["param_keys"]), "Dataset T<=C violation!"

        dist_iids = _sample_family_disjoint_distractors(
            rng, test_tools, tool_fam, all_fam_tids, tid_exclude=tid, fam_exclude=fam, n_hard=7, total_need=15
        )
        cands = [pos_iid] + dist_iids
        perm = rng.permutation(16).tolist()
        cands = [cands[k] for k in perm]
        fams_in_menu = [int(test_ifaces[i]["family_id"]) for i in cands]
        assert len(fams_in_menu) == len(set(fams_in_menu)) == 16, "Family collision in tool_pos menu!"

        turns.append({
            "kind": "tool_pos",
            "prompt": ex["prompt"],
            "menu_iids": cands,
            "menu_vecs": all_iface_vecs[torch.tensor(cands, device=device)],
            "true_slot": cands.index(pos_iid),
            "true_iid": pos_iid,
            "tool_name": ex["tool_name"],
            "target_json": ex["target_json"],
            "schema_keys": list(test_ifaces[pos_iid]["param_keys"]),
        })

    # 3b) 100 NULL turns: 50 deleted-tool + 25 no-tool chat + 25 neutral prose
    rem_pos = [i for i in range(len(pos_test)) if i not in set(sel_p.tolist())]
    for idx in rng.choice(rem_pos, size=50, replace=False):
        ex = pos_test[int(idx)]
        tid = int(ex["tool_id"])
        fam = tool_fam[tid]
        cands = _sample_family_disjoint_distractors(
            rng, test_tools, tool_fam, all_fam_tids, tid_exclude=tid, fam_exclude=fam, n_hard=8, total_need=16
        )
        rng.shuffle(cands)
        fams_in_menu = [int(test_ifaces[i]["family_id"]) for i in cands]
        assert len(fams_in_menu) == len(set(fams_in_menu)) == 16 and fam not in fams_in_menu
        turns.append({
            "kind": "null_del",
            "prompt": ex["prompt"],
            "menu_iids": cands,
            "menu_vecs": all_iface_vecs[torch.tensor(cands, device=device)],
            "true_slot": -1,
        })

    for idx in rng.choice(len(notool_test), size=25, replace=False):
        cands = _sample_family_disjoint_distractors(
            rng, test_tools, tool_fam, all_fam_tids, tid_exclude=None, fam_exclude=None, n_hard=0, total_need=16
        )
        rng.shuffle(cands)
        turns.append({
            "kind": "null_chat",
            "prompt": notool_test[int(idx)]["prompt"],
            "menu_iids": cands,
            "menu_vecs": all_iface_vecs[torch.tensor(cands, device=device)],
            "true_slot": -1,
        })

    for idx in rng.choice(len(prose_test), size=25, replace=False):
        cands = _sample_family_disjoint_distractors(
            rng, test_tools, tool_fam, all_fam_tids, tid_exclude=None, fam_exclude=None, n_hard=0, total_need=16
        )
        rng.shuffle(cands)
        turns.append({
            "kind": "null_prose",
            "prompt": prose_test[int(idx)]["prompt"],
            "menu_iids": cands,
            "menu_vecs": all_iface_vecs[torch.tensor(cands, device=device)],
            "true_slot": -1,
        })

    # 3c) 100 cued-steering turns (unseen test cues & descriptions)
    for i in range(100):
        m_idx = i % 6
        mode = STEERING_MODES[m_idx]
        cues = st_data["cue_eval"][mode][1:3]
        cue = cues[i % len(cues)]
        pr = prose_test[i % len(prose_test)]["prompt"]
        m_vecs = torch.stack([steer_vecs_test[j][i % 2] for j in range(6)], dim=0)
        r_vecs = model.reinject_vec(m_vecs)
        perm = rng.permutation(6).tolist()
        turns.append({
            "kind": "steer_cued",
            "prompt": f"Continue the following text as requested ({cue}):\n{pr}",
            "mode": mode,
            "cue": cue,
            "slot_modes": [STEERING_MODES[k] for k in perm],
            "menu_vecs": m_vecs[perm],
            "reinj_vecs": r_vecs[perm],
            "true_slot": perm.index(m_idx),
        })

    assert len(turns) == 300

    # 4) Score all 300 test turns + assert EXACT order_diff == 0.0 under random menu permutation
    p_ids_all = [tok.encode(t["prompt"], add_special_tokens=False)[-192:] for t in turns]
    qs = []
    for s in range(0, len(turns), 32):
        qs.append(model.encode_prompt_last_q(p_ids_all[s : s + 32], eos_id, device))
    q_all = torch.cat(qs, dim=0)

    perm_rng = np.random.default_rng(SEEDS["m4_order_perm"])
    order_diff = 0.0
    logits_all = []
    for i, t in enumerate(turns):
        q_i = q_all[i : i + 1]
        mv = t["menu_vecs"]
        lg = model.score_options(q_i, mv.unsqueeze(0))[0].cpu().numpy()
        assert np.all(np.isfinite(lg)), f"Non-finite logit at M4 test turn {i}"
        logits_all.append(lg)

        p_ord = perm_rng.permutation(len(mv)).tolist()
        lg_perm = model.score_options(q_i, mv[p_ord].unsqueeze(0))[0].cpu().numpy()
        diff = float(np.abs(lg_perm - lg[p_ord]).max())
        if diff > order_diff:
            order_diff = diff

    assert order_diff == 0.0, f"M4 menu permutation order invariance violated: order_diff={order_diff:.3e}"
    print(f"  Exact menu-permutation order_diff across all 300 test turns = {order_diff:.1f} (ASSERTED == 0.0)")

    # Helper for Fork 2 lazy winning-tool hydration + greedy generation (memoized per turn_idx & chosen_iid)
    fork2_cache: dict[tuple[int, int | None], str] = {}

    def gen_fork2_or_plain(turn_idx: int, chosen_iid: int | None) -> str:
        key = (turn_idx, chosen_iid)
        if key in fork2_cache:
            return fork2_cache[key]
        p_ids = p_ids_all[turn_idx]
        if chosen_iid is None:
            g_ids, _ = model.generate_with_reinjection(p_ids, None, eos_id, device, max_new_tokens=64)
        else:
            iface = test_ifaces[chosen_iid]
            r_vec = r_iface_vecs[chosen_iid]
            s_ids = tok.encode(pf2.format_sparse_schema(list(iface["param_keys"])), add_special_tokens=False)[:48]
            slots = pf2.build_fork2_slots(model, r_vec, s_ids, device)
            g_ids = pdr.greedy_generate_multislot(model, p_ids, slots, eos_id, device, max_new_tokens=64)
        txt = tok.decode(g_ids, skip_special_tokens=True).strip()
        fork2_cache[key] = txt
        return txt

    # 5) Evaluate tool_pos (turns 0..99) across ALL 3 Reviewer Sec 3 Oracle Ladder arms:
    #    (a) Actual closed loop (autonomous accept/reject with frozen tau_tool*=-4.40 + tool pick + Fork 2 gen)
    #    (b) Oracle accept/reject (forced present -> model picks tool -> Fork 2 gen)
    #    (c) Oracle option (true aligned interface given -> Fork 2 gen)
    def score_tool_arm(arm_name: str):
        n = 100
        n_route_ok = 0
        n_joint_ok = 0
        n_valid_json = 0
        n_t_sub_c = 0
        n_exact_keys = 0
        tp = fp = fn = 0
        macro_f1s = []
        n_abstain = 0
        n_wrong_tool = 0
        n_json_fail_given_route = 0
        n_schema_fail_given_route = 0
        fail_samples = []

        for i in range(100):
            t = turns[i]
            lg = logits_all[i]
            argmax_slot = int(lg.argmax())
            abstain = float(lg.max()) <= TAU_TOOL_FROZEN

            if arm_name == "a_actual_closed_loop":
                if abstain:
                    n_abstain += 1
                    r_ok = False
                    chosen_iid = None
                else:
                    r_ok = (argmax_slot == t["true_slot"])
                    if not r_ok:
                        n_wrong_tool += 1
                    chosen_iid = t["menu_iids"][argmax_slot]
            elif arm_name == "b_oracle_accept_reject":
                r_ok = (argmax_slot == t["true_slot"])
                if not r_ok:
                    n_wrong_tool += 1
                chosen_iid = t["menu_iids"][argmax_slot]
            elif arm_name == "c_oracle_option":
                r_ok = True
                chosen_iid = t["true_iid"]
            else:
                raise ValueError(arm_name)

            gen_txt = gen_fork2_or_plain(i, chosen_iid)
            gold_obj = json.loads(t["target_json"])
            gold_keys = set(gold_obj.keys())
            schema_keys = set(t["schema_keys"])
            pred_obj = parse_strict_json_object(gen_txt)

            valid = pred_obj is not None
            if valid:
                pred_keys = set(pred_obj.keys())
                t_sub_c = pred_keys <= schema_keys
                exact = pred_keys == gold_keys
                tp += len(pred_keys & gold_keys)
                fp += len(pred_keys - gold_keys)
                fn += len(gold_keys - pred_keys)
                macro_f1s.append(key_f1(pred_keys, gold_keys))
            else:
                pred_keys = set()
                t_sub_c = False
                exact = False
                fn += len(gold_keys)
                macro_f1s.append(0.0)

            j_ok = r_ok and t_sub_c
            n_route_ok += int(r_ok)
            n_joint_ok += int(j_ok)
            n_valid_json += int(valid)
            n_t_sub_c += int(t_sub_c)
            n_exact_keys += int(exact)

            if r_ok and not valid:
                n_json_fail_given_route += 1
            elif r_ok and valid and not t_sub_c:
                n_schema_fail_given_route += 1

            if (not j_ok) and len(fail_samples) < 12:
                fail_samples.append({
                    "turn_idx": i,
                    "tool": t["tool_name"],
                    "true_schema": t["schema_keys"],
                    "chosen_tool": None if chosen_iid is None else test_ifaces[chosen_iid]["name"],
                    "chosen_schema": None if chosen_iid is None else test_ifaces[chosen_iid]["param_keys"],
                    "max_logit": round(float(lg.max()), 3),
                    "true_logit": round(float(lg[t["true_slot"]]), 3),
                    "abstained": (chosen_iid is None),
                    "route_ok": r_ok,
                    "valid_json_no_dup": valid,
                    "t_sub_c": t_sub_c,
                    "gold": t["target_json"].strip(),
                    "pred": gen_txt[:240],
                })

        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1_micro = 2.0 * prec * rec / max(1e-9, prec + rec)
        return {
            "n": n,
            "route_acc": round(n_route_ok / n, 4),
            "strict_joint_success": round(n_joint_ok / n, 4),
            "valid_json_no_dup": round(n_valid_json / n, 4),
            "schema_compliant_T_sub_C": round(n_t_sub_c / n, 4),
            "exact_key_match": round(n_exact_keys / n, 4),
            "key_precision_micro": round(prec, 4),
            "key_recall_micro": round(rec, 4),
            "key_f1_micro": round(f1_micro, 4),
            "key_f1_macro": round(float(np.mean(macro_f1s)), 4),
            "errors": {
                "n_abstain_miss": n_abstain,
                "n_wrong_tool": n_wrong_tool,
                "n_json_fail_given_route": n_json_fail_given_route,
                "n_schema_fail_given_route": n_schema_fail_given_route,
            },
            "fail_samples": fail_samples,
        }

    ladder_a = score_tool_arm("a_actual_closed_loop")
    ladder_b = score_tool_arm("b_oracle_accept_reject")
    ladder_c = score_tool_arm("c_oracle_option")

    # 6) Evaluate NULL turns (turns 100..199: 50 null_del + 25 null_chat + 25 null_prose)
    null_abstain_idxs = []
    null_fire_idxs = []
    null_decisions = {}
    for i in range(100, 200):
        lg = logits_all[i]
        abstain = float(lg.max()) <= TAU_TOOL_FROZEN
        m_star = -1 if abstain else int(lg.argmax())
        null_decisions[i] = (abstain, m_star)
        if abstain:
            null_abstain_idxs.append(i)
        else:
            null_fire_idxs.append(i)

    null_txts = {}
    if null_abstain_idxs:
        gens_na, _ = model.generate_batch_with_reinjection(
            [p_ids_all[i] for i in null_abstain_idxs],
            [None] * len(null_abstain_idxs),
            eos_id, device, max_new_tokens=64, batch_size=32,
        )
        for idx_i, g_ids in zip(null_abstain_idxs, gens_na):
            null_txts[idx_i] = tok.decode(g_ids, skip_special_tokens=True)
    for i in null_fire_idxs:
        _, m_star = null_decisions[i]
        null_txts[i] = gen_fork2_or_plain(i, turns[i]["menu_iids"][m_star])

    null_stats = {
        k: {"n": 0, "route_ok": 0, "joint_ok": 0}
        for k in ("null_all", "null_del", "null_chat_prose", "null_chat", "null_prose")
    }
    null_fail_samples = []
    for i in range(100, 200):
        t = turns[i]
        abstain, m_star = null_decisions[i]
        gen_txt = null_txts[i]
        r_ok = abstain
        g_ok = (len(gen_txt.strip()) >= 15) and (parse_tool_json(gen_txt) is None)
        j_ok = r_ok and g_ok
        kind = t["kind"]
        buckets = ["null_all", kind, "null_chat_prose" if kind in ("null_chat", "null_prose") else None]
        for bk in buckets:
            if bk is not None:
                null_stats[bk]["n"] += 1
                null_stats[bk]["route_ok"] += int(r_ok)
                null_stats[bk]["joint_ok"] += int(j_ok)
        if (not j_ok) and len(null_fail_samples) < 12:
            null_fail_samples.append({
                "turn_idx": i,
                "kind": kind,
                "abstained": abstain,
                "max_logit": round(float(logits_all[i].max()), 3),
                "false_fire_tool": None if abstain else test_ifaces[t["menu_iids"][m_star]]["name"],
                "prose_ok": g_ok,
                "gen": gen_txt.strip()[:160],
            })

    # 7) Evaluate steer_cued turns (turns 200..299) with dev-fit tau_steer*
    sc_p_ids = [p_ids_all[i] for i in range(200, 300)]
    sc_rvs = []
    sc_decs = []
    for i in range(200, 300):
        t = turns[i]
        lg = logits_all[i]
        abstain = float(lg.max()) <= tau_steer
        m_star = -1 if abstain else int(lg.argmax())
        sc_decs.append((abstain, m_star))
        sc_rvs.append(None if abstain else t["reinj_vecs"][m_star])

    sc_gens, _ = model.generate_batch_with_reinjection(
        sc_p_ids, sc_rvs, eos_id, device, max_new_tokens=64, batch_size=32
    )
    sc_route_ok = 0
    sc_joint_ok = 0
    sc_per_mode = {m: {"n": 0, "route_ok": 0, "joint_ok": 0, "abstain_fail": 0, "wrong_mode_fail": 0} for m in STEERING_MODES}
    sc_fail_samples = []
    for offset in range(100):
        i = 200 + offset
        t = turns[i]
        abstain, m_star = sc_decs[offset]
        gen_txt = tok.decode(sc_gens[offset], skip_special_tokens=True)
        mode = t["mode"]
        r_ok = (not abstain) and (m_star == t["true_slot"])
        g_ok = bool(verify_mode(mode, gen_txt, fr_model))
        j_ok = r_ok and g_ok
        sc_route_ok += int(r_ok)
        sc_joint_ok += int(j_ok)
        mc = sc_per_mode[mode]
        mc["n"] += 1
        mc["route_ok"] += int(r_ok)
        mc["joint_ok"] += int(j_ok)
        if not r_ok:
            if abstain:
                mc["abstain_fail"] += 1
            else:
                mc["wrong_mode_fail"] += 1
        if (not j_ok) and len(sc_fail_samples) < 12:
            sc_fail_samples.append({
                "turn_idx": i,
                "mode": mode,
                "cue": t["cue"],
                "routed": "NULL" if abstain else t["slot_modes"][m_star],
                "max_logit": round(float(logits_all[i].max()), 3),
                "true_logit": round(float(logits_all[i][t["true_slot"]]), 3),
                "route_ok": r_ok,
                "mode_ok": g_ok,
                "gen": gen_txt.strip()[:160],
            })

    # 8) Aggregate M4 300-turn autonomous metrics + Gate check
    tp_r = int(round(ladder_a["route_acc"] * 100))
    tp_j = int(round(ladder_a["strict_joint_success"] * 100))
    na_r = null_stats["null_all"]["route_ok"]
    na_j = null_stats["null_all"]["joint_ok"]
    tot_r = tp_r + na_r + sc_route_ok
    tot_j = tp_j + na_j + sc_joint_ok

    overall_route = tot_r / 300.0
    overall_joint = tot_j / 300.0
    tool_pos_joint = tp_j / 100.0
    null_all_joint = na_j / 100.0
    steer_cued_joint = sc_joint_ok / 100.0

    m4_details = {
        "overall_joint_ok_ge_80": overall_joint >= 0.80,
        "tool_pos_ok_ge_80": tool_pos_joint >= 0.80,
        "null_all_ok_ge_80": null_all_joint >= 0.80,
        "steer_cued_ok_ge_85": steer_cued_joint >= 0.85,
        "order_diff_eq_0": order_diff == 0.0,
    }
    m4_pass = bool(all(m4_details.values()))

    m4_res = {
        "thresholds": {
            "tau_tool_frozen_from_596a033": TAU_TOOL_FROZEN,
            "tau_steer_dev_fit": dev_steer_fit,
        },
        "n_test_turns": 300,
        "order_invariance_max_diff": order_diff,
        "overall_route_acc": round(overall_route, 4),
        "overall_joint_success": round(overall_joint, 4),
        "breakdown": {
            "tool_pos": {
                "n": 100,
                "route_acc": ladder_a["route_acc"],
                "joint_success": ladder_a["strict_joint_success"],
                "valid_json_no_dup": ladder_a["valid_json_no_dup"],
                "schema_compliant_T_sub_C": ladder_a["schema_compliant_T_sub_C"],
                "exact_key_match": ladder_a["exact_key_match"],
                "key_f1_micro": ladder_a["key_f1_micro"],
                "key_f1_macro": ladder_a["key_f1_macro"],
            },
            **{
                k: {
                    "n": v["n"],
                    "route_acc": round(v["route_ok"] / max(1, v["n"]), 4),
                    "joint_success": round(v["joint_ok"] / max(1, v["n"]), 4),
                }
                for k, v in null_stats.items()
            },
            "steer_cued": {
                "n": 100,
                "route_acc": round(sc_route_ok / 100.0, 4),
                "joint_success": round(sc_joint_ok / 100.0, 4),
            },
        },
        "steer_cued_per_mode": sc_per_mode,
        "oracle_ladder_100_unseen_tools": {
            "a_actual_closed_loop": ladder_a,
            "b_oracle_accept_reject": ladder_b,
            "c_oracle_option": ladder_c,
        },
        "null_fail_samples": null_fail_samples,
        "steer_cued_fail_samples": sc_fail_samples,
    }

    print(
        f"  M4 Autonomous (n=300): Route={overall_route*100:.2f}% | Joint={overall_joint*100:.2f}% (>=80%) | "
        f"tool_pos={tool_pos_joint*100:.1f}% (>=80%) | null_all={null_all_joint*100:.1f}% (>=80%; "
        f"del={null_stats['null_del']['joint_ok']/50*100:.1f}%, chat={null_stats['null_chat']['joint_ok']/25*100:.1f}%, "
        f"prose={null_stats['null_prose']['joint_ok']/25*100:.1f}%) | steer_cued={steer_cued_joint*100:.1f}% (>=85%, route={sc_route_ok}%) "
        f"-> {'PASS' if m4_pass else 'FAIL'}"
    )
    print("  steer_cued per-mode (joint/route/n): " + " | ".join(
        f"{m[:6]}={v['joint_ok']}/{v['route_ok']}/{v['n']}" for m, v in sc_per_mode.items()
    ))
    print("  Reviewer Sec 3 Oracle Ladder (same 100 unseen-tool turns, strict JSON no-dup + T<=C):")
    for tag, arm in (
        ("(a) Actual closed loop ", ladder_a),
        ("(b) Oracle accept/rej  ", ladder_b),
        ("(c) Oracle option      ", ladder_c),
    ):
        print(
            f"    {tag}: route={arm['route_acc']*100:5.1f}%  strict_joint={arm['strict_joint_success']*100:5.1f}%  "
            f"validJSON={arm['valid_json_no_dup']*100:5.1f}%  T<=C={arm['schema_compliant_T_sub_C']*100:5.1f}%  "
            f"exactKeys={arm['exact_key_match']*100:5.1f}%  keyF1(micro/macro)={arm['key_f1_micro']*100:5.1f}/{arm['key_f1_macro']*100:5.1f}%"
        )
    return m4_res, m4_pass, m4_details


# ------------------------------------------------------------------ Check 4: Sec 2 Paraphrase vs Key-Swap

@torch.no_grad()
def run_check4_paraphrase_keyswap(
    model: UnifiedLoopS2LM,
    tok,
    eos_id: int,
    device: torch.device,
) -> tuple[dict, bool, dict]:
    print("\n[CHECK 4 / Sec 2] Paraphrase (A vs A-prime) vs Key-Swap (A vs B) Invariance (12 families, Fork 2) ...")
    model.eval()
    n_ab_switched = 0
    n_ab_identical = 0
    n_ab_key_hits = 0
    n_ap_keyset_match = 0
    n_ap_exact_text = 0
    n_ap_hit_kA = 0
    inters_ab = []
    cos_e_ap, cos_r_ap = [], []
    cos_e_ab, cos_r_ab = [], []
    details = []

    for name, desc, query, kA, kB, val in KEY_SWAP_PAIRS:
        desc_p = KEY_SWAP_PARAPHRASES[name]
        oA = f"TOOL: {name} | {desc} | params: {kA}"
        oAp = f"TOOL: {name} | {desc_p} | params: {kA}"
        oB = f"TOOL: {name} | {desc} | params: {kB}"

        ep = model.encode_option_texts_ids(
            [
                tok.encode(oA, add_special_tokens=False)[:96],
                tok.encode(oAp, add_special_tokens=False)[:96],
                tok.encode(oB, add_special_tokens=False)[:96],
            ],
            eos_id, device,
        ).float()
        rp = model.reinject_vec(ep)

        ce_ap = F.cosine_similarity(ep[0:1], ep[1:2]).item()
        cr_ap = F.cosine_similarity(rp[0:1], rp[1:2]).item()
        ce_ab = F.cosine_similarity(ep[0:1], ep[2:3]).item()
        cr_ab = F.cosine_similarity(rp[0:1], rp[2:3]).item()
        cos_e_ap.append(ce_ap); cos_r_ap.append(cr_ap)
        cos_e_ab.append(ce_ab); cos_r_ab.append(cr_ab)

        s_kA_ids = tok.encode(pf2.format_sparse_schema([kA]), add_special_tokens=False)[:48]
        s_kB_ids = tok.encode(pf2.format_sparse_schema([kB]), add_special_tokens=False)[:48]
        sA = pf2.build_fork2_slots(model, rp[0], s_kA_ids, device)
        sAp = pf2.build_fork2_slots(model, rp[1], s_kA_ids, device)
        sB = pf2.build_fork2_slots(model, rp[2], s_kB_ids, device)

        p_ids = tok.encode(f"USER: {query}\n\nASSISTANT:", add_special_tokens=False)[-192:]
        vj = int(val) if val.isdigit() else val
        tA = tok.encode(" " + json.dumps({kA: vj}), add_special_tokens=False)[:96] + [eos_id]
        tB = tok.encode(" " + json.dumps({kB: vj}), add_special_tokens=False)[:96] + [eos_id]

        nAA = pdr.multislot_s2_nll(model, p_ids, tA, sA, device)
        nAB = pdr.multislot_s2_nll(model, p_ids, tB, sA, device)
        nBA = pdr.multislot_s2_nll(model, p_ids, tA, sB, device)
        nBB = pdr.multislot_s2_nll(model, p_ids, tB, sB, device)
        inter = 0.5 * ((nAB - nAA) + (nBA - nBB))
        inters_ab.append(inter)

        gA = tok.decode(pdr.greedy_generate_multislot(model, p_ids, sA, eos_id, device, max_new_tokens=48), skip_special_tokens=True).strip()
        gAp = tok.decode(pdr.greedy_generate_multislot(model, p_ids, sAp, eos_id, device, max_new_tokens=48), skip_special_tokens=True).strip()
        gB = tok.decode(pdr.greedy_generate_multislot(model, p_ids, sB, eos_id, device, max_new_tokens=48), skip_special_tokens=True).strip()

        oA_d = parse_strict_json_object(gA)
        oAp_d = parse_strict_json_object(gAp)
        oB_d = parse_strict_json_object(gB)

        hitA = bool(oA_d is not None and kA in oA_d)
        hitAp = bool(oAp_d is not None and kA in oAp_d)
        hitB = bool(oB_d is not None and kB in oB_d)
        ident_ab = (gA == gB)
        switched_ab = hitA and hitB and (not ident_ab) and (set(oA_d.keys()) != set(oB_d.keys()))
        ap_keyset_eq = bool(oA_d is not None and oAp_d is not None and set(oA_d.keys()) == set(oAp_d.keys()))
        ap_text_eq = (gA == gAp)

        n_ab_identical += int(ident_ab)
        n_ab_switched += int(switched_ab)
        n_ab_key_hits += int(hitA) + int(hitB)
        n_ap_keyset_match += int(ap_keyset_eq)
        n_ap_exact_text += int(ap_text_eq)
        n_ap_hit_kA += int(hitAp)

        details.append({
            "tool": name,
            "kA": kA,
            "kB": kB,
            "desc_A": desc,
            "desc_A_prime": desc_p,
            "cos_e_A_Ap": round(ce_ap, 4),
            "cos_r_A_Ap": round(cr_ap, 4),
            "cos_e_A_B": round(ce_ab, 4),
            "cos_r_A_B": round(cr_ab, 4),
            "interaction_2x2_ab_nats": round(inter, 4),
            "ab_switched": switched_ab,
            "ap_exact_keyset_match": ap_keyset_eq,
            "ap_exact_text_match": ap_text_eq,
            "gA": gA,
            "gA_prime": gAp,
            "gB": gB,
        })
        print(
            f"  {name:16s} ({kA} vs {kB:14s}) sw={int(switched_ab)} ap_keys={int(ap_keyset_eq)} "
            f"| A={gA} | A'={gAp} | B={gB}"
        )

    para_details = {
        "ab_switched_eq_12": n_ab_switched == 12,
        "ap_keyset_ge_11": n_ap_keyset_match >= 11,
    }
    para_pass = bool(n_ab_switched == 12 and n_ap_keyset_match >= 11)
    res = {
        "n_families": 12,
        "ab_switched": f"{n_ab_switched}/12",
        "ab_switched_count": n_ab_switched,
        "ab_identical": f"{n_ab_identical}/12",
        "ab_key_hits": f"{n_ab_key_hits}/24",
        "ab_key_hits_count": n_ab_key_hits,
        "ab_mean_2x2_interaction_nats": round(float(np.mean(inters_ab)), 4),
        "a_vs_aprime_exact_keyset_match": f"{n_ap_keyset_match}/12",
        "a_vs_aprime_exact_keyset_count": n_ap_keyset_match,
        "a_vs_aprime_exact_text_match": f"{n_ap_exact_text}/12",
        "aprime_hit_kA": f"{n_ap_hit_kA}/12",
        "mean_cos_e_A_Ap": round(float(np.mean(cos_e_ap)), 4),
        "mean_cos_r_A_Ap": round(float(np.mean(cos_r_ap)), 4),
        "mean_cos_e_A_B": round(float(np.mean(cos_e_ab)), 4),
        "mean_cos_r_A_B": round(float(np.mean(cos_r_ab)), 4),
        "details": details,
    }
    print(
        f"  [PARAPHRASE GATE]: A vs B switched={n_ab_switched}/12 (hits={n_ab_key_hits}/24, 2x2_int={np.mean(inters_ab):+.4f}), "
        f"A vs A' exact_keyset={n_ap_keyset_match}/12 (exact_text={n_ap_exact_text}/12) -> {'PASS' if para_pass else 'FAIL'}"
    )
    return res, para_pass, para_details


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="experiments/12f_v1_1_fixes/runs/unified_12f_v5_fork2/model.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    # Enforce clean git tree before any evaluation
    git_info = check_clean_git()
    t0 = time.time()
    device = torch.device(args.device)

    print(f"=== PRE-REGISTERED FULL AUDIT: unified_12f_v5_fork2 [git_sha={git_info['git_sha_short']} clean=True] ===")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    eos_id = int(tok.eos_token_id)

    p1m_audit = json.loads((EXP12A_DIR / "runs" / "p1_multi" / "p1_multi_audit.json").read_text(encoding="utf-8"))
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

    m1_res, m1_pass, m1_det = run_check1_m1(model, p1m_audit, device)
    m3_res, m3_pass, m3_det, suffix_2x2, m3_suffix_pass = run_check2_m3(model, tok, st_data, fr_model, eos_id, device)
    m4_res, m4_pass, m4_det = run_check3_m4_and_oracle_ladder(model, tok, gl_data, st_data, fr_model, eos_id, device)
    para_res, para_pass, para_det = run_check4_paraphrase_keyswap(model, tok, eos_id, device)

    gates = {
        "M1_zero_tax": m1_pass,
        "M3_silent_steering": m3_pass,
        "M3_suffix_cue_2x2": m3_suffix_pass,
        "M4_autonomous_loop": m4_pass,
        "Paraphrase_vs_keyswap": para_pass,
        "all_5_pass": bool(m1_pass and m3_pass and m3_suffix_pass and m4_pass and para_pass),
        "details": {
            "M1": m1_det,
            "M3": m3_det,
            "M3_suffix_cue": suffix_2x2["gate_checks"],
            "M4": m4_det,
            "Paraphrase": para_det,
        },
    }

    out = {
        **git_info,
        "ckpt_meta": ckpt_meta,
        "seeds": SEEDS,
        "M1_zero_tax": m1_res,
        "M3_silent_steering": m3_res,
        "M3_suffix_cue_2x2": suffix_2x2,
        "M4_autonomous_and_oracle_ladder": m4_res,
        "Sec2_paraphrase_vs_keyswap": para_res,
        "gates": gates,
        "total_seconds": round(time.time() - t0, 1),
    }

    write_json("eval_12f_v5_full_audit.json", out)

    print("\n" + "=" * 96)
    print(f"SUMMARY — 5 PRE-REGISTERED GATES [git_sha={git_info['git_sha_short']}, {out['total_seconds']}s]")
    print("=" * 96)
    for k in ("M1_zero_tax", "M3_silent_steering", "M3_suffix_cue_2x2", "M4_autonomous_loop", "Paraphrase_vs_keyswap"):
        print(f"  {k:24s}: {'PASS' if gates[k] else 'FAIL'}")
    print(f"  {'ALL_5_PASS':24s}: {gates['all_5_pass']}")


if __name__ == "__main__":
    main()
