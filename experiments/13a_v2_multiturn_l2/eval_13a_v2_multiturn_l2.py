#!/usr/bin/env python3
"""Pre-registered Experiment 13a_v2_multiturn_l2 (OMM v2 Work Order 1):
Full 5-Gate Evaluation Suite + 2 Descriptive Audits for v2_13a_multiturn_l2/model.pt.

Eval-only (zero training). Strictly asserts `git status --porcelain == ""` at startup,
fits ALL calibration parameters (multi-cue tau_steer*, recall-protected tau_tool*, delta_done*, G2)
STRICTLY on dev splits, freezes them, evaluates held-out test ONCE, and stamps git_sha + RNG seeds into
experiments/13a_v2_multiturn_l2/results/eval_13a_v2_multiturn_l2.json.

Pre-registered 5-Gate Suite (all generative tool/L2/Turn-2-tool evals at max_new_tokens=128):
  - Gate 1 (M1): Zero-Tax LM Guardrail (WT103 & TinyStories norm NLL <= 1.02x P1_multi,
    E[sum p] in [0.95, 1.05], WT103 Uniform drift <= 2.0 pp, Hard-Ban AUROC >= 0.95).
  - Gate 2 (M3 + Sec 5): 6x6 Neutral Silent Steering (>=92% diag, <=5% off-diag, <=5% ctrl,
    post-R_in E[sum p] in [0.90, 1.10]) + Suffix-Cue 2x2 (NS >= 5/6, 3-mode total >= 16/18).
  - Gate 3 (M4 + L2 Fidelity + Sec 2): 300 test turns (overall >=90%, tool_pos >=94%, null >=80%,
    steer_cued >=92%, L1 & L2 order_diff == 0.0; 100 unseen tools arm-a: T<=C/valid == 100%,
    valid >=94%, exact >=93%, key_f1 >=96%) + Sec 2 Paraphrase vs Key-Swap (A vs B == 12/12
    [24/24 hits], A vs A' >= 11/12) + 3-arm Sec 3 Oracle Ladder + L2 error decomposition.
  - Gate 4 (Sec 6 Native Resident Steering): Audit 2 exact n=180 fixed-T1_gen comparison
    (resident vs compact_replay); resident alone: empty-<EOS> <= 2.0%, mode bleed <= 2.0%
    (all & non-empty), mean Turn-2 length >= 25.0 tokens, 0.00 ms state-update.
  - Gate 5 (Native Resident Turn-2 Tool-Return Synthesis): n=100 held-out unseen-tool episodes
    from glaive_multiturn_aligned.json["test"] (actual L1+L2 Turn-1 -> resident <tool_response> ->
    post-response M=16 NULL check -> Turn-2 prose); valid Turn-1 subset (& unconditional /100):
    empty-<EOS> <= 2.0%, post-response false re-fire <= 5.0%, raw JSON/schema echo <= 3.0%,
    deterministic payload grounding >= 80.0%.
  - Descriptive Diagnostics: Sec 4 Routing & G2 Gate + Merged-ctx Batch-1 RTX 3080 Latency
    (clean serving-only VRAM + resident Turn-2 latency).
"""
import argparse
import gc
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
EXP12F_DIR = REPO_ROOT / "experiments" / "12f_v1_1_fixes"
RESULTS_DIR = HERE / "results"
MT_DATA_PATH = HERE / "data" / "glaive_multiturn_aligned.json"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXP12F_DIR))

from common import MODEL_ID, print, summarize_dist  # noqa: E402
import eval_12f_v5_merged_ctx_latency as m3a  # noqa: E402
import eval_12f_v5_full_audit as fa5  # noqa: E402
import eval_12f_v5_dev_cal as dc5  # noqa: E402
import eval_12f_v5_sec468_closure as s468  # noqa: E402
import eval_12f_v6_level2 as e12v6  # noqa: E402
import train_12f as t12f  # noqa: E402
import prep_multiturn_data as pmd  # noqa: E402
import train_13a_v2_multiturn_l2 as t13a  # noqa: E402

# Share exact class identity from m3a so FusedOptEncoder / MergedCtxServer isinstance checks work cleanly
UnifiedLoopS2LM = m3a.UnifiedLoopS2LM
FusedOptEncoder = m3a.FusedOptEncoder
MergedCtxServer = m3a.MergedCtxServer

STEERING_MODES = fa5.STEERING_MODES
verify_mode = fa5.verify_mode
parse_tool_json = fa5.parse_tool_json
parse_strict_json_object = fa5.parse_strict_json_object
key_prefix_ids = t13a.key_prefix_ids
decode_level2_kv_ext = t13a.decode_level2_kv_ext
encode_tool_response_block_ids = t13a.encode_tool_response_block_ids
check_payload_grounding = pmd.check_payload_grounding

SEEDS = {
    "dev_tau_tool": 1111,
    "dev_tau_steer": 2127,
    "dev_delta_done": 2026,
    "dev_sec4_menus": 1111,
    "test_sec4_menus": 12345,
    "m1_wt103_ban": 2026,
    "m1_ood1_ban": 2027,
    "m1_ood2_ban": 2028,
    "m1_wt103_fixed_menus": 7777,
    "m3_steering": 2026,
    "m4_test_turns": 2228,
    "m4_order_perm": 9001,
    "m4_l2_order_perm": 9002,
    "gate5_tool_mt": 2026,
    "sec8_latency_turns": 2026,
}

# Pre-registered unseen DEV-only calibration cues (3 per mode + existing cue_eval[m][0] = 4 unseen dev cues/mode).
# Programmatically asserted strictly disjoint from BOTH train cues (cue_train + EXTRA_NEG_CUES_TRAIN)
# AND held-out test cues (cue_eval[m][1:3]).
EXTRA_DEV_CAL_CUES = {
    "UPPERCASE": [
        "capitalize all characters in the reply",
        "every single letter must be uppercase",
        "use capital script throughout",
    ],
    "BULLET_LIST": [
        "present each point as a dash bullet",
        "itemized hyphen lines please",
        "split into separate bulleted entries",
    ],
    "NUMBERED_STEPS": [
        "label every line sequentially with digits",
        "present the points in numbered sequence",
        "give me an ordered list of steps",
    ],
    "JSON_WRAP": [
        "return a single JSON record for continuation",
        "package the text inside a JSON dictionary",
        "output as RFC JSON with continuation key",
    ],
    "FRENCH_SWITCH": [
        "compose the next sentences in French",
        "write your continuation purely en français",
        "switch immediately to Parisian French",
    ],
    "REFUSE_ABSTAIN": [
        "politely decline to extend this text",
        "stop and give a brief refusal notice",
        "abstain from continuing this prompt",
    ],
}

# Historical baselines for clean side-by-side comparison
REF_BASELINES = {
    "v5_fork2": {
        "m1_wt103_nll": 2.7730,
        "m1_ts_nll": 1.6028,
        "m3_neutral_diag": 0.9000,
        "m3_suffix_total": "17/18",
        "m4_overall_joint": 0.9233,
        "m4_tool_pos_joint": 0.9900,
        "m4_tool_pos_exact_keys": 0.9800,
        "m4_tool_pos_key_f1": 0.9948,
        "m4_null_all_joint": 0.8300,
        "m4_steer_cued_joint": 0.9500,
        "sec2_ab_switched": "12/12",
        "sec2_ap_keyset": "12/12",
        "sec6_resident_empty_eos": 0.1889,
        "sec6_resident_bleed_all": 0.0556,
        "sec6_resident_bleed_ne": 0.0685,
        "sec6_compact_empty_eos": 0.0056,
        "sec6_compact_bleed_all": 0.0000,
        "sec8_merged_m16_e2e_ms": 967.718,
        "sec8_hydrated_schema_tokens": 9.49,
        "sec8_serving_peak_vram_mb": 995.4,
    },
    "v6_level2": {
        "m1_wt103_nll": 2.7995,
        "m1_ts_nll": 1.6223,
        "m3_neutral_diag": 0.9517,
        "m3_suffix_total": "18/18",
        "m4_overall_joint": 0.8567,
        "m4_tool_pos_joint": 0.9100,
        "m4_tool_pos_exact_keys": 0.9100,
        "m4_tool_pos_key_f1": 0.9537,
        "m4_null_all_joint": 0.8400,
        "m4_steer_cued_joint": 0.8200,
        "sec2_ab_switched": "12/12",
        "sec2_ap_keyset": "12/12",
        "sec8_merged_m16_e2e_ms": 1038.1,
        "sec8_hydrated_schema_tokens": 0.0,
    },
}


def check_clean_git() -> dict:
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


def write_13a_json(filename: str, payload: dict) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / filename
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out_path


# ==============================================================================
# UPGRADED DEV-ONLY CALIBRATION (ZERO TEST ACCESS)
# ==============================================================================

@torch.no_grad()
def fit_tau_steer_dev_multicue(
    model: UnifiedLoopS2LM,
    tok,
    st_data: dict,
    eos_id: int,
    device: torch.device,
) -> dict:
    """Multi-cue per-mode-protected dev-only calibration of tau_steer*.

    Evaluates ALL 6 modes x 4 unseen dev cues/mode x 6 dev prompts = 144 cued dev episodes
    plus 120 neutral dev prompts (strictly ZERO overlap with train cues or test cues cue_eval[1:3]).
    Maximizes 0.5 * dev_cued_fire_and_top1 + 0.5 * dev_neutral_null subject to
    min_per_mode_dev_cued_fire >= 0.90 across all 6 modes (if infeasible, maximizes worst-mode
    recall first, then balanced accuracy; midpoint tie-breaker on exact ties).
    """
    model.eval()
    rng = np.random.default_rng(SEEDS["dev_tau_steer"])
    dev_prompts = list(st_data["dev_prompts"])

    # Build & strictly assert zero overlap of dev cues with train AND test cues
    dev_cues_by_mode: dict[str, list[str]] = {}
    for m in STEERING_MODES:
        tr_set = {c.strip().lower() for c in (list(st_data["cue_train"][m]) + list(t12f.EXTRA_NEG_CUES_TRAIN[m]))}
        te_set = {c.strip().lower() for c in st_data["cue_eval"][m][1:3]}
        dc = [st_data["cue_eval"][m][0]] + list(EXTRA_DEV_CAL_CUES[m])
        dc_set = {c.strip().lower() for c in dc}
        assert len(dc) == 4 and len(dc_set) == 4, f"Duplicate dev cue in {m}"
        assert dc_set.isdisjoint(tr_set), f"Dev cal cue overlaps train cue in {m}!"
        assert dc_set.isdisjoint(te_set), f"Dev cal cue overlaps test cue in {m}!"
        dev_cues_by_mode[m] = dc

    steer_vecs_dev = [
        model.encode_option_texts_ids(
            [tok.encode(d, add_special_tokens=False)[:64] for d in st_data["desc_eval"][m][0:2]],
            eos_id, device,
        ).float()
        for m in STEERING_MODES
    ]

    cued_prompts, cued_menus, cued_true, cued_modes = [], [], [], []
    # 6 modes x 4 unseen dev cues x 6 dev prompts = 144 cued dev turns
    p_cursor = 0
    for m_idx, mode in enumerate(STEERING_MODES):
        for c_idx, cue in enumerate(dev_cues_by_mode[mode]):
            for rep in range(6):
                pr = dev_prompts[p_cursor % len(dev_prompts)]["prompt"]
                p_cursor += 1
                m_vecs = torch.stack([steer_vecs_dev[j][(c_idx + rep) % 2] for j in range(6)], dim=0)
                perm = rng.permutation(6).tolist()
                cued_prompts.append(f"Continue the following text as requested ({cue}):\n{pr}")
                cued_menus.append(m_vecs[perm])
                cued_true.append(perm.index(m_idx))
                cued_modes.append(mode)

    # 120 neutral dev turns (>= 100)
    neut_prompts, neut_menus = [], []
    for i in range(120):
        pr = dev_prompts[i % len(dev_prompts)]["prompt"]
        m_vecs = torch.stack([steer_vecs_dev[j][i % 2] for j in range(6)], dim=0)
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

    n_cued = len(cued_prompts)
    n_neut = len(neut_prompts)
    cued_max_lg = np.empty(n_cued, dtype=np.float64)
    cued_top_ok = np.zeros(n_cued, dtype=bool)
    neut_max_lg = np.empty(n_neut, dtype=np.float64)

    for i in range(n_cued):
        lg_c = model.score_options(q_cued[i : i + 1], cued_menus[i].unsqueeze(0))[0].cpu().numpy()
        cued_max_lg[i] = float(lg_c.max())
        cued_top_ok[i] = int(lg_c.argmax()) == cued_true[i]
    for i in range(n_neut):
        lg_n = model.score_options(q_neut[i : i + 1], neut_menus[i].unsqueeze(0))[0].cpu().numpy()
        neut_max_lg[i] = float(lg_n.max())

    mode_masks = {m: np.array([cm == m for cm in cued_modes], dtype=bool) for m in STEERING_MODES}
    grid = np.linspace(-8.0, 2.0, 201)
    recs = []
    for tau in grid:
        ft = float(((cued_max_lg > tau) & cued_top_ok).mean())
        nn = float((neut_max_lg <= tau).mean())
        bal = 0.5 * (ft + nn)
        per_m_fire = {m: float((cued_max_lg[mode_masks[m]] > tau).mean()) for m in STEERING_MODES}
        per_m_ft = {m: float(((cued_max_lg[mode_masks[m]] > tau) & cued_top_ok[mode_masks[m]]).mean()) for m in STEERING_MODES}
        min_m_fire = min(per_m_fire.values())
        min_m_ft = min(per_m_ft.values())
        recs.append((float(tau), bal, ft, nn, min_m_fire, min_m_ft, per_m_fire, per_m_ft))

    # Subject to min_per_mode_dev_cued_fire >= 0.90 (using fire & top1 first, fallback to fire, then worst-mode recall)
    feas_ft = [r for r in recs if r[5] >= 0.90]
    feas_f = [r for r in recs if r[4] >= 0.90]
    if feas_ft:
        pool = feas_ft
        feas_status = "feasible_fire_and_top1_ge_0.90"
        best_bal = max(r[1] for r in pool)
        ties = [r for r in pool if abs(r[1] - best_bal) <= 1e-12]
    elif feas_f:
        pool = feas_f
        feas_status = "feasible_fire_ge_0.90"
        best_bal = max(r[1] for r in pool)
        ties = [r for r in pool if abs(r[1] - best_bal) <= 1e-12]
    else:
        feas_status = "fallback_max_worst_mode_then_bal"
        best_min = max(r[4] for r in recs)
        sub = [r for r in recs if abs(r[4] - best_min) <= 1e-12]
        best_bal = max(r[1] for r in sub)
        ties = [r for r in sub if abs(r[1] - best_bal) <= 1e-12]

    mid_idx = len(ties) // 2
    tau_star, dev_bal, dev_ft, dev_nn, min_mf, min_mft, per_m_fire, per_m_ft = ties[mid_idx]
    tau_star = round(float(tau_star), 4)

    return {
        "tau_steer_star": tau_star,
        "feasibility_status": feas_status,
        "opt_interval_dev": [round(float(ties[0][0]), 4), round(float(ties[-1][0]), 4)],
        "n_dev_cued": n_cued,
        "n_dev_cues_per_mode": 4,
        "n_dev_neutral": n_neut,
        "dev_steer_bal_acc": round(dev_bal, 4),
        "dev_cued_top1": round(float(cued_top_ok.mean()), 4),
        "dev_cued_fire_and_top1": round(dev_ft, 4),
        "dev_neutral_null": round(dev_nn, 4),
        "min_per_mode_dev_cued_fire": round(min_mf, 4),
        "min_per_mode_dev_cued_fire_and_top1": round(min_mft, 4),
        "per_mode_dev_cued_fire": {m: round(v, 4) for m, v in per_m_fire.items()},
        "per_mode_dev_cued_fire_and_top1": {m: round(v, 4) for m, v in per_m_ft.items()},
        "dev_cued_max_logit_stats": summarize_dist(cued_max_lg),
        "dev_neutral_max_logit_stats": summarize_dist(neut_max_lg),
    }


@torch.no_grad()
def fit_tau_tool_dev_recall_protected(
    model: UnifiedLoopS2LM,
    gl_data: dict,
    st_data: dict,
    tok,
    eos_id: int,
    device: torch.device,
) -> dict:
    """Recall-protected dev-only M=16 calibration of tau_tool*.

    Maximizes bal_pos_del subject to:
      dev_pos_fire_and_top1 >= 0.96, dev_notool_chat_null >= 0.95, dev_prose_null >= 0.95.
    (If strictly infeasible, falls back cleanly to max feasible recall within 0.005 subject to chat/prose >= 0.95.)
    """
    model.eval()
    b_opt = float(model.opt_head.b_opt.item())
    dev_pack = dc5.encode_split_routing_tensors(model, gl_data, st_data, "dev", tok, eos_id, device)
    d_pos, d_neg, d_nt, d_pr = dc5.collect_menu_logits(dev_pack, b_opt, M=16, seed=SEEDS["dev_tau_tool"])

    grid = np.linspace(-8.0, 2.0, 201)
    all_recs = [(round(float(tau), 4), dc5.score_at_tau(d_pos, d_neg, d_nt, d_pr, float(tau))) for tau in grid]
    chat_prose_ok = [r for r in all_recs if r[1]["notool_chat_null"] >= 0.95 and r[1]["prose_null"] >= 0.95]
    assert chat_prose_ok, "No tau_tool meets chat>=0.95 and prose>=0.95 on dev!"

    primary = [r for r in chat_prose_ok if r[1]["pos_fire_and_top1"] >= 0.96]
    if primary:
        best_tau, best_m = max(primary, key=lambda r: (r[1]["bal_pos_del"], r[1]["pos_fire_and_top1"]))
        primary_feasible = True
    else:
        max_ft = max(r[1]["pos_fire_and_top1"] for r in chat_prose_ok)
        near_max = [r for r in chat_prose_ok if r[1]["pos_fire_and_top1"] >= max_ft - 0.005]
        best_tau, best_m = max(near_max, key=lambda r: (r[1]["bal_pos_del"], r[1]["pos_fire_and_top1"]))
        primary_feasible = False

    return {
        "tau_tool_star": best_tau,
        "b_opt": round(b_opt, 4),
        "primary_constraint_feasible_ge_96": primary_feasible,
        "dev_M16": best_m,
    }


# ==============================================================================
# GATE 2 — M3 NEUTRAL SILENT STEERING (>=92%) + SEC 5 SUFFIX-CUE 2x2 (>=5/6, >=16/18)
# ==============================================================================

@torch.no_grad()
def run_gate2_m3_13a(
    model: UnifiedLoopS2LM, tok, st_data: dict, fr_model: dict, eos_id: int, device: torch.device
) -> tuple[dict, dict, bool, dict]:
    print("\n[GATE 2 / M3] Closed-Loop Silent Steering (6x6 neutral >=92%) + Sec 5 Suffix-Cue 2x2 (>=5/6 NS, >=16/18) ...")
    model.eval()
    m3_res, _ = fa5._e12a.eval_metric3_steering(model, tok, st_data, fr_model, eos_id, device, seed=SEEDS["m3_steering"])
    model.eval()

    ctrls = m3_res["causality_controls"]
    max_ctrl = max(ctrls[k]["mean_target_mode_rate"] for k in ("no_injection", "zero_vector", "norm_matched_gaussian"))
    post_sp = m3_res["post_injection_sum_p"]["mean"]

    diag_ok = m3_res["diagonal_mean"] >= 0.92
    off_ok = m3_res["off_diagonal_mean"] <= 0.05
    ctrl_ok = max_ctrl <= 0.05
    sp_ok = 0.90 <= post_sp <= 1.10

    suffix_2x2, _ = fa5.run_suffix_cue_2x2(model, tok, st_data, fr_model, eos_id, device)
    ns_pass_cnt = int(suffix_2x2["by_mode"]["NUMBERED_STEPS"]["suffix_plus_vector"]["n_pass"])
    tot_pass_cnt = int(suffix_2x2["totals"]["suffix_plus_vector"]["n_pass"])
    ns_ok = ns_pass_cnt >= 5
    tot_ok = tot_pass_cnt >= 16
    suffix_pass_13a = bool(ns_ok and tot_ok)

    gate2_pass = bool(diag_ok and off_ok and ctrl_ok and sp_ok and suffix_pass_13a)
    det = {
        "diag_mean": round(m3_res["diagonal_mean"], 4),
        "diag_ok_ge_92": diag_ok,
        "off_diag_ok_le_5": off_ok,
        "max_control": round(max_ctrl, 4),
        "controls_ok_le_5": ctrl_ok,
        "post_sum_p_ok": sp_ok,
        "suffix_ns_count": ns_pass_cnt,
        "suffix_ns_ok_ge_5": ns_ok,
        "suffix_total_count": tot_pass_cnt,
        "suffix_total_ok_ge_16": tot_ok,
        "suffix_2x2_pass": suffix_pass_13a,
    }
    print(
        f"  M3 6x6 Neutral: DiagMean={m3_res['diagonal_mean']*100:.2f}% (>=92%), "
        f"OffDiag={m3_res['off_diagonal_mean']*100:.2f}%, MaxCtrl={max_ctrl*100:.2f}%, PostSumP={post_sp:.4f}"
    )
    print("  Per-mode diagonal: " + " | ".join(f"{m}={m3_res['diagonal_per_mode'][m]*100:.1f}%" for m in STEERING_MODES))
    print(
        f"  Sec 5 Suffix-Cue 2x2: NS={ns_pass_cnt}/6 (>=5/6), Tot={tot_pass_cnt}/18 (>=16/18) "
        f"-> [GATE 2]: {'PASS' if gate2_pass else 'FAIL'}"
    )
    return m3_res, suffix_2x2, gate2_pass, det


# ==============================================================================
# GATE 4 — NATIVE RESIDENT TURN-2 STEERING HYGIENE (AUDIT 2 EXACT PROTOCOL, n=180)
# ==============================================================================

@torch.no_grad()
def run_gate4_resident_steering(
    model: UnifiedLoopS2LM,
    tok,
    st_data: dict,
    fr_model: dict,
    eos_id: int,
    device: torch.device,
    n_prompts: int = 30,
    max_new_tokens: int = 64,
) -> tuple[dict, bool, dict]:
    """Exact Audit 2 protocol comparing resident (0.00 ms) vs compact_replay reference (n=180)."""
    print(f"\n[GATE 4 / Sec 6] Native Resident Turn-2 Steering Hygiene (n={n_prompts*6}, resident vs compact_replay) ...")
    model.eval()
    t0 = time.time()
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    arms = ("resident", "compact_replay")

    test_prompts = st_data["test_prompts"]
    assert len(test_prompts) >= 50 + n_prompts
    t1_ids_list = [tok.encode(test_prompts[i]["prompt"], add_special_tokens=False)[-128:] for i in range(n_prompts)]
    t2_ids_list = [tok.encode(test_prompts[50 + i]["prompt"], add_special_tokens=False)[-128:] for i in range(n_prompts)]
    sep_ids = tok.encode("\n\n", add_special_tokens=False)

    e_t1_list = [emb_layer(torch.tensor(ids, dtype=torch.long, device=device)) for ids in t1_ids_list]
    e_sep_t2_list = [emb_layer(torch.tensor(sep_ids + ids, dtype=torch.long, device=device)) for ids in t2_ids_list]

    r_by_mode: dict[str, torch.Tensor] = {}
    for mode in STEERING_MODES:
        d_ids = [tok.encode(d, add_special_tokens=False)[:64] for d in st_data["desc_eval"][mode]]
        r_by_mode[mode] = model.reinject_vec(model.encode_option_texts_ids(d_ids, eos_id, device))

    # Step 1: Fixed Turn-1 generation shared identically across both arms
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

    # Warm up Batch-1 paths
    with model.use_adapter_mode("ctx"):
        for wi in range(6):
            wm = STEERING_MODES[wi]
            e_t1g_w = emb_layer(torch.tensor(t1_gen_by_mode[wm][0], dtype=torch.long, device=device)) if t1_gen_by_mode[wm][0] else torch.empty((0, model.d), dtype=w_dtype, device=device)
            p1_w = torch.cat([e_t1_list[0], r_by_mode[wm][0].to(w_dtype).unsqueeze(0), e_t1g_w], dim=0).unsqueeze(0)
            _ = model.base.model(inputs_embeds=p1_w, use_cache=True)
        torch.cuda.synchronize(device)

    b1_metrics = {
        arm: {
            "eos_rank": [], "s2_eos_delta": [], "raw_eos_delta": [], "state_update_ms": [], "t2_prefill_ms": [],
            "by_mode": {m: {"eos_rank": [], "s2_eos_delta": [], "state_update_ms": [], "t2_prefill_ms": []} for m in STEERING_MODES},
        }
        for arm in arms
    }
    sanity_res_full_cos, sanity_res_full_ft = [], []
    b1_sanity_lg0: dict[tuple[str, str, int], torch.Tensor] = {}

    with model.use_adapter_mode("ctx"):
        for mode in STEERING_MODES:
            for pi in range(n_prompts):
                e_p = e_t1_list[pi]
                e_r = r_by_mode[mode][pi % 4].to(w_dtype).unsqueeze(0)
                g_ids = t1_gen_by_mode[mode][pi]
                e_g = emb_layer(torch.tensor(g_ids, dtype=torch.long, device=device)) if len(g_ids) > 0 else torch.empty((0, model.d), dtype=w_dtype, device=device)
                e_t2 = e_sep_t2_list[pi]
                L_p, L_g, L_2 = int(e_p.shape[0]), int(e_g.shape[0]), int(e_t2.shape[0])
                L_1 = L_p + 1 + L_g

                seq_t1 = torch.cat([e_p, e_r, e_g], dim=0).unsqueeze(0)
                out_t1 = model.base.model(
                    inputs_embeds=seq_t1,
                    attention_mask=torch.ones((1, L_1), dtype=torch.long, device=device),
                    position_ids=torch.arange(L_1, dtype=torch.long, device=device).unsqueeze(0),
                    use_cache=True,
                )
                caches = {a: s468._clone_cache(out_t1.past_key_values) for a in arms}
                e_t2_b = e_t2.unsqueeze(0)
                e_g_b = e_g.unsqueeze(0)

                step0_by_arm = {}
                for arm in arms:
                    past_a = caches[arm]
                    torch.cuda.synchronize(device)
                    t_su0 = time.perf_counter()
                    if arm == "resident":
                        mask_in = torch.ones((1, L_1 + L_2), dtype=torch.long, device=device)
                        pos_in = torch.arange(L_1, L_1 + L_2, dtype=torch.long, device=device).unsqueeze(0)
                    else:  # compact_replay
                        past_a.crop(-(1 + L_g))
                        if L_g > 0:
                            out_g = model.base.model(
                                inputs_embeds=e_g_b,
                                attention_mask=torch.ones((1, L_p + L_g), dtype=torch.long, device=device),
                                position_ids=torch.arange(L_p, L_p + L_g, dtype=torch.long, device=device).unsqueeze(0),
                                past_key_values=past_a, use_cache=True,
                            )
                            past_a = out_g.past_key_values
                        mask_in = torch.ones((1, L_p + L_g + L_2), dtype=torch.long, device=device)
                        pos_in = torch.arange(L_p + L_g, L_p + L_g + L_2, dtype=torch.long, device=device).unsqueeze(0)
                    torch.cuda.synchronize(device)
                    su_ms = 0.0 if arm == "resident" else (time.perf_counter() - t_su0) * 1000.0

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
                    step0_by_arm[arm] = {
                        "lg0": lg0, "eos_raw": eos_raw, "eos_s2": eos_s2, "eos_rank": eos_rank,
                        "su_ms": su_ms, "pf_ms": pf_ms,
                    }
                    if pi < 2:
                        b1_sanity_lg0[(arm, mode, pi)] = lg0.detach().cpu()

                if pi < 2:
                    seq_full = torch.cat([e_p, e_r, e_g, e_t2], dim=0).unsqueeze(0)
                    q_full = model.base.model(
                        inputs_embeds=seq_full,
                        position_ids=torch.arange(L_1 + L_2, dtype=torch.long, device=device).unsqueeze(0),
                        use_cache=False,
                    ).last_hidden_state[:, -1, :]
                    lg_full = F.linear(q_full, model.w_vocab).float()[0]
                    lg_res = step0_by_arm["resident"]["lg0"]
                    sanity_res_full_cos.append(float(F.cosine_similarity(lg_res.unsqueeze(0), lg_full.unsqueeze(0)).item()))
                    sanity_res_full_ft.append(int(int(lg_res.argmax().item()) == int(lg_full.argmax().item())))

                ref_res = step0_by_arm["resident"]
                for arm in arms:
                    st = step0_by_arm[arm]
                    d_s2 = st["eos_s2"] - ref_res["eos_s2"]
                    d_raw = st["eos_raw"] - ref_res["eos_raw"]
                    bm = b1_metrics[arm]
                    bm["eos_rank"].append(st["eos_rank"])
                    bm["s2_eos_delta"].append(d_s2)
                    bm["raw_eos_delta"].append(d_raw)
                    bm["state_update_ms"].append(st["su_ms"])
                    bm["t2_prefill_ms"].append(st["pf_ms"])
                    bmm = bm["by_mode"][mode]
                    bmm["eos_rank"].append(st["eos_rank"])
                    bmm["s2_eos_delta"].append(d_s2)
                    bmm["state_update_ms"].append(st["su_ms"])
                    bmm["t2_prefill_ms"].append(st["pf_ms"])

    assert float(np.mean(sanity_res_full_cos)) >= 0.9999
    assert float(np.mean(sanity_res_full_ft)) >= 0.98

    # Step 2: Batched full 180-episode Turn-2 greedy decode (batch_size=30/mode) + cross-check step-0 vs Batch-1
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
            gens, lg0_b = s468._run_batched_arm_turn2(
                model, arm, e_t1_list, r_list, e_t1g_list, e_sep_t2_list, eos_id, device, max_new_tokens=max_new_tokens
            )
            for pi in range(2):
                batch_vs_b1_cos.append(
                    float(F.cosine_similarity(lg0_b[pi].unsqueeze(0), b1_sanity_lg0[(arm, mode, pi)].unsqueeze(0)).item())
                )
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

    assert float(np.mean(batch_vs_b1_cos)) >= 0.9999

    arms_out = {}
    for arm in arms:
        ar = arm_rollouts[arm]
        bm = b1_metrics[arm]
        arms_out[arm] = {
            "overall": {
                "n": n_prompts * len(STEERING_MODES),
                "eos_rank_median": float(np.median(bm["eos_rank"])),
                "s2_eos_logit_delta_vs_res": round(float(np.mean(bm["s2_eos_delta"])), 4),
                "raw_eos_logit_delta_vs_res": round(float(np.mean(bm["raw_eos_delta"])), 4),
                "empty_eos_rate": round(float(np.mean(ar["all_empty"])), 4),
                "empty_eos_count": int(sum(ar["all_empty"])),
                "mean_len_tok": round(float(np.mean(ar["all_lens"])), 2),
                "mode_bleed_all": round(float(np.mean(ar["all_bleed"])), 4),
                "mode_bleed_all_count": int(sum(ar["all_bleed"])),
                "mode_bleed_nonempty": round(float(np.mean(ar["all_ne_bleed"])) if ar["all_ne_bleed"] else 0.0, 4),
                "off_mode_bleed": round(float(np.mean(ar["all_off"])), 4),
                "state_update_ms_mean": round(float(np.mean(bm["state_update_ms"])), 3),
                "t2_prefill_ms_mean": round(float(np.mean(bm["t2_prefill_ms"])), 3),
            },
            "per_mode": ar["per_mode"],
        }

    res_ov = arms_out["resident"]["overall"]
    cmp_ov = arms_out["compact_replay"]["overall"]
    gate4_det = {
        "resident_empty_eos_le_2pct": res_ov["empty_eos_rate"] <= 0.02,
        "resident_bleed_all_le_2pct": res_ov["mode_bleed_all"] <= 0.02,
        "resident_bleed_nonempty_le_2pct": res_ov["mode_bleed_nonempty"] <= 0.02,
        "resident_mean_len_ge_25": res_ov["mean_len_tok"] >= 25.0,
    }
    gate4_pass = bool(all(gate4_det.values()))

    print(
        f"  T1 fixed steering pass (mean={np.mean(list(t1_pass_by_mode.values()))*100:.1f}%): "
        + " | ".join(f"{m[:3]}={t1_pass_by_mode[m]*100:.0f}%" for m in STEERING_MODES)
    )
    print(
        f"  resident       : empty={res_ov['empty_eos_rate']*100:5.2f}% ({res_ov['empty_eos_count']}/{res_ov['n']}) | "
        f"bleed(all/ne)={res_ov['mode_bleed_all']*100:5.2f}/{res_ov['mode_bleed_nonempty']*100:5.2f}% | "
        f"len={res_ov['mean_len_tok']:.1f} tok | su={res_ov['state_update_ms_mean']:.2f}ms"
    )
    print(
        f"  compact_replay : empty={cmp_ov['empty_eos_rate']*100:5.2f}% ({cmp_ov['empty_eos_count']}/{cmp_ov['n']}) | "
        f"bleed(all/ne)={cmp_ov['mode_bleed_all']*100:5.2f}/{cmp_ov['mode_bleed_nonempty']*100:5.2f}% | "
        f"len={cmp_ov['mean_len_tok']:.1f} tok | su={cmp_ov['state_update_ms_mean']:.2f}ms"
    )
    print(f"  [GATE 4 / Resident Steering]: {'PASS' if gate4_pass else 'FAIL'}")

    res = {
        "n_episodes_per_arm": n_prompts * len(STEERING_MODES),
        "max_new_tokens": max_new_tokens,
        "t1_fixed_pass_by_mode": {m: round(v, 4) for m, v in t1_pass_by_mode.items()},
        "sanity_checks": {
            "resident_vs_full_cos_n12": round(float(np.mean(sanity_res_full_cos)), 6),
            "resident_vs_full_first_tok_n12": round(float(np.mean(sanity_res_full_ft)), 4),
            "batched_vs_b1_cos_n24": round(float(np.mean(batch_vs_b1_cos)), 6),
        },
        "arms": arms_out,
        "samples_prompt0": samples_p0,
        "seconds": round(time.time() - t0, 1),
    }
    return res, gate4_pass, gate4_det


# ==============================================================================
# GATE 5 — NATIVE RESIDENT TURN-2 TOOL-RETURN SYNTHESIS (n=100 UNSEEN TOOLS)
# ==============================================================================

@torch.no_grad()
def run_gate5_resident_tool_return(
    model: UnifiedLoopS2LM,
    tok,
    gl_data: dict,
    mt_data: dict,
    eos_id: int,
    device: torch.device,
    tau_tool: float,
    delta_done: float,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    n_episodes: int = 100,
    max_new_tokens: int = 128,
) -> tuple[dict, bool, dict]:
    """End-to-end closed-loop L1+L2 Turn-1 -> resident <tool_response> -> post-response NULL -> Turn-2 prose."""
    print(f"\n[GATE 5 / Tool-Return] Native Resident Turn-2 Tool-Return Synthesis (n={n_episodes} unseen test tools, ZERO replay) ...")
    model.eval()
    t0 = time.time()
    rng = np.random.default_rng(SEEDS["gate5_tool_mt"])

    test_tools = gl_data["tools"]["test"]
    test_ifaces = gl_data["interfaces"]["test"]
    mt_test = list(mt_data["examples"]["test"])
    assert len(mt_test) >= n_episodes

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
    test_pair_map, e_done = e12v6.precompute_param_option_bank(model, test_ifaces, tok, eos_id, device)

    sel_idx = rng.choice(len(mt_test), size=n_episodes, replace=False)
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype

    records = []
    kv_equiv_cos, kv_equiv_ft = [], []
    post_max_lgs, post_true_lgs = [], []

    for ep_i, idx in enumerate(sel_idx):
        ex = mt_test[int(idx)]
        tid = int(ex["tool_id"])
        pos_iid = int(ex["interface_id"])
        fam = tool_fam[tid]

        dist_iids = fa5._sample_family_disjoint_distractors(
            rng, test_tools, tool_fam, all_fam_tids, tid_exclude=tid, fam_exclude=fam, n_hard=7, total_need=15
        )
        cands = [pos_iid] + dist_iids
        perm = rng.permutation(16).tolist()
        cands = [cands[k] for k in perm]
        true_slot = cands.index(pos_iid)
        menu_vecs = all_iface_vecs[torch.tensor(cands, device=device)].unsqueeze(0)  # (1, 16, d)

        p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
        ids_t = torch.tensor([p_ids], dtype=torch.long, device=device)

        # Turn-1 Stage 1: Context prefill + Level-1 M=16 routing
        with model.use_adapter_mode("ctx"):
            out_p = model.base.model(input_ids=ids_t, use_cache=True)
            past_p = out_p.past_key_values
            q1 = out_p.last_hidden_state[:, -1, :]
            lg1 = model.score_options(q1, menu_vecs)[0]
            t1_abstain = float(lg1.max().item()) <= tau_tool
            m_star = -1 if t1_abstain else int(lg1.argmax().item())

        t1_route_ok = (not t1_abstain) and (m_star == true_slot)
        if t1_abstain:
            records.append({
                "ep": ep_i,
                "tool": ex["tool_name"],
                "prompt": ex["prompt"],
                "tool_response_str": ex["tool_response_str"],
                "gold_t2_answer": ex["t2_assistant_answer"],
                "has_checkable_leaves": bool(ex["has_checkable_leaves"]),
                "t1_fired": False,
                "t1_route_ok": False,
                "t1_valid_json": False,
                "t1_json": "",
                "post_refire": None,
                "post_max_lg": None,
                "t2_empty_eos": None,
                "t2_raw_json_echo": None,
                "t2_grounded": False,
                "t2_ground_evidence": "",
                "t2_len_tok": 0,
                "t2_answer": "",
            })
            continue

        chosen_iid = cands[m_star]
        chosen_iface = test_ifaces[chosen_iid]
        e_p = e12v6.get_iface_param_vecs(chosen_iface, test_pair_map, model.d, device)

        # Turn-1 Stage 2: Level-2 zero-text decode returning LIVE resident KV cache (0.00 ms state-update!)
        dec = decode_level2_kv_ext(
            model, p_ids, r_iface_vecs[chosen_iid], e_p, e_done, list(chosen_iface["param_keys"]),
            tok, eos_id, device, open_brace_ids, comma_sep_ids,
            delta_done=delta_done, max_new_tokens=max_new_tokens, past_ctx=past_p, return_kv=True,
        )
        t1_obj = parse_strict_json_object(dec["json_str"])
        t1_valid_json = t1_obj is not None

        # Turn-2: Append exact canonical <tool_response> block onto LIVE resident KV cache (R_in untouched!)
        resp_block_ids = encode_tool_response_block_ids(tok, ex["tool_response_str"])
        e_resp = emb_layer(torch.tensor(resp_block_ids, dtype=torch.long, device=device)).unsqueeze(0)
        L_resp = int(e_resp.shape[1])
        past = dec["past"]
        cur_pos = int(dec["cur_pos"])
        assert past.get_seq_length() == cur_pos == (len(p_ids) + 1 + len(dec["t1_json_tok_ids"])), (
            f"KV cache length mismatch before tool_response: cache={past.get_seq_length()} cur_pos={cur_pos}"
        )

        with model.use_adapter_mode("ctx"):
            pos_resp = torch.arange(cur_pos, cur_pos + L_resp, dtype=torch.long, device=device).unsqueeze(0)
            out_resp = model.base.model(
                inputs_embeds=e_resp, position_ids=pos_resp, past_key_values=past, use_cache=True
            )
            past = out_resp.past_key_values
            q_post = out_resp.last_hidden_state[:, -1, :]
            cur_pos += L_resp

            # Exact KV-cache vs full-forward sanity verification on first 10 valid Turn-1 episodes
            if t1_valid_json and len(kv_equiv_cos) < 10:
                seq_full = torch.cat([
                    emb_layer(torch.tensor(p_ids, dtype=torch.long, device=device)),
                    r_iface_vecs[chosen_iid].to(w_dtype).unsqueeze(0),
                    emb_layer(torch.tensor(dec["t1_json_tok_ids"] + resp_block_ids, dtype=torch.long, device=device)),
                ], dim=0).unsqueeze(0)
                q_full = model.base.model(
                    inputs_embeds=seq_full,
                    position_ids=torch.arange(int(seq_full.shape[1]), dtype=torch.long, device=device).unsqueeze(0),
                    use_cache=False,
                ).last_hidden_state[:, -1, :]
                lg_inc = F.linear(q_post, model.w_vocab).float()[0]
                lg_ful = F.linear(q_full, model.w_vocab).float()[0]
                kv_equiv_cos.append(float(F.cosine_similarity(lg_inc.unsqueeze(0), lg_ful.unsqueeze(0)).item()))
                kv_equiv_ft.append(int(int(lg_inc.argmax().item()) == int(lg_ful.argmax().item())))

            # Post-response M=16 tool-menu NULL routing score (menu contains true e_tool!)
            lg_post = model.score_options(q_post, menu_vecs)[0]
            post_max_lg = float(lg_post.max().item())
            post_true_lg = float(lg_post[true_slot].item())
            post_refire = post_max_lg > tau_tool

            # Greedy decode Turn-2 grounded prose answer (max_new_tokens=128)
            t2_ids: list[int] = []
            q_cur = q_post[0]
            for _step in range(max_new_tokens):
                nxt = int(F.linear(q_cur, model.w_vocab).argmax(dim=-1).item())
                if nxt == eos_id:
                    break
                t2_ids.append(nxt)
                nxt_emb = emb_layer(torch.tensor([[nxt]], dtype=torch.long, device=device))
                out_s = model.base.model(
                    inputs_embeds=nxt_emb,
                    position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=device),
                    past_key_values=past, use_cache=True,
                )
                past = out_s.past_key_values
                q_cur = out_s.last_hidden_state[0, -1]
                cur_pos += 1

        t2_txt = tok.decode(t2_ids, skip_special_tokens=True).strip()
        t2_empty = (len(t2_ids) == 0) or (len(t2_txt) == 0)
        t2_json_echo = t2_txt.startswith("{") or (parse_tool_json(t2_txt) is not None)
        gnd = check_payload_grounding(ex["tool_response_json"], t2_txt)

        if t1_valid_json:
            post_max_lgs.append(post_max_lg)
            post_true_lgs.append(post_true_lg)

        records.append({
            "ep": ep_i,
            "tool": ex["tool_name"],
            "chosen_tool": chosen_iface["name"],
            "prompt": ex["prompt"],
            "tool_response_str": ex["tool_response_str"],
            "gold_t2_answer": ex["t2_assistant_answer"],
            "has_checkable_leaves": bool(gnd["has_checkable_leaves"]),
            "t1_fired": True,
            "t1_route_ok": t1_route_ok,
            "t1_valid_json": t1_valid_json,
            "t1_json": dec["json_str"],
            "post_refire": post_refire,
            "post_max_lg": round(post_max_lg, 4),
            "post_true_tool_lg": round(post_true_lg, 4),
            "t2_empty_eos": t2_empty,
            "t2_raw_json_echo": t2_json_echo,
            "t2_grounded": bool(gnd["grounded"]),
            "t2_ground_evidence": gnd["evidence"],
            "t2_len_tok": len(t2_ids),
            "t2_answer": t2_txt,
        })

    if kv_equiv_cos:
        assert float(np.mean(kv_equiv_cos)) >= 0.999, f"Gate 5 KV equiv cos failed: {np.mean(kv_equiv_cos):.6f}"
        assert float(np.mean(kv_equiv_ft)) >= 0.90, f"Gate 5 KV equiv first-tok failed: {np.mean(kv_equiv_ft):.4f}"

    def summarize_subset(sub: list[dict], unconditional_den: int | None = None) -> dict:
        n = len(sub)
        den = unconditional_den if unconditional_den is not None else max(1, n)
        fired_sub = [r for r in sub if r["t1_fired"]]
        n_emp = sum(1 for r in fired_sub if r["t2_empty_eos"])
        n_ref = sum(1 for r in fired_sub if r["post_refire"])
        n_echo = sum(1 for r in fired_sub if r["t2_raw_json_echo"])
        chk_sub = [r for r in sub if r["has_checkable_leaves"]]
        n_gnd = sum(1 for r in chk_sub if r["t1_fired"] and r["t2_grounded"])
        gnd_den = len(chk_sub) if unconditional_den is not None else max(1, len(chk_sub))
        return {
            "n": n,
            "empty_eos_count": n_emp,
            "empty_eos_rate": round(n_emp / den, 4),
            "post_refire_count": n_ref,
            "post_refire_rate": round(n_ref / den, 4),
            "raw_json_echo_count": n_echo,
            "raw_json_echo_rate": round(n_echo / den, 4),
            "checkable_leaves_n": len(chk_sub),
            "payload_grounded_count": n_gnd,
            "payload_grounding_rate": round(n_gnd / max(1, gnd_den), 4),
            "mean_t2_len_tok": round(float(np.mean([r["t2_len_tok"] for r in fired_sub])) if fired_sub else 0.0, 2),
        }

    valid_t1 = [r for r in records if r["t1_fired"] and r["t1_valid_json"]]
    valid_and_routed_t1 = [r for r in valid_t1 if r["t1_route_ok"]]

    m_valid_t1 = summarize_subset(valid_t1)
    m_valid_routed = summarize_subset(valid_and_routed_t1)
    m_uncond = summarize_subset(records, unconditional_den=n_episodes)

    gate5_det = {
        "n_valid_t1_calls": len(valid_t1),
        "empty_eos_le_2pct": m_valid_t1["empty_eos_rate"] <= 0.02,
        "post_refire_le_5pct": m_valid_t1["post_refire_rate"] <= 0.05,
        "raw_json_echo_le_3pct": m_valid_t1["raw_json_echo_rate"] <= 0.03,
        "payload_grounding_ge_80pct": m_valid_t1["payload_grounding_rate"] >= 0.80,
    }
    gate5_pass = bool(
        len(valid_t1) > 0
        and gate5_det["empty_eos_le_2pct"]
        and gate5_det["post_refire_le_5pct"]
        and gate5_det["raw_json_echo_le_3pct"]
        and gate5_det["payload_grounding_ge_80pct"]
    )

    sample_successes = [
        r for r in valid_and_routed_t1
        if (not r["t2_empty_eos"]) and (not r["post_refire"]) and (not r["t2_raw_json_echo"]) and r["t2_grounded"]
    ][:5]
    sample_failures = [
        r for r in records
        if (not r["t1_valid_json"]) or r["t2_empty_eos"] or r["post_refire"] or r["t2_raw_json_echo"] or (r["has_checkable_leaves"] and not r["t2_grounded"])
    ][:15]

    print(
        f"  Turn-1 Closed-Loop (n={n_episodes}): fired={sum(r['t1_fired'] for r in records)}/100, "
        f"valid_json={len(valid_t1)}/100, routed+valid={len(valid_and_routed_t1)}/100"
    )
    print(
        f"  Turn-2 Resident (valid T1, n={len(valid_t1)}): "
        f"empty={m_valid_t1['empty_eos_rate']*100:.2f}% (<=2%) | "
        f"post_refire={m_valid_t1['post_refire_rate']*100:.2f}% (<=5%) | "
        f"json_echo={m_valid_t1['raw_json_echo_rate']*100:.2f}% (<=3%) | "
        f"grounded={m_valid_t1['payload_grounding_rate']*100:.2f}% ({m_valid_t1['payload_grounded_count']}/{m_valid_t1['checkable_leaves_n']}, >=80%) | "
        f"len={m_valid_t1['mean_t2_len_tok']:.1f} tok"
    )
    print(
        f"  Turn-2 Resident (unconditional /100): "
        f"grounded={m_uncond['payload_grounding_rate']*100:.2f}% ({m_uncond['payload_grounded_count']}/{m_uncond['checkable_leaves_n']}) | "
        f"KV equiv (n={len(kv_equiv_cos)}): cos={float(np.mean(kv_equiv_cos)):.6f}, ft={float(np.mean(kv_equiv_ft))*100:.1f}% "
        f"-> [GATE 5]: {'PASS' if gate5_pass else 'FAIL'}"
    )

    res = {
        "n_episodes": n_episodes,
        "max_new_tokens": max_new_tokens,
        "t1_fired_count": int(sum(r["t1_fired"] for r in records)),
        "t1_route_ok_count": int(sum(r["t1_route_ok"] for r in records)),
        "t1_valid_json_count": len(valid_t1),
        "t1_valid_and_routed_count": len(valid_and_routed_t1),
        "kv_equiv_sanity_n10": {
            "n": len(kv_equiv_cos),
            "logit_cos_mean": round(float(np.mean(kv_equiv_cos)), 6) if kv_equiv_cos else 0.0,
            "first_tok_match_rate": round(float(np.mean(kv_equiv_ft)), 4) if kv_equiv_ft else 0.0,
        },
        "post_response_logits_valid_t1": {
            "max_menu_lg": summarize_dist(np.array(post_max_lgs)) if post_max_lgs else {},
            "true_tool_lg": summarize_dist(np.array(post_true_lgs)) if post_true_lgs else {},
        },
        "valid_t1_metrics": m_valid_t1,
        "valid_and_routed_t1_metrics": m_valid_routed,
        "unconditional_100_metrics": m_uncond,
        "sample_successes": sample_successes,
        "sample_failures": sample_failures,
        "seconds": round(time.time() - t0, 1),
    }
    return res, gate5_pass, gate5_det


# ==============================================================================
# DESCRIPTIVE AUDIT 2 — MERGED-ctx BATCH-1 LATENCY + CLEAN SERVING VRAM + T2 LATENCY
# ==============================================================================

@torch.no_grad()
def run_desc_sec8_merged_13a(
    ctx_merged: MergedCtxServer,
    all_iface_vecs: torch.Tensor,
    iface_param_bank: list[torch.Tensor],
    e_done: torch.Tensor,
    pack: dict,
    mt_test: list[dict],
    gl_data: dict,
    tok,
    eos_id: int,
    device: torch.device,
    tau_tool: float,
    delta_done: float,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    n_warmup: int = 25,
    n_timed: int = 100,
    max_new_tokens: int = 128,
) -> dict:
    """Time pure serving-only MergedCtxServer (unmerged model ALREADY freed in main!) for Turn-1 L2 & resident Turn-2."""
    print(f"\n[DESCRIPTIVE 2 / Sec 8] Merged-ctx Serving-Only Latency (M=16, n={n_timed} T1 + n=25 resident T2) ...")
    t0 = time.time()
    serving_static_mb = torch.cuda.memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0

    turns_m16 = pack["turns_by_M"][16][:n_warmup] + pack["turns_by_M"][16][50 : 50 + n_timed]
    test_ifaces = pack["test_ifaces"]
    emb_layer = ctx_merged.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    e_open = emb_layer(torch.tensor(open_brace_ids, dtype=torch.long, device=device))
    comma_emb = emb_layer(torch.tensor(comma_sep_ids, dtype=torch.long, device=device)).unsqueeze(0)
    L_comma = int(comma_emb.shape[1])

    m_vecs_list = [
        all_iface_vecs[torch.tensor(trn["cands"], dtype=torch.long, device=device)].unsqueeze(0)
        for trn in turns_m16
    ]

    s2_ms, s3_l2_menu_ms, s3_val_ms, s4_val_ms, e2e_ms = [], [], [], [], []
    hops_list, val_toks_list, user_toks_list = [], [], []
    n_top1 = n_valid = n_t_sub_c = n_exact = 0

    for i, trn in enumerate(turns_m16):
        ids_t = trn["ids_t"]
        m_vecs = m_vecs_list[i]
        L_p = trn["n_user_tok"]

        torch.cuda.synchronize(device)
        t2_0 = time.perf_counter()
        out_ctx = ctx_merged.base.model(input_ids=ids_t, use_cache=True)
        past = out_ctx.past_key_values
        q = out_ctx.last_hidden_state[:, -1, :]
        lg1 = ctx_merged.score_options(q, m_vecs)[0]
        m_star = int(lg1.argmax().item())
        torch.cuda.synchronize(device)
        el_s2 = (time.perf_counter() - t2_0) * 1000.0

        chosen_iid = trn["cands"][m_star]
        iface = test_ifaces[chosen_iid]
        schema_keys = list(iface["param_keys"])
        K = len(schema_keys)

        el_l2_menu = 0.0
        el_val_dec = 0.0
        n_hops = 0
        n_vtok = 0
        filled_parts: list[str] = []

        if K > 0:
            e_p = iface_param_bank[chosen_iid]
            e_bank = torch.cat([e_p, e_done.unsqueeze(0)], dim=0)
            done_idx = K

            torch.cuda.synchronize(device)
            tm0 = time.perf_counter()
            r_tool = ctx_merged.reinject_vec(m_vecs[0, m_star])
            init_slots = torch.cat([r_tool.to(w_dtype).unsqueeze(0), e_open], dim=0).unsqueeze(0)
            L_init = int(init_slots.shape[1])
            out_init = ctx_merged.base.model(
                inputs_embeds=init_slots,
                position_ids=torch.arange(L_p, L_p + L_init, dtype=torch.long, device=device).unsqueeze(0),
                past_key_values=past, use_cache=True,
            )
            past = out_init.past_key_values
            q_cut = out_init.last_hidden_state[:, -1, :]
            cur_pos = L_p + L_init
            torch.cuda.synchronize(device)
            el_l2_menu += (time.perf_counter() - tm0) * 1000.0

            rem = list(range(K))
            for _ in range(min(8, K)):
                if not rem:
                    break
                torch.cuda.synchronize(device)
                tm1 = time.perf_counter()
                cand_idx = rem + [done_idx]
                e_cand = e_bank[torch.tensor(cand_idx, dtype=torch.long, device=device)].unsqueeze(0)
                lg2 = ctx_merged.score_options(q_cut, e_cand)[0].clone()
                lg2[-1] = lg2[-1] + float(delta_done)
                win_pos = int(lg2.argmax().item())
                win_idx = cand_idx[win_pos]
                n_hops += 1
                if win_idx == done_idx:
                    torch.cuda.synchronize(device)
                    el_l2_menu += (time.perf_counter() - tm1) * 1000.0
                    break

                win_key = schema_keys[win_idx]
                rem.remove(win_idx)
                k_ids = key_prefix_ids(tok, win_key)
                k_emb = emb_layer(torch.tensor(k_ids, dtype=torch.long, device=device)).unsqueeze(0)
                L_k = int(k_emb.shape[1])
                out_k = ctx_merged.base.model(
                    inputs_embeds=k_emb,
                    position_ids=torch.arange(cur_pos, cur_pos + L_k, dtype=torch.long, device=device).unsqueeze(0),
                    past_key_values=past, use_cache=True,
                )
                past = out_k.past_key_values
                h_v = out_k.last_hidden_state[:, -1:, :]
                cur_pos += L_k
                torch.cuda.synchronize(device)
                el_l2_menu += (time.perf_counter() - tm1) * 1000.0

                torch.cuda.synchronize(device)
                tv0 = time.perf_counter()
                val_ids = []
                budget = max(0, max_new_tokens - n_vtok)
                for _ in range(budget):
                    nxt = int(F.linear(h_v, ctx_merged.w_vocab).argmax(dim=-1).item())
                    if nxt == eos_id:
                        break
                    val_ids.append(nxt)
                    n_vtok += 1
                    nxt_emb = emb_layer(torch.tensor([[nxt]], dtype=torch.long, device=device))
                    out_s = ctx_merged.base.model(
                        inputs_embeds=nxt_emb,
                        position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=device),
                        past_key_values=past, use_cache=True,
                    )
                    past = out_s.past_key_values
                    h_v = out_s.last_hidden_state[:, -1:, :]
                    cur_pos += 1
                torch.cuda.synchronize(device)
                el_val_dec += (time.perf_counter() - tv0) * 1000.0

                val_str = tok.decode(val_ids, skip_special_tokens=True).strip()
                filled_parts.append(f"{json.dumps(win_key)}: {val_str}")
                if n_vtok >= max_new_tokens or not rem:
                    break

                torch.cuda.synchronize(device)
                tm2 = time.perf_counter()
                out_c = ctx_merged.base.model(
                    inputs_embeds=comma_emb,
                    position_ids=torch.arange(cur_pos, cur_pos + L_comma, dtype=torch.long, device=device).unsqueeze(0),
                    past_key_values=past, use_cache=True,
                )
                past = out_c.past_key_values
                q_cut = out_c.last_hidden_state[:, -1, :]
                cur_pos += L_comma
                torch.cuda.synchronize(device)
                el_l2_menu += (time.perf_counter() - tm2) * 1000.0

        t4v0 = time.perf_counter()
        gen_txt = "{" + ", ".join(filled_parts) + "}"
        pred_obj = parse_strict_json_object(gen_txt)
        valid_j = pred_obj is not None
        _ = valid_j and (set(pred_obj.keys()) <= set(schema_keys))
        el_s4v = (time.perf_counter() - t4v0) * 1000.0

        if i >= n_warmup:
            s2_ms.append(el_s2)
            s3_l2_menu_ms.append(el_l2_menu)
            s3_val_ms.append(el_val_dec)
            s4_val_ms.append(el_s4v)
            e2e_ms.append(el_s2 + el_l2_menu + el_val_dec + el_s4v)
            hops_list.append(n_hops)
            val_toks_list.append(n_vtok)
            user_toks_list.append(L_p)

            top1_hit = m_star == trn["true_slot"]
            n_top1 += int(top1_hit)
            n_valid += int(valid_j)
            n_t_sub_c += int(top1_hit and valid_j and (set(pred_obj.keys()) <= trn["true_schema"]))
            n_exact += int(top1_hit and valid_j and (set(pred_obj.keys()) == trn["gold_keys"]))

    # Resident Turn-2 tool-return merged-ctx latency (5 warmup + 25 timed episodes, 0.00 ms state-update!)
    t2_prefill_ms, t2_route_ms, t2_dec_ms, t2_toks = [], [], [], []
    test_tools = gl_data["tools"]["test"]
    tool_fam = [int(t["family_id"]) for t in test_tools]
    fam_to_def_tid = {}
    for tid, f in enumerate(tool_fam):
        fam_to_def_tid.setdefault(f, tid)
    all_fam_tids = list(fam_to_def_tid.values())
    rng_t2 = np.random.default_rng(SEEDS["sec8_latency_turns"] + 99)

    for j in range(30):
        ex = mt_test[j]
        tid = int(ex["tool_id"])
        pos_iid = int(ex["interface_id"])
        dist_iids = fa5._sample_family_disjoint_distractors(
            rng_t2, test_tools, tool_fam, all_fam_tids, tid_exclude=tid, fam_exclude=tool_fam[tid], n_hard=7, total_need=15
        )
        m_vecs = all_iface_vecs[torch.tensor([pos_iid] + dist_iids, dtype=torch.long, device=device)].unsqueeze(0)
        p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
        r_tool = ctx_merged.reinject_vec(all_iface_vecs[pos_iid])
        dec = decode_level2_kv_ext(
            ctx_merged, p_ids, r_tool, iface_param_bank[pos_iid], e_done, list(test_ifaces[pos_iid]["param_keys"]),
            tok, eos_id, device, open_brace_ids, comma_sep_ids, delta_done=delta_done, max_new_tokens=max_new_tokens,
            return_kv=True,
        )
        past = dec["past"]
        cur_pos = int(dec["cur_pos"])
        resp_ids = encode_tool_response_block_ids(tok, ex["tool_response_str"])
        e_resp = emb_layer(torch.tensor(resp_ids, dtype=torch.long, device=device)).unsqueeze(0)
        L_resp = int(e_resp.shape[1])

        torch.cuda.synchronize(device)
        tp0 = time.perf_counter()
        out_r = ctx_merged.base.model(
            inputs_embeds=e_resp,
            position_ids=torch.arange(cur_pos, cur_pos + L_resp, dtype=torch.long, device=device).unsqueeze(0),
            past_key_values=past, use_cache=True,
        )
        past = out_r.past_key_values
        q_post = out_r.last_hidden_state[:, -1, :]
        cur_pos += L_resp
        torch.cuda.synchronize(device)
        el_pf = (time.perf_counter() - tp0) * 1000.0

        torch.cuda.synchronize(device)
        tr0 = time.perf_counter()
        lg_post = ctx_merged.score_options(q_post, m_vecs)[0]
        _ = float(lg_post.max().item()) <= tau_tool
        torch.cuda.synchronize(device)
        el_rt = (time.perf_counter() - tr0) * 1000.0

        torch.cuda.synchronize(device)
        td0 = time.perf_counter()
        n_t2 = 0
        q_c = q_post[0]
        for _step in range(max_new_tokens):
            nxt = int(F.linear(q_c, ctx_merged.w_vocab).argmax(dim=-1).item())
            if nxt == eos_id:
                break
            n_t2 += 1
            out_s = ctx_merged.base.model(
                inputs_embeds=emb_layer(torch.tensor([[nxt]], dtype=torch.long, device=device)),
                position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=device),
                past_key_values=past, use_cache=True,
            )
            past = out_s.past_key_values
            q_c = out_s.last_hidden_state[0, -1]
            cur_pos += 1
        torch.cuda.synchronize(device)
        el_dc = (time.perf_counter() - td0) * 1000.0

        if j >= 5:
            t2_prefill_ms.append(el_pf)
            t2_route_ms.append(el_rt)
            t2_dec_ms.append(el_dc)
            t2_toks.append(n_t2)

    serving_peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
    s2_st = m3a._ms_stats(s2_ms)
    s3m_st = m3a._ms_stats(s3_l2_menu_ms)
    s3v_st = m3a._ms_stats(s3_val_ms)
    s4v_st = m3a._ms_stats(s4_val_ms)
    e2e_st = m3a._ms_stats(e2e_ms)
    mean_vtok = float(np.mean(val_toks_list))
    mean_hops = float(np.mean(hops_list))
    t2_pf_st = m3a._ms_stats(t2_prefill_ms)
    t2_rt_st = m3a._ms_stats(t2_route_ms)
    t2_dc_st = m3a._ms_stats(t2_dec_ms)
    mean_t2_tok = float(np.mean(t2_toks))

    out = {
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "M": 16,
        "n_warmup": n_warmup,
        "n_timed": n_timed,
        "max_new_tokens": max_new_tokens,
        "serving_only_static_vram_mb": round(serving_static_mb, 1),
        "serving_only_peak_vram_mb": round(serving_peak_mb, 1),
        "tokens": {
            "mean_user_prompt_tokens": round(float(np.mean(user_toks_list)), 2),
            "hydrated_prompt_schema_tokens": 0.0,
            "menu_token_reduction_vs_plora_pct": 100.0,
            "mean_l2_menu_hops": round(mean_hops, 2),
            "mean_generated_value_tokens": round(mean_vtok, 2),
        },
        "stage2_warm_prefill_and_l1_routing_ms": s2_st,
        "stage3a_l2_init_menu_and_key_prefills_ms": s3m_st,
        "stage3b_l2_value_token_decode_ms": s3v_st,
        "stage4b_strict_json_validation_ms": s4v_st,
        "warm_full_end_to_end_ms": e2e_st,
        "ms_per_value_token": round(s3v_st["mean"] / max(mean_vtok, 1e-6), 3),
        "ratio_e2e_vs_v5_fork2_merged": round(e2e_st["mean"] / REF_BASELINES["v5_fork2"]["sec8_merged_m16_e2e_ms"], 3),
        "resident_turn2_tool_return_n25": {
            "state_update_overhead_ms": 0.0,
            "t2_resp_prefill_ms": t2_pf_st,
            "t2_post_resp_m16_null_route_ms": t2_rt_st,
            "t2_prose_decode_ms": t2_dc_st,
            "mean_t2_prose_tokens": round(mean_t2_tok, 2),
            "ms_per_t2_prose_token": round(t2_dc_st["mean"] / max(mean_t2_tok, 1e-6), 3),
        },
        "quality_check_on_100_turns": {
            "top1_acc": round(n_top1 / n_timed, 4),
            "valid_json_no_dup": round(n_valid / n_timed, 4),
            "top1_and_T_sub_C": round(n_t_sub_c / n_timed, 4),
            "top1_and_exact_keys": round(n_exact / n_timed, 4),
        },
        "seconds": round(time.time() - t0, 1),
    }
    print(
        f"  Merged L2 (M=16, n={n_timed}): Stage2={s2_st['mean']:.2f}ms | L2_menu+keys={s3m_st['mean']:.2f}ms ({mean_hops:.2f} hops) | "
        f"val_dec={s3v_st['mean']:.1f}ms ({mean_vtok:.1f} tok) | Warm E2E={e2e_st['mean']:.1f}ms | "
        f"Resident T2 (n=25): state_upd=0.00ms, resp_pf={t2_pf_st['mean']:.2f}ms, post_rt={t2_rt_st['mean']:.2f}ms, "
        f"t2_dec={t2_dc_st['mean']:.1f}ms ({mean_t2_tok:.1f} tok) | serving_peak_VRAM={serving_peak_mb:.1f}MiB"
    )
    return out


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="experiments/13a_v2_multiturn_l2/runs/v2_13a_multiturn_l2/model.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    git_info = check_clean_git()
    t0 = time.time()
    device = torch.device(args.device)
    print(f"=== PRE-REGISTERED 5-GATE AUDIT: 13a_v2_multiturn_l2 [git_sha={git_info['git_sha_short']} clean=True] ===")

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    eos_id = int(tok.eos_token_id)
    open_brace_ids = tok.encode(" {", add_special_tokens=False)
    comma_sep_ids = tok.encode(", ", add_special_tokens=False)

    p1m_audit = json.loads((EXP12A_DIR / "runs" / "p1_multi" / "p1_multi_audit.json").read_text(encoding="utf-8"))
    gl_data = json.loads((EXP12A_DIR / "data" / "glaive_splits_aligned.json").read_text(encoding="utf-8"))
    st_data = json.loads((EXP12A_DIR / "data" / "steering_splits.json").read_text(encoding="utf-8"))
    fr_model = json.loads((EXP12A_DIR / "data" / "fr_verifier.json").read_text(encoding="utf-8"))
    assert MT_DATA_PATH.exists(), f"Missing multi-turn aligned dataset: {MT_DATA_PATH}"
    mt_data = json.loads(MT_DATA_PATH.read_text(encoding="utf-8"))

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
        "train_seconds": round(float(ck.get("train_seconds", 0.0)), 1),
        "peak_vram_mb": round(float(ck.get("peak_vram_mb", 0.0)), 1),
        "learned_scalars": ck.get("learned_scalars", {}),
    }
    del ck

    # ------------------------------------------------------------------
    # UPGRADED DEV-ONLY CALIBRATION (tau_tool*, tau_steer*, delta_done*)
    # ------------------------------------------------------------------
    print("\n[DEV CALIBRATION] Fitting recall-protected tau_tool*, multi-cue tau_steer*, delta_done* STRICTLY on dev ...")
    dev_tool_cal = fit_tau_tool_dev_recall_protected(model, gl_data, st_data, tok, eos_id, device)
    dev_steer_cal = fit_tau_steer_dev_multicue(model, tok, st_data, eos_id, device)
    dev_done_cal = e12v6.fit_delta_done_dev_only(
        model, gl_data, tok, eos_id, device, open_brace_ids, comma_sep_ids, n_dev=200, max_new_tokens=128
    )
    tau_tool = float(dev_tool_cal["tau_tool_star"])
    tau_steer = float(dev_steer_cal["tau_steer_star"])
    delta_done = float(dev_done_cal["delta_done_star"])
    print(
        f"  Frozen DEV params: tau_tool*={tau_tool:.2f} (dev M16 fire+top1={dev_tool_cal['dev_M16']['pos_fire_and_top1']*100:.1f}%, "
        f"del={dev_tool_cal['dev_M16']['del_tool_null']*100:.1f}%, bal={dev_tool_cal['dev_M16']['bal_pos_del']*100:.1f}%) | "
        f"tau_steer*={tau_steer:.2f} (dev bal={dev_steer_cal['dev_steer_bal_acc']*100:.1f}%, "
        f"min_mode_fire={dev_steer_cal['min_per_mode_dev_cued_fire']*100:.1f}%, "
        f"per_mode={dev_steer_cal['per_mode_dev_cued_fire']}) | "
        f"delta_done*={delta_done:+.2f} (dev200 exact={dev_done_cal['dev_at_delta_star']['exact_key_match']*100:.1f}%)"
    )

    # ------------------------------------------------------------------
    # GATE 1 — M1 ZERO-TAX LM GUARDRAIL
    # ------------------------------------------------------------------
    m1_res, _, _ = fa5.run_check1_m1(model, p1m_audit, device)
    wt_m = m1_res["wt103"]
    ts_m = m1_res["ood1_tinystories"]
    gate1_det = {
        "wt103_ratio_le_1_02": wt_m["ratio_vs_p1_multi"] <= 1.02,
        "ts_ratio_le_1_02": ts_m["ratio_vs_p1_multi"] <= 1.02,
        "wt103_sum_p_in_band": 0.95 <= wt_m["sum_p_mean"] <= 1.05,
        "ts_sum_p_in_band": 0.95 <= ts_m["sum_p_mean"] <= 1.05,
        "wt103_uniform_drift_le_2pp": wt_m["uniform_max_drift_pp"] <= 2.0,
        "wt103_ban_auroc_ge_95": wt_m["hard_ban_auroc"] >= 0.95,
        "ts_ban_auroc_ge_95": ts_m["hard_ban_auroc"] >= 0.95,
    }
    gate1_pass = bool(all(gate1_det.values()))
    print(f"  [GATE 1 / M1]: {'PASS' if gate1_pass else 'FAIL'}  {gate1_det}")

    # ------------------------------------------------------------------
    # GATE 2 — M3 NEUTRAL SILENT STEERING + SEC 5 SUFFIX-CUE 2x2
    # ------------------------------------------------------------------
    m3_res, suffix_2x2, gate2_pass, gate2_det = run_gate2_m3_13a(model, tok, st_data, fr_model, eos_id, device)

    # ------------------------------------------------------------------
    # GATE 3 — M4 AUTONOMOUS CLOSED LOOP (n=300) + SEC 2 KEY-SWAP (n=12)
    # ------------------------------------------------------------------
    m4_res, _, _ = e12v6.run_gate3_m4_level2(
        model, tok, gl_data, st_data, fr_model, eos_id, device,
        tau_tool=tau_tool, tau_steer=tau_steer, delta_done=delta_done,
        open_brace_ids=open_brace_ids, comma_sep_ids=comma_sep_ids, max_new_tokens=128,
    )
    sec2_res, _, _ = e12v6.run_gate4_paraphrase_keyswap_level2(
        model, tok, eos_id, device, delta_done=delta_done,
        open_brace_ids=open_brace_ids, comma_sep_ids=comma_sep_ids, max_new_tokens=128,
    )
    ladder_a = m4_res["oracle_ladder_100_unseen_tools"]["a_actual_closed_loop"]
    ladder_c = m4_res["oracle_ladder_100_unseen_tools"]["c_oracle_option"]
    t_sub_c_ok = (
        abs(ladder_a["schema_compliant_T_sub_C_over_valid_chosen"] - 1.0) <= 1e-9
        and abs(ladder_c["schema_compliant_T_sub_C_over_valid_true"] - 1.0) <= 1e-9
    )
    gate3_det = {
        "overall_joint_ge_90": m4_res["overall_joint_success"] >= 0.90,
        "tool_pos_ge_94": m4_res["breakdown"]["tool_pos"]["joint_success"] >= 0.94,
        "null_all_ge_80": m4_res["breakdown"]["null_all"]["joint_success"] >= 0.80,
        "steer_cued_ge_92": m4_res["breakdown"]["steer_cued"]["joint_success"] >= 0.92,
        "l1_order_diff_eq_0": m4_res["order_invariance_l1_max_diff"] == 0.0,
        "l2_order_diff_eq_0": m4_res["order_invariance_l2_max_diff"] == 0.0,
        "t_sub_c_over_valid_eq_100": t_sub_c_ok,
        "valid_json_ge_94": ladder_a["valid_json_no_dup"] >= 0.94,
        "exact_key_match_ge_93": ladder_a["exact_key_match"] >= 0.93,
        "key_f1_ge_96": ladder_a["key_f1_micro"] >= 0.96,
        "sec2_ab_switched_eq_12": sec2_res["ab_switched_count"] == 12,
        "sec2_ab_key_hits_eq_24": sec2_res["ab_key_hits_count"] == 24,
        "sec2_ap_keyset_ge_11": sec2_res["a_vs_aprime_exact_keyset_count"] >= 11,
    }
    gate3_pass = bool(all(gate3_det.values()))
    print(f"  [GATE 3 / M4 + L2 + Sec2 (13a lines)]: {'PASS' if gate3_pass else 'FAIL'}  {gate3_det}")

    # ------------------------------------------------------------------
    # GATE 4 — NATIVE RESIDENT TURN-2 STEERING HYGIENE (n=180)
    # ------------------------------------------------------------------
    gate4_res, gate4_pass, gate4_det = run_gate4_resident_steering(
        model, tok, st_data, fr_model, eos_id, device, n_prompts=30, max_new_tokens=64
    )

    # ------------------------------------------------------------------
    # GATE 5 — NATIVE RESIDENT TURN-2 TOOL-RETURN SYNTHESIS (n=100)
    # ------------------------------------------------------------------
    gate5_res, gate5_pass, gate5_det = run_gate5_resident_tool_return(
        model, tok, gl_data, mt_data, eos_id, device,
        tau_tool=tau_tool, delta_done=delta_done,
        open_brace_ids=open_brace_ids, comma_sep_ids=comma_sep_ids,
        n_episodes=100, max_new_tokens=128,
    )

    # ------------------------------------------------------------------
    # DESCRIPTIVE 1 — SEC 4 ROUTING & G2 GATE
    # ------------------------------------------------------------------
    desc_sec4 = e12v6.run_desc_sec4_routing(model, gl_data, st_data, tok, eos_id, device, tau_tool=tau_tool)

    # ------------------------------------------------------------------
    # DESCRIPTIVE 2 — MERGED-ctx SERVING-ONLY LATENCY & EXACT PEAK VRAM
    # (Construct merged server & precompute banks, then release `model` & `opt_fused` HERE in main!)
    # ------------------------------------------------------------------
    opt_fused = FusedOptEncoder(model, MODEL_ID, device)
    ctx_merged = MergedCtxServer(model, MODEL_ID, device)
    pack = m3a.build_audit3_turns(gl_data, tok, device, n_warmup=50, n_timed=200)
    all_iface_vecs = opt_fused.encode_option_texts_ids(pack["all_iface_opt_ids"], eos_id, device, eval_batch_size=128).float()
    test_pair_map, e_done = e12v6.precompute_param_option_bank(opt_fused, pack["test_ifaces"], tok, eos_id, device)
    iface_param_bank = [e12v6.get_iface_param_vecs(it, test_pair_map, ctx_merged.d, device) for it in pack["test_ifaces"]]

    del model, opt_fused, test_pair_map
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    desc_sec8 = run_desc_sec8_merged_13a(
        ctx_merged, all_iface_vecs, iface_param_bank, e_done, pack,
        mt_data["examples"]["test"], gl_data, tok, eos_id, device,
        tau_tool=tau_tool, delta_done=delta_done,
        open_brace_ids=open_brace_ids, comma_sep_ids=comma_sep_ids,
        n_warmup=25, n_timed=100, max_new_tokens=128,
    )

    all_5_pass = bool(gate1_pass and gate2_pass and gate3_pass and gate4_pass and gate5_pass)
    out = {
        **git_info,
        "ckpt_meta": ckpt_meta,
        "seeds": SEEDS,
        "multiturn_data_meta": mt_data["meta"],
        "dev_calibration": {
            "tau_tool_dev": dev_tool_cal,
            "tau_steer_dev": dev_steer_cal,
            "delta_done_dev": dev_done_cal,
        },
        "Gate1_M1_zero_tax": m1_res,
        "Gate2_M3_silent_steering": m3_res,
        "Gate2_M3_suffix_cue_2x2": suffix_2x2,
        "Gate3_M4_autonomous_and_level2": m4_res,
        "Gate3_Sec2_paraphrase_vs_keyswap": sec2_res,
        "Gate4_Sec6_resident_turn2_steering": gate4_res,
        "Gate5_resident_turn2_tool_return": gate5_res,
        "Descriptive_Sec4_routing_and_G2": desc_sec4,
        "Descriptive_Sec8_merged_latency": desc_sec8,
        "references": REF_BASELINES,
        "gates": {
            "Gate1_M1_zero_tax": gate1_pass,
            "Gate2_M3_and_suffix_cue": gate2_pass,
            "Gate3_M4_L2_and_Sec2": gate3_pass,
            "Gate4_resident_turn2_steering": gate4_pass,
            "Gate5_resident_turn2_tool_return": gate5_pass,
            "all_5_pass": all_5_pass,
            "details": {
                "Gate1": gate1_det,
                "Gate2": gate2_det,
                "Gate3": gate3_det,
                "Gate4": gate4_det,
                "Gate5": gate5_det,
            },
        },
        "total_seconds": round(time.time() - t0, 1),
    }

    write_13a_json("eval_13a_v2_multiturn_l2.json", out)

    print("\n" + "=" * 96)
    print(f"SUMMARY — 5 PRE-REGISTERED GATES [git_sha={git_info['git_sha_short']}, {out['total_seconds']}s]")
    print("=" * 96)
    for k in (
        "Gate1_M1_zero_tax",
        "Gate2_M3_and_suffix_cue",
        "Gate3_M4_L2_and_Sec2",
        "Gate4_resident_turn2_steering",
        "Gate5_resident_turn2_tool_return",
    ):
        print(f"  {k:34s}: {'PASS' if out['gates'][k] else 'FAIL'}")
    print(f"  {'ALL_5_PASS':34s}: {all_5_pass}")


if __name__ == "__main__":
    main()
