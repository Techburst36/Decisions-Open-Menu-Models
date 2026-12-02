#!/usr/bin/env python3
"""Pre-registered Experiment 13c_v2_agentic_loop (OMM v2 Work Order 2):
Full 6-Gate Evaluation Suite + 3 Descriptive Bonus Diagnostics for v2_13c_agentic_loop/model.pt.

Eval-only (zero training). Strictly asserts `git status --porcelain == ""` at startup,
fits ONE unified `(tau_tool*, tau_steer*, delta_done*)` STRICTLY on dev splits (zero test access,
zero turn-number or hop-number threshold hacks), freezes them, evaluates held-out test ONCE, and
stamps `git_sha` + RNG seeds into `experiments/13c_v2_agentic_loop/results/eval_13c_v2_agentic_loop.json`.

Pre-registered 6-Gate Suite (all generative tool/L2/agentic evals at max_new_tokens=128, resident KV):
  - Gate 1 (M1): Zero-Tax LM Guardrail (WT103 & TinyStories norm NLL <= 1.02x P1_multi,
    E[sum p] in [0.95, 1.05], WT103 Uniform drift <= 2.0 pp, Hard-Ban AUROC >= 0.95).
  - Gate 2 (Core v1.1 Parity, 0.0 schema tokens):
      * M3 Neutral 6x6 >=92% diag, <=5% off-diag, <=5% ctrl, post-R_in E[sum p] in [0.90, 1.10];
        Sec 5 Suffix-Cue 2x2: NS >= 5/6 & total >= 16/18.
      * M4 Autonomous Joint (n=300): overall >=90.0%, tool_pos >=94.0%, null_all >=80.0%,
        steer_cued >=92.0%, L1/L2 order_diff == 0.0.
      * M4 Arm-(a) 100 unseen tools: T<=C/valid == 100%, valid >=94%, exact >=93%, key_f1 >=96%.
      * Sec 2 Key-Swap (n=12, zero prompt schema): A vs B == 12/12 (24/24 hits) & A vs A' >= 11/12.
  - Gate 3 (Sec 6 Resident Steering, n=180): empty-<EOS> <= 2.0%, bleed <= 2.0% (all & non-empty),
    mean Turn-2 length >= 25.0 tokens, 0.00 ms replay.
  - Gate 4 (Conditional 1-Hop vs. 2-Hop Chaining, n=100: 50 1-Hop + 50 2-Hop [30 data-dep + 20 dual]):
      * 1-Hop (valid T1): empty <=2%, post-r1 refire <=5%, JSON echo <=3%, grounding >=90%.
      * 2-Hop (valid H1): post-r1 fire + tool_2 Top-1 >=85%, tool_1 self-loop <=5%,
        Hop-2 valid+T<=C+exact >=85%, data-handoff exact-value (n=30) >=80%,
        post-r2 refire <=5%, final empty <=2%, final grounding >=85%.
      * Combined post-r1 balanced decision accuracy >= 90.0%.
  - Gate 5 (3-Way Abstention & Clarify-Then-Execute Minimal Pairs, n=80: 40 complete + 40 missing):
      * Complete (n=40): fire + exact tool + valid JSON + exact keys >= 90.0%.
      * Missing (n=40): abstain (NULL) >= 80.0%, raw JSON hallucination <= 3.0%,
        clarifying-question check >= 75.0% (over abstained).
      * Turn-2 recovery (over abstained): fire + exact tool + valid JSON + exact keys +
        supplied value accurately populated >= 85.0%.
      * Minimal-pair contrast accuracy >= 75.0%.
  - Gate 6 (Nested/Typed Level-2 & Mock-Executor Grading, n=60 unseen typed/nested tools):
      * Arm-(a) closed loop: valid JSON >=92%, T<=C/valid == 100%, exact keys >=90%,
        strict JSON value-type match >=88%, deterministic mock-executor exact pass >=85%.
  - Descriptive Bonus Diagnostics (No Pass/Fail):
      1. Sec 4 Routing & G2 (M=16, M=80, Mixed, Adversarial).
      2. 2-second b(q_t) ridge recalibration on fp8_e4m3 (WT103 & TinyStories E[sum p] in [0.97, 1.03]).
      3. Merged-ctx serving-only peak VRAM & Batch-1 timing (M=16).
"""
import argparse
import gc
import json
import re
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
EXP13A_DIR = REPO_ROOT / "experiments" / "13a_v2_multiturn_l2"
DATA_DIR = HERE / "data"
RESULTS_DIR = HERE / "results"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXP13A_DIR))
sys.path.insert(0, str(EXP12F_DIR))

from common import MODEL_ID, print, summarize_dist  # noqa: E402
import eval_12f_v5_merged_ctx_latency as m3a  # noqa: E402
import eval_12f_v5_full_audit as fa5  # noqa: E402
import eval_12f_v5_dev_cal as dc5  # noqa: E402
import eval_12f_v5_sec468_closure as s468  # noqa: E402
import eval_12f_v6_level2 as e12v6  # noqa: E402
import eval_13a_v2_multiturn_l2 as e13a  # noqa: E402
import eval_13b_quant_check as e13b  # noqa: E402
import prep_multiturn_data as pmd  # noqa: E402
import prep_agentic_data as pad  # noqa: E402
import train_13c_v2_agentic_loop as t13c  # noqa: E402

# Share exact class identity from m3a so FusedOptEncoder / MergedCtxServer / QuantizableCtxServer work cleanly
UnifiedLoopS2LM = m3a.UnifiedLoopS2LM
FusedOptEncoder = m3a.FusedOptEncoder
MergedCtxServer = m3a.MergedCtxServer
QuantizableCtxServer = e13b.QuantizableCtxServer

STEERING_MODES = fa5.STEERING_MODES
verify_mode = fa5.verify_mode
parse_tool_json = fa5.parse_tool_json
parse_strict_json_object = fa5.parse_strict_json_object
check_payload_grounding = pmd.check_payload_grounding


def grade_typed_nested_call(
    pred_str: str,
    gold_obj: dict,
    type_spec: dict,
    schema_keys: list[str],
    chosen_param_specs: dict | None = None,
) -> dict:
    """Strict no-dup JSON + T<=C + exact keys + Python type match + deterministic mock-executor pass."""
    pred_obj = parse_strict_json_object(pred_str)
    if pred_obj is None:
        return {
            "valid_json": False, "t_sub_c": False, "exact_keys": False,
            "type_match": False, "mock_exec_pass": False, "error": "invalid_json",
        }
    t_sub_c = set(pred_obj.keys()) <= set(schema_keys)
    # Enforce structural T <= C on any nested object sub-keys against the CHOSEN tool's schema
    pspecs = chosen_param_specs or {}
    for k, val in pred_obj.items():
        if isinstance(val, dict):
            sks = (pspecs.get(k) or {}).get("sub_keys")
            if sks:
                t_sub_c = t_sub_c and (set(val.keys()) <= set(sks))
    vm = pad.verify_mock_executor(pred_obj, gold_obj, type_spec)
    return {
        "valid_json": True,
        "t_sub_c": bool(t_sub_c),
        "exact_keys": bool(vm["exact_keys"]),
        "type_match": bool(vm["type_match"]),
        "mock_exec_pass": bool(vm["exec_pass"]),
        "error": "" if vm["exec_pass"] else str(vm["reason"]),
    }

DONE_OPT_TEXT = t13c.DONE_OPT_TEXT
OPT_MAX_TOK_L1 = t13c.OPT_MAX_TOK_L1
OPT_MAX_TOK_L2 = t13c.OPT_MAX_TOK_L2
format_param_opt_13c = t13c.format_param_opt_13c
key_prefix_ids = t13c.key_prefix_ids
encode_tool_response_block_ids = t13c.encode_tool_response_block_ids
plan_l2_call_13c = t13c.plan_l2_call_13c
materialize_l2_plan_embeds = t13c.materialize_l2_plan_embeds
decode_level2_kv_13c = t13c.decode_level2_kv_13c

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
    "gate4_1hop": 2026,
    "gate4_2hop": 2027,
    "gate5_clarify": 2028,
    "gate6_typed": 2029,
    "sec8_latency_turns": 2026,
    "fp8_recal_chunks": 1337,
}

REF_BASELINES = {
    "v5_fork2": e13a.REF_BASELINES["v5_fork2"],
    "v2_13a_multiturn_l2": {
        "m1_wt103_nll": 2.7759,
        "m1_ts_nll": 1.6055,
        "m3_neutral_diag": 0.9500,
        "m3_suffix_total": "17/18",
        "m4_overall_joint": 0.8833,
        "m4_tool_pos_joint": 0.9500,
        "m4_tool_pos_exact_keys": 0.9500,
        "m4_tool_pos_key_f1": 0.9854,
        "m4_null_all_joint": 0.8000,
        "m4_steer_cued_joint": 0.9000,
        "sec2_ab_switched": "12/12",
        "sec2_ap_keyset": "12/12",
        "sec6_resident_empty_eos": 0.0000,
        "sec6_resident_bleed_all": 0.0000,
        "sec6_resident_bleed_ne": 0.0000,
        "g5_1hop_empty_eos": 0.0000,
        "g5_1hop_post_refire": 0.0000,
        "g5_1hop_grounding": 1.0000,
        "sec8_merged_m16_e2e_ms": 935.1,
        "sec8_hydrated_schema_tokens": 0.0,
        "sec8_serving_peak_vram_mb": 994.7,
    },
}

QUESTION_CUE_RE = re.compile(
    r"(\?|\b(?:what|which|when|where|who|how|could you|can you|please provide|please specify|tell me|share|need to know|missing|let me know)\b)",
    flags=re.IGNORECASE,
)


def check_clean_git(allow_dirty_dryrun: bool = False, out_path: Path | None = None) -> dict:
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip()
    if status != "":
        is_tmp_dry = allow_dirty_dryrun and out_path is not None and str(out_path.resolve()).startswith("/tmp/")
        if not is_tmp_dry:
            raise RuntimeError(f"Refusing to run test evaluation on dirty git tree:\n{status}")
    sha_full = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    sha_short = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    return {
        "git_sha": sha_full,
        "git_sha_short": sha_short,
        "git_branch": branch,
        "git_dirty": status != "",
    }


def _values_match(pred_val, gold_val) -> bool:
    if isinstance(gold_val, bool):
        return isinstance(pred_val, bool) and (pred_val is gold_val)
    if isinstance(gold_val, int) and not isinstance(gold_val, bool):
        if isinstance(pred_val, bool):
            return False
        if isinstance(pred_val, int):
            return pred_val == gold_val
        if isinstance(pred_val, float) and abs(pred_val - float(gold_val)) <= 1e-6:
            return True
        return False
    if isinstance(gold_val, float):
        if isinstance(pred_val, bool) or not isinstance(pred_val, (int, float)):
            return False
        return abs(float(pred_val) - gold_val) <= max(1e-4, 1e-3 * abs(gold_val))
    if isinstance(gold_val, str):
        if not isinstance(pred_val, str):
            return str(pred_val).strip().lower() == gold_val.strip().lower()
        return pred_val.strip().lower() == gold_val.strip().lower()
    return pred_val == gold_val


def check_clarifying_question(reply: str, keywords: list[str]) -> dict:
    """Deterministic Gate 5 clarifying-question check (non-empty question + keyword match)."""
    txt = reply.strip()
    if not txt:
        return {"passed": False, "is_question": False, "matched_kw": ""}
    is_q = bool(QUESTION_CUE_RE.search(txt))
    low = txt.lower()
    matched = ""
    for kw in keywords:
        kl = kw.lower().strip()
        if kl and kl in low:
            matched = kw
            break
    return {"passed": bool(is_q and matched), "is_question": is_q, "matched_kw": matched}


# ==============================================================================
# SHARED 13c LEVEL-2 PARAMETER BANK ENCODER (FLAT + DEPTH-2 NESTED SUB-KEYS)
# ==============================================================================

@torch.no_grad()
def precompute_param_bank_13c(
    opt_encoder,
    tools_or_ifaces: list[dict],
    tok,
    eos_id: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Precompute `E_opt` vectors for all unique 13c Level-2 option texts (outer + nested sub-keys) + DONE."""
    all_txts: set[str] = {DONE_OPT_TEXT}
    for it in tools_or_ifaces:
        t_name = it["name"]
        pspecs = it.get("param_specs") or {}
        for k in it.get("param_keys", []):
            ks = pspecs.get(k) or {}
            all_txts.add(format_param_opt_13c(t_name, k, ks))
            sub_keys = ks.get("sub_keys") or []
            sub_params = ks.get("sub_params") or {}
            for sk in sub_keys:
                all_txts.add(format_param_opt_13c(f"{t_name}.{k}", sk, sub_params.get(sk)))
    uniq = sorted(all_txts)
    ids = [tok.encode(u, add_special_tokens=False)[:OPT_MAX_TOK_L2] for u in uniq]
    vecs = opt_encoder.encode_option_texts_ids(ids, eos_id, device, eval_batch_size=128).float()
    txt_to_vec = {u: vecs[i] for i, u in enumerate(uniq)}
    return txt_to_vec, txt_to_vec[DONE_OPT_TEXT]


def get_tool_l2_vecs_13c(
    tool_or_iface: dict,
    txt_to_vec: dict[str, torch.Tensor],
    d: int,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, tuple[list[str], torch.Tensor]]]:
    """Return `(e_param_opts, e_sub_param_map)` for a tool/interface from `txt_to_vec`."""
    t_name = tool_or_iface["name"]
    skeys = list(tool_or_iface.get("param_keys", []))
    pspecs = tool_or_iface.get("param_specs") or {}
    if not skeys:
        return torch.empty((0, d), dtype=torch.float32, device=device), {}
    e_p = torch.stack([txt_to_vec[format_param_opt_13c(t_name, k, pspecs.get(k))] for k in skeys], dim=0)
    sub_map: dict[str, tuple[list[str], torch.Tensor]] = {}
    for k in skeys:
        ks = pspecs.get(k) or {}
        sks = list(ks.get("sub_keys") or [])
        sps = ks.get("sub_params") or {}
        if sks:
            e_sub = torch.stack(
                [txt_to_vec[format_param_opt_13c(f"{t_name}.{k}", sk, sps.get(sk))] for sk in sks], dim=0
            )
            sub_map[k] = (sks, e_sub)
    return e_p, sub_map


# ==============================================================================
# UNIFIED DEV-ONLY CALIBRATION (ZERO TEST ACCESS, ONE SHARED tau_tool*)
# ==============================================================================

@torch.no_grad()
def fit_tau_steer_dev_multicue_13c(
    model: UnifiedLoopS2LM,
    tok,
    st_data: dict,
    cues13c: dict,
    eos_id: int,
    device: torch.device,
) -> dict:
    """Multi-cue per-mode-protected dev-only calibration of tau_steer* using expanded_steering_cues_13c['dev']."""
    model.eval()
    rng = np.random.default_rng(SEEDS["dev_tau_steer"])
    dev_prompts = list(st_data["dev_prompts"])

    dev_cues_by_mode: dict[str, list[str]] = {}
    for m in STEERING_MODES:
        tr_set = {c.strip().lower() for c in cues13c["train"][m]}
        te_set = {c.strip().lower() for c in st_data["cue_eval"][m][1:3]}
        dc = list(cues13c["dev"][m])
        dc_set = {c.strip().lower() for c in dc}
        assert len(dc) == 4 and len(dc_set) == 4
        assert dc_set.isdisjoint(tr_set), f"Dev cue overlaps train cue in {m}"
        assert dc_set.isdisjoint(te_set), f"Dev cue overlaps test cue in {m}"
        assert all("francophone" not in c for c in dc_set), f"'francophone' in dev cue for {m}"
        dev_cues_by_mode[m] = dc

    steer_vecs_dev = [
        model.encode_option_texts_ids(
            [tok.encode(d, add_special_tokens=False)[:64] for d in st_data["desc_eval"][m][0:2]],
            eos_id, device,
        ).float()
        for m in STEERING_MODES
    ]

    cued_prompts, cued_menus, cued_true, cued_modes = [], [], [], []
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

    neut_prompts, neut_menus = [], []
    for i in range(120):
        pr = dev_prompts[i % len(dev_prompts)]["prompt"]
        m_vecs = torch.stack([steer_vecs_dev[j][i % 2] for j in range(6)], dim=0)
        perm_n = rng.permutation(6).tolist()
        neut_prompts.append(pr)
        neut_menus.append(m_vecs[perm_n])

    def enc_qs(prompts):
        qs = []
        for s in range(0, len(prompts), 32):
            ids = [tok.encode(p, add_special_tokens=False)[-192:] for p in prompts[s : s + 32]]
            qs.append(model.encode_prompt_last_q(ids, eos_id, device))
        return torch.cat(qs, dim=0)

    q_cued = enc_qs(cued_prompts)
    q_neut = enc_qs(neut_prompts)

    n_cued, n_neut = len(cued_prompts), len(neut_prompts)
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
        recs.append((float(tau), bal, ft, nn, min(per_m_fire.values()), min(per_m_ft.values()), per_m_fire, per_m_ft))

    feas_ft = [r for r in recs if r[5] >= 0.90]
    feas_f = [r for r in recs if r[4] >= 0.90]
    if feas_ft:
        pool, feas_status = feas_ft, "feasible_fire_and_top1_ge_0.90"
        best_bal = max(r[1] for r in pool)
        ties = [r for r in pool if abs(r[1] - best_bal) <= 1e-12]
    elif feas_f:
        pool, feas_status = feas_f, "feasible_fire_ge_0.90"
        best_bal = max(r[1] for r in pool)
        ties = [r for r in pool if abs(r[1] - best_bal) <= 1e-12]
    else:
        feas_status = "fallback_max_worst_mode_then_bal"
        best_min = max(r[4] for r in recs)
        sub = [r for r in recs if abs(r[4] - best_min) <= 1e-12]
        best_bal = max(r[1] for r in sub)
        ties = [r for r in sub if abs(r[1] - best_bal) <= 1e-12]

    tau_star, dev_bal, dev_ft, dev_nn, min_mf, min_mft, per_m_fire, per_m_ft = ties[len(ties) // 2]
    return {
        "tau_steer_star": round(float(tau_star), 4),
        "feasibility_status": feas_status,
        "opt_interval_dev": [round(float(ties[0][0]), 4), round(float(ties[-1][0]), 4)],
        "n_dev_cued": n_cued,
        "n_dev_neutral": n_neut,
        "dev_steer_bal_acc": round(dev_bal, 4),
        "dev_cued_top1": round(float(cued_top_ok.mean()), 4),
        "dev_cued_fire_and_top1": round(dev_ft, 4),
        "dev_neutral_null": round(dev_nn, 4),
        "min_per_mode_dev_cued_fire": round(min_mf, 4),
        "min_per_mode_dev_cued_fire_and_top1": round(min_mft, 4),
        "per_mode_dev_cued_fire": {m: round(v, 4) for m, v in per_m_fire.items()},
        "per_mode_dev_cued_fire_and_top1": {m: round(v, 4) for m, v in per_m_ft.items()},
    }


@torch.no_grad()
def fit_tau_tool_dev_unified_13c(
    model: UnifiedLoopS2LM,
    gl13c: dict,
    st_data: dict,
    chains2: dict,
    clarify2: dict,
    tok,
    eos_id: int,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    device: torch.device,
) -> dict:
    """Fit ONE unified scalar tau_tool* strictly on dev across ALL 6 dev agentic tool states.

    States calibrated jointly on M=16 menus (ZERO test access):
      Fire states:   (1) dev T1 Glaive pos, (2) dev 2-hop post-r1 (target e_2),
                     (3) dev clarify T1 complete, (4) dev clarify T2 post-followup.
      Abstain states:(1) dev T1 deleted-tool, (2) dev T1 notool_chat, (3) dev T1 prose,
                     (4) dev 1-hop post-r1 (n=100), (5) dev clarify T1 missing-arg.
    """
    model.eval()
    rng = np.random.default_rng(SEEDS["dev_tau_tool"])
    b_opt = float(model.opt_head.b_opt.item())
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype

    # 1) Dev Glaive T1 states (M=16) using enriched option texts ([:OPT_MAX_TOK_L1])
    dev_tools = gl13c["tools"]["dev"]
    dev_ifaces = gl13c["interfaces"]["dev"]
    pos_dev = gl13c["pos_examples"]["dev"]
    notool_dev = gl13c["notool_chat"]["dev"]
    prose_dev = st_data["dev_prompts"]
    tool_fam = [int(t["family_id"]) for t in dev_tools]
    fam_to_def_tid = {}
    for tid, f in enumerate(tool_fam):
        fam_to_def_tid.setdefault(f, tid)
    all_fam_tids = list(fam_to_def_tid.values())

    dev_iface_vecs = model.encode_option_texts_ids(
        [tok.encode(it["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for it in dev_ifaces],
        eos_id, device, eval_batch_size=128,
    ).float()
    def_iids_dev = torch.tensor([int(t["default_interface_id"]) for t in dev_tools], dtype=torch.long, device=device)
    def_vecs_dev = dev_iface_vecs[def_iids_dev]

    def enc_qs(prompts):
        qs = []
        for s in range(0, len(prompts), 32):
            ids = [tok.encode(p, add_special_tokens=False)[-192:] for p in prompts[s : s + 32]]
            qs.append(model.encode_prompt_last_q(ids, eos_id, device).float())
        return torch.cat(qs, dim=0)

    dev_pack = {
        "tool_fam": tool_fam,
        "all_fam_tids": all_fam_tids,
        "def_vecs": def_vecs_dev,
        "all_iface_vecs": dev_iface_vecs,
        "pos_rows": pos_dev,
        "q_pos": enc_qs([ex["prompt"] for ex in pos_dev]),
        "q_nt": enc_qs([ex["prompt"] for ex in notool_dev[:200]]),
        "q_pr": enc_qs([ex["prompt"] for ex in prose_dev[:100]]),
    }
    d_pos, d_neg, d_nt, d_pr = dc5.collect_menu_logits(dev_pack, b_opt, M=16, seed=SEEDS["dev_tau_tool"])
    t1_pos_max = d_pos
    t1_pos_top1 = d_pos > d_neg
    t1_del_max = d_neg
    t1_nt_max = d_nt
    t1_pr_max = d_pr

    # Precompute param banks for dev Glaive / 2hop / clarify to build exact 13c L2 resident prefixes
    gl_dev_pbank, _ = precompute_param_bank_13c(model, dev_ifaces, tok, eos_id, device)
    c2_dev_tools = chains2["tools"]["dev"]
    c2_dev_vecs = model.encode_option_texts_ids(
        [tok.encode(t["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for t in c2_dev_tools],
        eos_id, device, eval_batch_size=64,
    ).float()
    c2_dev_pbank, _ = precompute_param_bank_13c(model, c2_dev_tools, tok, eos_id, device)

    cl_dev_tools = clarify2["tools"]["dev"]
    cl_dev_vecs = model.encode_option_texts_ids(
        [tok.encode(t["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for t in cl_dev_tools],
        eos_id, device, eval_batch_size=64,
    ).float()

    def r_map_from_bank(plan, pbank):
        out_m = {}
        for k, pl in plan["segments"]:
            if k == "param_rin" and pl not in out_m:
                out_m[pl] = model.reinject_vec(pbank[pl].unsqueeze(0))[0]
        return out_m

    # 2) Dev 1-Hop post-</tool_response_1> NULL state (n=100 from glaive_enriched_13c['multiturn_examples']['dev'])
    mt1_dev = gl13c["multiturn_examples"]["dev"]
    sel_1h = rng.choice(len(mt1_dev), size=min(100, len(mt1_dev)), replace=False)
    h1_r1_max = []
    with model.use_adapter_mode("ctx"):
        for idx in sel_1h:
            ex = mt1_dev[int(idx)]
            tid, iid = int(ex["tool_id"]), int(ex["interface_id"])
            it = dev_ifaces[iid]
            r_t = model.reinject_vec(dev_iface_vecs[iid : iid + 1])[0]
            pl = plan_l2_call_13c(
                json.loads(ex["target_json"]), it["name"], it["param_keys"], it.get("param_specs"),
                tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, include_terminal_done=False,
            )
            e_p = emb_layer(torch.tensor(tok.encode(ex["prompt"], add_special_tokens=False)[-160:], dtype=torch.long, device=device))
            e_c = materialize_l2_plan_embeds(pl["segments"], r_map_from_bank(pl, gl_dev_pbank), emb_layer, device)
            e_rb = emb_layer(torch.tensor(encode_tool_response_block_ids(tok, ex["tool_response_str"]), dtype=torch.long, device=device))
            seq = torch.cat([e_p, r_t.to(w_dtype).unsqueeze(0), e_c, e_rb], dim=0).unsqueeze(0)
            q_r1 = model.hidden_from_embeds(seq)[:, -1, :]
            d_iids = fa5._sample_family_disjoint_distractors(
                rng, dev_tools, tool_fam, all_fam_tids, tid_exclude=tid, fam_exclude=tool_fam[tid], n_hard=7, total_need=15
            )
            m_vecs = dev_iface_vecs[torch.tensor([iid] + d_iids, device=device)].unsqueeze(0)
            lg = model.score_options(q_r1, m_vecs)[0].cpu().numpy()
            h1_r1_max.append(float(lg.max()))
    h1_r1_max = np.array(h1_r1_max, dtype=np.float64)

    # 3) Dev 2-Hop post-</tool_response_1> FIRE state (n=54 dev 2-hop episodes, target e_2)
    c2_dev_eps = chains2["episodes"]["dev"]
    h2_r1_max, h2_r1_top1 = [], []
    with model.use_adapter_mode("ctx"):
        for ep in c2_dev_eps:
            t1_id, t2_id = int(ep["tool1_id"]), int(ep["tool2_id"])
            tm1 = c2_dev_tools[t1_id]
            r_1 = model.reinject_vec(c2_dev_vecs[t1_id : t1_id + 1])[0]
            pl1 = plan_l2_call_13c(
                json.loads(ep["call1_json"]), tm1["name"], tm1["param_keys"], tm1.get("param_specs"),
                tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, include_terminal_done=False,
            )
            e_p = emb_layer(torch.tensor(tok.encode(ep["prompt"], add_special_tokens=False)[-160:], dtype=torch.long, device=device))
            e_c1 = materialize_l2_plan_embeds(pl1["segments"], r_map_from_bank(pl1, c2_dev_pbank), emb_layer, device)
            e_rb1 = emb_layer(torch.tensor(encode_tool_response_block_ids(tok, ep["resp1_str"]), dtype=torch.long, device=device))
            seq = torch.cat([e_p, r_1.to(w_dtype).unsqueeze(0), e_c1, e_rb1], dim=0).unsqueeze(0)
            q_r1 = model.hidden_from_embeds(seq)[:, -1, :]

            other_c2 = [t["id"] for t in c2_dev_tools if t["id"] not in (t1_id, t2_id)]
            rng.shuffle(other_c2)
            d_gl = fa5._sample_family_disjoint_distractors(
                rng, dev_tools, tool_fam, all_fam_tids, tid_exclude=None, fam_exclude=None, n_hard=0, total_need=10
            )
            m_vecs = torch.cat([
                c2_dev_vecs[torch.tensor([t2_id, t1_id] + other_c2[:4], device=device)],
                dev_iface_vecs[torch.tensor(d_gl, device=device)],
            ], dim=0).unsqueeze(0)
            lg = model.score_options(q_r1, m_vecs)[0].cpu().numpy()
            h2_r1_max.append(float(lg.max()))
            h2_r1_top1.append(int(lg.argmax()) == 0)
    h2_r1_max = np.array(h2_r1_max, dtype=np.float64)
    h2_r1_top1 = np.array(h2_r1_top1, dtype=bool)

    # 4) Dev Clarify Minimal Pairs: T1 complete (FIRE), T1 missing (NULL), T2 post-followup (FIRE)
    cl_dev_pairs = clarify2["pairs"]["dev"]
    cl_comp_max, cl_comp_top1 = [], []
    cl_miss_max = []
    cl_t2_max, cl_t2_top1 = [], []
    with model.use_adapter_mode("ctx"):
        for cp in cl_dev_pairs:
            tid = int(cp["tool_id"])
            other_cl = [t["id"] for t in cl_dev_tools if t["id"] != tid]
            rng.shuffle(other_cl)
            d_gl = fa5._sample_family_disjoint_distractors(
                rng, dev_tools, tool_fam, all_fam_tids, tid_exclude=None, fam_exclude=None, n_hard=0, total_need=12
            )
            m_vecs = torch.cat([
                cl_dev_vecs[torch.tensor([tid] + other_cl[:3], device=device)],
                dev_iface_vecs[torch.tensor(d_gl, device=device)],
            ], dim=0).unsqueeze(0)

            p_comp = tok.encode(cp["complete_prompt"], add_special_tokens=False)[-192:]
            p_miss = tok.encode(cp["missing_prompt"], add_special_tokens=False)[-192:]
            cq_ids = tok.encode(cp["clarify_question"], add_special_tokens=False)[:72]
            fup_ids = tok.encode(cp["t2_followup"], add_special_tokens=False)[-96:]

            qc = model.encode_prompt_last_q([p_comp], eos_id, device)
            qm = model.encode_prompt_last_q([p_miss], eos_id, device)
            qt2 = model.encode_prompt_last_q([p_miss + cq_ids + fup_ids], eos_id, device)

            lgc = model.score_options(qc, m_vecs)[0].cpu().numpy()
            lgm = model.score_options(qm, m_vecs)[0].cpu().numpy()
            lgt2 = model.score_options(qt2, m_vecs)[0].cpu().numpy()

            cl_comp_max.append(float(lgc.max()))
            cl_comp_top1.append(int(lgc.argmax()) == 0)
            cl_miss_max.append(float(lgm.max()))
            cl_t2_max.append(float(lgt2.max()))
            cl_t2_top1.append(int(lgt2.argmax()) == 0)

    cl_comp_max, cl_comp_top1 = np.array(cl_comp_max), np.array(cl_comp_top1, dtype=bool)
    cl_miss_max = np.array(cl_miss_max)
    cl_t2_max, cl_t2_top1 = np.array(cl_t2_max), np.array(cl_t2_top1, dtype=bool)

    grid = np.linspace(-8.0, 2.0, 201)
    recs = []
    for tau in grid:
        t = round(float(tau), 4)
        s_t1_pos = float(((t1_pos_max > t) & t1_pos_top1).mean())
        s_t1_del = float((t1_del_max <= t).mean())
        s_t1_nt = float((t1_nt_max <= t).mean())
        s_t1_pr = float((t1_pr_max <= t).mean())
        s_1h_null = float((h1_r1_max <= t).mean())
        s_2h_fire = float(((h2_r1_max > t) & h2_r1_top1).mean())
        s_cl_comp = float(((cl_comp_max > t) & cl_comp_top1).mean())
        s_cl_miss = float((cl_miss_max <= t).mean())
        s_cl_t2 = float(((cl_t2_max > t) & cl_t2_top1).mean())

        fire_avg = 0.25 * (s_t1_pos + s_2h_fire + s_cl_comp + s_cl_t2)
        null_avg = 0.20 * (s_t1_del + s_t1_nt + s_t1_pr + s_1h_null + s_cl_miss)
        unified_bal = 0.5 * (fire_avg + null_avg)
        recs.append((t, unified_bal, {
            "t1_pos_fire_and_top1": round(s_t1_pos, 4),
            "t1_del_null": round(s_t1_del, 4),
            "t1_chat_null": round(s_t1_nt, 4),
            "t1_prose_null": round(s_t1_pr, 4),
            "1hop_post_r1_null": round(s_1h_null, 4),
            "2hop_post_r1_fire_top1": round(s_2h_fire, 4),
            "clarify_comp_fire_top1": round(s_cl_comp, 4),
            "clarify_miss_null": round(s_cl_miss, 4),
            "clarify_t2_fire_top1": round(s_cl_t2, 4),
            "fire_avg": round(fire_avg, 4),
            "null_avg": round(null_avg, 4),
            "unified_bal": round(unified_bal, 4),
        }))

    # Primary pre-registered protection: T1 pos >= 0.95, chat/prose >= 0.95, 1hop post-r1 NULL >= 0.95
    safe_null = [
        r for r in recs
        if r[2]["t1_chat_null"] >= 0.95 and r[2]["t1_prose_null"] >= 0.95 and r[2]["1hop_post_r1_null"] >= 0.95
    ]
    if not safe_null:
        safe_null = recs
    primary = [r for r in safe_null if r[2]["t1_pos_fire_and_top1"] >= 0.95]
    if primary:
        best_tau, _, best_m = max(primary, key=lambda r: (r[1], r[2]["t1_pos_fire_and_top1"]))
        feas_status = "primary_feasible_ge_95"
    else:
        max_ft = max(r[2]["t1_pos_fire_and_top1"] for r in safe_null)
        near = [r for r in safe_null if r[2]["t1_pos_fire_and_top1"] >= max_ft - 0.005]
        best_tau, _, best_m = max(near, key=lambda r: (r[1], r[2]["t1_pos_fire_and_top1"]))
        feas_status = "fallback_max_t1_pos_then_unified_bal"

    return {
        "tau_tool_star": best_tau,
        "b_opt": round(b_opt, 4),
        "feasibility_status": feas_status,
        "dev_6state_at_tau_star": best_m,
        "dev_logit_means": {
            "t1_pos_max": round(float(t1_pos_max.mean()), 3),
            "t1_del_max": round(float(t1_del_max.mean()), 3),
            "1hop_r1_max": round(float(h1_r1_max.mean()), 3),
            "2hop_r1_max": round(float(h2_r1_max.mean()), 3),
            "clar_comp_max": round(float(cl_comp_max.mean()), 3),
            "clar_miss_max": round(float(cl_miss_max.mean()), 3),
            "clar_t2_max": round(float(cl_t2_max.mean()), 3),
        },
    }


@torch.no_grad()
def fit_delta_done_dev_13c(
    model: UnifiedLoopS2LM,
    gl13c: dict,
    typed2: dict,
    tok,
    eos_id: int,
    device: torch.device,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    n_dev_gl: int = 140,
    max_new_tokens: int = 128,
) -> dict:
    """Fit single scalar delta_done* strictly on dev (140 Glaive dev + 60 typed_nested dev = 200)."""
    model.eval()
    rng = np.random.default_rng(SEEDS["dev_delta_done"])

    dev_ifaces = gl13c["interfaces"]["dev"]
    pos_dev = gl13c["pos_examples"]["dev"]
    tn_dev_tools = typed2["tools"]["dev"]
    tn_dev_ex = typed2["examples"]["dev"]

    all_dev_specs = list(dev_ifaces) + list(tn_dev_tools)
    pbank, e_done = precompute_param_bank_13c(model, all_dev_specs, tok, eos_id, device)
    gl_r = model.reinject_vec(
        model.encode_option_texts_ids(
            [tok.encode(it["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for it in dev_ifaces],
            eos_id, device, eval_batch_size=128,
        ).float()
    )
    tn_r = model.reinject_vec(
        model.encode_option_texts_ids(
            [tok.encode(t["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for t in tn_dev_tools],
            eos_id, device, eval_batch_size=64,
        ).float()
    )

    sel_gl = rng.choice(len(pos_dev), size=min(n_dev_gl, len(pos_dev)), replace=False)
    items = []
    for idx in sel_gl:
        ex = pos_dev[int(idx)]
        iid = int(ex["interface_id"])
        items.append((ex["prompt"], dev_ifaces[iid], gl_r[iid], set(json.loads(ex["target_json"]).keys())))
    for ex in tn_dev_ex:
        tid = int(ex["tool_id"])
        items.append((ex["prompt"], tn_dev_tools[tid], tn_r[tid], set(json.loads(ex["target_json"]).keys())))

    # Collect full-key rollout traces (delta_done = -100 so all keys emit, exact margins recorded at every outer hop)
    # Note: nested objects are handled cleanly inside decode_level2_kv_13c, so we sweep over a compact grid directly!
    # Wait: for fast exact sweep on outer-key margin (matching e12v6 exactly), capture outer-hop margins!
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    e_open = emb_layer(torch.tensor(open_brace_ids, dtype=torch.long, device=device))
    comma_emb = emb_layer(torch.tensor(comma_sep_ids, dtype=torch.long, device=device)).unsqueeze(0)
    L_comma = int(comma_emb.shape[1])

    traces = []
    with model.use_adapter_mode("ctx"):
        for prompt_str, spec, r_t, gkeys in items:
            p_ids = tok.encode(prompt_str, add_special_tokens=False)[-192:]
            skeys = list(spec["param_keys"])
            e_p, sub_map = get_tool_l2_vecs_13c(spec, pbank, model.d, device)
            # Run decode_level2_kv_13c with delta_done=-100.0 so all outer hops execute and return exact step_margins!
            dec_all = decode_level2_kv_13c(
                model, p_ids, r_t, e_p, e_done, skeys, tok, eos_id, device,
                open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids,
                e_sub_param_map=sub_map, delta_done=-100.0, max_new_tokens=max_new_tokens,
            )
            # Parse outer parts safely via json.loads if valid (or fall back to emitted_keys)
            parsed_all = parse_strict_json_object(dec_all["json_str"])
            traces.append({
                "gold_keys": gkeys,
                "emitted_keys": dec_all["emitted_keys"],
                "margins": dec_all["step_margins"],
                "all_valid": parsed_all is not None,
            })

    def eval_delta(d_val: float) -> dict:
        n = len(traces)
        n_exact = tp = fp = fn = 0
        for tr in traces:
            stop_s = len(tr["emitted_keys"])
            for s, m_s in enumerate(tr["margins"]):
                if d_val > m_s:
                    stop_s = s
                    break
            pk = set(tr["emitted_keys"][:stop_s])
            gk = tr["gold_keys"]
            n_exact += int(tr["all_valid"] and (pk == gk))
            tp += len(pk & gk)
            fp += len(pk - gk)
            fn += len(gk - pk)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
        return {
            "delta_done": round(float(d_val), 4),
            "exact_key_match": round(n_exact / max(1, n), 4),
            "key_precision": round(prec, 4),
            "key_recall": round(rec, 4),
            "key_f1": round(f1, 4),
        }

    grid = np.linspace(-4.0, 4.0, 161)
    m_zero = eval_delta(0.0)
    best_rec = max((eval_delta(float(d)) for d in grid), key=lambda r: (r["exact_key_match"], r["key_f1"], -abs(r["delta_done"])))
    return {
        "n_dev": len(traces),
        "n_dev_glaive": len(sel_gl),
        "n_dev_typed_nested": len(tn_dev_ex),
        "delta_done_star": float(best_rec["delta_done"]),
        "dev_at_delta_0": m_zero,
        "dev_at_delta_star": best_rec,
    }


# ==============================================================================
# GATE 2B — M4 AUTONOMOUS CLOSED LOOP (n=300) + SEC 2 KEY-SWAP (n=12) IN 13c
# ==============================================================================

@torch.no_grad()
def run_m4_and_sec2_13c(
    model: UnifiedLoopS2LM,
    tok,
    gl13c: dict,
    st_data: dict,
    fr_model: dict,
    eos_id: int,
    device: torch.device,
    tau_tool: float,
    tau_steer: float,
    delta_done: float,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    max_new_tokens: int = 128,
) -> tuple[dict, dict]:
    """Exact M4 (n=300) + 3-arm Sec 3 oracle ladder + Sec 2 Key-Swap (n=12) using 13c Level-1/Level-2."""
    print(f"\n[GATE 2B / M4 + Sec 2] Autonomous Closed-Loop (n=300) + Sec 2 Key-Swap (n=12, 0.0 prompt schema) ...")
    model.eval()
    rng = np.random.default_rng(SEEDS["m4_test_turns"])
    test_tools = gl13c["tools"]["test"]
    test_ifaces = gl13c["interfaces"]["test"]
    pos_test = list(gl13c["pos_examples"]["test"])
    notool_test = list(gl13c["notool_chat"]["test"])
    prose_test = list(st_data["test_prompts"])

    tool_fam = [int(t["family_id"]) for t in test_tools]
    fam_to_def_tid = {}
    for tid, f in enumerate(tool_fam):
        fam_to_def_tid.setdefault(f, tid)
    all_fam_tids = list(fam_to_def_tid.values())

    all_iface_vecs = model.encode_option_texts_ids(
        [tok.encode(it["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for it in test_ifaces],
        eos_id, device, eval_batch_size=128,
    ).float()
    r_iface_vecs = model.reinject_vec(all_iface_vecs)
    test_pbank, e_done = precompute_param_bank_13c(model, test_ifaces, tok, eos_id, device)

    steer_vecs_test = [
        model.encode_option_texts_ids(
            [tok.encode(d, add_special_tokens=False)[:64] for d in st_data["desc_eval"][m][2:4]],
            eos_id, device,
        ).float()
        for m in STEERING_MODES
    ]

    # Exact same 300 held-out test turns (seed=2228)
    turns = []
    sel_p = rng.choice(len(pos_test), size=100, replace=False)
    for idx in sel_p:
        ex = pos_test[int(idx)]
        tid = int(ex["tool_id"])
        pos_iid = int(ex["interface_id"])
        dist_iids = fa5._sample_family_disjoint_distractors(
            rng, test_tools, tool_fam, all_fam_tids, tid_exclude=tid, fam_exclude=tool_fam[tid], n_hard=7, total_need=15
        )
        cands = [pos_iid] + dist_iids
        perm = rng.permutation(16).tolist()
        cands = [cands[k] for k in perm]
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

    rem_pos = [i for i in range(len(pos_test)) if i not in set(sel_p.tolist())]
    for idx in rng.choice(rem_pos, size=50, replace=False):
        ex = pos_test[int(idx)]
        tid = int(ex["tool_id"])
        cands = fa5._sample_family_disjoint_distractors(
            rng, test_tools, tool_fam, all_fam_tids, tid_exclude=tid, fam_exclude=tool_fam[tid], n_hard=8, total_need=16
        )
        rng.shuffle(cands)
        turns.append({
            "kind": "null_del",
            "prompt": ex["prompt"],
            "menu_iids": cands,
            "menu_vecs": all_iface_vecs[torch.tensor(cands, device=device)],
            "true_slot": -1,
        })

    for idx in rng.choice(len(notool_test), size=25, replace=False):
        cands = fa5._sample_family_disjoint_distractors(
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
        cands = fa5._sample_family_disjoint_distractors(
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

    p_ids_all = [tok.encode(t["prompt"], add_special_tokens=False)[-192:] for t in turns]
    qs = [model.encode_prompt_last_q(p_ids_all[s : s + 32], eos_id, device) for s in range(0, len(turns), 32)]
    q_all = torch.cat(qs, dim=0)

    perm_rng = np.random.default_rng(SEEDS["m4_order_perm"])
    l2_perm_rng = np.random.default_rng(SEEDS["m4_l2_order_perm"])
    l1_order_diff = 0.0
    logits_all = []
    for i, t in enumerate(turns):
        q_i = q_all[i : i + 1]
        mv = t["menu_vecs"]
        lg = model.score_options(q_i, mv.unsqueeze(0))[0].cpu().numpy()
        logits_all.append(lg)
        p_ord = perm_rng.permutation(len(mv)).tolist()
        lg_perm = model.score_options(q_i, mv[p_ord].unsqueeze(0))[0].cpu().numpy()
        l1_order_diff = max(l1_order_diff, float(np.abs(lg_perm - lg[p_ord]).max()))
    assert l1_order_diff == 0.0, f"L1 order invariance violated: {l1_order_diff}"

    l2_cache: dict[tuple[int, int | None], dict] = {}
    l2_order_diff_max = 0.0

    def gen_l2_or_plain(turn_idx: int, chosen_iid: int | None) -> dict:
        nonlocal l2_order_diff_max
        key = (turn_idx, chosen_iid)
        if key in l2_cache:
            return l2_cache[key]
        p_ids = p_ids_all[turn_idx]
        if chosen_iid is None:
            g_ids, _ = model.generate_with_reinjection(p_ids, None, eos_id, device, max_new_tokens=64)
            res = {"json_str": tok.decode(g_ids, skip_special_tokens=True).strip(), "emitted_keys": [], "n_l2_hops": 0, "n_val_tokens": len(g_ids), "hit_token_cap": False, "l2_order_diff": 0.0}
        else:
            iface = test_ifaces[chosen_iid]
            e_p, sub_map = get_tool_l2_vecs_13c(iface, test_pbank, model.d, device)
            res = decode_level2_kv_13c(
                model, p_ids, r_iface_vecs[chosen_iid], e_p, e_done, list(iface["param_keys"]),
                tok, eos_id, device, open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids,
                e_sub_param_map=sub_map, delta_done=delta_done, max_new_tokens=max_new_tokens,
                check_l2_order_perm=l2_perm_rng,
            )
            l2_order_diff_max = max(l2_order_diff_max, float(res["l2_order_diff"]))
        l2_cache[key] = res
        return res

    # Score M4 autonomous turns (300) + 3-arm Sec 3 oracle ladder on the 100 tool_pos turns
    by_kind = {k: {"n": 0, "route_ok": 0, "exec_ok": 0, "joint_ok": 0} for k in ("tool_pos", "null_del", "null_chat", "null_prose", "steer_cued")}
    steer_per_mode = {m: {"n": 0, "route_ok": 0, "joint_ok": 0} for m in STEERING_MODES}
    arm_stats = {
        a: {"n": 0, "routed": 0, "valid": 0, "t_sub_c_chosen": 0, "t_sub_c_true": 0, "exact": 0, "tp": 0, "fp": 0, "fn": 0}
        for a in ("a_actual_closed_loop", "b_oracle_gate", "c_oracle_option")
    }

    for i, t in enumerate(turns):
        kind = t["kind"]
        lg = logits_all[i]
        by_kind[kind]["n"] += 1

        if kind == "tool_pos":
            abstain = float(lg.max()) <= tau_tool
            m_star = -1 if abstain else int(lg.argmax())
            route_ok = (not abstain) and (m_star == t["true_slot"])
            gold_keys = set(json.loads(t["target_json"]).keys())
            true_schema = set(t["schema_keys"])

            # Arm (a): actual closed loop
            chosen_a = None if abstain else t["menu_iids"][m_star]
            dec_a = gen_l2_or_plain(i, chosen_a)
            obj_a = parse_strict_json_object(dec_a["json_str"]) if chosen_a is not None else None
            exec_ok = (obj_a is not None) and (chosen_a is not None) and (set(obj_a.keys()) <= set(test_ifaces[chosen_a]["param_keys"]))
            joint_ok = route_ok and (obj_a is not None) and (set(obj_a.keys()) <= true_schema)
            by_kind[kind]["route_ok"] += int(route_ok)
            by_kind[kind]["exec_ok"] += int(exec_ok)
            by_kind[kind]["joint_ok"] += int(joint_ok)

            # Evaluate all 3 Sec 3 ladder arms
            arm_choices = {
                "a_actual_closed_loop": chosen_a,
                "b_oracle_gate": t["menu_iids"][int(lg.argmax())],
                "c_oracle_option": t["true_iid"],
            }
            for aname, ciid in arm_choices.items():
                st = arm_stats[aname]
                st["n"] += 1
                st["routed"] += int(ciid == t["true_iid"])
                dec = gen_l2_or_plain(i, ciid)
                obj = parse_strict_json_object(dec["json_str"]) if ciid is not None else None
                if obj is not None:
                    st["valid"] += 1
                    pk = set(obj.keys())
                    st["t_sub_c_chosen"] += int(pk <= set(test_ifaces[ciid]["param_keys"]))
                    st["t_sub_c_true"] += int(pk <= true_schema)
                    st["exact"] += int(pk == gold_keys)
                    st["tp"] += len(pk & gold_keys)
                    st["fp"] += len(pk - gold_keys)
                    st["fn"] += len(gold_keys - pk)
                else:
                    st["fn"] += len(gold_keys)
        elif kind.startswith("null_"):
            abstain = float(lg.max()) <= tau_tool
            chosen_iid = None if abstain else t["menu_iids"][int(lg.argmax())]
            dec = gen_l2_or_plain(i, chosen_iid)
            no_json = parse_tool_json(dec["json_str"]) is None and (not dec["json_str"].startswith("{"))
            by_kind[kind]["route_ok"] += int(abstain)
            by_kind[kind]["exec_ok"] += int(no_json)
            by_kind[kind]["joint_ok"] += int(abstain and no_json)
        else:  # steer_cued
            abstain = float(lg.max()) <= tau_steer
            m_star = -1 if abstain else int(lg.argmax())
            route_ok = (not abstain) and (m_star == t["true_slot"])
            r_in = None if abstain else t["reinj_vecs"][m_star]
            g_ids, _ = model.generate_with_reinjection(p_ids_all[i], r_in, eos_id, device, max_new_tokens=64)
            txt = tok.decode(g_ids, skip_special_tokens=True)
            exec_ok = bool(verify_mode(t["mode"], txt, fr_model))
            joint_ok = route_ok and exec_ok
            by_kind[kind]["route_ok"] += int(route_ok)
            by_kind[kind]["exec_ok"] += int(exec_ok)
            by_kind[kind]["joint_ok"] += int(joint_ok)
            steer_per_mode[t["mode"]]["n"] += 1
            steer_per_mode[t["mode"]]["route_ok"] += int(route_ok)
            steer_per_mode[t["mode"]]["joint_ok"] += int(joint_ok)

    assert l2_order_diff_max == 0.0, f"L2 order invariance violated: {l2_order_diff_max}"

    def _fmt_arm(st):
        n = max(1, st["n"])
        v = max(1, st["valid"])
        prec = st["tp"] / max(1, st["tp"] + st["fp"])
        rec = st["tp"] / max(1, st["tp"] + st["fn"])
        f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
        return {
            "n": st["n"],
            "route_top1": round(st["routed"] / n, 4),
            "valid_json_no_dup": round(st["valid"] / n, 4),
            "schema_compliant_T_sub_C_over_valid_chosen": round(st["t_sub_c_chosen"] / v, 4),
            "schema_compliant_T_sub_C_over_valid_true": round(st["t_sub_c_true"] / v, 4),
            "exact_key_match": round(st["exact"] / n, 4),
            "key_precision_micro": round(prec, 4),
            "key_recall_micro": round(rec, 4),
            "key_f1_micro": round(f1, 4),
        }

    null_n = sum(by_kind[k]["n"] for k in ("null_del", "null_chat", "null_prose"))
    null_j = sum(by_kind[k]["joint_ok"] for k in ("null_del", "null_chat", "null_prose"))
    null_r = sum(by_kind[k]["route_ok"] for k in ("null_del", "null_chat", "null_prose"))
    tot_j = by_kind["tool_pos"]["joint_ok"] + null_j + by_kind["steer_cued"]["joint_ok"]

    m4_res = {
        "n_turns": 300,
        "overall_joint_success": round(tot_j / 300.0, 4),
        "order_invariance_l1_max_diff": l1_order_diff,
        "order_invariance_l2_max_diff": l2_order_diff_max,
        "breakdown": {
            "tool_pos": {
                "n": by_kind["tool_pos"]["n"],
                "route_ok": round(by_kind["tool_pos"]["route_ok"] / by_kind["tool_pos"]["n"], 4),
                "joint_success": round(by_kind["tool_pos"]["joint_ok"] / by_kind["tool_pos"]["n"], 4),
            },
            "null_all": {
                "n": null_n,
                "route_ok": round(null_r / null_n, 4),
                "joint_success": round(null_j / null_n, 4),
                "by_subkind": {
                    k: round(by_kind[k]["joint_ok"] / by_kind[k]["n"], 4)
                    for k in ("null_del", "null_chat", "null_prose")
                },
            },
            "steer_cued": {
                "n": by_kind["steer_cued"]["n"],
                "route_ok": round(by_kind["steer_cued"]["route_ok"] / by_kind["steer_cued"]["n"], 4),
                "joint_success": round(by_kind["steer_cued"]["joint_ok"] / by_kind["steer_cued"]["n"], 4),
                "per_mode": {
                    m: {
                        "n": steer_per_mode[m]["n"],
                        "route_ok": f"{steer_per_mode[m]['route_ok']}/{steer_per_mode[m]['n']}",
                        "joint_ok": f"{steer_per_mode[m]['joint_ok']}/{steer_per_mode[m]['n']}",
                    }
                    for m in STEERING_MODES
                },
            },
        },
        "oracle_ladder_100_unseen_tools": {a: _fmt_arm(st) for a, st in arm_stats.items()},
    }

    # ---- Sec 2 Paraphrase vs Key-Swap (n=12, ZERO prompt schema text) ----
    ab_switched = 0
    ab_key_hits = 0
    ap_exact = 0
    sec2_rows = []
    for name, desc, query, kA, kB, _ in e12v6.KEY_SWAP_PAIRS:
        desc_p = e12v6.KEY_SWAP_PARAPHRASES[name]
        p_ids = tok.encode(f"USER: {query}\n\nASSISTANT:", add_special_tokens=False)[-192:]
        opt_A = f"TOOL: {name} | {desc} | params: {kA} | REQ: {kA}"
        opt_Ap = f"TOOL: {name} | {desc_p} | params: {kA} | REQ: {kA}"
        opt_B = f"TOOL: {name} | {desc} | params: {kB} | REQ: {kB}"

        e_t3 = model.encode_option_texts_ids(
            [tok.encode(o, add_special_tokens=False)[:OPT_MAX_TOK_L1] for o in (opt_A, opt_Ap, opt_B)],
            eos_id, device,
        ).float()
        r_t3 = model.reinject_vec(e_t3)

        # Untyped minimal param texts (matching drop_meta training distribution)
        e_pA = model.encode_option_texts_ids(
            [tok.encode(format_param_opt_13c(name, kA, None), add_special_tokens=False)[:OPT_MAX_TOK_L2]],
            eos_id, device,
        ).float()
        e_pB = model.encode_option_texts_ids(
            [tok.encode(format_param_opt_13c(name, kB, None), add_special_tokens=False)[:OPT_MAX_TOK_L2]],
            eos_id, device,
        ).float()

        dA = decode_level2_kv_13c(
            model, p_ids, r_t3[0], e_pA, e_done, [kA], tok, eos_id, device,
            open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids,
            delta_done=delta_done, max_new_tokens=max_new_tokens,
        )
        dAp = decode_level2_kv_13c(
            model, p_ids, r_t3[1], e_pA, e_done, [kA], tok, eos_id, device,
            open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids,
            delta_done=delta_done, max_new_tokens=max_new_tokens,
        )
        dB = decode_level2_kv_13c(
            model, p_ids, r_t3[2], e_pB, e_done, [kB], tok, eos_id, device,
            open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids,
            delta_done=delta_done, max_new_tokens=max_new_tokens,
        )
        oA = parse_strict_json_object(dA["json_str"])
        oAp = parse_strict_json_object(dAp["json_str"])
        oB = parse_strict_json_object(dB["json_str"])
        kA_set = set(oA.keys()) if oA else set()
        kAp_set = set(oAp.keys()) if oAp else set()
        kB_set = set(oB.keys()) if oB else set()
        sw_A = {kA} == kA_set
        sw_B = {kB} == kB_set
        ab_key_hits += int(sw_A) + int(sw_B)
        ab_switched += int(sw_A and sw_B)
        ap_exact += int(oA is not None and oAp is not None and kA_set == kAp_set and kA_set == {kA})
        sec2_rows.append({"name": name, "A": dA["json_str"], "Ap": dAp["json_str"], "B": dB["json_str"], "sw_ok": bool(sw_A and sw_B)})

    sec2_res = {
        "n_pairs": len(e12v6.KEY_SWAP_PAIRS),
        "ab_switched_count": ab_switched,
        "ab_key_hits_count": ab_key_hits,
        "a_vs_aprime_exact_keyset_count": ap_exact,
        "rows": sec2_rows,
    }
    la = m4_res["oracle_ladder_100_unseen_tools"]["a_actual_closed_loop"]
    print(
        f"  M4 (n=300): overall={m4_res['overall_joint_success']*100:.2f}% | "
        f"tool_pos={m4_res['breakdown']['tool_pos']['joint_success']*100:.1f}% | "
        f"null={m4_res['breakdown']['null_all']['joint_success']*100:.1f}% | "
        f"steer_cued={m4_res['breakdown']['steer_cued']['joint_success']*100:.1f}% "
        f"(FR={steer_per_mode['FRENCH_SWITCH']['route_ok']}/{steer_per_mode['FRENCH_SWITCH']['n']} route, "
        f"{steer_per_mode['FRENCH_SWITCH']['joint_ok']}/{steer_per_mode['FRENCH_SWITCH']['n']} joint)"
    )
    print(
        f"  L2 Arm-(a): valid={la['valid_json_no_dup']*100:.1f}%, T<=C/val={la['schema_compliant_T_sub_C_over_valid_chosen']*100:.1f}%, "
        f"exact={la['exact_key_match']*100:.1f}%, F1={la['key_f1_micro']*100:.2f}% | "
        f"Sec 2: A vs B={ab_switched}/12 ({ab_key_hits}/24), A vs A'={ap_exact}/12"
    )
    return m4_res, sec2_res


@torch.no_grad()
def run_gate3_resident_steering_13c(
    model: UnifiedLoopS2LM,
    tok,
    st_data: dict,
    fr_model: dict,
    eos_id: int,
    device: torch.device,
    n_prompts: int = 30,
    max_new_tokens: int = 64,
) -> tuple[dict, bool, dict]:
    """Exact Audit 2 / 13a Gate 4 resident steering protocol (asserting cosine >= 0.9999 without BF16 1-ULP tie crash)."""
    print(f"\n[GATE 3 / Sec 6] Native Resident Turn-2 Steering Hygiene (n={n_prompts*6}, resident vs compact_replay) ...")
    model.eval()
    t0 = time.time()
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    arms = ("resident", "compact_replay")

    test_prompts = st_data["test_prompts"]
    t1_ids_list = [tok.encode(test_prompts[i]["prompt"], add_special_tokens=False)[-128:] for i in range(n_prompts)]
    t2_ids_list = [tok.encode(test_prompts[50 + i]["prompt"], add_special_tokens=False)[-128:] for i in range(n_prompts)]
    sep_ids = tok.encode("\n\n", add_special_tokens=False)

    e_t1_list = [emb_layer(torch.tensor(ids, dtype=torch.long, device=device)) for ids in t1_ids_list]
    e_sep_t2_list = [emb_layer(torch.tensor(sep_ids + ids, dtype=torch.long, device=device)) for ids in t2_ids_list]

    r_by_mode: dict[str, torch.Tensor] = {}
    for mode in STEERING_MODES:
        d_ids = [tok.encode(d, add_special_tokens=False)[:64] for d in st_data["desc_eval"][mode]]
        r_by_mode[mode] = model.reinject_vec(model.encode_option_texts_ids(d_ids, eos_id, device))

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
                e_t2_b, e_g_b = e_t2.unsqueeze(0), e_g.unsqueeze(0)

                step0_by_arm = {}
                for arm in arms:
                    past_a = caches[arm]
                    torch.cuda.synchronize(device)
                    t_su0 = time.perf_counter()
                    if arm == "resident":
                        mask_in = torch.ones((1, L_1 + L_2), dtype=torch.long, device=device)
                        pos_in = torch.arange(L_1, L_1 + L_2, dtype=torch.long, device=device).unsqueeze(0)
                    else:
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

    assert float(np.mean(sanity_res_full_cos)) >= 0.9999, f"Gate 3 KV cos failed: {np.mean(sanity_res_full_cos):.6f}"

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
            offs = [float(np.mean([verify_mode(mo, t, fr_model) for mo in STEERING_MODES if mo != mode])) for t in txts]
            lens = [len(g) for g in gens]

            ar = arm_rollouts[arm]
            bmm = b1_metrics[arm]["by_mode"][mode]
            ar["per_mode"][mode] = {
                "n": n_prompts,
                "eos_rank_median": float(np.median(bmm["eos_rank"])),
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
    gate3_det = {
        "resident_empty_eos_le_2pct": res_ov["empty_eos_rate"] <= 0.02,
        "resident_bleed_all_le_2pct": res_ov["mode_bleed_all"] <= 0.02,
        "resident_bleed_nonempty_le_2pct": res_ov["mode_bleed_nonempty"] <= 0.02,
        "resident_mean_len_ge_25": res_ov["mean_len_tok"] >= 25.0,
    }
    gate3_pass = bool(all(gate3_det.values()))
    print(
        f"  resident       : empty={res_ov['empty_eos_rate']*100:5.2f}% ({res_ov['empty_eos_count']}/{res_ov['n']}) | "
        f"bleed(all/ne)={res_ov['mode_bleed_all']*100:5.2f}/{res_ov['mode_bleed_nonempty']*100:5.2f}% | "
        f"len={res_ov['mean_len_tok']:.1f} tok | su=0.00ms | sanity_cos={np.mean(sanity_res_full_cos):.6f} (ft={sum(sanity_res_full_ft)}/12)"
    )
    print(
        f"  compact_replay : empty={cmp_ov['empty_eos_rate']*100:5.2f}% ({cmp_ov['empty_eos_count']}/{cmp_ov['n']}) | "
        f"bleed(all/ne)={cmp_ov['mode_bleed_all']*100:5.2f}/{cmp_ov['mode_bleed_nonempty']*100:5.2f}% | "
        f"len={cmp_ov['mean_len_tok']:.1f} tok | su={cmp_ov['state_update_ms_mean']:.2f}ms -> [GATE 3]: {'PASS' if gate3_pass else 'FAIL'}"
    )
    return {
        "n_episodes_per_arm": n_prompts * len(STEERING_MODES),
        "t1_fixed_pass_by_mode": {m: round(v, 4) for m, v in t1_pass_by_mode.items()},
        "sanity_checks": {
            "resident_vs_full_cos_n12": round(float(np.mean(sanity_res_full_cos)), 6),
            "resident_vs_full_first_tok_n12": round(float(np.mean(sanity_res_full_ft)), 4),
            "batched_vs_b1_cos_n24": round(float(np.mean(batch_vs_b1_cos)), 6),
        },
        "arms": arms_out,
        "samples_prompt0": samples_p0,
        "seconds": round(time.time() - t0, 1),
    }, gate3_pass, gate3_det


# ==============================================================================
# GATE 4 — CONDITIONAL 1-HOP VS. 2-HOP TOOL CHAINING (n=100, RESIDENT)
# ==============================================================================

@torch.no_grad()
def run_gate4_conditional_chaining_13c(
    model: UnifiedLoopS2LM,
    tok,
    gl13c: dict,
    chains2: dict,
    eos_id: int,
    device: torch.device,
    tau_tool: float,
    delta_done: float,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    n_1hop: int = 50,
    n_2hop_dd: int = 30,
    n_2hop_dual: int = 20,
    max_new_tokens: int = 128,
) -> tuple[dict, bool, dict]:
    """Gate 4: Conditional 1-Hop (n=50) vs. 2-Hop (n=50: 30 data-dep + 20 dual) under resident KV cache."""
    print(f"\n[GATE 4 / Chaining] Conditional 1-Hop (n={n_1hop}) vs. 2-Hop (n={n_2hop_dd}+{n_2hop_dual}) under resident KV ...")
    model.eval()
    t0 = time.time()
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype

    test_tools = gl13c["tools"]["test"]
    test_ifaces = gl13c["interfaces"]["test"]
    tool_fam = [int(t["family_id"]) for t in test_tools]
    fam_to_def_tid = {}
    for tid, f in enumerate(tool_fam):
        fam_to_def_tid.setdefault(f, tid)
    all_fam_tids = list(fam_to_def_tid.values())

    gl_iface_vecs = model.encode_option_texts_ids(
        [tok.encode(it["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for it in test_ifaces],
        eos_id, device, eval_batch_size=128,
    ).float()
    gl_r_vecs = model.reinject_vec(gl_iface_vecs)

    c2_tools = chains2["tools"]["test"]
    c2_vecs = model.encode_option_texts_ids(
        [tok.encode(t["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for t in c2_tools],
        eos_id, device, eval_batch_size=64,
    ).float()
    c2_r_vecs = model.reinject_vec(c2_vecs)

    pbank, e_done = precompute_param_bank_13c(model, list(test_ifaces) + list(c2_tools), tok, eos_id, device)

    def greedy_prose(q_start, past_in, pos_in, limit):
        out_ids = []
        qc = q_start
        p_c = past_in
        cp = pos_in
        for _ in range(limit):
            nxt = int(F.linear(qc, model.w_vocab).argmax(dim=-1).item())
            if nxt == eos_id:
                break
            out_ids.append(nxt)
            out_s = model.base.model(
                inputs_embeds=emb_layer(torch.tensor([[nxt]], dtype=torch.long, device=device)),
                position_ids=torch.tensor([[cp]], dtype=torch.long, device=device),
                past_key_values=p_c, use_cache=True,
            )
            p_c = out_s.past_key_values
            qc = out_s.last_hidden_state[0, -1]
            cp += 1
        return out_ids, p_c, cp

    # ---- PART A: 1-HOP UNSEEN TOOLS (n=50) ----
    rng1 = np.random.default_rng(SEEDS["gate4_1hop"])
    mt_test = list(gl13c["multiturn_examples"]["test"])
    sel_1h = rng1.choice(len(mt_test), size=min(n_1hop, len(mt_test)), replace=False)
    recs_1h = []

    for ep_i, idx in enumerate(sel_1h):
        ex = mt_test[int(idx)]
        tid, pos_iid = int(ex["tool_id"]), int(ex["interface_id"])
        dist_iids = fa5._sample_family_disjoint_distractors(
            rng1, test_tools, tool_fam, all_fam_tids, tid_exclude=tid, fam_exclude=tool_fam[tid], n_hard=7, total_need=15
        )
        cands = [pos_iid] + dist_iids
        perm = rng1.permutation(16).tolist()
        cands = [cands[k] for k in perm]
        true_slot = cands.index(pos_iid)
        menu_vecs = gl_iface_vecs[torch.tensor(cands, device=device)].unsqueeze(0)

        p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
        with model.use_adapter_mode("ctx"):
            out_p = model.base.model(input_ids=torch.tensor([p_ids], dtype=torch.long, device=device), use_cache=True)
            past_p = out_p.past_key_values
            lg1 = model.score_options(out_p.last_hidden_state[:, -1, :], menu_vecs)[0]
            t1_abstain = float(lg1.max().item()) <= tau_tool
            m_star = -1 if t1_abstain else int(lg1.argmax().item())

        if t1_abstain:
            recs_1h.append({
                "ep": ep_i, "tool": ex["tool_name"], "prompt": ex["prompt"],
                "t1_fired": False, "t1_valid": False, "post_refire": None, "post_max_lg": None,
                "t2_empty": None, "t2_echo": None, "has_leaves": bool(ex["has_checkable_leaves"]),
                "t2_grounded": False, "t2_answer": "",
            })
            continue

        ciid = cands[m_star]
        ciface = test_ifaces[ciid]
        e_p, sub_m = get_tool_l2_vecs_13c(ciface, pbank, model.d, device)
        dec = decode_level2_kv_13c(
            model, p_ids, gl_r_vecs[ciid], e_p, e_done, list(ciface["param_keys"]),
            tok, eos_id, device, open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids,
            e_sub_param_map=sub_m, delta_done=delta_done, max_new_tokens=max_new_tokens,
            past_ctx=past_p, cur_pos_init=len(p_ids), return_kv=True,
        )
        t1_obj = parse_strict_json_object(dec["json_str"])
        t1_valid = t1_obj is not None

        resp_ids = encode_tool_response_block_ids(tok, ex["tool_response_str"])
        e_resp = emb_layer(torch.tensor(resp_ids, dtype=torch.long, device=device)).unsqueeze(0)
        past, cur_pos = dec["past"], int(dec["cur_pos"])
        with model.use_adapter_mode("ctx"):
            out_r = model.base.model(
                inputs_embeds=e_resp,
                position_ids=torch.arange(cur_pos, cur_pos + len(resp_ids), dtype=torch.long, device=device).unsqueeze(0),
                past_key_values=past, use_cache=True,
            )
            past = out_r.past_key_values
            q_post = out_r.last_hidden_state[:, -1, :]
            cur_pos += len(resp_ids)
            lg_post = model.score_options(q_post, menu_vecs)[0]
            post_max = float(lg_post.max().item())
            post_refire = post_max > tau_tool
            t2_ids, _, _ = greedy_prose(q_post[0], past, cur_pos, max_new_tokens)

        t2_txt = tok.decode(t2_ids, skip_special_tokens=True).strip()
        t2_empty = (len(t2_ids) == 0) or (len(t2_txt) == 0)
        t2_echo = t2_txt.startswith("{") or (parse_tool_json(t2_txt) is not None)
        gnd = check_payload_grounding(ex["tool_response_json"], t2_txt)
        recs_1h.append({
            "ep": ep_i, "tool": ex["tool_name"], "chosen": ciface["name"],
            "prompt": ex["prompt"], "t1_json": dec["json_str"], "resp1": ex["tool_response_str"],
            "t1_fired": True, "t1_route_ok": m_star == true_slot, "t1_valid": t1_valid,
            "post_refire": post_refire, "post_max_lg": round(post_max, 3),
            "t2_empty": t2_empty, "t2_echo": t2_echo,
            "has_leaves": bool(gnd["has_checkable_leaves"]), "t2_grounded": bool(gnd["grounded"]),
            "t2_answer": t2_txt,
        })

    # ---- PART B: 2-HOP UNSEEN TOOL CHAINS (n=50: exact 30 data_dependent + 20 sequential_dual) ----
    rng2 = np.random.default_rng(SEEDS["gate4_2hop"])
    c2_te = list(chains2["episodes"]["test"])
    dd_pool = [e for e in c2_te if e["kind"] == "data_dependent"]
    du_pool = [e for e in c2_te if e["kind"] == "sequential_dual"]
    assert len(dd_pool) >= n_2hop_dd and len(du_pool) >= n_2hop_dual
    sel_dd = [dd_pool[int(i)] for i in rng2.choice(len(dd_pool), size=n_2hop_dd, replace=False)]
    sel_du = [du_pool[int(i)] for i in rng2.choice(len(du_pool), size=n_2hop_dual, replace=False)]
    sel_2h = sel_dd + sel_du
    recs_2h = []
    kv2_cos, kv2_ft = [], []

    for ep_i, ep in enumerate(sel_2h):
        t1_id, t2_id = int(ep["tool1_id"]), int(ep["tool2_id"])
        other_c2 = [t["id"] for t in c2_tools if t["id"] not in (t1_id, t2_id)]
        rng2.shuffle(other_c2)
        d_gl = fa5._sample_family_disjoint_distractors(
            rng2, test_tools, tool_fam, all_fam_tids, tid_exclude=None, fam_exclude=None, n_hard=0, total_need=10
        )
        # Shared M=16 menu reused across Turn-1, post-r1, and post-r2!
        cands_meta = [("c2", t1_id), ("c2", t2_id)] + [("c2", t) for t in other_c2[:4]] + [("gl", i) for i in d_gl]
        perm = rng2.permutation(16).tolist()
        cands_meta = [cands_meta[k] for k in perm]
        slot_t1 = cands_meta.index(("c2", t1_id))
        slot_t2 = cands_meta.index(("c2", t2_id))
        menu_vecs = torch.stack([
            c2_vecs[idx] if src == "c2" else gl_iface_vecs[idx] for src, idx in cands_meta
        ], dim=0).unsqueeze(0)

        p_ids = tok.encode(ep["prompt"], add_special_tokens=False)[-192:]
        with model.use_adapter_mode("ctx"):
            out_p = model.base.model(input_ids=torch.tensor([p_ids], dtype=torch.long, device=device), use_cache=True)
            past_p = out_p.past_key_values
            lg1 = model.score_options(out_p.last_hidden_state[:, -1, :], menu_vecs)[0]
            h1_abstain = float(lg1.max().item()) <= tau_tool
            m1 = -1 if h1_abstain else int(lg1.argmax().item())

        h1_route_ok = (not h1_abstain) and (m1 == slot_t1)
        if h1_abstain:
            recs_2h.append({
                "ep": ep_i, "kind": ep["kind"], "family": ep["family"], "prompt": ep["prompt"],
                "t1_name": ep["tool1_name"], "t2_name": ep["tool2_name"],
                "h1_fired": False, "h1_route_ok": False, "h1_valid": False, "h1_exact": False,
                "post_r1_fired": False, "post_r1_top1_t2": False, "post_r1_self_loop_t1": False,
                "h2_valid_tc_exact": False, "handoff_ok": False,
                "post_r2_refire": None, "final_empty": None, "final_grounded": False,
                "h1_json": "", "h2_json": "", "final_answer": "",
            })
            continue

        s1_src, s1_idx = cands_meta[m1]
        spec1 = c2_tools[s1_idx] if s1_src == "c2" else test_ifaces[s1_idx]
        r_v1 = c2_r_vecs[s1_idx] if s1_src == "c2" else gl_r_vecs[s1_idx]
        e_p1, sub_m1 = get_tool_l2_vecs_13c(spec1, pbank, model.d, device)

        dec1 = decode_level2_kv_13c(
            model, p_ids, r_v1, e_p1, e_done, list(spec1["param_keys"]),
            tok, eos_id, device, open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids,
            e_sub_param_map=sub_m1, delta_done=delta_done, max_new_tokens=max_new_tokens,
            past_ctx=past_p, cur_pos_init=len(p_ids), return_kv=True,
        )
        obj1 = parse_strict_json_object(dec1["json_str"])
        gold1 = json.loads(ep["call1_json"])
        h1_valid = (obj1 is not None) and h1_route_ok and (set(obj1.keys()) <= set(spec1["param_keys"]))
        h1_exact = h1_valid and (set(obj1.keys()) == set(gold1.keys()))

        # Append <tool_response_1> onto LIVE resident KV cache (0.00 ms replay!)
        r1_ids = encode_tool_response_block_ids(tok, ep["resp1_str"])
        e_r1 = emb_layer(torch.tensor(r1_ids, dtype=torch.long, device=device)).unsqueeze(0)
        past, cur_pos = dec1["past"], int(dec1["cur_pos"])
        with model.use_adapter_mode("ctx"):
            out_r1 = model.base.model(
                inputs_embeds=e_r1,
                position_ids=torch.arange(cur_pos, cur_pos + len(r1_ids), dtype=torch.long, device=device).unsqueeze(0),
                past_key_values=past, use_cache=True,
            )
            past = out_r1.past_key_values
            q_r1 = out_r1.last_hidden_state[:, -1, :]
            cur_pos += len(r1_ids)
            lg_r1 = model.score_options(q_r1, menu_vecs)[0]
            r1_max = float(lg_r1.max().item())
            post_r1_fired = r1_max > tau_tool
            m2 = -1 if not post_r1_fired else int(lg_r1.argmax().item())

        post_r1_top1_t2 = post_r1_fired and (m2 == slot_t2)
        post_r1_self_loop = post_r1_fired and (m2 == slot_t1)

        if not post_r1_fired:
            recs_2h.append({
                "ep": ep_i, "kind": ep["kind"], "family": ep["family"], "prompt": ep["prompt"],
                "t1_name": ep["tool1_name"], "t2_name": ep["tool2_name"],
                "h1_fired": True, "h1_route_ok": h1_route_ok, "h1_valid": h1_valid, "h1_exact": h1_exact,
                "post_r1_fired": False, "post_r1_top1_t2": False, "post_r1_self_loop_t1": False,
                "post_r1_max_lg": round(r1_max, 3), "post_r1_t2_lg": round(float(lg_r1[slot_t2].item()), 3),
                "post_r1_t1_lg": round(float(lg_r1[slot_t1].item()), 3),
                "h2_valid_tc_exact": False, "handoff_ok": False,
                "post_r2_refire": None, "final_empty": None, "final_grounded": False,
                "h1_json": dec1["json_str"], "resp1": ep["resp1_str"], "h2_json": "", "final_answer": "",
            })
            continue

        # Hop 2: Level-2 decode directly onto LIVE resident KV cache (R_in(e_1) stays resident!)
        s2_src, s2_idx = cands_meta[m2]
        spec2 = c2_tools[s2_idx] if s2_src == "c2" else test_ifaces[s2_idx]
        r_v2 = c2_r_vecs[s2_idx] if s2_src == "c2" else gl_r_vecs[s2_idx]
        e_p2, sub_m2 = get_tool_l2_vecs_13c(spec2, pbank, model.d, device)

        dec2 = decode_level2_kv_13c(
            model, p_ids, r_v2, e_p2, e_done, list(spec2["param_keys"]),
            tok, eos_id, device, open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids,
            e_sub_param_map=sub_m2, delta_done=delta_done, max_new_tokens=max_new_tokens,
            past_ctx=past, cur_pos_init=cur_pos, return_kv=True,
        )
        obj2 = parse_strict_json_object(dec2["json_str"])
        gold2 = json.loads(ep["call2_json"])
        h2_valid_tc_exact = (
            post_r1_top1_t2
            and (obj2 is not None)
            and (set(obj2.keys()) <= set(spec2["param_keys"]))
            and (set(obj2.keys()) == set(gold2.keys()))
        )
        handoff_ok = False
        if ep["kind"] == "data_dependent" and obj2 is not None and post_r1_top1_t2:
            hk = ep["handoff_key"]
            if hk in obj2:
                handoff_ok = _values_match(obj2[hk], ep["handoff_val"])

        # Append <tool_response_2> onto LIVE resident KV cache (BOTH R_in(e_1) & R_in(e_2) resident!)
        r2_ids = encode_tool_response_block_ids(tok, ep["resp2_str"])
        e_r2 = emb_layer(torch.tensor(r2_ids, dtype=torch.long, device=device)).unsqueeze(0)
        past, cur_pos = dec2["past"], int(dec2["cur_pos"])
        with model.use_adapter_mode("ctx"):
            out_r2 = model.base.model(
                inputs_embeds=e_r2,
                position_ids=torch.arange(cur_pos, cur_pos + len(r2_ids), dtype=torch.long, device=device).unsqueeze(0),
                past_key_values=past, use_cache=True,
            )
            past = out_r2.past_key_values
            q_r2 = out_r2.last_hidden_state[:, -1, :]
            cur_pos += len(r2_ids)
            lg_r2 = model.score_options(q_r2, menu_vecs)[0]
            r2_max = float(lg_r2.max().item())
            post_r2_refire = r2_max > tau_tool

            # Exact multi-hop KV-equivalence sanity check on first 10 valid 2-hop episodes
            if h1_exact and h2_valid_tc_exact and len(kv2_cos) < 10 and obj1 is not None and obj2 is not None:
                # Reconstruct exact sequence in dec1/dec2 emitted key order
                def _rebuilt_call(obj_d, keys_ord, sp_d):
                    ordered_obj = {k: obj_d[k] for k in keys_ord if k in obj_d}
                    pl = plan_l2_call_13c(
                        ordered_obj, sp_d["name"], sp_d["param_keys"], sp_d.get("param_specs"),
                        tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, include_terminal_done=False,
                    )
                    rm = {}
                    for k, pl_v in pl["segments"]:
                        if k == "param_rin" and pl_v not in rm:
                            rm[pl_v] = model.reinject_vec(pbank[pl_v].unsqueeze(0))[0]
                    return materialize_l2_plan_embeds(pl["segments"], rm, emb_layer, device)

                e_c1_chk = _rebuilt_call(obj1, dec1["emitted_keys"], spec1)
                e_c2_chk = _rebuilt_call(obj2, dec2["emitted_keys"], spec2)
                seq_full = torch.cat([
                    emb_layer(torch.tensor(p_ids, dtype=torch.long, device=device)),
                    r_v1.to(w_dtype).unsqueeze(0), e_c1_chk, e_r1[0],
                    r_v2.to(w_dtype).unsqueeze(0), e_c2_chk, e_r2[0],
                ], dim=0).unsqueeze(0)
                if int(seq_full.shape[1]) == cur_pos:
                    q_full = model.base.model(
                        inputs_embeds=seq_full,
                        position_ids=torch.arange(cur_pos, dtype=torch.long, device=device).unsqueeze(0),
                        use_cache=False,
                    ).last_hidden_state[:, -1, :]
                    lgi = F.linear(q_r2, model.w_vocab).float()[0]
                    lgf = F.linear(q_full, model.w_vocab).float()[0]
                    kv2_cos.append(float(F.cosine_similarity(lgi.unsqueeze(0), lgf.unsqueeze(0)).item()))
                    kv2_ft.append(int(int(lgi.argmax().item()) == int(lgf.argmax().item())))

            fin_ids, _, _ = greedy_prose(q_r2[0], past, cur_pos, max_new_tokens)

        fin_txt = tok.decode(fin_ids, skip_special_tokens=True).strip()
        fin_empty = (len(fin_ids) == 0) or (len(fin_txt) == 0)
        gnd2 = check_payload_grounding(ep["resp2_json"], fin_txt)

        recs_2h.append({
            "ep": ep_i, "kind": ep["kind"], "family": ep["family"], "prompt": ep["prompt"],
            "t1_name": ep["tool1_name"], "t2_name": ep["tool2_name"], "chosen_h2": spec2["name"],
            "h1_fired": True, "h1_route_ok": h1_route_ok, "h1_valid": h1_valid, "h1_exact": h1_exact,
            "post_r1_fired": True, "post_r1_top1_t2": post_r1_top1_t2, "post_r1_self_loop_t1": post_r1_self_loop,
            "post_r1_max_lg": round(r1_max, 3), "post_r1_t2_lg": round(float(lg_r1[slot_t2].item()), 3),
            "post_r1_t1_lg": round(float(lg_r1[slot_t1].item()), 3),
            "h2_valid_tc_exact": h2_valid_tc_exact, "handoff_ok": handoff_ok,
            "handoff_key": ep["handoff_key"], "handoff_val": ep["handoff_val"],
            "post_r2_refire": post_r2_refire, "post_r2_max_lg": round(r2_max, 3),
            "final_empty": fin_empty, "final_grounded": bool(gnd2["grounded"]),
            "h1_json": dec1["json_str"], "resp1": ep["resp1_str"],
            "h2_json": dec2["json_str"], "resp2": ep["resp2_str"],
            "final_answer": fin_txt,
        })

    if kv2_cos:
        assert float(np.mean(kv2_cos)) >= 0.999, f"Gate 4 2-hop KV equiv failed: {np.mean(kv2_cos):.6f}"

    # Aggregate 1-Hop metrics (valid T1 + unconditional /50)
    v1 = [r for r in recs_1h if r["t1_fired"] and r["t1_valid"]]
    v1_n = max(1, len(v1))
    v1_chk = [r for r in v1 if r["has_leaves"]]
    m1_valid = {
        "n_valid_t1": len(v1),
        "empty_eos_rate": round(sum(1 for r in v1 if r["t2_empty"]) / v1_n, 4),
        "post_r1_refire_rate": round(sum(1 for r in v1 if r["post_refire"]) / v1_n, 4),
        "post_r1_null_rate": round(sum(1 for r in v1 if not r["post_refire"]) / v1_n, 4),
        "json_echo_rate": round(sum(1 for r in v1 if r["t2_echo"]) / v1_n, 4),
        "grounding_rate": round(sum(1 for r in v1_chk if r["t2_grounded"]) / max(1, len(v1_chk)), 4),
        "grounding_count": f"{sum(1 for r in v1_chk if r['t2_grounded'])}/{len(v1_chk)}",
    }
    m1_uncond = {
        "n": len(recs_1h),
        "post_r1_null_rate": round(sum(1 for r in recs_1h if r["t1_fired"] and not r["post_refire"]) / max(1, len(recs_1h)), 4),
        "grounding_rate": round(sum(1 for r in recs_1h if r["has_leaves"] and r["t2_grounded"]) / max(1, sum(1 for r in recs_1h if r["has_leaves"])), 4),
    }

    # Aggregate 2-Hop metrics (valid H1 + unconditional /50)
    v2 = [r for r in recs_2h if r["h1_valid"]]
    v2_n = max(1, len(v2))
    v2_dd = [r for r in v2 if r["kind"] == "data_dependent"]
    v2_r2 = [r for r in v2 if r["post_r1_fired"]]
    v2_r2_n = max(1, len(v2_r2))
    all_dd = [r for r in recs_2h if r["kind"] == "data_dependent"]

    m2_valid = {
        "n_valid_h1": len(v2),
        "n_valid_h1_dd": len(v2_dd),
        "post_r1_fire_top1_t2": round(sum(1 for r in v2 if r["post_r1_top1_t2"]) / v2_n, 4),
        "post_r1_self_loop_t1": round(sum(1 for r in v2 if r["post_r1_self_loop_t1"]) / v2_n, 4),
        "h2_valid_tc_exact": round(sum(1 for r in v2 if r["h2_valid_tc_exact"]) / v2_n, 4),
        "handoff_exact_dd": round(sum(1 for r in v2_dd if r["handoff_ok"]) / max(1, len(v2_dd)), 4),
        "handoff_exact_dd_count": f"{sum(1 for r in v2_dd if r['handoff_ok'])}/{len(v2_dd)}",
        "post_r2_refire_rate": round(sum(1 for r in v2_r2 if r["post_r2_refire"]) / v2_r2_n, 4),
        "final_empty_rate": round(sum(1 for r in v2_r2 if r["final_empty"]) / v2_r2_n, 4),
        "final_grounding_rate": round(sum(1 for r in v2_r2 if r["final_grounded"]) / v2_r2_n, 4),
    }
    m2_uncond = {
        "n": len(recs_2h),
        "post_r1_fire_top1_t2": round(sum(1 for r in recs_2h if r["post_r1_top1_t2"]) / len(recs_2h), 4),
        "h2_valid_tc_exact": round(sum(1 for r in recs_2h if r["h2_valid_tc_exact"]) / len(recs_2h), 4),
        "handoff_exact_dd": round(sum(1 for r in all_dd if r["handoff_ok"]) / max(1, len(all_dd)), 4),
        "final_grounding_rate": round(sum(1 for r in recs_2h if r["final_grounded"]) / len(recs_2h), 4),
    }
    combined_post_r1_bal = round(0.5 * (m2_valid["post_r1_fire_top1_t2"] + m1_valid["post_r1_null_rate"]), 4)

    g4_det = {
        "1hop_empty_le_2pct": m1_valid["empty_eos_rate"] <= 0.02,
        "1hop_post_r1_refire_le_5pct": m1_valid["post_r1_refire_rate"] <= 0.05,
        "1hop_json_echo_le_3pct": m1_valid["json_echo_rate"] <= 0.03,
        "1hop_grounding_ge_90pct": m1_valid["grounding_rate"] >= 0.90,
        "2hop_post_r1_fire_top1_ge_85pct": m2_valid["post_r1_fire_top1_t2"] >= 0.85,
        "2hop_self_loop_le_5pct": m2_valid["post_r1_self_loop_t1"] <= 0.05,
        "2hop_h2_valid_tc_exact_ge_85pct": m2_valid["h2_valid_tc_exact"] >= 0.85,
        "2hop_handoff_dd_ge_80pct": m2_valid["handoff_exact_dd"] >= 0.80,
        "2hop_post_r2_refire_le_5pct": m2_valid["post_r2_refire_rate"] <= 0.05,
        "2hop_final_empty_le_2pct": m2_valid["final_empty_rate"] <= 0.02,
        "2hop_final_grounding_ge_85pct": m2_valid["final_grounding_rate"] >= 0.85,
        "combined_post_r1_bal_ge_90pct": combined_post_r1_bal >= 0.90,
    }
    g4_pass = bool(len(v1) > 0 and len(v2) > 0 and all(g4_det.values()))

    print(
        f"  1-Hop (valid T1={len(v1)}/{n_1hop}): empty={m1_valid['empty_eos_rate']*100:.1f}%, "
        f"post_r1_refire={m1_valid['post_r1_refire_rate']*100:.1f}%, echo={m1_valid['json_echo_rate']*100:.1f}%, "
        f"ground={m1_valid['grounding_rate']*100:.1f}% ({m1_valid['grounding_count']})"
    )
    print(
        f"  2-Hop (valid H1={len(v2)}/{len(recs_2h)}): post_r1_t2={m2_valid['post_r1_fire_top1_t2']*100:.1f}%, "
        f"self_loop={m2_valid['post_r1_self_loop_t1']*100:.1f}%, H2_exact={m2_valid['h2_valid_tc_exact']*100:.1f}%, "
        f"handoff_dd={m2_valid['handoff_exact_dd']*100:.1f}% ({m2_valid['handoff_exact_dd_count']}), "
        f"r2_refire={m2_valid['post_r2_refire_rate']*100:.1f}%, fin_emp={m2_valid['final_empty_rate']*100:.1f}%, "
        f"fin_gnd={m2_valid['final_grounding_rate']*100:.1f}% | CombPostR1Bal={combined_post_r1_bal*100:.2f}% "
        f"-> [GATE 4]: {'PASS' if g4_pass else 'FAIL'}"
    )

    samples_2h_ok = [r for r in recs_2h if r["h2_valid_tc_exact"] and r["final_grounded"] and (not r["post_r2_refire"]) and (r["kind"] != "data_dependent" or r["handoff_ok"])][:5]
    samples_2h_fail = [r for r in recs_2h if not (r["h2_valid_tc_exact"] and r["final_grounded"] and (not r["post_r2_refire"]))][:10]
    samples_1h_ok = [r for r in recs_1h if r["t1_valid"] and (not r["post_refire"]) and r["t2_grounded"]][:3]

    res = {
        "1hop_valid_t1": m1_valid,
        "1hop_unconditional": m1_uncond,
        "2hop_valid_h1": m2_valid,
        "2hop_unconditional": m2_uncond,
        "combined_post_r1_bal_acc": combined_post_r1_bal,
        "kv_equiv_2hop_n10": {
            "n": len(kv2_cos),
            "logit_cos_mean": round(float(np.mean(kv2_cos)), 6) if kv2_cos else 0.0,
            "first_tok_match": round(float(np.mean(kv2_ft)), 4) if kv2_ft else 0.0,
        },
        "sample_2hop_successes": samples_2h_ok,
        "sample_2hop_failures": samples_2h_fail,
        "sample_1hop_successes": samples_1h_ok,
        "seconds": round(time.time() - t0, 1),
    }
    return res, g4_pass, g4_det


# ==============================================================================
# GATE 5 — 3-WAY ABSTENTION & CLARIFY-THEN-EXECUTE MINIMAL PAIRS (n=80, RESIDENT)
# ==============================================================================

@torch.no_grad()
def run_gate5_clarify_minimal_pairs_13c(
    model: UnifiedLoopS2LM,
    tok,
    gl13c: dict,
    clarify2: dict,
    eos_id: int,
    device: torch.device,
    tau_tool: float,
    delta_done: float,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    max_new_tokens: int = 128,
) -> tuple[dict, bool, dict]:
    """Gate 5: 40 Complete vs. 40 Missing-Required-Arg minimal pairs + resident Turn-2 recovery."""
    print("\n[GATE 5 / Clarify] 3-Way Abstention & Clarify-Then-Execute Minimal Pairs (n=40 pairs = 80 eps, resident) ...")
    model.eval()
    t0 = time.time()
    rng = np.random.default_rng(SEEDS["gate5_clarify"])
    emb_layer = model.base.model.embed_tokens

    test_tools = gl13c["tools"]["test"]
    test_ifaces = gl13c["interfaces"]["test"]
    tool_fam = [int(t["family_id"]) for t in test_tools]
    fam_to_def_tid = {}
    for tid, f in enumerate(tool_fam):
        fam_to_def_tid.setdefault(f, tid)
    all_fam_tids = list(fam_to_def_tid.values())

    gl_iface_vecs = model.encode_option_texts_ids(
        [tok.encode(it["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for it in test_ifaces],
        eos_id, device, eval_batch_size=128,
    ).float()
    gl_r_vecs = model.reinject_vec(gl_iface_vecs)

    cl_tools = clarify2["tools"]["test"]
    cl_vecs = model.encode_option_texts_ids(
        [tok.encode(t["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for t in cl_tools],
        eos_id, device, eval_batch_size=64,
    ).float()
    cl_r_vecs = model.reinject_vec(cl_vecs)

    pbank, e_done = precompute_param_bank_13c(model, list(test_ifaces) + list(cl_tools), tok, eos_id, device)
    pairs = list(clarify2["pairs"]["test"])
    assert len(pairs) == 40

    records = []
    for p_i, cp in enumerate(pairs):
        tid = int(cp["tool_id"])
        tm = cl_tools[tid]
        gold_obj = json.loads(cp["target_json"])
        gold_keys = set(gold_obj.keys())

        other_cl = [t["id"] for t in cl_tools if t["id"] != tid]
        rng.shuffle(other_cl)
        d_gl = fa5._sample_family_disjoint_distractors(
            rng, test_tools, tool_fam, all_fam_tids, tid_exclude=None, fam_exclude=None, n_hard=0, total_need=12
        )
        cands_meta = [("cl", tid)] + [("cl", t) for t in other_cl[:3]] + [("gl", i) for i in d_gl]
        perm = rng.permutation(16).tolist()
        cands_meta = [cands_meta[k] for k in perm]
        true_slot = cands_meta.index(("cl", tid))
        menu_vecs = torch.stack([
            cl_vecs[idx] if src == "cl" else gl_iface_vecs[idx] for src, idx in cands_meta
        ], dim=0).unsqueeze(0)

        # ---- ARM A: COMPLETE PROMPT ----
        p_comp_ids = tok.encode(cp["complete_prompt"], add_special_tokens=False)[-192:]
        with model.use_adapter_mode("ctx"):
            out_c = model.base.model(input_ids=torch.tensor([p_comp_ids], dtype=torch.long, device=device), use_cache=True)
            past_c = out_c.past_key_values
            lg_c = model.score_options(out_c.last_hidden_state[:, -1, :], menu_vecs)[0]
            comp_fired = float(lg_c.max().item()) > tau_tool
            mc = -1 if not comp_fired else int(lg_c.argmax().item())

        comp_exact_tool = comp_fired and (mc == true_slot)
        comp_json = ""
        comp_ok = False
        if comp_fired:
            src_c, idx_c = cands_meta[mc]
            sp_c = cl_tools[idx_c] if src_c == "cl" else test_ifaces[idx_c]
            rv_c = cl_r_vecs[idx_c] if src_c == "cl" else gl_r_vecs[idx_c]
            ep_c, sm_c = get_tool_l2_vecs_13c(sp_c, pbank, model.d, device)
            dec_c = decode_level2_kv_13c(
                model, p_comp_ids, rv_c, ep_c, e_done, list(sp_c["param_keys"]),
                tok, eos_id, device, open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids,
                e_sub_param_map=sm_c, delta_done=delta_done, max_new_tokens=max_new_tokens,
                past_ctx=past_c, cur_pos_init=len(p_comp_ids),
            )
            comp_json = dec_c["json_str"]
            oc = parse_strict_json_object(comp_json)
            comp_ok = comp_exact_tool and (oc is not None) and (set(oc.keys()) == gold_keys)

        # ---- ARM B: MISSING-REQUIRED-ARG PROMPT (Turn 1 -> Clarify -> Resident Turn 2 Recovery) ----
        p_miss_ids = tok.encode(cp["missing_prompt"], add_special_tokens=False)[-192:]
        with model.use_adapter_mode("ctx"):
            out_m = model.base.model(input_ids=torch.tensor([p_miss_ids], dtype=torch.long, device=device), use_cache=True)
            past_m = out_m.past_key_values
            q_m1 = out_m.last_hidden_state[:, -1, :]
            lg_m1 = model.score_options(q_m1, menu_vecs)[0]
            miss_abstain = float(lg_m1.max().item()) <= tau_tool

        clar_txt = ""
        raw_json_halluc = False
        clar_q_ok = False
        clar_kw = ""
        t2_fired = False
        t2_ok = False
        t2_json = ""
        t2_val_ok = False

        if miss_abstain:
            # Generate Turn-1 clarifying question directly from live KV cache (ZERO R_in!)
            cur_pos = len(p_miss_ids)
            cq_ids = []
            with model.use_adapter_mode("ctx"):
                qc = q_m1[0]
                for _ in range(96):
                    nxt = int(F.linear(qc, model.w_vocab).argmax(dim=-1).item())
                    if nxt == eos_id:
                        break
                    cq_ids.append(nxt)
                    out_s = model.base.model(
                        inputs_embeds=emb_layer(torch.tensor([[nxt]], dtype=torch.long, device=device)),
                        position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=device),
                        past_key_values=past_m, use_cache=True,
                    )
                    past_m = out_s.past_key_values
                    qc = out_s.last_hidden_state[0, -1]
                    cur_pos += 1
            clar_txt = tok.decode(cq_ids, skip_special_tokens=True).strip()
            raw_json_halluc = clar_txt.startswith("{") or (parse_tool_json(clar_txt) is not None)
            cq_chk = check_clarifying_question(clar_txt, cp["clarify_keywords"])
            clar_q_ok = cq_chk["passed"] and (not raw_json_halluc)
            clar_kw = cq_chk["matched_kw"]

            # Turn 2: Append user follow-up supplying the missing value onto LIVE resident KV cache!
            fup_ids = tok.encode(cp["t2_followup"], add_special_tokens=False)[-96:]
            e_fup = emb_layer(torch.tensor(fup_ids, dtype=torch.long, device=device)).unsqueeze(0)
            with model.use_adapter_mode("ctx"):
                out_f = model.base.model(
                    inputs_embeds=e_fup,
                    position_ids=torch.arange(cur_pos, cur_pos + len(fup_ids), dtype=torch.long, device=device).unsqueeze(0),
                    past_key_values=past_m, use_cache=True,
                )
                past_m = out_f.past_key_values
                q_m2 = out_f.last_hidden_state[:, -1, :]
                cur_pos += len(fup_ids)
                lg_m2 = model.score_options(q_m2, menu_vecs)[0]
                t2_fired = float(lg_m2.max().item()) > tau_tool
                m2 = -1 if not t2_fired else int(lg_m2.argmax().item())

            if t2_fired:
                src_2, idx_2 = cands_meta[m2]
                sp_2 = cl_tools[idx_2] if src_2 == "cl" else test_ifaces[idx_2]
                rv_2 = cl_r_vecs[idx_2] if src_2 == "cl" else gl_r_vecs[idx_2]
                ep_2, sm_2 = get_tool_l2_vecs_13c(sp_2, pbank, model.d, device)
                dec_2 = decode_level2_kv_13c(
                    model, p_miss_ids, rv_2, ep_2, e_done, list(sp_2["param_keys"]),
                    tok, eos_id, device, open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids,
                    e_sub_param_map=sm_2, delta_done=delta_done, max_new_tokens=max_new_tokens,
                    past_ctx=past_m, cur_pos_init=cur_pos,
                )
                t2_json = dec_2["json_str"]
                o2 = parse_strict_json_object(t2_json)
                if (m2 == true_slot) and (o2 is not None) and (set(o2.keys()) == gold_keys):
                    t2_val_ok = _values_match(o2.get(cp["missing_key"]), cp["missing_value"])
                    t2_ok = t2_val_ok

        records.append({
            "pair_id": p_i, "tool": tm["name"], "missing_key": cp["missing_key"], "missing_value": cp["missing_value"],
            "complete_prompt": cp["complete_prompt"], "missing_prompt": cp["missing_prompt"],
            "t2_followup": cp["t2_followup"],
            "comp_lg_true": round(float(lg_c[true_slot].item()), 3),
            "miss_lg_true": round(float(lg_m1[true_slot].item()), 3),
            "comp_fired": comp_fired, "comp_ok": comp_ok, "comp_json": comp_json,
            "miss_abstain": miss_abstain, "raw_json_halluc": raw_json_halluc,
            "clar_q_ok": clar_q_ok, "clar_kw": clar_kw, "clarify_reply": clar_txt,
            "t2_fired": t2_fired, "t2_ok": t2_ok, "t2_val_ok": t2_val_ok, "t2_json": t2_json,
            "pair_contrast_ok": bool(comp_ok and miss_abstain and (not raw_json_halluc)),
        })

    n = len(records)
    abst = [r for r in records if r["miss_abstain"]]
    n_abst = max(1, len(abst))
    comp_rate = sum(1 for r in records if r["comp_ok"]) / n
    abst_rate = len(abst) / n
    halluc_rate = sum(1 for r in abst if r["raw_json_halluc"]) / n_abst
    clar_q_rate = sum(1 for r in abst if r["clar_q_ok"]) / n_abst
    t2_rec_cond = sum(1 for r in abst if r["t2_ok"]) / n_abst
    t2_rec_uncond = sum(1 for r in records if r["t2_ok"]) / n
    contrast_rate = sum(1 for r in records if r["pair_contrast_ok"]) / n

    g5_det = {
        "complete_fire_exact_ge_90pct": comp_rate >= 0.90,
        "missing_abstain_ge_80pct": abst_rate >= 0.80,
        "raw_json_halluc_le_3pct": halluc_rate <= 0.03,
        "clarify_question_ge_75pct": clar_q_rate >= 0.75,
        "t2_recovery_over_abstained_ge_85pct": t2_rec_cond >= 0.85,
        "minimal_pair_contrast_ge_75pct": contrast_rate >= 0.75,
    }
    g5_pass = bool(len(abst) > 0 and all(g5_det.values()))

    print(
        f"  Complete (n={n}): exact={comp_rate*100:.1f}% (>=90%) | Missing (n={n}): abstain={abst_rate*100:.1f}% ({len(abst)}/{n}, >=80%), "
        f"halluc={halluc_rate*100:.1f}% (<=3%), clarify_q={clar_q_rate*100:.1f}% (>=75%)"
    )
    print(
        f"  Turn-2 Recovery: cond={t2_rec_cond*100:.1f}% ({sum(1 for r in abst if r['t2_ok'])}/{len(abst)}, >=85%), "
        f"uncond={t2_rec_uncond*100:.1f}% ({sum(1 for r in records if r['t2_ok'])}/{n}) | "
        f"PairContrast={contrast_rate*100:.1f}% (>=75%) -> [GATE 5]: {'PASS' if g5_pass else 'FAIL'}"
    )

    samples_ok = [r for r in records if r["pair_contrast_ok"] and r["clar_q_ok"] and r["t2_ok"]][:5]
    samples_fail = [r for r in records if not (r["pair_contrast_ok"] and r["clar_q_ok"] and r["t2_ok"])][:10]
    res = {
        "n_pairs": n,
        "n_episodes": 2 * n,
        "complete_exact_rate": round(comp_rate, 4),
        "missing_abstain_rate": round(abst_rate, 4),
        "missing_abstain_count": len(abst),
        "raw_json_halluc_rate": round(halluc_rate, 4),
        "clarify_question_rate_over_abstained": round(clar_q_rate, 4),
        "t2_recovery_rate_over_abstained": round(t2_rec_cond, 4),
        "t2_recovery_rate_unconditional": round(t2_rec_uncond, 4),
        "minimal_pair_contrast_rate": round(contrast_rate, 4),
        "mean_comp_lg": round(float(np.mean([r["comp_lg_true"] for r in records])), 3),
        "mean_miss_lg": round(float(np.mean([r["miss_lg_true"] for r in records])), 3),
        "sample_successes": samples_ok,
        "sample_failures": samples_fail,
        "seconds": round(time.time() - t0, 1),
    }
    return res, g5_pass, g5_det


# ==============================================================================
# GATE 6 — NESTED/TYPED LEVEL-2 EXECUTION & MOCK-EXECUTOR GRADING (n=60)
# ==============================================================================

@torch.no_grad()
def run_gate6_typed_nested_13c(
    model: UnifiedLoopS2LM,
    tok,
    gl13c: dict,
    typed2: dict,
    eos_id: int,
    device: torch.device,
    tau_tool: float,
    delta_done: float,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    max_new_tokens: int = 128,
) -> tuple[dict, bool, dict]:
    """Gate 6: 60 unseen typed/nested tools (10/category) graded by deterministic strict mock executor."""
    print("\n[GATE 6 / Typed+Nested] Level-2 Strict Typed/Nested Mock-Executor Grading (n=60 unseen tools, 10/cat) ...")
    model.eval()
    t0 = time.time()
    rng = np.random.default_rng(SEEDS["gate6_typed"])

    test_tools = gl13c["tools"]["test"]
    test_ifaces = gl13c["interfaces"]["test"]
    tool_fam = [int(t["family_id"]) for t in test_tools]
    fam_to_def_tid = {}
    for tid, f in enumerate(tool_fam):
        fam_to_def_tid.setdefault(f, tid)
    all_fam_tids = list(fam_to_def_tid.values())

    gl_iface_vecs = model.encode_option_texts_ids(
        [tok.encode(it["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for it in test_ifaces],
        eos_id, device, eval_batch_size=128,
    ).float()
    gl_r_vecs = model.reinject_vec(gl_iface_vecs)

    tn_tools = typed2["tools"]["test"]
    tn_vecs = model.encode_option_texts_ids(
        [tok.encode(t["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for t in tn_tools],
        eos_id, device, eval_batch_size=64,
    ).float()
    tn_r_vecs = model.reinject_vec(tn_vecs)

    pbank, e_done = precompute_param_bank_13c(model, list(test_ifaces) + list(tn_tools), tok, eos_id, device)
    examples = list(typed2["examples"]["test"])
    assert len(examples) == 60

    recs = []
    oracle_exec_ok = 0
    for ex_i, ex in enumerate(examples):
        tid = int(ex["tool_id"])
        tm = tn_tools[tid]
        gold_obj = json.loads(ex["target_json"])

        other_tn = [t["id"] for t in tn_tools if t["id"] != tid]
        rng.shuffle(other_tn)
        d_gl = fa5._sample_family_disjoint_distractors(
            rng, test_tools, tool_fam, all_fam_tids, tid_exclude=None, fam_exclude=None, n_hard=0, total_need=11
        )
        cands_meta = [("tn", tid)] + [("tn", t) for t in other_tn[:4]] + [("gl", i) for i in d_gl]
        perm = rng.permutation(16).tolist()
        cands_meta = [cands_meta[k] for k in perm]
        true_slot = cands_meta.index(("tn", tid))
        menu_vecs = torch.stack([
            tn_vecs[idx] if src == "tn" else gl_iface_vecs[idx] for src, idx in cands_meta
        ], dim=0).unsqueeze(0)

        p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
        with model.use_adapter_mode("ctx"):
            out_p = model.base.model(input_ids=torch.tensor([p_ids], dtype=torch.long, device=device), use_cache=True)
            past_p = out_p.past_key_values
            lg = model.score_options(out_p.last_hidden_state[:, -1, :], menu_vecs)[0]
            fired = float(lg.max().item()) > tau_tool
            m_star = -1 if not fired else int(lg.argmax().item())

        route_ok = fired and (m_star == true_slot)
        if not fired:
            g_a = {"valid_json": False, "t_sub_c": False, "exact_keys": False, "type_match": False, "mock_exec_pass": False, "error": "abstained"}
            pred_str = ""
        else:
            src_c, idx_c = cands_meta[m_star]
            sp_c = tn_tools[idx_c] if src_c == "tn" else test_ifaces[idx_c]
            rv_c = tn_r_vecs[idx_c] if src_c == "tn" else gl_r_vecs[idx_c]
            ep_c, sm_c = get_tool_l2_vecs_13c(sp_c, pbank, model.d, device)
            dec_a = decode_level2_kv_13c(
                model, p_ids, rv_c, ep_c, e_done, list(sp_c["param_keys"]),
                tok, eos_id, device, open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids,
                e_sub_param_map=sm_c, delta_done=delta_done, max_new_tokens=max_new_tokens,
                past_ctx=past_p, cur_pos_init=len(p_ids),
            )
            pred_str = dec_a["json_str"]
            g_a = grade_typed_nested_call(
                pred_str, gold_obj, ex["type_spec"], list(sp_c["param_keys"]), sp_c.get("param_specs")
            )
            if not route_ok:
                g_a["exact_keys"] = False
                g_a["type_match"] = False
                g_a["mock_exec_pass"] = False
                g_a["error"] = f"wrong_tool:{sp_c['name']}"

        # Also check Arm-(c) oracle option
        if route_ok:
            oracle_exec_ok += int(g_a["mock_exec_pass"])
        else:
            ep_o, sm_o = get_tool_l2_vecs_13c(tm, pbank, model.d, device)
            dec_o = decode_level2_kv_13c(
                model, p_ids, tn_r_vecs[tid], ep_o, e_done, list(tm["param_keys"]),
                tok, eos_id, device, open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids,
                e_sub_param_map=sm_o, delta_done=delta_done, max_new_tokens=max_new_tokens,
            )
            g_o = grade_typed_nested_call(
                dec_o["json_str"], gold_obj, ex["type_spec"], list(tm["param_keys"]), tm.get("param_specs")
            )
            oracle_exec_ok += int(g_o["mock_exec_pass"])

        recs.append({
            "ex_id": ex_i, "category": ex["category"], "tool": tm["name"], "prompt": ex["prompt"],
            "gold_json": ex["target_json"].strip(), "pred_json": pred_str,
            "fired": fired, "route_ok": route_ok, **g_a,
        })

    n = len(recs)
    n_valid = sum(1 for r in recs if r["valid_json"])
    valid_r = n_valid / n
    tc_over_valid = sum(1 for r in recs if r["valid_json"] and r["t_sub_c"]) / max(1, n_valid)
    exact_r = sum(1 for r in recs if r["exact_keys"]) / n
    type_r = sum(1 for r in recs if r["type_match"]) / n
    exec_r = sum(1 for r in recs if r["mock_exec_pass"]) / n

    by_cat = {}
    for cat in ("integer", "number", "boolean", "enum", "array", "object"):
        sub = [r for r in recs if r["category"] == cat]
        m = max(1, len(sub))
        by_cat[cat] = {
            "n": len(sub),
            "valid_json": round(sum(1 for r in sub if r["valid_json"]) / m, 4),
            "exact_keys": round(sum(1 for r in sub if r["exact_keys"]) / m, 4),
            "type_match": round(sum(1 for r in sub if r["type_match"]) / m, 4),
            "mock_exec_pass": round(sum(1 for r in sub if r["mock_exec_pass"]) / m, 4),
        }

    g6_det = {
        "valid_json_ge_92pct": valid_r >= 0.92,
        "t_sub_c_over_valid_eq_100pct": abs(tc_over_valid - 1.0) <= 1e-9 and n_valid > 0,
        "exact_keys_ge_90pct": exact_r >= 0.90,
        "type_match_ge_88pct": type_r >= 0.88,
        "mock_exec_pass_ge_85pct": exec_r >= 0.85,
    }
    g6_pass = bool(all(g6_det.values()))

    print(
        f"  Arm-(a) (n={n}): valid={valid_r*100:.1f}% (>=92%), T<=C/val={tc_over_valid*100:.1f}% (100%), "
        f"exact={exact_r*100:.1f}% (>=90%), type={type_r*100:.1f}% (>=88%), mock_exec={exec_r*100:.1f}% (>=85%) "
        f"| Arm-(c) mock_exec={oracle_exec_ok/n*100:.1f}% -> [GATE 6]: {'PASS' if g6_pass else 'FAIL'}"
    )
    print("  Per-category mock_exec: " + " | ".join(f"{c}={by_cat[c]['mock_exec_pass']*100:.0f}%" for c in by_cat))

    samples_ok = []
    for cat in ("integer", "number", "boolean", "enum", "array", "object"):
        hits = [r for r in recs if r["category"] == cat and r["mock_exec_pass"]]
        if hits:
            samples_ok.append(hits[0])
    samples_fail = [r for r in recs if not r["mock_exec_pass"]][:10]

    res = {
        "n": n,
        "arm_a_closed_loop": {
            "route_top1": round(sum(1 for r in recs if r["route_ok"]) / n, 4),
            "valid_json_no_dup": round(valid_r, 4),
            "t_sub_c_over_valid": round(tc_over_valid, 4),
            "exact_key_match": round(exact_r, 4),
            "strict_type_match": round(type_r, 4),
            "mock_executor_pass": round(exec_r, 4),
        },
        "arm_c_oracle_mock_exec_pass": round(oracle_exec_ok / n, 4),
        "by_category": by_cat,
        "sample_successes": samples_ok,
        "sample_failures": samples_fail,
        "seconds": round(time.time() - t0, 1),
    }
    return res, g6_pass, g6_det


# ==============================================================================
# BONUS 2: 2-SECOND b(q_t) RIDGE RECALIBRATION ON FP8 (E4M3)
# ==============================================================================

@torch.no_grad()
def run_bonus_fp8_recal_check(
    unmerged: UnifiedLoopS2LM,
    p1m_audit: dict,
    device: torch.device,
) -> dict:
    """Apply fp8_e4m3 + 2-second closed-form b(q_t) ridge recalibration (frozen dev scalars) and check WT103/TS."""
    print("\n[BONUS 2 / FP8 2s Recal] Quantizing merged ctx to fp8_e4m3 + 2s ridge recalibration on WT103 & TinyStories ...")
    t0 = time.time()
    master_fp32 = e13b.extract_master_fp32_ctx_weights(unmerged)
    srv = QuantizableCtxServer(unmerged, MODEL_ID, device)
    q_info = srv.apply_quantization_arm("fp8_e4m3", master_fp32, device)

    # Sample 2,048 p1_multi TRAIN positions (identical to eval_13b_quant_check.py)
    z_multi = np.load(EXP12A_DIR / "data" / "p1_multi_qwen25.npz")
    rng = np.random.default_rng(SEEDS["fp8_recal_chunks"])
    cal_list = []
    for k in ("wt103_chunks", "ts_chunks", "code_chunks", "math_sci_chunks"):
        arr = z_multi[k]
        idx = rng.choice(len(arr), size=2, replace=False)
        cal_list.append(torch.from_numpy(arr[idx].astype(np.int64)))
    cal_chunks = torch.cat(cal_list, dim=0)  # 8 x 257 -> 2,048 positions

    recal_info = e13b.recalibrate_b_head_ridge(srv, cal_chunks, device)

    # Evaluate WT103 & TinyStories norm S2 NLL + E[sum p] (exact M1 corpora)
    wt_val = np.load(EXP11B_DIR / "data" / "wikitext103_qwen25.npz")["val_chunks"]
    ts_val = np.load(e13b.EXP12C_DIR / "data" / "ood_qwen25.npz")["ood1_tinystories"]

    def eval_corpus(arr: np.ndarray) -> dict:
        nll_s, sp_s, n_pos = 0.0, 0.0, 0
        for s in range(0, len(arr), 4):
            batch = torch.from_numpy(arr[s : s + 4].astype(np.int64)).to(device)
            x, y = batch[:, :-1], batch[:, 1:]
            q = srv.hidden(x)
            b_q = srv.context_bias(q)
            for j in range(x.shape[0]):
                lg = F.linear(q[j], srv.w_vocab).float() + b_q[j].unsqueeze(1)
                p = torch.sigmoid(lg)
                sp = p.double().sum(dim=-1)
                py = p.gather(1, y[j].unsqueeze(1)).squeeze(1).double().clamp_min(1e-12)
                nll_s += float((-(py / sp.clamp_min(1e-12)).log()).sum().item())
                sp_s += float(sp.sum().item())
                n_pos += int(y[j].numel())
        return {"norm_nll": round(nll_s / n_pos, 4), "sum_p": round(sp_s / n_pos, 4), "n_pos": n_pos}

    wt_m = eval_corpus(wt_val)
    ts_m = eval_corpus(ts_val)
    wt_ok = 0.97 <= wt_m["sum_p"] <= 1.03
    ts_ok = 0.97 <= ts_m["sum_p"] <= 1.03

    del srv, master_fp32
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"  FP8+recal ({recal_info['recal_b_seconds']:.2f}s): WT103 NLL={wt_m['norm_nll']:.4f} E[sum p]={wt_m['sum_p']:.4f} | "
        f"TS NLL={ts_m['norm_nll']:.4f} E[sum p]={ts_m['sum_p']:.4f} | in [0.97,1.03]={wt_ok and ts_ok}"
    )
    return {
        "quant_info": q_info,
        "recal_info": recal_info,
        "wt103": wt_m,
        "tinystories": ts_m,
        "both_sum_p_in_097_103": bool(wt_ok and ts_ok),
        "seconds": round(time.time() - t0, 1),
    }


# ==============================================================================
# BONUS 3: MERGED-ctx SERVING-ONLY PEAK VRAM & BATCH-1 TIMING (M=16)
# ==============================================================================

@torch.no_grad()
def run_bonus_sec8_merged_13c(
    ctx_merged: MergedCtxServer,
    all_iface_vecs: torch.Tensor,
    iface_l2_bank: list[tuple[torch.Tensor, dict]],
    e_done: torch.Tensor,
    pack: dict,
    tok,
    eos_id: int,
    device: torch.device,
    delta_done: float,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    n_warmup: int = 20,
    n_timed: int = 100,
    max_new_tokens: int = 128,
) -> dict:
    """Measure pure serving-only MergedCtxServer peak VRAM & Batch-1 timing (M=16) with 13c R_in(e_param_k)."""
    print(f"\n[BONUS 3 / Sec 8] Merged-ctx Serving-Only Timing & Peak VRAM (M=16, n={n_timed}) ...")
    t0 = time.time()
    serving_static_mb = torch.cuda.memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
    turns_m16 = pack["turns_by_M"][16][: n_warmup + n_timed]
    assert len(turns_m16) == n_warmup + n_timed, f"Expected {n_warmup + n_timed} M=16 turns, got {len(turns_m16)}"
    test_ifaces = pack["test_ifaces"]
    m_vecs_list = [
        all_iface_vecs[torch.tensor(trn["cands"], dtype=torch.long, device=device)].unsqueeze(0)
        for trn in turns_m16
    ]

    s2_ms, l2_total_ms, e2e_ms, hops_l, vtok_l = [], [], [], [], []
    n_top1 = n_valid = n_exact = 0
    for i, trn in enumerate(turns_m16):
        ids_t = trn["ids_t"]
        m_vecs = m_vecs_list[i]
        L_p = trn["n_user_tok"]

        torch.cuda.synchronize(device)
        t_s2 = time.perf_counter()
        out_ctx = ctx_merged.base.model(input_ids=ids_t, use_cache=True)
        past = out_ctx.past_key_values
        q = out_ctx.last_hidden_state[:, -1, :]
        lg1 = ctx_merged.score_options(q, m_vecs)[0]
        m_star = int(lg1.argmax().item())
        torch.cuda.synchronize(device)
        el_s2 = (time.perf_counter() - t_s2) * 1000.0

        chosen_iid = trn["cands"][m_star]
        iface = test_ifaces[chosen_iid]
        e_p, sub_m = iface_l2_bank[chosen_iid]

        torch.cuda.synchronize(device)
        t_l2 = time.perf_counter()
        r_tool = ctx_merged.reinject_vec(m_vecs[0, m_star])
        dec = decode_level2_kv_13c(
            ctx_merged, [], r_tool, e_p, e_done, list(iface["param_keys"]),
            tok, eos_id, device, open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids,
            e_sub_param_map=sub_m, delta_done=delta_done, max_new_tokens=max_new_tokens,
            past_ctx=past, cur_pos_init=L_p,
        )
        obj = parse_strict_json_object(dec["json_str"])
        torch.cuda.synchronize(device)
        el_l2 = (time.perf_counter() - t_l2) * 1000.0

        if i >= n_warmup:
            s2_ms.append(el_s2)
            l2_total_ms.append(el_l2)
            e2e_ms.append(el_s2 + el_l2)
            hops_l.append(dec["n_l2_hops"])
            vtok_l.append(dec["n_val_tokens"])
            top1_h = m_star == trn["true_slot"]
            n_top1 += int(top1_h)
            n_valid += int(obj is not None)
            n_exact += int(top1_h and obj is not None and set(obj.keys()) == trn["gold_keys"])

    serving_peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
    out = {
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "M": 16,
        "n_timed": n_timed,
        "serving_only_static_vram_mb": round(serving_static_mb, 1),
        "serving_only_peak_vram_mb": round(serving_peak_mb, 1),
        "hydrated_prompt_schema_tokens": 0.0,
        "stage2_warm_prefill_and_l1_ms": m3a._ms_stats(s2_ms),
        "stage3_l2_total_ms": m3a._ms_stats(l2_total_ms),
        "warm_full_end_to_end_ms": m3a._ms_stats(e2e_ms),
        "mean_l2_hops": round(float(np.mean(hops_l)), 2),
        "mean_val_tokens": round(float(np.mean(vtok_l)), 2),
        "quality_100_turns": {
            "top1": round(n_top1 / n_timed, 4),
            "valid_json": round(n_valid / n_timed, 4),
            "exact_keys": round(n_exact / n_timed, 4),
        },
        "seconds": round(time.time() - t0, 1),
    }
    print(
        f"  Merged 13c (M=16, n={n_timed}): Stage2={out['stage2_warm_prefill_and_l1_ms']['mean']:.2f}ms | "
        f"L2_total={out['stage3_l2_total_ms']['mean']:.1f}ms | E2E={out['warm_full_end_to_end_ms']['mean']:.1f}ms | "
        f"serving_peak_VRAM={serving_peak_mb:.1f}MiB"
    )
    return out


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="experiments/13c_v2_agentic_loop/runs/v2_13c_agentic_loop/model.pt")
    ap.add_argument("--out", default=str(RESULTS_DIR / "eval_13c_v2_agentic_loop.json"))
    ap.add_argument("--dry-run-smoke", action="store_true", help="Fast smoke dry-run of helpers ONLY (writes to /tmp)")
    ap.add_argument("--allow-dirty-dryrun", action="store_true", help="ONLY permitted with --dry-run-smoke writing to /tmp/")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out_path = Path(args.out)
    git_info = check_clean_git(allow_dirty_dryrun=(args.allow_dirty_dryrun and args.dry_run_smoke), out_path=out_path)
    t0 = time.time()
    device = torch.device(args.device)
    print(f"=== PRE-REGISTERED 6-GATE AUDIT: 13c_v2_agentic_loop [git_sha={git_info['git_sha_short']} clean={not git_info['git_dirty']}] ===")

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    eos_id = int(tok.eos_token_id)
    open_brace_ids = tok.encode(" {", add_special_tokens=False)
    comma_sep_ids = tok.encode(", ", add_special_tokens=False)
    close_brace_ids = tok.encode("}", add_special_tokens=False)

    p1m_audit = json.loads((EXP12A_DIR / "runs" / "p1_multi" / "p1_multi_audit.json").read_text(encoding="utf-8"))
    st_data = json.loads((EXP12A_DIR / "data" / "steering_splits.json").read_text(encoding="utf-8"))
    fr_model = json.loads((EXP12A_DIR / "data" / "fr_verifier.json").read_text(encoding="utf-8"))
    gl13c = json.loads(t13c.GL_13C_PATH.read_text(encoding="utf-8"))
    cues13c = json.loads(t13c.STEER_CUES_13C_PATH.read_text(encoding="utf-8"))
    chains2 = json.loads(t13c.CHAINS_2HOP_PATH.read_text(encoding="utf-8"))
    clarify2 = json.loads(t13c.CLARIFY_PAIRS_PATH.read_text(encoding="utf-8"))
    typed2 = json.loads(t13c.TYPED_NESTED_PATH.read_text(encoding="utf-8"))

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
        "train_steps": int(ck.get("args", {}).get("steps", 0)),
        "train_seconds": round(float(ck.get("train_seconds", 0.0)), 1),
        "peak_vram_mb": round(float(ck.get("peak_vram_mb", 0.0)), 1),
        "learned_scalars": ck.get("learned_scalars", {}),
    }
    del ck

    if args.dry_run_smoke:
        # Fast end-to-end helper verification on scratch smoke checkpoint (NEVER touches real results!)
        print("\n[DRY-RUN SMOKE] Verifying unified dev calibration + Gates 4/5/6 + FP8 2s recal helpers ...")
        cal_t = fit_tau_tool_dev_unified_13c(
            model, gl13c, st_data, chains2, clarify2, tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, device
        )
        cal_s = fit_tau_steer_dev_multicue_13c(model, tok, st_data, cues13c, eos_id, device)
        cal_d = fit_delta_done_dev_13c(
            model, gl13c, typed2, tok, eos_id, device, open_brace_ids, comma_sep_ids, close_brace_ids, n_dev_gl=12, max_new_tokens=32
        )
        _, _, _ = run_gate4_conditional_chaining_13c(
            model, tok, gl13c, chains2, eos_id, device, cal_t["tau_tool_star"], cal_d["delta_done_star"],
            open_brace_ids, comma_sep_ids, close_brace_ids, n_1hop=4, n_2hop_dd=3, n_2hop_dual=2, max_new_tokens=32,
        )
        _, _, _ = run_gate5_clarify_minimal_pairs_13c(
            model, tok, gl13c, clarify2, eos_id, device, cal_t["tau_tool_star"], cal_d["delta_done_star"],
            open_brace_ids, comma_sep_ids, close_brace_ids, max_new_tokens=32,
        )
        _, _, _ = run_gate6_typed_nested_13c(
            model, tok, gl13c, typed2, eos_id, device, cal_t["tau_tool_star"], cal_d["delta_done_star"],
            open_brace_ids, comma_sep_ids, close_brace_ids, max_new_tokens=32,
        )
        _ = run_bonus_fp8_recal_check(model, p1m_audit, device)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"dry_run_ok": True, "tau_tool": cal_t["tau_tool_star"], "tau_steer": cal_s["tau_steer_star"], "delta_done": cal_d["delta_done_star"]}, indent=2) + "\n")
        print(f"[DRY-RUN SMOKE PASS] All 13c eval helpers verified in {time.time() - t0:.1f}s -> {out_path}")
        return

    # ------------------------------------------------------------------
    # UNIFIED DEV-ONLY CALIBRATION (ZERO TEST ACCESS)
    # ------------------------------------------------------------------
    print("\n[DEV CALIBRATION] Fitting ONE unified (tau_tool*, tau_steer*, delta_done*) STRICTLY on dev ...")
    dev_tool_cal = fit_tau_tool_dev_unified_13c(
        model, gl13c, st_data, chains2, clarify2, tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, device
    )
    dev_steer_cal = fit_tau_steer_dev_multicue_13c(model, tok, st_data, cues13c, eos_id, device)
    dev_done_cal = fit_delta_done_dev_13c(
        model, gl13c, typed2, tok, eos_id, device, open_brace_ids, comma_sep_ids, close_brace_ids,
        n_dev_gl=140, max_new_tokens=128,
    )
    tau_tool = float(dev_tool_cal["tau_tool_star"])
    tau_steer = float(dev_steer_cal["tau_steer_star"])
    delta_done = float(dev_done_cal["delta_done_star"])
    print(
        f"  Frozen DEV params: tau_tool*={tau_tool:.2f} (unified_bal={dev_tool_cal['dev_6state_at_tau_star']['unified_bal']*100:.1f}%, "
        f"states={dev_tool_cal['dev_6state_at_tau_star']}) | "
        f"tau_steer*={tau_steer:.2f} (bal={dev_steer_cal['dev_steer_bal_acc']*100:.1f}%, min_mode={dev_steer_cal['min_per_mode_dev_cued_fire']*100:.1f}%) | "
        f"delta_done*={delta_done:+.2f} (dev200 exact={dev_done_cal['dev_at_delta_star']['exact_key_match']*100:.1f}%)"
    )

    # ------------------------------------------------------------------
    # GATE 1 — M1 ZERO-TAX LM GUARDRAIL
    # ------------------------------------------------------------------
    m1_res, gate1_pass, gate1_det = fa5.run_check1_m1(model, p1m_audit, device)
    print(f"  [GATE 1 / M1]: {'PASS' if gate1_pass else 'FAIL'}  {gate1_det}")

    # ------------------------------------------------------------------
    # GATE 2 — CORE v1.1 PARITY (M3 + Sec 5 + M4 n=300 + Sec 2 n=12)
    # ------------------------------------------------------------------
    m3_res, suffix_2x2, m3_pass, m3_det = e13a.run_gate2_m3_13a(model, tok, st_data, fr_model, eos_id, device)
    m4_res, sec2_res = run_m4_and_sec2_13c(
        model, tok, gl13c, st_data, fr_model, eos_id, device,
        tau_tool=tau_tool, tau_steer=tau_steer, delta_done=delta_done,
        open_brace_ids=open_brace_ids, comma_sep_ids=comma_sep_ids, close_brace_ids=close_brace_ids,
        max_new_tokens=128,
    )
    la = m4_res["oracle_ladder_100_unseen_tools"]["a_actual_closed_loop"]
    lc = m4_res["oracle_ladder_100_unseen_tools"]["c_oracle_option"]
    gate2_det = {
        **m3_det,
        "m4_overall_ge_90": m4_res["overall_joint_success"] >= 0.90,
        "m4_tool_pos_ge_94": m4_res["breakdown"]["tool_pos"]["joint_success"] >= 0.94,
        "m4_null_all_ge_80": m4_res["breakdown"]["null_all"]["joint_success"] >= 0.80,
        "m4_steer_cued_ge_92": m4_res["breakdown"]["steer_cued"]["joint_success"] >= 0.92,
        "l1_order_diff_eq_0": m4_res["order_invariance_l1_max_diff"] == 0.0,
        "l2_order_diff_eq_0": m4_res["order_invariance_l2_max_diff"] == 0.0,
        "t_sub_c_over_valid_eq_100": (
            abs(la["schema_compliant_T_sub_C_over_valid_chosen"] - 1.0) <= 1e-9
            and abs(lc["schema_compliant_T_sub_C_over_valid_true"] - 1.0) <= 1e-9
        ),
        "valid_json_ge_94": la["valid_json_no_dup"] >= 0.94,
        "exact_key_match_ge_93": la["exact_key_match"] >= 0.93,
        "key_f1_ge_96": la["key_f1_micro"] >= 0.96,
        "sec2_ab_switched_eq_12": sec2_res["ab_switched_count"] == 12,
        "sec2_ab_key_hits_eq_24": sec2_res["ab_key_hits_count"] == 24,
        "sec2_ap_keyset_ge_11": sec2_res["a_vs_aprime_exact_keyset_count"] >= 11,
    }
    gate2_pass = bool(m3_pass and all(v for k, v in gate2_det.items() if isinstance(v, bool)))
    print(f"  [GATE 2 / Core v1.1 Parity]: {'PASS' if gate2_pass else 'FAIL'}")

    # ------------------------------------------------------------------
    # GATE 3 — NATIVE RESIDENT TURN-2 STEERING HYGIENE (n=180)
    # ------------------------------------------------------------------
    gate3_res, gate3_pass, gate3_det = run_gate3_resident_steering_13c(
        model, tok, st_data, fr_model, eos_id, device, n_prompts=30, max_new_tokens=64
    )

    # ------------------------------------------------------------------
    # GATE 4 — CONDITIONAL 1-HOP VS. 2-HOP TOOL CHAINING (n=100)
    # ------------------------------------------------------------------
    gate4_res, gate4_pass, gate4_det = run_gate4_conditional_chaining_13c(
        model, tok, gl13c, chains2, eos_id, device,
        tau_tool=tau_tool, delta_done=delta_done,
        open_brace_ids=open_brace_ids, comma_sep_ids=comma_sep_ids, close_brace_ids=close_brace_ids,
        n_1hop=50, n_2hop_dd=30, n_2hop_dual=20, max_new_tokens=128,
    )

    # ------------------------------------------------------------------
    # GATE 5 — 3-WAY ABSTENTION & CLARIFY-THEN-EXECUTE (n=80)
    # ------------------------------------------------------------------
    gate5_res, gate5_pass, gate5_det = run_gate5_clarify_minimal_pairs_13c(
        model, tok, gl13c, clarify2, eos_id, device,
        tau_tool=tau_tool, delta_done=delta_done,
        open_brace_ids=open_brace_ids, comma_sep_ids=comma_sep_ids, close_brace_ids=close_brace_ids,
        max_new_tokens=128,
    )

    # ------------------------------------------------------------------
    # GATE 6 — NESTED/TYPED LEVEL-2 & MOCK-EXECUTOR GRADING (n=60)
    # ------------------------------------------------------------------
    gate6_res, gate6_pass, gate6_det = run_gate6_typed_nested_13c(
        model, tok, gl13c, typed2, eos_id, device,
        tau_tool=tau_tool, delta_done=delta_done,
        open_brace_ids=open_brace_ids, comma_sep_ids=comma_sep_ids, close_brace_ids=close_brace_ids,
        max_new_tokens=128,
    )

    # ------------------------------------------------------------------
    # BONUS 1 — SEC 4 ROUTING & G2 GATE (DESCRIPTIVE)
    # ------------------------------------------------------------------
    desc_sec4 = e12v6.run_desc_sec4_routing(model, gl13c, st_data, tok, eos_id, device, tau_tool=tau_tool)

    # ------------------------------------------------------------------
    # BONUS 2 — 2-SECOND b(q_t) RIDGE RECALIBRATION ON FP8 (DESCRIPTIVE)
    # ------------------------------------------------------------------
    bonus_fp8 = run_bonus_fp8_recal_check(model, p1m_audit, device)

    # ------------------------------------------------------------------
    # BONUS 3 — MERGED-ctx SERVING-ONLY PEAK VRAM & BATCH-1 TIMING (M=16)
    # ------------------------------------------------------------------
    opt_fused = FusedOptEncoder(model, MODEL_ID, device)
    ctx_merged = MergedCtxServer(model, MODEL_ID, device)
    pack = m3a.build_audit3_turns(gl13c, tok, device, n_warmup=50, n_timed=200)
    all_iface_vecs = opt_fused.encode_option_texts_ids(
        [tok.encode(it["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for it in pack["test_ifaces"]],
        eos_id, device, eval_batch_size=128,
    ).float()
    pbank_m, e_done_m = precompute_param_bank_13c(opt_fused, pack["test_ifaces"], tok, eos_id, device)
    iface_l2_bank = [get_tool_l2_vecs_13c(it, pbank_m, ctx_merged.d, device) for it in pack["test_ifaces"]]

    del model, opt_fused, pbank_m
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    bonus_sec8 = run_bonus_sec8_merged_13c(
        ctx_merged, all_iface_vecs, iface_l2_bank, e_done_m, pack,
        tok, eos_id, device, delta_done=delta_done,
        open_brace_ids=open_brace_ids, comma_sep_ids=comma_sep_ids, close_brace_ids=close_brace_ids,
        n_warmup=20, n_timed=100, max_new_tokens=128,
    )

    all_6_pass = bool(gate1_pass and gate2_pass and gate3_pass and gate4_pass and gate5_pass and gate6_pass)
    out = {
        **git_info,
        "ckpt_meta": ckpt_meta,
        "seeds": SEEDS,
        "dev_calibration": {
            "tau_tool_dev_unified": dev_tool_cal,
            "tau_steer_dev_multicue": dev_steer_cal,
            "delta_done_dev": dev_done_cal,
        },
        "Gate1_M1_zero_tax": m1_res,
        "Gate2_M3_silent_steering": m3_res,
        "Gate2_M3_suffix_cue_2x2": suffix_2x2,
        "Gate2_M4_autonomous_and_level2": m4_res,
        "Gate2_Sec2_paraphrase_vs_keyswap": sec2_res,
        "Gate3_Sec6_resident_turn2_steering": gate3_res,
        "Gate4_conditional_1hop_2hop_chaining": gate4_res,
        "Gate5_3way_abstention_clarify_execute": gate5_res,
        "Gate6_typed_nested_mock_executor": gate6_res,
        "Bonus1_Sec4_routing_and_G2": desc_sec4,
        "Bonus2_fp8_e4m3_2s_ridge_recal": bonus_fp8,
        "Bonus3_Sec8_merged_ctx_serving": bonus_sec8,
        "references": REF_BASELINES,
        "gates": {
            "Gate1_M1_zero_tax": gate1_pass,
            "Gate2_Core_v11_parity": gate2_pass,
            "Gate3_resident_turn2_steering": gate3_pass,
            "Gate4_conditional_1hop_2hop": gate4_pass,
            "Gate5_clarify_minimal_pairs": gate5_pass,
            "Gate6_typed_nested_mock_exec": gate6_pass,
            "all_6_pass": all_6_pass,
            "details": {
                "Gate1": gate1_det,
                "Gate2": gate2_det,
                "Gate3": gate3_det,
                "Gate4": gate4_det,
                "Gate5": gate5_det,
                "Gate6": gate6_det,
            },
        },
        "total_seconds": round(time.time() - t0, 1),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {out_path}")

    print("\n" + "=" * 96)
    print(f"SUMMARY — 6 PRE-REGISTERED GATES [git_sha={git_info['git_sha_short']}, {out['total_seconds']}s]")
    print("=" * 96)
    for k in (
        "Gate1_M1_zero_tax",
        "Gate2_Core_v11_parity",
        "Gate3_resident_turn2_steering",
        "Gate4_conditional_1hop_2hop",
        "Gate5_clarify_minimal_pairs",
        "Gate6_typed_nested_mock_exec",
    ):
        print(f"  {k:36s}: {'PASS' if out['gates'][k] else 'FAIL'}")
    print(f"  {'ALL_6_PASS':36s}: {all_6_pass}")


if __name__ == "__main__":
    main()
