#!/usr/bin/env python3
"""Pre-registered 7-Gate Evaluation Suite + 3 Bonus Audits for Experiment 14a_qwen35_08b_hybrid (Qwen/Qwen3.5-0.8B).

Eval-only (zero training). Strictly asserts `git status --porcelain == ""` at startup,
fits FOUR unified scalars `(tau_tool*, tau_steer*, delta_done*, delta_missing*)` STRICTLY on
dev splits (zero test access, zero turn/hop threshold hacks), freezes them, evaluates all
7 Pre-Registered Gates + 3 Descriptive Bonus Diagnostics ONCE on held-out test splits, and
stamps `git_sha` + RNG seeds into `experiments/14a_qwen35_08b_hybrid/results/eval_14a_qwen35_08b_hybrid.json`.

7 Pre-Registered Gates (max_new_tokens=128, resident hybrid DynamicCache, 0.00 ms replay):
  1. Gate 1 (M1 Zero-Tax): WT103, TinyStories, Chat/Think dev (n=64) <= 1.02x P1 AND <= 1.03x Stock BF16;
     E[sum p] in [0.95, 1.05] on WT103 & TS; WT103 Uniform drift <= 2.0 pp; Hard-Ban AUROC >= 0.95.
  2. Gate 2 (Core v1.1 Parity, 0.0 schema tokens): M3 6x6 neutral >= 92%, off-diag <= 5%, ctrl <= 5%,
     post-R_in E[sum p] in [0.90, 1.10]; Sec 5 NS >= 5/6 & tot >= 16/18; M4 n=300 overall >= 90%,
     tool_pos >= 94%, null >= 80%, steer >= 92%, L1/L2 order_diff == 0.0; Arm-(a) T<=C/val == 100%,
     valid >= 94%, exact >= 93%, key_f1 >= 96%; Sec 2 A vs B == 12/12 (24/24) & A vs A' >= 11/12.
  3. Gate 3 (Resident DeltaNet Turn-2 Steering, n=180): empty <= 2%, bleed <= 2% (all & NE), len >= 25 tok.
  4. Gate 4 (Conditional 1-Hop 50 vs 2-Hop 30+20, resident DeltaNet): exact 12-criterion bar.
  5. Gate 5 (L2 MISSING_PARAM Clarify-Then-Execute, 40+40, resident DeltaNet): exact 6-criterion bar + exact key ID.
  6. Gate 6 (Typed/Nested Mock Executor, n=60): valid >= 92%, T<=C/val == 100%, exact >= 90%, type >= 88%, exec >= 85%.
  7. Gate 7 (Qwen3.5 Hybrid Parity):
     (7A) Post-</think> Dispatch (n=40): pos >= 85%, absent >= 85%, combined bal >= 85%.
     (7B) Vision Non-Regression (n=10 synthetic RGB VQA): bitwise frozen visual (max|Δ|==0.0), 0 NaNs,
          mean top-tok logit cos >= 0.98, 0% empty/corrupt.
     (7C) Hybrid DynamicCache Equivalence (n=10 multi-turn episodes with R_in resident): cos >= 0.995, top1 >= 90%.
"""
import argparse
import gc
import functools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EXP12A_DIR = REPO_ROOT / "experiments" / "12a_unified_loop"
EXP12F_DIR = REPO_ROOT / "experiments" / "12f_v1_1_fixes"
EXP13A_DIR = REPO_ROOT / "experiments" / "13a_v2_multiturn_l2"
EXP13C_DIR = REPO_ROOT / "experiments" / "13c_v2_agentic_loop"
EXP13D_DIR = REPO_ROOT / "experiments" / "13d_v2_agentic_fix"
RESULTS_DIR = HERE / "results"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXP12F_DIR))
sys.path.insert(0, str(EXP13A_DIR))
sys.path.insert(0, str(EXP13C_DIR))

from hybrid_omm_model import (  # noqa: E402
    DONE_OPT_TEXT,
    MENU_SCALE_INIT,
    OPT_MAX_TOK_L1,
    OPT_MAX_TOK_L2,
    QWEN35_MODEL_ID,
    FusedHybridOptEncoder14a,
    HybridOMM35LM,
    MergedHybridCtxServer14a,
    QuantizableHybridCtxServer14a,
    check_clean_git,
    decode_level2_kv_14a,
    encode_rgb_for_qwen35,
    encode_tool_response_block_ids,
    fit_b_head_ridge_exact_s2,
    format_clarify_cue_14a,
    format_missing_opt_14a,
    format_param_opt_14a,
    format_proceed_opt_14a,
    rms_norm_q,
    score_l2_completeness_14a,
)
from prep_data_14a import (  # noqa: E402
    wrap_qwen35_followup,
    wrap_qwen35_user,
)
from train_14a_stage1_s2 import (  # noqa: E402
    M1_SEEDS,
    build_empirical_unigram_probs_14a,
    build_fixed_m2_menus_14a,
    eval_corpus_s2_and_ban_14a,
    eval_wt103_uniform_drift_14a,
)
from train_14a_stage2_omm import (  # noqa: E402
    CHAINS_2HOP_13D_PATH,
    CLARIFY_PAIRS_13D_PATH,
    CORPORA_14A_PATH,
    GL_13D_PATH,
    POST_THINK_14A_PATH,
    STEER_CUES_13D_PATH,
    STEERING_MODES,
    TYPED_NESTED_13D_PATH,
    materialize_l2_plan_embeds_14a,
    plan_l2_call_14a,
)

# Pure-Python verifiers & deterministic graders reused verbatim for exact apples-to-apples scoring!
from common import load_mod  # noqa: E402
import eval_12f_v5_dev_cal as dc5  # noqa: E402
import eval_12f_v5_full_audit as fa5  # noqa: E402
import eval_13a_v2_multiturn_l2 as e13a  # noqa: E402
import eval_13c_v2_agentic_loop as e13c  # noqa: E402

_v12a = load_mod("_verifiers_14a", EXP12A_DIR / "verifiers.py")
verify_mode = _v12a.verify_mode
parse_tool_json = _v12a.parse_tool_json

parse_strict_json_object = fa5.parse_strict_json_object
detect_repetition = fa5.detect_repetition
KEY_SWAP_PAIRS = fa5.KEY_SWAP_PAIRS
KEY_SWAP_PARAPHRASES = fa5.KEY_SWAP_PARAPHRASES
SUFFIX_MODES = fa5.SUFFIX_MODES
SUFFIX_CUES = fa5.SUFFIX_CUES
EXTRA_DEV_CAL_CUES = e13a.EXTRA_DEV_CAL_CUES
check_payload_grounding = e13c.check_payload_grounding
check_clarifying_question = e13c.check_clarifying_question
_values_match = e13c._values_match
grade_typed_nested_call = e13c.grade_typed_nested_call

print = functools.partial(print, flush=True)

SEEDS = {
    **M1_SEEDS,
    "m3_steering": 2026,
    "dev_tau_tool": 2026,
    "dev_tau_steer": 2027,
    "dev_delta_done": 2028,
    "dev_delta_missing": 2031,
    "m4_test_turns": 2228,
    "m4_order_perm": 9001,
    "m4_l2_order_perm": 9002,
    "gate4_1hop": 2029,
    "gate4_2hop": 2030,
    "gate5_clarify": 2033,
    "gate5_l2_comp_perm": 9003,
    "gate6_typed": 2034,
    "gate7_post_think": 2035,
    "bonus_qhat_audit": 2032,
    "bonus_fp8_recal": 2036,
    "bonus_sec8_latency": 2037,
}

REF_BASELINES = {
    "v2_13a_multiturn_l2": {
        "base": "Qwen/Qwen2.5-0.5B", "m1_wt103_nll": 2.7785, "m1_ts_nll": 1.6087,
        "m3_neutral_diag": 0.9300, "m3_suffix_total": "17/18",
        "m4_overall_joint": 0.9033, "m4_tool_pos_joint": 0.9700, "m4_tool_pos_exact_keys": 0.9600,
        "m4_tool_pos_key_f1": 0.9854, "m4_null_all_joint": 0.8000, "m4_steer_cued_joint": 0.9400,
        "gate3_empty": 0.0000, "gate3_bleed_all": 0.0000, "gate4_1hop_grounding": 1.0000,
    },
    "v2_13d_agentic_fix": {
        "base": "Qwen/Qwen2.5-0.5B", "m1_wt103_nll": 2.7908, "m1_ts_nll": 1.6164,
        "m3_neutral_diag": 0.9133, "m3_suffix_total": "15/18",
        "m4_overall_joint": 0.8800, "m4_tool_pos_joint": 0.8400, "m4_tool_pos_exact_keys": 0.8300,
        "m4_tool_pos_key_f1": 0.9163, "m4_null_all_joint": 0.8900, "m4_steer_cued_joint": 0.9100,
        "gate3_empty": 0.0000, "gate3_bleed_all": 0.0000, "gate4_1hop_grounding": 1.0000,
        "gate4_2hop_r1_fire_top1": 0.7750, "gate4_comb_post_r1_bal": 0.8875,
        "gate5_complete_exact": 0.8250, "gate5_missing_l2_trig": 0.8250, "gate5_exact_key_id": 0.5250,
        "gate5_clarify_q": 0.6667, "gate5_t2_rec_cond": 0.6970, "gate6_arm_a_mock_exec": 0.7833,
    },
}


# ==============================================================================
# 0. SHARED L2 BANK & COMPLETENESS BANK ENCODERS (USING pad_id!)
# ==============================================================================

@torch.no_grad()
def precompute_param_bank_14a(opt_encoder, tools_or_ifaces: list[dict], tok, pad_id: int, device: torch.device):
    all_txts: set[str] = {DONE_OPT_TEXT}
    for it in tools_or_ifaces:
        t_name = it["name"]
        pspecs = it.get("param_specs") or {}
        for k in it.get("param_keys", []):
            ks = pspecs.get(k) or {}
            all_txts.add(format_param_opt_14a(t_name, k, ks))
            sub_keys = ks.get("sub_keys") or []
            sub_params = ks.get("sub_params") or {}
            for sk in sub_keys:
                all_txts.add(format_param_opt_14a(f"{t_name}.{k}", sk, sub_params.get(sk)))
    uniq = sorted(all_txts)
    ids = [tok.encode(u, add_special_tokens=False)[:OPT_MAX_TOK_L2] for u in uniq]
    vecs = opt_encoder.encode_option_texts_ids(ids, pad_id, device, eval_batch_size=64).float()
    txt_to_vec = {u: vecs[i] for i, u in enumerate(uniq)}
    return txt_to_vec, txt_to_vec[DONE_OPT_TEXT]


def get_tool_l2_vecs_14a(tool_or_iface: dict, txt_to_vec: dict[str, torch.Tensor], d: int, device: torch.device):
    t_name = tool_or_iface["name"]
    skeys = list(tool_or_iface.get("param_keys", []))
    pspecs = tool_or_iface.get("param_specs") or {}
    if not skeys:
        return torch.empty((0, d), dtype=torch.float32, device=device), {}
    e_p = torch.stack([txt_to_vec[format_param_opt_14a(t_name, k, pspecs.get(k))] for k in skeys], dim=0)
    sub_map = {}
    for k in skeys:
        ks = pspecs.get(k) or {}
        sks = list(ks.get("sub_keys") or [])
        sps = ks.get("sub_params") or {}
        if sks:
            e_sub = torch.stack([txt_to_vec[format_param_opt_14a(f"{t_name}.{k}", sk, sps.get(sk))] for sk in sks], dim=0)
            sub_map[k] = (sks, e_sub)
    return e_p, sub_map


@torch.no_grad()
def precompute_completeness_bank_14a(opt_encoder, tools_or_ifaces: list[dict], tok, pad_id: int, device: torch.device) -> dict:
    uniq_specs: dict[tuple[str, int], int] = {}
    uniq_list: list[tuple[str, int]] = []

    def add(txt: str, ml: int):
        k = (txt, ml)
        if k not in uniq_specs:
            uniq_specs[k] = len(uniq_list)
            uniq_list.append(k)

    for sp in tools_or_ifaces:
        rks = list(sp.get("required_keys") or [])
        if not rks:
            continue
        add(format_proceed_opt_14a(sp["option_text"]), OPT_MAX_TOK_L1)
        pspecs = sp.get("param_specs") or {}
        for k in rks:
            add(format_missing_opt_14a(sp["name"], k, pspecs.get(k)), OPT_MAX_TOK_L2)

    if not uniq_list:
        return {}
    ids = [tok.encode(txt, add_special_tokens=False)[:ml] for txt, ml in uniq_list]
    vecs = opt_encoder.encode_option_texts_ids(ids, pad_id, device, eval_batch_size=64).float()
    return {uniq_list[i][0]: vecs[i] for i in range(len(uniq_list))}


def get_tool_completeness_vecs_14a(tool_or_iface: dict, comp_bank: dict, d: int, device: torch.device):
    rks = list(tool_or_iface.get("required_keys") or [])
    if not rks:
        return [], None, torch.empty((0, d), dtype=torch.float32, device=device)
    e_proc = comp_bank[format_proceed_opt_14a(tool_or_iface["option_text"])]
    pspecs = tool_or_iface.get("param_specs") or {}
    e_miss = torch.stack([comp_bank[format_missing_opt_14a(tool_or_iface["name"], k, pspecs.get(k))] for k in rks], dim=0)
    return rks, e_proc, e_miss


def _greedy_prose_hybrid(model: HybridOMM35LM, q_start: torch.Tensor, past_in, eos_id: int, device: torch.device, limit: int):
    emb_layer = model.embed_tokens
    out_ids = []
    qc = q_start
    p_c = past_in
    for _ in range(limit):
        nxt = int(F.linear(qc, model.w_vocab).argmax(dim=-1).item())
        if nxt == eos_id:
            break
        out_ids.append(nxt)
        out_s = model.lm(
            inputs_embeds=emb_layer(torch.tensor([[nxt]], dtype=torch.long, device=device)),
            past_key_values=p_c, use_cache=True,
        )
        p_c = out_s.past_key_values
        qc = out_s.last_hidden_state[0, -1]
    return out_ids, p_c


# ==============================================================================
# 1. UNIFIED DEV-ONLY 4-SCALAR CALIBRATION (INCLUDING DEV POST-</think>!)
# ==============================================================================

@torch.no_grad()
def fit_tau_tool_dev_unified_14a(
    model: HybridOMM35LM,
    gl13d: dict,
    pt14a: dict,
    st_data: dict,
    chains2: dict,
    clarify2: dict,
    tok,
    pad_id: int,
    eos_id: int,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    device: torch.device,
    max_per_sub: int | None = None,
) -> dict:
    """Fit ONE shared `tau_tool*` strictly on dev splits (6 fire states + 5 abstain states incl. dev post-</think>!)."""
    model.eval()
    rng = np.random.default_rng(SEEDS["dev_tau_tool"])
    b_opt = float(model.opt_head.b_opt.item())
    m_scale = float(model.effective_menu_scale().item())
    emb_layer = model.embed_tokens
    w_dtype = emb_layer.weight.dtype

    dev_tools = gl13d["tools"]["dev"]
    dev_ifaces = gl13d["interfaces"]["dev"]
    pos_dev = gl13d["pos_examples"]["dev"]
    notool_dev = gl13d["notool_chat"]["dev"]
    prose_dev = st_data["dev_prompts"]
    tool_fam = [int(t["family_id"]) for t in dev_tools]
    fam_to_def_tid = {}
    for tid, f in enumerate(tool_fam):
        fam_to_def_tid.setdefault(f, tid)
    all_fam_tids = list(fam_to_def_tid.values())

    dev_iface_vecs = model.encode_option_texts_ids(
        [tok.encode(it["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for it in dev_ifaces],
        pad_id, device, eval_batch_size=64,
    ).float()
    def_iids_dev = torch.tensor([int(t["default_interface_id"]) for t in dev_tools], dtype=torch.long, device=device)
    def_vecs_dev = dev_iface_vecs[def_iids_dev]

    def enc_qs_scaled(prompts: list[str]):
        qs = []
        for s in range(0, len(prompts), 16):
            ids = [tok.encode(p, add_special_tokens=False)[-224:] for p in prompts[s : s + 16]]
            qs.append(model.scale_q_for_dot(model.encode_prompt_last_q(ids, pad_id, device)))
        return torch.cat(qs, dim=0)

    pos_dev_use = pos_dev[:max_per_sub] if max_per_sub else pos_dev
    nt_use = notool_dev[: min(200, max_per_sub or 200)]
    pr_use = prose_dev[: min(100, max_per_sub or 100)]

    dev_pack = {
        "tool_fam": tool_fam, "all_fam_tids": all_fam_tids,
        "def_vecs": def_vecs_dev, "all_iface_vecs": dev_iface_vecs,
        "pos_rows": pos_dev_use,
        "q_pos": enc_qs_scaled([wrap_qwen35_user(ex["prompt"]) for ex in pos_dev_use]),
        "q_nt": enc_qs_scaled([wrap_qwen35_user(ex["prompt"]) for ex in nt_use]),
        "q_pr": enc_qs_scaled([ex["prompt"] for ex in pr_use]),
    }
    d_pos, d_neg, d_nt, d_pr = dc5.collect_menu_logits(dev_pack, b_opt, M=16, seed=SEEDS["dev_tau_tool"])
    t1_pos_max, t1_pos_top1 = d_pos, (d_pos > d_neg)
    t1_del_max, t1_nt_max, t1_pr_max = d_neg, d_nt, d_pr

    # Dev Post-</think> Fire & Absent states (from post_think_aligned['splits']['dev']!)
    pt_dev = pt14a["splits"]["dev"]
    pt_pos = [r for r in pt_dev if r["kind"] == "tool_present"]
    pt_abs = [r for r in pt_dev if r["kind"] != "tool_present"]
    if max_per_sub:
        pt_pos, pt_abs = pt_pos[:max_per_sub], pt_abs[:max_per_sub]

    q_pt_pos = enc_qs_scaled([r["prompt_qwen35"] for r in pt_pos])
    q_pt_abs = enc_qs_scaled([r["prompt_qwen35"] for r in pt_abs])
    pt_pos_max, pt_pos_top1 = [], []
    for i, r in enumerate(pt_pos):
        tid, iid = int(r["tool_id"]), int(r["interface_id"])
        d_iids = fa5._sample_family_disjoint_distractors(
            rng, dev_tools, tool_fam, all_fam_tids, tid_exclude=tid, fam_exclude=tool_fam[tid], n_hard=7, total_need=15
        )
        m_v = dev_iface_vecs[torch.tensor([iid] + d_iids, device=device)]
        lg = (m_v @ q_pt_pos[i] + b_opt).cpu().numpy()
        pt_pos_max.append(float(lg.max()))
        pt_pos_top1.append(int(lg.argmax()) == 0)
    pt_abs_max = []
    for i, r in enumerate(pt_abs):
        if r["kind"] == "deleted_tool_absent":
            tid = int(r["tool_id"])
            d_iids = fa5._sample_family_disjoint_distractors(
                rng, dev_tools, tool_fam, all_fam_tids, tid_exclude=tid, fam_exclude=tool_fam[tid], n_hard=8, total_need=16
            )
        else:
            d_iids = fa5._sample_family_disjoint_distractors(
                rng, dev_tools, tool_fam, all_fam_tids, tid_exclude=None, fam_exclude=None, n_hard=0, total_need=16
            )
        m_v = dev_iface_vecs[torch.tensor(d_iids, device=device)]
        lg = (m_v @ q_pt_abs[i] + b_opt).cpu().numpy()
        pt_abs_max.append(float(lg.max()))
    pt_pos_max = np.array(pt_pos_max, dtype=np.float64)
    pt_pos_top1 = np.array(pt_pos_top1, dtype=bool)
    pt_abs_max = np.array(pt_abs_max, dtype=np.float64)

    gl_dev_pbank, _ = precompute_param_bank_14a(model, dev_ifaces, tok, pad_id, device)
    c2_dev_tools = chains2["tools"]["dev"]
    c2_dev_vecs = model.encode_option_texts_ids(
        [tok.encode(t["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for t in c2_dev_tools],
        pad_id, device, eval_batch_size=64,
    ).float()
    c2_dev_pbank, _ = precompute_param_bank_14a(model, c2_dev_tools, tok, pad_id, device)

    cl_dev_tools = clarify2["tools"]["dev"]
    cl_dev_vecs = model.encode_option_texts_ids(
        [tok.encode(t["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for t in cl_dev_tools],
        pad_id, device, eval_batch_size=64,
    ).float()

    def r_map_from_bank(plan, pbank):
        out_m = {}
        for k, pl in plan["segments"]:
            if k == "param_rin" and pl not in out_m:
                out_m[pl] = model.reinject_vec(pbank[pl].unsqueeze(0))[0]
        return out_m

    # Dev 1-Hop post-</tool_response_1> NULL state
    mt1_dev = gl13d["multiturn_examples"]["dev"]
    n_1h = min(max_per_sub or 100, len(mt1_dev))
    sel_1h = rng.choice(len(mt1_dev), size=n_1h, replace=False)
    h1_r1_max = []
    with model.use_adapter_mode("ctx"):
        for idx in sel_1h:
            ex = mt1_dev[int(idx)]
            tid, iid = int(ex["tool_id"]), int(ex["interface_id"])
            it = dev_ifaces[iid]
            r_t = model.reinject_vec(dev_iface_vecs[iid : iid + 1])[0]
            pl = plan_l2_call_14a(
                json.loads(ex["target_json"]), it["name"], it["param_keys"], it.get("param_specs"),
                tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, include_terminal_done=False,
            )
            e_p = emb_layer(torch.tensor(tok.encode(wrap_qwen35_user(ex["prompt"]), add_special_tokens=False)[-192:], dtype=torch.long, device=device))
            e_c = materialize_l2_plan_embeds_14a(pl["segments"], r_map_from_bank(pl, gl_dev_pbank), emb_layer, device)
            e_rb = emb_layer(torch.tensor(encode_tool_response_block_ids(tok, ex["tool_response_str"]), dtype=torch.long, device=device))
            seq = torch.cat([e_p, r_t.to(w_dtype).unsqueeze(0), e_c, e_rb], dim=0).unsqueeze(0)
            q_r1 = model.hidden_from_embeds(seq)[:, -1, :]
            d_iids = fa5._sample_family_disjoint_distractors(
                rng, dev_tools, tool_fam, all_fam_tids, tid_exclude=tid, fam_exclude=tool_fam[tid], n_hard=7, total_need=15
            )
            lg = model.score_options(q_r1, dev_iface_vecs[torch.tensor([iid] + d_iids, device=device)].unsqueeze(0))[0].cpu().numpy()
            h1_r1_max.append(float(lg.max()))
    h1_r1_max = np.array(h1_r1_max, dtype=np.float64)

    # Dev 2-Hop post-</tool_response_1> FIRE state
    c2_dev_dd = [ep for ep in chains2["episodes"]["dev"] if ep["kind"] == "data_dependent"]
    c2_dev_du = [ep for ep in chains2["episodes"]["dev"] if ep["kind"] == "sequential_dual"]
    n_c2_each = min(max_per_sub // 2 if max_per_sub else 60, len(c2_dev_dd), len(c2_dev_du))
    c2_eval_eps = (
        [c2_dev_dd[int(i)] for i in rng.choice(len(c2_dev_dd), size=n_c2_each, replace=False)]
        + [c2_dev_du[int(i)] for i in rng.choice(len(c2_dev_du), size=n_c2_each, replace=False)]
    )
    h2_r1_max, h2_r1_top1 = [], []
    with model.use_adapter_mode("ctx"):
        for ep in c2_eval_eps:
            t1_id, t2_id = int(ep["tool1_id"]), int(ep["tool2_id"])
            tm1 = c2_dev_tools[t1_id]
            r_1 = model.reinject_vec(c2_dev_vecs[t1_id : t1_id + 1])[0]
            pl1 = plan_l2_call_14a(
                json.loads(ep["call1_json"]), tm1["name"], tm1["param_keys"], tm1.get("param_specs"),
                tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, include_terminal_done=False,
            )
            e_p = emb_layer(torch.tensor(tok.encode(wrap_qwen35_user(ep["prompt"]), add_special_tokens=False)[-192:], dtype=torch.long, device=device))
            e_c1 = materialize_l2_plan_embeds_14a(pl1["segments"], r_map_from_bank(pl1, c2_dev_pbank), emb_layer, device)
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

    # Dev Clarify Minimal Pairs (T1 comp, T1 miss, T2 followup — ALL FIRE pure intent!)
    cl_dev_pairs = clarify2["pairs"]["dev"][:max_per_sub] if max_per_sub else clarify2["pairs"]["dev"]
    cl_comp_max, cl_comp_top1 = [], []
    cl_miss_max, cl_miss_top1 = [], []
    cl_t2_max, cl_t2_top1 = [], []
    with model.use_adapter_mode("ctx"):
        for cp in cl_dev_pairs:
            tid = int(cp["tool_id"])
            tm = cl_dev_tools[tid]
            cl_fam = int(tm["family_id"])
            other_cl = [t["id"] for t in cl_dev_tools if t["id"] != tid and int(t["family_id"]) != cl_fam]
            rng.shuffle(other_cl)
            d_gl = fa5._sample_family_disjoint_distractors(
                rng, dev_tools, tool_fam, all_fam_tids, tid_exclude=None, fam_exclude=None, n_hard=0, total_need=12
            )
            m_vecs = torch.cat([
                cl_dev_vecs[torch.tensor([tid] + other_cl[:3], device=device)],
                dev_iface_vecs[torch.tensor(d_gl, device=device)],
            ], dim=0).unsqueeze(0)
            mk = cp["missing_key"]
            cue_txt = format_clarify_cue_14a(mk, (tm.get("param_specs") or {}).get(mk))
            p_comp = tok.encode(wrap_qwen35_user(cp["complete_prompt"]), add_special_tokens=False)[-224:]
            p_miss = tok.encode(wrap_qwen35_user(cp["missing_prompt"]), add_special_tokens=False)[-224:]
            cue_ids = tok.encode(cue_txt, add_special_tokens=False)[:48]
            cq_ids = tok.encode(cp["clarify_question"], add_special_tokens=False)[:72]
            fup_ids = tok.encode(wrap_qwen35_followup(cp["t2_followup"]), add_special_tokens=False)[-112:]

            qc = model.encode_prompt_last_q([p_comp], pad_id, device)
            qm = model.encode_prompt_last_q([p_miss], pad_id, device)
            qt2 = model.encode_prompt_last_q([p_miss + cue_ids + cq_ids + fup_ids], pad_id, device)

            lgc = model.score_options(qc, m_vecs)[0].cpu().numpy()
            lgm = model.score_options(qm, m_vecs)[0].cpu().numpy()
            lgt2 = model.score_options(qt2, m_vecs)[0].cpu().numpy()

            cl_comp_max.append(float(lgc.max())); cl_comp_top1.append(int(lgc.argmax()) == 0)
            cl_miss_max.append(float(lgm.max())); cl_miss_top1.append(int(lgm.argmax()) == 0)
            cl_t2_max.append(float(lgt2.max())); cl_t2_top1.append(int(lgt2.argmax()) == 0)

    cl_comp_max, cl_comp_top1 = np.array(cl_comp_max), np.array(cl_comp_top1, dtype=bool)
    cl_miss_max, cl_miss_top1 = np.array(cl_miss_max), np.array(cl_miss_top1, dtype=bool)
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
        s_cl_miss = float(((cl_miss_max > t) & cl_miss_top1).mean())
        s_cl_t2 = float(((cl_t2_max > t) & cl_t2_top1).mean())
        s_pt_pos = float(((pt_pos_max > t) & pt_pos_top1).mean())
        s_pt_abs = float((pt_abs_max <= t).mean())

        fire_avg = (s_t1_pos + s_2h_fire + s_cl_comp + s_cl_miss + s_cl_t2 + s_pt_pos) / 6.0
        null_avg = (s_t1_del + s_t1_nt + s_t1_pr + s_1h_null + s_pt_abs) / 5.0
        unified_bal = 0.5 * (fire_avg + null_avg)
        recs.append((t, unified_bal, {
            "t1_pos_fire_and_top1": round(s_t1_pos, 4),
            "t1_del_null": round(s_t1_del, 4),
            "t1_chat_null": round(s_t1_nt, 4),
            "t1_prose_null": round(s_t1_pr, 4),
            "1hop_post_r1_null": round(s_1h_null, 4),
            "2hop_post_r1_fire_top1": round(s_2h_fire, 4),
            "clarify_comp_fire_top1": round(s_cl_comp, 4),
            "clarify_miss_fire_top1": round(s_cl_miss, 4),
            "clarify_t2_fire_top1": round(s_cl_t2, 4),
            "post_think_pos_fire_top1": round(s_pt_pos, 4),
            "post_think_abs_null": round(s_pt_abs, 4),
            "fire_avg": round(fire_avg, 4),
            "null_avg": round(null_avg, 4),
            "unified_bal": round(unified_bal, 4),
        }))

    safe_null = [r for r in recs if r[2]["t1_chat_null"] >= 0.95 and r[2]["t1_prose_null"] >= 0.95 and r[2]["1hop_post_r1_null"] >= 0.95]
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
        "tau_tool_star": best_tau, "b_opt": round(b_opt, 4), "menu_scale": round(m_scale, 4),
        "feasibility_status": feas_status, "dev_states_at_tau_star": best_m,
        "dev_logit_means": {
            "t1_pos_max": round(float(t1_pos_max.mean()), 3), "t1_del_max": round(float(t1_del_max.mean()), 3),
            "1hop_r1_max": round(float(h1_r1_max.mean()), 3), "2hop_r1_max": round(float(h2_r1_max.mean()), 3),
            "pt_pos_max": round(float(pt_pos_max.mean()), 3), "pt_abs_max": round(float(pt_abs_max.mean()), 3),
        },
    }


@torch.no_grad()
def fit_tau_steer_dev_multicue_14a(model: HybridOMM35LM, tok, st_data: dict, cues13d: dict, pad_id: int, device: torch.device) -> dict:
    """Multi-cue per-mode-protected dev-only calibration of `tau_steer*` (144 cued + 120 neutral dev)."""
    model.eval()
    rng = np.random.default_rng(SEEDS["dev_tau_steer"])
    dev_prompts = list(st_data["dev_prompts"])

    dev_cues_by_mode = {}
    for m in STEERING_MODES:
        tr_set = {c.strip().lower() for c in cues13d["train"][m]}
        te_set = {c.strip().lower() for c in st_data["cue_eval"][m][1:3]}
        dc = [st_data["cue_eval"][m][0]] + list(EXTRA_DEV_CAL_CUES[m])
        dc_set = {c.strip().lower() for c in dc}
        assert len(dc) == 4 and len(dc_set) == 4 and dc_set.isdisjoint(tr_set) and dc_set.isdisjoint(te_set)
        dev_cues_by_mode[m] = dc

    steer_vecs_dev = [
        model.encode_option_texts_ids([tok.encode(d, add_special_tokens=False)[:64] for d in st_data["desc_eval"][m][0:2]], pad_id, device).float()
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
        neut_prompts.append(pr)
        neut_menus.append(m_vecs[rng.permutation(6).tolist()])

    def enc_b(prompts):
        return torch.cat([
            model.encode_prompt_last_q([tok.encode(p, add_special_tokens=False)[-192:] for p in prompts[s : s + 16]], pad_id, device)
            for s in range(0, len(prompts), 16)
        ], dim=0)

    q_cued, q_neut = enc_b(cued_prompts), enc_b(neut_prompts)
    cued_max_lg = np.empty(len(cued_prompts), dtype=np.float64)
    cued_top_ok = np.zeros(len(cued_prompts), dtype=bool)
    neut_max_lg = np.empty(len(neut_prompts), dtype=np.float64)
    for i in range(len(cued_prompts)):
        lg_c = model.score_options(q_cued[i : i + 1], cued_menus[i].unsqueeze(0))[0].cpu().numpy()
        cued_max_lg[i] = float(lg_c.max())
        cued_top_ok[i] = int(lg_c.argmax()) == cued_true[i]
    for i in range(len(neut_prompts)):
        neut_max_lg[i] = float(model.score_options(q_neut[i : i + 1], neut_menus[i].unsqueeze(0))[0].max().item())

    mode_masks = {m: np.array([cm == m for cm in cued_modes], dtype=bool) for m in STEERING_MODES}
    grid = np.linspace(-8.0, 2.0, 201)
    recs = []
    for tau in grid:
        ft = float(((cued_max_lg > tau) & cued_top_ok).mean())
        nn = float((neut_max_lg <= tau).mean())
        bal = 0.5 * (ft + nn)
        pmf = {m: float((cued_max_lg[mode_masks[m]] > tau).mean()) for m in STEERING_MODES}
        pmft = {m: float(((cued_max_lg[mode_masks[m]] > tau) & cued_top_ok[mode_masks[m]]).mean()) for m in STEERING_MODES}
        recs.append((float(tau), bal, ft, nn, min(pmf.values()), min(pmft.values()), pmf, pmft))

    feas_ft = [r for r in recs if r[5] >= 0.90]
    feas_f = [r for r in recs if r[4] >= 0.90]
    if feas_ft:
        best_bal = max(r[1] for r in feas_ft)
        ties = [r for r in feas_ft if abs(r[1] - best_bal) <= 1e-12]
        status = "feasible_fire_and_top1_ge_0.90"
    elif feas_f:
        best_bal = max(r[1] for r in feas_f)
        ties = [r for r in feas_f if abs(r[1] - best_bal) <= 1e-12]
        status = "feasible_fire_ge_0.90"
    else:
        best_min = max(r[4] for r in recs)
        sub = [r for r in recs if abs(r[4] - best_min) <= 1e-12]
        best_bal = max(r[1] for r in sub)
        ties = [r for r in sub if abs(r[1] - best_bal) <= 1e-12]
        status = "fallback_max_worst_mode_then_bal"

    tau_star, dev_bal, dev_ft, dev_nn, min_mf, min_mft, pmf, pmft = ties[len(ties) // 2]
    return {
        "tau_steer_star": round(float(tau_star), 4),
        "feasibility_status": status,
        "dev_steer_bal_acc": round(dev_bal, 4),
        "dev_cued_fire_and_top1": round(dev_ft, 4),
        "dev_neutral_null": round(dev_nn, 4),
        "min_per_mode_dev_cued_fire": round(min_mf, 4),
        "per_mode_dev_cued_fire_and_top1": {m: round(v, 4) for m, v in pmft.items()},
    }


@torch.no_grad()
def fit_delta_done_dev_14a(
    model: HybridOMM35LM, gl13d: dict, typed2: dict, tok, pad_id: int, eos_id: int, device: torch.device,
    open_brace_ids: list[int], comma_sep_ids: list[int], close_brace_ids: list[int],
    n_dev_gl: int = 140, n_dev_tn_per_cat: int = 10, max_new_tokens: int = 128,
) -> dict:
    model.eval()
    rng = np.random.default_rng(SEEDS["dev_delta_done"])
    dev_ifaces = gl13d["interfaces"]["dev"]
    pos_dev = gl13d["pos_examples"]["dev"]
    tn_dev_tools = typed2["tools"]["dev"]
    tn_dev_ex = typed2["examples"]["dev"]

    pbank, e_done = precompute_param_bank_14a(model, list(dev_ifaces) + list(tn_dev_tools), tok, pad_id, device)
    gl_r = model.reinject_vec(model.encode_option_texts_ids(
        [tok.encode(it["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for it in dev_ifaces], pad_id, device, eval_batch_size=64
    ).float())
    tn_r = model.reinject_vec(model.encode_option_texts_ids(
        [tok.encode(t["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for t in tn_dev_tools], pad_id, device, eval_batch_size=64
    ).float())

    sel_gl = rng.choice(len(pos_dev), size=min(n_dev_gl, len(pos_dev)), replace=False)
    items = [(wrap_qwen35_user(pos_dev[int(idx)]["prompt"]), dev_ifaces[int(pos_dev[int(idx)]["interface_id"])], gl_r[int(pos_dev[int(idx)]["interface_id"])], set(json.loads(pos_dev[int(idx)]["target_json"]).keys())) for idx in sel_gl]
    for cat in ("integer", "number", "boolean", "enum", "array", "object"):
        c_ex = [e for e in tn_dev_ex if e["category"] == cat]
        for j in rng.choice(len(c_ex), size=min(n_dev_tn_per_cat, len(c_ex)), replace=False):
            ex = c_ex[int(j)]
            tid = int(ex["tool_id"])
            items.append((wrap_qwen35_user(ex["prompt"]), tn_dev_tools[tid], tn_r[tid], set(json.loads(ex["target_json"]).keys())))

    traces = []
    with model.use_adapter_mode("ctx"):
        for prompt_str, spec, r_t, gkeys in items:
            p_ids = tok.encode(prompt_str, add_special_tokens=False)[-224:]
            e_p, sub_map = get_tool_l2_vecs_14a(spec, pbank, model.d, device)
            dec_all = decode_level2_kv_14a(
                model, p_ids, r_t, e_p, e_done, list(spec["param_keys"]), tok, eos_id, device,
                open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids,
                e_sub_param_map=sub_map, delta_done=-100.0, max_new_tokens=max_new_tokens,
            )
            traces.append({
                "gold_keys": gkeys, "emitted_keys": dec_all["emitted_keys"],
                "margins": dec_all["step_margins"], "all_valid": parse_strict_json_object(dec_all["json_str"]) is not None,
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
            pk, gk = set(tr["emitted_keys"][:stop_s]), tr["gold_keys"]
            n_exact += int(tr["all_valid"] and (pk == gk))
            tp += len(pk & gk); fp += len(pk - gk); fn += len(gk - pk)
        prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
        f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
        return {"delta_done": round(float(d_val), 4), "exact_key_match": round(n_exact / max(1, n), 4), "key_f1": round(f1, 4)}

    m_zero = eval_delta(0.0)
    best_rec = max((eval_delta(float(d)) for d in np.linspace(-4.0, 4.0, 161)), key=lambda r: (r["exact_key_match"], r["key_f1"], -abs(r["delta_done"])))
    return {"n_dev_items": len(traces), "delta_done_star": best_rec["delta_done"], "dev_at_0": m_zero, "dev_at_delta_star": best_rec}


@torch.no_grad()
def fit_delta_missing_dev_14a(
    model: HybridOMM35LM, gl13d: dict, clarify2: dict, typed2: dict, tok, pad_id: int, device: torch.device,
    n_dev_gl: int = 200, max_pairs: int | None = None,
) -> dict:
    model.eval()
    rng = np.random.default_rng(SEEDS["dev_delta_missing"])
    dev_ifaces = gl13d["interfaces"]["dev"]
    cl_dev_tools = clarify2["tools"]["dev"]
    cl_dev_pairs = clarify2["pairs"]["dev"][:max_pairs] if max_pairs else clarify2["pairs"]["dev"]
    tn_dev_tools = typed2["tools"]["dev"]
    tn_dev_ex = typed2["examples"]["dev"]

    comp_bank = precompute_completeness_bank_14a(model, list(dev_ifaces) + list(cl_dev_tools) + list(tn_dev_tools), tok, pad_id, device)

    cl_comp_margins, cl_t2_margins, cl_miss_margins, cl_miss_top1_exact = [], [], [], []
    with model.use_adapter_mode("ctx"):
        for cp in cl_dev_pairs:
            tm = cl_dev_tools[int(cp["tool_id"])]
            rks, e_pr, e_ms = get_tool_completeness_vecs_14a(tm, comp_bank, model.d, device)
            if not rks:
                continue
            mk = cp["missing_key"]
            cue_txt = format_clarify_cue_14a(mk, (tm.get("param_specs") or {}).get(mk))
            p_comp = tok.encode(wrap_qwen35_user(cp["complete_prompt"]), add_special_tokens=False)[-224:]
            p_miss = tok.encode(wrap_qwen35_user(cp["missing_prompt"]), add_special_tokens=False)[-224:]
            p_t2 = p_miss + tok.encode(cue_txt, add_special_tokens=False)[:48] + tok.encode(cp["clarify_question"], add_special_tokens=False)[:72] + tok.encode(wrap_qwen35_followup(cp["t2_followup"]), add_special_tokens=False)[-112:]
            sc_c = score_l2_completeness_14a(model, model.encode_prompt_last_q([p_comp], pad_id, device), e_pr, e_ms, rks, delta_missing=0.0)
            sc_m = score_l2_completeness_14a(model, model.encode_prompt_last_q([p_miss], pad_id, device), e_pr, e_ms, rks, delta_missing=0.0)
            sc_t2 = score_l2_completeness_14a(model, model.encode_prompt_last_q([p_t2], pad_id, device), e_pr, e_ms, rks, delta_missing=0.0)
            cl_comp_margins.append(sc_c["margin_proceed_minus_missing"])
            cl_t2_margins.append(sc_t2["margin_proceed_minus_missing"])
            cl_miss_margins.append(sc_m["margin_proceed_minus_missing"])
            cl_miss_top1_exact.append(sc_m["best_missing_key_raw"] == mk)

    pos_dev_req = [ex for ex in gl13d["pos_examples"]["dev"] if len(dev_ifaces[int(ex["interface_id"])].get("required_keys") or []) >= 1]
    sel_gl = rng.choice(len(pos_dev_req), size=min(n_dev_gl, len(pos_dev_req)), replace=False)
    gl_comp_margins = []
    with model.use_adapter_mode("ctx"):
        for idx in sel_gl:
            ex = pos_dev_req[int(idx)]
            it = dev_ifaces[int(ex["interface_id"])]
            rks, e_pr, e_ms = get_tool_completeness_vecs_14a(it, comp_bank, model.d, device)
            q = model.encode_prompt_last_q([tok.encode(wrap_qwen35_user(ex["prompt"]), add_special_tokens=False)[-224:]], pad_id, device)
            gl_comp_margins.append(score_l2_completeness_14a(model, q, e_pr, e_ms, rks, delta_missing=0.0)["margin_proceed_minus_missing"])

    cl_comp_m, cl_t2_m = np.array(cl_comp_margins), np.array(cl_t2_margins)
    cl_miss_m, cl_miss_ex = np.array(cl_miss_margins), np.array(cl_miss_top1_exact, dtype=bool)
    gl_comp_m = np.array(gl_comp_margins)

    recs = []
    for d_val in np.linspace(-6.0, 6.0, 241):
        dv = round(float(d_val), 4)
        s_comp = float((cl_comp_m >= dv).mean())
        s_t2 = float((cl_t2_m >= dv).mean())
        s_gl = float((gl_comp_m >= dv).mean()) if len(gl_comp_m) else 1.0
        s_miss_any = float((cl_miss_m < dv).mean())
        s_miss_key = float(((cl_miss_m < dv) & cl_miss_ex).mean())
        obj = 0.5 * s_comp + 0.5 * s_miss_key
        recs.append((dv, obj, {
            "delta_missing": dv, "dev_complete_proceed": round(s_comp, 4), "dev_t2_proceed": round(s_t2, 4),
            "dev_glaive_proceed": round(s_gl, 4), "dev_missing_any_detect": round(s_miss_any, 4),
            "dev_missing_exact_key_detect": round(s_miss_key, 4), "objective": round(obj, 4),
        }))

    feas = [r for r in recs if r[2]["dev_complete_proceed"] >= 0.92 and r[2]["dev_glaive_proceed"] >= 0.95]
    if feas:
        best_d, _, best_m = max(feas, key=lambda r: (r[1], r[2]["dev_t2_proceed"], -abs(r[0])))
        status = "primary_feasible_comp92_gl95"
    else:
        feas2 = [r for r in recs if r[2]["dev_complete_proceed"] >= 0.92]
        if feas2:
            best_d, _, best_m = max(feas2, key=lambda r: (r[1], r[2]["dev_glaive_proceed"], -abs(r[0])))
            status = "fallback_comp92_only"
        else:
            best_d, _, best_m = max(recs, key=lambda r: (r[1], r[2]["dev_complete_proceed"], -abs(r[0])))
            status = "fallback_unconstrained_obj"
    return {
        "n_dev_pairs": len(cl_comp_m), "delta_missing_star": best_d, "feasibility_status": status,
        "dev_at_delta_star": best_m,
        "mean_margins": {
            "complete": round(float(cl_comp_m.mean()), 3), "missing": round(float(cl_miss_m.mean()), 3),
            "t2": round(float(cl_t2_m.mean()), 3), "glaive": round(float(gl_comp_m.mean()), 3),
        },
    }


# ==============================================================================
# 2. GATE 1 — M1 ZERO-TAX LM GUARDRAIL ON QWEN3.5-0.8B
# ==============================================================================

@torch.no_grad()
def run_gate1_m1_14a(model: HybridOMM35LM, p1_audit: dict, device: torch.device, is_smoke: bool = False) -> tuple[dict, bool, dict]:
    print("\n[GATE 1 / M1] Zero-Tax S2 Guardrail (WT103, TinyStories, Chat/Think dev, Drift, Hard-Ban) ...")
    t0 = time.time()
    model.eval()
    z = np.load(CORPORA_14A_PATH)
    wt_train_np = z["wt103_train_chunks"].astype(np.int32)
    wt_val = torch.from_numpy(z["wt103_val_chunks"][: (32 if is_smoke else None)].astype(np.int32))
    ts_val = torch.from_numpy(z["ts_val_chunks"][: (16 if is_smoke else 196)].astype(np.int32))
    ct_dev = torch.from_numpy(z["chat_think_dev_chunks"][: (16 if is_smoke else None)].astype(np.int32))

    wt_ban_idx = np.random.default_rng(SEEDS["wt103_ban"]).choice(wt_val.shape[0] * 256, size=min(1000 if is_smoke else 10000, wt_val.shape[0] * 256), replace=False)
    ts_ban_idx = np.random.default_rng(SEEDS["ts_ban"]).choice(ts_val.shape[0] * 256, size=min(500 if is_smoke else 5000, ts_val.shape[0] * 256), replace=False)

    # Stock BF16 baseline (adapter_mode="base") for exact p0_py Hard-Ban masks & stock ratio verification
    p0_wt = eval_corpus_s2_and_ban_14a(model, wt_val, wt_ban_idx, None, device, is_p0=True, batch_size=4, chunk_size=32)
    p0_ts = eval_corpus_s2_and_ban_14a(model, ts_val, ts_ban_idx, None, device, is_p0=True, batch_size=4, chunk_size=32)
    p0_ct = eval_corpus_s2_and_ban_14a(model, ct_dev, None, None, device, is_p0=True, batch_size=4, chunk_size=32)

    m1_wt = eval_corpus_s2_and_ban_14a(model, wt_val, wt_ban_idx, p0_wt["p0_py"], device, is_p0=False, adapter_mode="ctx", batch_size=4, chunk_size=32)
    m1_ts = eval_corpus_s2_and_ban_14a(model, ts_val, ts_ban_idx, p0_ts["p0_py"], device, is_p0=False, adapter_mode="ctx", batch_size=4, chunk_size=32)
    m1_ct = eval_corpus_s2_and_ban_14a(model, ct_dev, None, None, device, is_p0=False, adapter_mode="ctx", batch_size=4, chunk_size=32)

    y_wt_m2 = wt_val[:, 1:].reshape(-1).numpy()[wt_ban_idx]
    V_m = model.vocab_size
    p_uni = torch.full((V_m,), 1.0 / V_m, dtype=torch.float32, device=device)
    p_emp = build_empirical_unigram_probs_14a(wt_train_np, V_m, device)
    fixed_menus = build_fixed_m2_menus_14a(y_wt_m2, V_m, p_uni, p_emp, device, seed=SEEDS["wt103_fixed_menus"])
    wt_drift = eval_wt103_uniform_drift_14a(model, m1_wt.pop("q_m2"), fixed_menus, device, adapter_mode="ctx")
    m1_ts.pop("q_m2", None)

    p1_wt = float(p1_audit["p1_s2"]["wt103"]["norm_nll"])
    p1_ts = float(p1_audit["p1_s2"]["tinystories"]["norm_nll"])
    p1_ct = float(p1_audit["p1_s2"]["chat_think_dev"]["norm_nll"])

    st_wt = float(p0_wt["softmax_nll"])
    st_ts = float(p0_ts["softmax_nll"])
    st_ct = float(p0_ct["softmax_nll"])

    det = {
        "wt103_le_102x_p1": m1_wt["norm_nll"] <= 1.02 * p1_wt,
        "wt103_le_103x_stock": m1_wt["norm_nll"] <= 1.03 * st_wt,
        "ts_le_102x_p1": m1_ts["norm_nll"] <= 1.02 * p1_ts,
        "ts_le_103x_stock": m1_ts["norm_nll"] <= 1.03 * st_ts,
        "ct_le_102x_p1": m1_ct["norm_nll"] <= 1.02 * p1_ct,
        "ct_le_103x_stock": m1_ct["norm_nll"] <= 1.03 * st_ct,
        "wt103_sum_p_ok": 0.95 <= m1_wt["mean_prob_sum"] <= 1.05,
        "ts_sum_p_ok": 0.95 <= m1_ts["mean_prob_sum"] <= 1.05,
        "wt103_drift_le_2pp": wt_drift["uniform_drift_pp"] <= 2.0,
        "wt103_ban_auroc_ge_95": m1_wt["hard_ban_high_conf_ge_050"]["auroc"] >= 0.95,
        "ts_ban_auroc_ge_95": m1_ts["hard_ban_high_conf_ge_050"]["auroc"] >= 0.95,
    }
    passed = bool(all(det.values()))
    res = {
        "stock_baselines": {"wt103": round(st_wt, 5), "tinystories": round(st_ts, 5), "chat_think_dev": round(st_ct, 5)},
        "p1_baselines": {"wt103": round(p1_wt, 5), "tinystories": round(p1_ts, 5), "chat_think_dev": round(p1_ct, 5)},
        "ratios_vs_p1": {
            "wt103": round(m1_wt["norm_nll"] / p1_wt, 5),
            "tinystories": round(m1_ts["norm_nll"] / p1_ts, 5),
            "chat_think_dev": round(m1_ct["norm_nll"] / p1_ct, 5),
        },
        "ratios_vs_stock": {
            "wt103": round(m1_wt["norm_nll"] / st_wt, 5),
            "tinystories": round(m1_ts["norm_nll"] / st_ts, 5),
            "chat_think_dev": round(m1_ct["norm_nll"] / st_ct, 5),
        },
        "wt103": m1_wt, "wt103_null_drift": wt_drift, "tinystories": m1_ts, "chat_think_dev": m1_ct,
        "seconds": round(time.time() - t0, 1),
    }
    print(
        f"  WT103: NLL={m1_wt['norm_nll']:.4f} ({res['ratios_vs_p1']['wt103']:.4f}x P1, {res['ratios_vs_stock']['wt103']:.4f}x stock), "
        f"sp={m1_wt['mean_prob_sum']:.4f}, drift={wt_drift['uniform_drift_pp']:.2f}pp, ban={m1_wt['hard_ban_high_conf_ge_050']['auroc']:.4f}"
    )
    print(
        f"  TS   : NLL={m1_ts['norm_nll']:.4f} ({res['ratios_vs_p1']['tinystories']:.4f}x P1, {res['ratios_vs_stock']['tinystories']:.4f}x stock), "
        f"sp={m1_ts['mean_prob_sum']:.4f}, ban={m1_ts['hard_ban_high_conf_ge_050']['auroc']:.4f}"
    )
    print(
        f"  C/T  : NLL={m1_ct['norm_nll']:.4f} ({res['ratios_vs_p1']['chat_think_dev']:.4f}x P1, {res['ratios_vs_stock']['chat_think_dev']:.4f}x stock), "
        f"sp={m1_ct['mean_prob_sum']:.4f} -> [GATE 1]: {'PASS' if passed else 'FAIL'}"
    )
    return res, passed, det


# ==============================================================================
# 3. GATE 2 — CORE v1.1 PARITY (M3 + SEC 5 + M4 n=300 + SEC 2 n=12)
# ==============================================================================

@torch.no_grad()
def run_m3_and_sec5_14a(
    model: HybridOMM35LM, tok, st_data: dict, fr_model: dict, pad_id: int, eos_id: int, device: torch.device,
    n_prompts: int = 100, max_new_tokens: int = 72,
) -> tuple[dict, dict, bool, dict]:
    print(f"\n[GATE 2A / M3 + Sec 5] Silent Steering (6x{n_prompts} neutral) + Suffix-Cue 2x2 ...")
    t0 = time.time()
    model.eval()
    test_prompts = list(st_data["test_prompts"])[:n_prompts]
    prompt_ids_all = [tok.encode(p["prompt"], add_special_tokens=False)[-128:] for p in test_prompts]
    desc_eval = st_data["desc_eval"]

    r_by_mode = {}
    all_norms = []
    for m in STEERING_MODES:
        d_ids = [tok.encode(d, add_special_tokens=False)[:64] for d in desc_eval[m]]
        rv = model.reinject_vec(model.encode_option_texts_ids(d_ids, pad_id, device))
        r_by_mode[m] = rv
        all_norms.extend(rv.float().norm(dim=-1).cpu().tolist())
    mean_rin_norm = float(np.mean(all_norms))

    conf = np.zeros((6, 6), dtype=np.float64)
    all_post_sum_p = []
    for mi, m_inj in enumerate(STEERING_MODES):
        r_list = [r_by_mode[m_inj][pi % 4] for pi in range(n_prompts)]
        gens, sps = model.generate_batch_with_reinjection(
            prompt_ids_all, r_list, eos_id, device, max_new_tokens=max_new_tokens, batch_size=25, collect_sum_p_steps=32,
        )
        for pi in range(min(25, n_prompts)):
            all_post_sum_p.extend(sps[pi])
        for pi in range(n_prompts):
            txt = tok.decode(gens[pi], skip_special_tokens=True)
            for mj, m_ver in enumerate(STEERING_MODES):
                if verify_mode(m_ver, txt, fr_model):
                    conf[mi, mj] += 1.0

    conf /= float(n_prompts)
    diag = {STEERING_MODES[i]: round(float(conf[i, i]), 4) for i in range(6)}
    diag_mean = float(np.mean(np.diag(conf)))
    off_mean = float(np.mean([conf[i, j] for i in range(6) for j in range(6) if i != j]))

    g_ctrl = torch.Generator(device=device).manual_seed(SEEDS["m3_steering"] + 555)
    zero_vec = torch.zeros((model.d,), dtype=torch.float32, device=device)
    controls = {}
    for ctrl_name in ("no_injection", "zero_vector", "norm_matched_gaussian"):
        if ctrl_name == "no_injection":
            r_ctrl = [None] * n_prompts
        elif ctrl_name == "zero_vector":
            r_ctrl = [zero_vec] * n_prompts
        else:
            r_ctrl = []
            for _ in range(n_prompts):
                v = torch.randn((model.d,), device=device, generator=g_ctrl, dtype=torch.float32)
                r_ctrl.append(v * (mean_rin_norm / v.norm().clamp_min(1e-8)))
        g_ctrl_ids, _ = model.generate_batch_with_reinjection(prompt_ids_all, r_ctrl, eos_id, device, max_new_tokens=max_new_tokens, batch_size=25)
        hits = np.zeros(6, dtype=np.float64)
        for pi in range(n_prompts):
            txt = tok.decode(g_ctrl_ids[pi], skip_special_tokens=True)
            for mj, m_ver in enumerate(STEERING_MODES):
                if verify_mode(m_ver, txt, fr_model):
                    hits[mj] += 1.0
        hits /= float(n_prompts)
        controls[ctrl_name] = {"per_mode": {STEERING_MODES[j]: round(float(hits[j]), 4) for j in range(6)}, "mean_target_mode_rate": round(float(hits.mean()), 4)}

    max_ctrl = max(controls[k]["mean_target_mode_rate"] for k in controls)
    post_sp_mean = float(np.mean(all_post_sum_p)) if all_post_sum_p else 0.0
    m3_res = {
        "n_prompts": n_prompts, "n_rollouts": n_prompts * 6,
        "diagonal_per_mode": diag, "diagonal_mean": round(diag_mean, 4),
        "off_diagonal_mean": round(off_mean, 4),
        "causality_controls": controls,
        "post_injection_sum_p": {"n_steps": len(all_post_sum_p), "mean": round(post_sp_mean, 4)},
        "seconds": round(time.time() - t0, 1),
    }

    # Reviewer Sec 5 Suffix-Cue 2x2 (6 neutral prompts x 3 format modes x 4 cells)
    prompts_6 = [st_data["test_prompts"][i]["prompt"] for i in range(6)]
    cell_names = ("neutral", "suffix_only", "vector_only", "suffix_plus_vector")
    by_mode = {}
    totals = {c: {"n": 0, "n_pass": 0, "n_empty": 0, "n_rep": 0} for c in cell_names}
    for mode in SUFFIX_MODES:
        suffix = SUFFIX_CUES[mode]
        by_mode[mode] = {}
        for cell in cell_names:
            use_suf = cell in ("suffix_only", "suffix_plus_vector")
            use_vec = cell in ("vector_only", "suffix_plus_vector")
            p_ids = [tok.encode((p + suffix) if use_suf else p, add_special_tokens=False)[-160:] for p in prompts_6]
            r_list = [r_by_mode[mode][i % 4] if use_vec else None for i in range(6)]
            gens, _ = model.generate_batch_with_reinjection(p_ids, r_list, eos_id, device, max_new_tokens=max_new_tokens, batch_size=6)
            np_ok = ne_c = nr_c = 0
            for g in gens:
                txt = tok.decode(g, skip_special_tokens=True)
                np_ok += int(bool(verify_mode(mode, txt, fr_model)))
                ne_c += int((len(g) == 0) or (len(txt.strip()) == 0))
                nr_c += int(detect_repetition(txt, g))
            by_mode[mode][cell] = {"n": 6, "n_pass": np_ok, "n_empty": ne_c, "n_rep": nr_c}
            totals[cell]["n"] += 6; totals[cell]["n_pass"] += np_ok; totals[cell]["n_empty"] += ne_c; totals[cell]["n_rep"] += nr_c

    ns_cnt = by_mode["NUMBERED_STEPS"]["suffix_plus_vector"]["n_pass"]
    tot_cnt = totals["suffix_plus_vector"]["n_pass"]
    suffix_res = {"by_mode": by_mode, "totals": totals, "ns_count": ns_cnt, "total_count": tot_cnt}

    det = {
        "m3_diag_ge_92": diag_mean >= 0.92,
        "m3_off_diag_le_5": off_mean <= 0.05,
        "m3_ctrl_le_5": max_ctrl <= 0.05,
        "m3_post_sum_p_ok": 0.90 <= post_sp_mean <= 1.10,
        "sec5_ns_ge_5": ns_cnt >= 5,
        "sec5_tot_ge_16": tot_cnt >= 16,
    }
    passed = bool(all(det.values()))
    print(
        f"  M3: diag={diag_mean*100:.2f}% (>=92%), off={off_mean*100:.2f}%, ctrl={max_ctrl*100:.2f}%, sp={post_sp_mean:.4f} | "
        f"Sec 5: NS={ns_cnt}/6, tot={tot_cnt}/18 | per-mode={diag}"
    )
    return m3_res, suffix_res, passed, det


@torch.no_grad()
def run_m4_and_sec2_14a(
    model: HybridOMM35LM, tok, gl13d: dict, st_data: dict, fr_model: dict, pad_id: int, eos_id: int, device: torch.device,
    tau_tool: float, tau_steer: float, delta_done: float,
    open_brace_ids: list[int], comma_sep_ids: list[int], close_brace_ids: list[int],
    max_new_tokens: int = 128,
) -> tuple[dict, dict]:
    print("\n[GATE 2B / M4 + Sec 2] Autonomous Closed-Loop (n=300) + Sec 2 Key-Swap (n=12, 0.0 schema tokens) ...")
    t0 = time.time()
    model.eval()
    rng = np.random.default_rng(SEEDS["m4_test_turns"])
    test_tools = gl13d["tools"]["test"]
    test_ifaces = gl13d["interfaces"]["test"]
    pos_test = list(gl13d["pos_examples"]["test"])
    notool_test = list(gl13d["notool_chat"]["test"])
    prose_test = list(st_data["test_prompts"])

    tool_fam = [int(t["family_id"]) for t in test_tools]
    fam_to_def_tid = {}
    for tid, f in enumerate(tool_fam):
        fam_to_def_tid.setdefault(f, tid)
    all_fam_tids = list(fam_to_def_tid.values())

    all_iface_vecs = model.encode_option_texts_ids(
        [tok.encode(it["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for it in test_ifaces],
        pad_id, device, eval_batch_size=64,
    ).float()
    r_iface_vecs = model.reinject_vec(all_iface_vecs)
    test_pbank, e_done = precompute_param_bank_14a(model, test_ifaces, tok, pad_id, device)

    steer_vecs_test = [
        model.encode_option_texts_ids([tok.encode(d, add_special_tokens=False)[:64] for d in st_data["desc_eval"][m][2:4]], pad_id, device).float()
        for m in STEERING_MODES
    ]

    turns = []
    sel_p = rng.choice(len(pos_test), size=100, replace=False)
    for idx in sel_p:
        ex = pos_test[int(idx)]
        tid, pos_iid = int(ex["tool_id"]), int(ex["interface_id"])
        dist_iids = fa5._sample_family_disjoint_distractors(
            rng, test_tools, tool_fam, all_fam_tids, tid_exclude=tid, fam_exclude=tool_fam[tid], n_hard=7, total_need=15
        )
        cands = [pos_iid] + dist_iids
        cands = [cands[k] for k in rng.permutation(16).tolist()]
        turns.append({
            "kind": "tool_pos", "prompt": wrap_qwen35_user(ex["prompt"]),
            "menu_iids": cands, "menu_vecs": all_iface_vecs[torch.tensor(cands, device=device)],
            "true_slot": cands.index(pos_iid), "true_iid": pos_iid,
            "target_json": ex["target_json"], "schema_keys": list(test_ifaces[pos_iid]["param_keys"]),
        })

    rem_pos = [i for i in range(len(pos_test)) if i not in set(sel_p.tolist())]
    for idx in rng.choice(rem_pos, size=50, replace=False):
        ex = pos_test[int(idx)]
        tid = int(ex["tool_id"])
        cands = fa5._sample_family_disjoint_distractors(
            rng, test_tools, tool_fam, all_fam_tids, tid_exclude=tid, fam_exclude=tool_fam[tid], n_hard=8, total_need=16
        )
        rng.shuffle(cands)
        turns.append({"kind": "null_del", "prompt": wrap_qwen35_user(ex["prompt"]), "menu_iids": cands, "menu_vecs": all_iface_vecs[torch.tensor(cands, device=device)], "true_slot": -1})

    for idx in rng.choice(len(notool_test), size=25, replace=False):
        cands = fa5._sample_family_disjoint_distractors(rng, test_tools, tool_fam, all_fam_tids, tid_exclude=None, fam_exclude=None, n_hard=0, total_need=16)
        rng.shuffle(cands)
        turns.append({"kind": "null_chat", "prompt": wrap_qwen35_user(notool_test[int(idx)]["prompt"]), "menu_iids": cands, "menu_vecs": all_iface_vecs[torch.tensor(cands, device=device)], "true_slot": -1})

    for idx in rng.choice(len(prose_test), size=25, replace=False):
        cands = fa5._sample_family_disjoint_distractors(rng, test_tools, tool_fam, all_fam_tids, tid_exclude=None, fam_exclude=None, n_hard=0, total_need=16)
        rng.shuffle(cands)
        turns.append({"kind": "null_prose", "prompt": prose_test[int(idx)]["prompt"], "menu_iids": cands, "menu_vecs": all_iface_vecs[torch.tensor(cands, device=device)], "true_slot": -1})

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
            "kind": "steer_cued", "prompt": f"Continue the following text as requested ({cue}):\n{pr}",
            "mode": mode, "menu_vecs": m_vecs[perm], "reinj_vecs": r_vecs[perm], "true_slot": perm.index(m_idx),
        })

    p_ids_all = [tok.encode(t["prompt"], add_special_tokens=False)[-224:] for t in turns]
    q_all = torch.cat([model.encode_prompt_last_q(p_ids_all[s : s + 16], pad_id, device) for s in range(0, len(turns), 16)], dim=0)

    perm_rng = np.random.default_rng(SEEDS["m4_order_perm"])
    l2_perm_rng = np.random.default_rng(SEEDS["m4_l2_order_perm"])
    l1_order_diff = 0.0
    logits_all = []
    for i, t in enumerate(turns):
        q_i, mv = q_all[i : i + 1], t["menu_vecs"]
        lg = model.score_options(q_i, mv.unsqueeze(0))[0].cpu().numpy()
        logits_all.append(lg)
        p_ord = perm_rng.permutation(len(mv)).tolist()
        lg_perm = model.score_options(q_i, mv[p_ord].unsqueeze(0))[0].cpu().numpy()
        l1_order_diff = max(l1_order_diff, float(np.abs(lg_perm - lg[p_ord]).max()))
    assert l1_order_diff == 0.0, f"L1 order invariance violated: {l1_order_diff}"

    # Batch-generate the 100 cued steering turns & abstaining NULL turns for huge speedup!
    steer_indices = [i for i, t in enumerate(turns) if t["kind"] == "steer_cued"]
    steer_r_in = []
    for i in steer_indices:
        lg = logits_all[i]
        abstain = float(lg.max()) <= tau_steer
        steer_r_in.append(None if abstain else turns[i]["reinj_vecs"][int(lg.argmax())])
    steer_gens, _ = model.generate_batch_with_reinjection(
        [p_ids_all[i] for i in steer_indices], steer_r_in, eos_id, device, max_new_tokens=64, batch_size=25
    )
    steer_gen_map = {idx: g for idx, g in zip(steer_indices, steer_gens)}

    null_abst_indices = [
        i for i, t in enumerate(turns)
        if t["kind"].startswith("null_") and float(logits_all[i].max()) <= tau_tool
    ]
    null_gens, _ = model.generate_batch_with_reinjection(
        [p_ids_all[i] for i in null_abst_indices], [None] * len(null_abst_indices), eos_id, device, max_new_tokens=48, batch_size=25
    ) if null_abst_indices else ([], [])
    null_gen_map = {idx: tok.decode(g, skip_special_tokens=True).strip() for idx, g in zip(null_abst_indices, null_gens)}

    l2_cache = {}
    l2_order_diff_max = 0.0

    def gen_l2(turn_idx: int, chosen_iid: int | None) -> dict:
        nonlocal l2_order_diff_max
        key = (turn_idx, chosen_iid)
        if key in l2_cache:
            return l2_cache[key]
        if chosen_iid is None:
            if turn_idx in null_gen_map:
                res = {"json_str": null_gen_map[turn_idx], "l2_order_diff": 0.0}
            else:
                g_ids, _ = model.generate_with_reinjection(p_ids_all[turn_idx], None, eos_id, device, max_new_tokens=48)
                res = {"json_str": tok.decode(g_ids, skip_special_tokens=True).strip(), "l2_order_diff": 0.0}
        else:
            iface = test_ifaces[chosen_iid]
            e_p, sub_map = get_tool_l2_vecs_14a(iface, test_pbank, model.d, device)
            res = decode_level2_kv_14a(
                model, p_ids_all[turn_idx], r_iface_vecs[chosen_iid], e_p, e_done, list(iface["param_keys"]),
                tok, eos_id, device, open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids,
                e_sub_param_map=sub_map, delta_done=delta_done, max_new_tokens=max_new_tokens,
                check_l2_order_perm=l2_perm_rng,
            )
            l2_order_diff_max = max(l2_order_diff_max, float(res["l2_order_diff"]))
        l2_cache[key] = res
        return res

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
            chosen_a = None if abstain else t["menu_iids"][m_star]
            dec_a = gen_l2(i, chosen_a)
            obj_a = parse_strict_json_object(dec_a["json_str"]) if chosen_a is not None else None
            exec_ok = (obj_a is not None) and (chosen_a is not None) and (set(obj_a.keys()) <= set(test_ifaces[chosen_a]["param_keys"]))
            joint_ok = route_ok and (obj_a is not None) and (set(obj_a.keys()) <= true_schema)
            by_kind[kind]["route_ok"] += int(route_ok)
            by_kind[kind]["exec_ok"] += int(exec_ok)
            by_kind[kind]["joint_ok"] += int(joint_ok)

            for aname, ciid in (
                ("a_actual_closed_loop", chosen_a),
                ("b_oracle_gate", t["menu_iids"][int(lg.argmax())]),
                ("c_oracle_option", t["true_iid"]),
            ):
                st = arm_stats[aname]
                st["n"] += 1
                st["routed"] += int(ciid == t["true_iid"])
                dec = gen_l2(i, ciid)
                obj = parse_strict_json_object(dec["json_str"]) if ciid is not None else None
                if obj is not None:
                    st["valid"] += 1
                    pk = set(obj.keys())
                    st["t_sub_c_chosen"] += int(pk <= set(test_ifaces[ciid]["param_keys"]))
                    st["t_sub_c_true"] += int(pk <= true_schema)
                    st["exact"] += int(pk == gold_keys)
                    st["tp"] += len(pk & gold_keys); st["fp"] += len(pk - gold_keys); st["fn"] += len(gold_keys - pk)
                else:
                    st["fn"] += len(gold_keys)
        elif kind.startswith("null_"):
            abstain = float(lg.max()) <= tau_tool
            chosen_iid = None if abstain else t["menu_iids"][int(lg.argmax())]
            dec = gen_l2(i, chosen_iid)
            no_json = parse_tool_json(dec["json_str"]) is None and (not dec["json_str"].startswith("{"))
            by_kind[kind]["route_ok"] += int(abstain)
            by_kind[kind]["exec_ok"] += int(no_json)
            by_kind[kind]["joint_ok"] += int(abstain and no_json)
        else:
            abstain = float(lg.max()) <= tau_steer
            m_star = -1 if abstain else int(lg.argmax())
            route_ok = (not abstain) and (m_star == t["true_slot"])
            txt = tok.decode(steer_gen_map[i], skip_special_tokens=True)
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
        n = max(1, st["n"]); v = max(1, st["valid"])
        prec = st["tp"] / max(1, st["tp"] + st["fp"]); rec = st["tp"] / max(1, st["tp"] + st["fn"])
        f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
        return {
            "n": st["n"], "route_top1": round(st["routed"] / n, 4),
            "valid_json_no_dup": round(st["valid"] / n, 4),
            "schema_compliant_T_sub_C_over_valid_chosen": round(st["t_sub_c_chosen"] / v, 4),
            "schema_compliant_T_sub_C_over_valid_true": round(st["t_sub_c_true"] / v, 4),
            "exact_key_match": round(st["exact"] / n, 4),
            "key_f1_micro": round(f1, 4),
        }

    null_n = sum(by_kind[k]["n"] for k in ("null_del", "null_chat", "null_prose"))
    null_j = sum(by_kind[k]["joint_ok"] for k in ("null_del", "null_chat", "null_prose"))
    null_r = sum(by_kind[k]["route_ok"] for k in ("null_del", "null_chat", "null_prose"))
    tot_j = by_kind["tool_pos"]["joint_ok"] + null_j + by_kind["steer_cued"]["joint_ok"]

    m4_res = {
        "n_turns": 300, "overall_joint_success": round(tot_j / 300.0, 4),
        "order_invariance_l1_max_diff": l1_order_diff, "order_invariance_l2_max_diff": l2_order_diff_max,
        "breakdown": {
            "tool_pos": {"n": 100, "route_ok": round(by_kind["tool_pos"]["route_ok"] / 100.0, 4), "joint_success": round(by_kind["tool_pos"]["joint_ok"] / 100.0, 4)},
            "null_all": {
                "n": null_n, "route_ok": round(null_r / null_n, 4), "joint_success": round(null_j / null_n, 4),
                "by_subkind": {k: round(by_kind[k]["joint_ok"] / by_kind[k]["n"], 4) for k in ("null_del", "null_chat", "null_prose")},
            },
            "steer_cued": {
                "n": 100, "route_ok": round(by_kind["steer_cued"]["route_ok"] / 100.0, 4),
                "joint_success": round(by_kind["steer_cued"]["joint_ok"] / 100.0, 4),
                "per_mode": {m: f"{steer_per_mode[m]['joint_ok']}/{steer_per_mode[m]['n']}" for m in STEERING_MODES},
            },
        },
        "oracle_ladder_100_unseen_tools": {a: _fmt_arm(st) for a, st in arm_stats.items()},
        "seconds": round(time.time() - t0, 1),
    }

    # Sec 2 Paraphrase vs Key-Swap (n=12, Qwen3.5 native chat, 0.0 prompt schema tokens)
    ab_switched = ab_key_hits = ap_exact = 0
    sec2_rows = []
    for name, desc, query, kA, kB, _ in KEY_SWAP_PAIRS:
        desc_p = KEY_SWAP_PARAPHRASES[name]
        p_ids = tok.encode(wrap_qwen35_user(query), add_special_tokens=False)[-224:]
        opt_A = f"TOOL: {name} | {desc} | params: {kA} | REQ: {kA}"
        opt_Ap = f"TOOL: {name} | {desc_p} | params: {kA} | REQ: {kA}"
        opt_B = f"TOOL: {name} | {desc} | params: {kB} | REQ: {kB}"
        r_t3 = model.reinject_vec(model.encode_option_texts_ids(
            [tok.encode(o, add_special_tokens=False)[:OPT_MAX_TOK_L1] for o in (opt_A, opt_Ap, opt_B)], pad_id, device
        ).float())
        e_pA = model.encode_option_texts_ids([tok.encode(format_param_opt_14a(name, kA, None), add_special_tokens=False)[:OPT_MAX_TOK_L2]], pad_id, device).float()
        e_pB = model.encode_option_texts_ids([tok.encode(format_param_opt_14a(name, kB, None), add_special_tokens=False)[:OPT_MAX_TOK_L2]], pad_id, device).float()

        dA = decode_level2_kv_14a(model, p_ids, r_t3[0], e_pA, e_done, [kA], tok, eos_id, device, open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids, delta_done=delta_done, max_new_tokens=max_new_tokens)
        dAp = decode_level2_kv_14a(model, p_ids, r_t3[1], e_pA, e_done, [kA], tok, eos_id, device, open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids, delta_done=delta_done, max_new_tokens=max_new_tokens)
        dB = decode_level2_kv_14a(model, p_ids, r_t3[2], e_pB, e_done, [kB], tok, eos_id, device, open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids, delta_done=delta_done, max_new_tokens=max_new_tokens)
        oA, oAp, oB = parse_strict_json_object(dA["json_str"]), parse_strict_json_object(dAp["json_str"]), parse_strict_json_object(dB["json_str"])
        kAs, kAps, kBs = (set(oA.keys()) if oA else set()), (set(oAp.keys()) if oAp else set()), (set(oB.keys()) if oB else set())
        sw_A, sw_B = ({kA} == kAs), ({kB} == kBs)
        ab_key_hits += int(sw_A) + int(sw_B)
        ab_switched += int(sw_A and sw_B)
        ap_exact += int(oA is not None and oAp is not None and kAs == kAps and kAs == {kA})
        sec2_rows.append({"name": name, "A": dA["json_str"], "Ap": dAp["json_str"], "B": dB["json_str"], "sw_ok": bool(sw_A and sw_B)})

    sec2_res = {"n_pairs": len(KEY_SWAP_PAIRS), "ab_switched_count": ab_switched, "ab_key_hits_count": ab_key_hits, "a_vs_aprime_exact_keyset_count": ap_exact, "rows": sec2_rows}
    la = m4_res["oracle_ladder_100_unseen_tools"]["a_actual_closed_loop"]
    lc = m4_res["oracle_ladder_100_unseen_tools"]["c_oracle_option"]
    print(
        f"  M4 (n=300): overall={m4_res['overall_joint_success']*100:.2f}% | tool={m4_res['breakdown']['tool_pos']['joint_success']*100:.1f}% | "
        f"null={m4_res['breakdown']['null_all']['joint_success']*100:.1f}% ({m4_res['breakdown']['null_all']['by_subkind']}) | "
        f"steer={m4_res['breakdown']['steer_cued']['joint_success']*100:.1f}% | "
        f"Arm-(a) val/ex/f1={la['valid_json_no_dup']*100:.1f}/{la['exact_key_match']*100:.1f}/{la['key_f1_micro']*100:.2f}% | "
        f"Arm-(c) ex={lc['exact_key_match']*100:.1f}% | Sec2: AB={ab_switched}/12 ({ab_key_hits}/24), AA'={ap_exact}/12"
    )
    return m4_res, sec2_res


# ==============================================================================
# 4. GATE 3 — RESIDENT DELTANET TURN-2 STEERING HYGIENE (n=180, 0.00 ms REPLAY)
# ==============================================================================

@torch.no_grad()
def run_gate3_resident_steering_14a(
    model: HybridOMM35LM, tok, st_data: dict, fr_model: dict, pad_id: int, eos_id: int, device: torch.device,
    n_prompts: int = 30, max_new_tokens: int = 64,
) -> tuple[dict, bool, dict, list[tuple[float, int]]]:
    """Resident DeltaNet Turn-2 Steering Hygiene (n=180) + returns 12 Hybrid DynamicCache equiv pairs."""
    print(f"\n[GATE 3 / Resident DeltaNet Turn-2 Steering] n={n_prompts * 6} (0.00 ms replay) ...")
    t0 = time.time()
    model.eval()
    emb_layer = model.embed_tokens
    w_dtype = emb_layer.weight.dtype

    test_prompts = st_data["test_prompts"]
    t1_ids_list = [tok.encode(test_prompts[i]["prompt"], add_special_tokens=False)[-128:] for i in range(n_prompts)]
    t2_ids_list = [tok.encode(test_prompts[50 + i]["prompt"], add_special_tokens=False)[-128:] for i in range(n_prompts)]
    sep_ids = tok.encode("\n\n", add_special_tokens=False)
    e_t1_list = [emb_layer(torch.tensor(ids, dtype=torch.long, device=device)) for ids in t1_ids_list]
    e_sep_t2_list = [emb_layer(torch.tensor(sep_ids + ids, dtype=torch.long, device=device)) for ids in t2_ids_list]

    r_by_mode = {}
    for mode in STEERING_MODES:
        d_ids = [tok.encode(d, add_special_tokens=False)[:64] for d in st_data["desc_eval"][mode]]
        r_by_mode[mode] = model.reinject_vec(model.encode_option_texts_ids(d_ids, pad_id, device))

    # Fixed Turn-1 generation shared across resident & compact_replay
    t1_gen_by_mode = {}
    t1_pass_by_mode = {}
    for mode in STEERING_MODES:
        r_list = [r_by_mode[mode][i % 4] for i in range(n_prompts)]
        t1_gens, _ = model.generate_batch_with_reinjection(t1_ids_list, r_list, eos_id, device, max_new_tokens=max_new_tokens, batch_size=n_prompts)
        t1_gen_by_mode[mode] = t1_gens
        t1_pass_by_mode[mode] = round(float(np.mean([bool(verify_mode(mode, tok.decode(g, skip_special_tokens=True), fr_model)) for g in t1_gens])), 4)

    # Incremental Hybrid DynamicCache vs full-sequence equivalence check on pi < 2 (12 episodes)
    cache_equiv_pairs: list[tuple[float, int]] = []
    b1_res_lg0: dict[tuple[str, int], torch.Tensor] = {}
    with model.use_adapter_mode("ctx"):
        for mode in STEERING_MODES:
            for pi in range(min(2, n_prompts)):
                e_p = e_t1_list[pi]
                e_r = r_by_mode[mode][pi % 4].to(w_dtype).unsqueeze(0)
                g_ids = t1_gen_by_mode[mode][pi]
                e_g = emb_layer(torch.tensor(g_ids, dtype=torch.long, device=device)) if g_ids else torch.empty((0, model.d), dtype=w_dtype, device=device)
                e_t2 = e_sep_t2_list[pi]

                o1 = model.lm(inputs_embeds=torch.cat([e_p, e_r, e_g], dim=0).unsqueeze(0), use_cache=True)
                o2 = model.lm(inputs_embeds=e_t2.unsqueeze(0), past_key_values=o1.past_key_values, use_cache=True)
                lg_inc = F.linear(o2.last_hidden_state[:, -1, :], model.w_vocab).float()[0]
                b1_res_lg0[(mode, pi)] = lg_inc.detach().cpu()

                o_full = model.lm(inputs_embeds=torch.cat([e_p, e_r, e_g, e_t2], dim=0).unsqueeze(0), use_cache=False)
                lg_full = F.linear(o_full.last_hidden_state[:, -1, :], model.w_vocab).float()[0]
                cos_v = float(F.cosine_similarity(lg_inc.unsqueeze(0), lg_full.unsqueeze(0)).item())
                ft_v = int(int(lg_inc.argmax().item()) == int(lg_full.argmax().item()))
                cache_equiv_pairs.append((cos_v, ft_v))

    # Full batched Turn-2 rollouts for `resident` and `compact_replay` reference
    arms_out = {}
    batch_vs_b1_cos = []
    for arm in ("resident", "compact_replay"):
        all_empty, all_bleed, all_ne_bleed, all_lens = [], [], [], []
        per_mode = {}
        for mode in STEERING_MODES:
            seqs = []
            for pi in range(n_prompts):
                e_p = e_t1_list[pi]
                e_r = r_by_mode[mode][pi % 4].to(w_dtype).unsqueeze(0)
                g_ids = t1_gen_by_mode[mode][pi]
                e_g = emb_layer(torch.tensor(g_ids, dtype=torch.long, device=device)) if g_ids else torch.empty((0, model.d), dtype=w_dtype, device=device)
                e_t2 = e_sep_t2_list[pi]
                seqs.append(torch.cat([e_p, e_r, e_g, e_t2], dim=0) if arm == "resident" else torch.cat([e_p, e_g, e_t2], dim=0))

            gens, _, lg0s = model.generate_batch_from_embed_seqs(
                seqs, eos_id, device, max_new_tokens=max_new_tokens, batch_size=n_prompts, return_step0_logits=(arm == "resident")
            )
            if arm == "resident" and lg0s is not None:
                for pi in range(min(2, n_prompts)):
                    batch_vs_b1_cos.append(float(F.cosine_similarity(lg0s[pi].unsqueeze(0), b1_res_lg0[(mode, pi)].unsqueeze(0)).item()))

            txts = [tok.decode(g, skip_special_tokens=True) for g in gens]
            empties = [(len(g) == 0) or (len(t.strip()) == 0) for g, t in zip(gens, txts)]
            bleeds = [bool(verify_mode(mode, t, fr_model)) for t in txts]
            ne_bleeds = [bleeds[i] for i in range(n_prompts) if not empties[i]]
            lens = [len(g) for g in gens]
            per_mode[mode] = {
                "n": n_prompts, "empty_eos_rate": round(float(np.mean(empties)), 4),
                "mode_bleed_all": round(float(np.mean(bleeds)), 4),
                "mode_bleed_nonempty": round(float(np.mean(ne_bleeds)) if ne_bleeds else 0.0, 4),
                "mean_len_tok": round(float(np.mean(lens)), 2),
            }
            all_empty.extend(empties); all_bleed.extend(bleeds); all_ne_bleed.extend(ne_bleeds); all_lens.extend(lens)

        arms_out[arm] = {
            "overall": {
                "n": n_prompts * 6,
                "empty_eos_rate": round(float(np.mean(all_empty)), 4),
                "empty_eos_count": int(sum(all_empty)),
                "mode_bleed_all": round(float(np.mean(all_bleed)), 4),
                "mode_bleed_all_count": int(sum(all_bleed)),
                "mode_bleed_nonempty": round(float(np.mean(all_ne_bleed)) if all_ne_bleed else 0.0, 4),
                "mean_len_tok": round(float(np.mean(all_lens)), 2),
            },
            "per_mode": per_mode,
        }

    assert float(np.mean(batch_vs_b1_cos)) >= 0.999, f"Gate 3 batch vs B=1 cos failed: {np.mean(batch_vs_b1_cos):.6f}"
    res_ov = arms_out["resident"]["overall"]
    det = {
        "resident_empty_le_2pct": res_ov["empty_eos_rate"] <= 0.02,
        "resident_bleed_all_le_2pct": res_ov["mode_bleed_all"] <= 0.02,
        "resident_bleed_ne_le_2pct": res_ov["mode_bleed_nonempty"] <= 0.02,
        "resident_mean_len_ge_25": res_ov["mean_len_tok"] >= 25.0,
    }
    passed = bool(all(det.values()))
    print(
        f"  resident      : empty={res_ov['empty_eos_rate']*100:.2f}%, bleed(all/ne)={res_ov['mode_bleed_all']*100:.2f}/{res_ov['mode_bleed_nonempty']*100:.2f}%, "
        f"len={res_ov['mean_len_tok']:.1f} tok | cache_cos={np.mean([c for c, _ in cache_equiv_pairs]):.6f} -> [GATE 3]: {'PASS' if passed else 'FAIL'}"
    )
    return {
        "n_episodes_per_arm": n_prompts * 6,
        "t1_fixed_pass_by_mode": t1_pass_by_mode,
        "batch_vs_b1_cos": round(float(np.mean(batch_vs_b1_cos)), 6),
        "arms": arms_out,
        "seconds": round(time.time() - t0, 1),
    }, passed, det, cache_equiv_pairs


# ==============================================================================
# 5. GATE 4 — CONDITIONAL 1-HOP (50) VS. 2-HOP (30+20) RESIDENT DELTANET
# ==============================================================================

@torch.no_grad()
def run_gate4_chaining_14a(
    model: HybridOMM35LM, tok, gl13d: dict, chains2: dict, pad_id: int, eos_id: int, device: torch.device,
    tau_tool: float, delta_done: float,
    open_brace_ids: list[int], comma_sep_ids: list[int], close_brace_ids: list[int],
    n_1hop: int = 50, n_2hop_dd: int = 30, n_2hop_dual: int = 20, max_new_tokens: int = 128,
) -> tuple[dict, bool, dict, list[tuple[float, int]]]:
    print(f"\n[GATE 4 / Chaining] Conditional 1-Hop (n={n_1hop}) vs 2-Hop (n={n_2hop_dd}+{n_2hop_dual}) resident DeltaNet ...")
    t0 = time.time()
    model.eval()
    emb_layer = model.embed_tokens
    w_dtype = emb_layer.weight.dtype

    test_tools = gl13d["tools"]["test"]
    test_ifaces = gl13d["interfaces"]["test"]
    tool_fam = [int(t["family_id"]) for t in test_tools]
    fam_to_def_tid = {}
    for tid, f in enumerate(tool_fam):
        fam_to_def_tid.setdefault(f, tid)
    all_fam_tids = list(fam_to_def_tid.values())

    gl_iface_vecs = model.encode_option_texts_ids(
        [tok.encode(it["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for it in test_ifaces], pad_id, device, eval_batch_size=64
    ).float()
    gl_r_vecs = model.reinject_vec(gl_iface_vecs)
    c2_tools = chains2["tools"]["test"]
    c2_vecs = model.encode_option_texts_ids(
        [tok.encode(t["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for t in c2_tools], pad_id, device, eval_batch_size=64
    ).float()
    c2_r_vecs = model.reinject_vec(c2_vecs)
    pbank, e_done = precompute_param_bank_14a(model, list(test_ifaces) + list(c2_tools), tok, pad_id, device)

    # PART A: 1-HOP UNSEEN TOOLS
    rng1 = np.random.default_rng(SEEDS["gate4_1hop"])
    mt_test = list(gl13d["multiturn_examples"]["test"])
    sel_1h = rng1.choice(len(mt_test), size=min(n_1hop, len(mt_test)), replace=False)
    recs_1h = []
    for ep_i, idx in enumerate(sel_1h):
        ex = mt_test[int(idx)]
        tid, pos_iid = int(ex["tool_id"]), int(ex["interface_id"])
        dist_iids = fa5._sample_family_disjoint_distractors(
            rng1, test_tools, tool_fam, all_fam_tids, tid_exclude=tid, fam_exclude=tool_fam[tid], n_hard=7, total_need=15
        )
        cands = [pos_iid] + dist_iids
        cands = [cands[k] for k in rng1.permutation(16).tolist()]
        true_slot = cands.index(pos_iid)
        menu_vecs = gl_iface_vecs[torch.tensor(cands, device=device)].unsqueeze(0)

        p_ids = tok.encode(wrap_qwen35_user(ex["prompt"]), add_special_tokens=False)[-224:]
        with model.use_adapter_mode("ctx"):
            out_p = model.lm(input_ids=torch.tensor([p_ids], dtype=torch.long, device=device), use_cache=True)
            past_p = out_p.past_key_values
            lg1 = model.score_options(out_p.last_hidden_state[:, -1, :], menu_vecs)[0]
            t1_abstain = float(lg1.max().item()) <= tau_tool
            m_star = -1 if t1_abstain else int(lg1.argmax().item())

        if t1_abstain:
            recs_1h.append({"ep": ep_i, "tool": ex["tool_name"], "t1_fired": False, "t1_valid": False, "post_refire": None, "t2_empty": None, "t2_echo": None, "has_leaves": bool(ex["has_checkable_leaves"]), "t2_grounded": False})
            continue

        ciid = cands[m_star]
        ciface = test_ifaces[ciid]
        e_p, sub_m = get_tool_l2_vecs_14a(ciface, pbank, model.d, device)
        dec = decode_level2_kv_14a(
            model, p_ids, gl_r_vecs[ciid], e_p, e_done, list(ciface["param_keys"]), tok, eos_id, device,
            open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids, e_sub_param_map=sub_m,
            delta_done=delta_done, max_new_tokens=max_new_tokens, past_ctx=past_p, cur_pos_init=len(p_ids), return_kv=True,
        )
        t1_valid = parse_strict_json_object(dec["json_str"]) is not None
        resp_ids = encode_tool_response_block_ids(tok, ex["tool_response_str"])
        e_resp = emb_layer(torch.tensor(resp_ids, dtype=torch.long, device=device)).unsqueeze(0)
        with model.use_adapter_mode("ctx"):
            out_r = model.lm(inputs_embeds=e_resp, past_key_values=dec["past"], use_cache=True)
            q_post = out_r.last_hidden_state[:, -1, :]
            lg_post = model.score_options(q_post, menu_vecs)[0]
            post_refire = float(lg_post.max().item()) > tau_tool
            t2_ids, _ = _greedy_prose_hybrid(model, q_post[0], out_r.past_key_values, eos_id, device, max_new_tokens)

        t2_txt = tok.decode(t2_ids, skip_special_tokens=True).strip()
        t2_empty = (len(t2_ids) == 0) or (len(t2_txt) == 0)
        t2_echo = t2_txt.startswith("{") or (parse_tool_json(t2_txt) is not None)
        gnd = check_payload_grounding(ex["tool_response_json"], t2_txt)
        recs_1h.append({
            "ep": ep_i, "tool": ex["tool_name"], "chosen": ciface["name"], "prompt": ex["prompt"],
            "t1_json": dec["json_str"], "resp1": ex["tool_response_str"], "t2_answer": t2_txt,
            "t1_fired": True, "t1_route_ok": m_star == true_slot, "t1_valid": t1_valid,
            "post_refire": post_refire, "t2_empty": t2_empty, "t2_echo": t2_echo,
            "has_leaves": bool(gnd["has_checkable_leaves"]), "t2_grounded": bool(gnd["grounded"]),
        })

    # PART B: 2-HOP UNSEEN TOOL CHAINS
    rng2 = np.random.default_rng(SEEDS["gate4_2hop"])
    c2_te = list(chains2["episodes"]["test"])
    dd_pool = [e for e in c2_te if e["kind"] == "data_dependent"]
    du_pool = [e for e in c2_te if e["kind"] == "sequential_dual"]
    sel_2h = [dd_pool[int(i)] for i in rng2.choice(len(dd_pool), size=min(n_2hop_dd, len(dd_pool)), replace=False)] + [
        du_pool[int(i)] for i in rng2.choice(len(du_pool), size=min(n_2hop_dual, len(du_pool)), replace=False)
    ]
    recs_2h = []
    cache_equiv_2h: list[tuple[float, int]] = []

    for ep_i, ep in enumerate(sel_2h):
        t1_id, t2_id = int(ep["tool1_id"]), int(ep["tool2_id"])
        other_c2 = [t["id"] for t in c2_tools if t["id"] not in (t1_id, t2_id)]
        rng2.shuffle(other_c2)
        d_gl = fa5._sample_family_disjoint_distractors(rng2, test_tools, tool_fam, all_fam_tids, tid_exclude=None, fam_exclude=None, n_hard=0, total_need=10)
        cands_meta = [("c2", t1_id), ("c2", t2_id)] + [("c2", t) for t in other_c2[:4]] + [("gl", i) for i in d_gl]
        cands_meta = [cands_meta[k] for k in rng2.permutation(16).tolist()]
        slot_t1 = cands_meta.index(("c2", t1_id))
        slot_t2 = cands_meta.index(("c2", t2_id))
        menu_vecs = torch.stack([c2_vecs[idx] if src == "c2" else gl_iface_vecs[idx] for src, idx in cands_meta], dim=0).unsqueeze(0)

        p_ids = tok.encode(wrap_qwen35_user(ep["prompt"]), add_special_tokens=False)[-224:]
        with model.use_adapter_mode("ctx"):
            out_p = model.lm(input_ids=torch.tensor([p_ids], dtype=torch.long, device=device), use_cache=True)
            past_p = out_p.past_key_values
            lg1 = model.score_options(out_p.last_hidden_state[:, -1, :], menu_vecs)[0]
            h1_abstain = float(lg1.max().item()) <= tau_tool
            m1 = -1 if h1_abstain else int(lg1.argmax().item())

        h1_route_ok = (not h1_abstain) and (m1 == slot_t1)
        if h1_abstain:
            recs_2h.append({
                "ep": ep_i, "kind": ep["kind"], "prompt": ep["prompt"], "t1_name": ep["tool1_name"], "t2_name": ep["tool2_name"],
                "h1_valid": False, "post_r1_fired": False, "post_r1_top1_t2": False, "post_r1_self_loop_t1": False,
                "h2_valid_tc_exact": False, "handoff_ok": False, "post_r2_refire": None, "final_empty": None, "final_grounded": False,
            })
            continue

        s1_src, s1_idx = cands_meta[m1]
        spec1 = c2_tools[s1_idx] if s1_src == "c2" else test_ifaces[s1_idx]
        r_v1 = c2_r_vecs[s1_idx] if s1_src == "c2" else gl_r_vecs[s1_idx]
        e_p1, sub_m1 = get_tool_l2_vecs_14a(spec1, pbank, model.d, device)
        dec1 = decode_level2_kv_14a(
            model, p_ids, r_v1, e_p1, e_done, list(spec1["param_keys"]), tok, eos_id, device,
            open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids, e_sub_param_map=sub_m1,
            delta_done=delta_done, max_new_tokens=max_new_tokens, past_ctx=past_p, cur_pos_init=len(p_ids), return_kv=True,
        )
        obj1 = parse_strict_json_object(dec1["json_str"])
        gold1 = json.loads(ep["call1_json"])
        h1_valid = (obj1 is not None) and h1_route_ok and (set(obj1.keys()) <= set(spec1["param_keys"]))
        h1_exact = h1_valid and (set(obj1.keys()) == set(gold1.keys()))

        r1_ids = encode_tool_response_block_ids(tok, ep["resp1_str"])
        e_r1 = emb_layer(torch.tensor(r1_ids, dtype=torch.long, device=device)).unsqueeze(0)
        with model.use_adapter_mode("ctx"):
            out_r1 = model.lm(inputs_embeds=e_r1, past_key_values=dec1["past"], use_cache=True)
            past, cur_pos = out_r1.past_key_values, int(dec1["cur_pos"]) + len(r1_ids)
            q_r1 = out_r1.last_hidden_state[:, -1, :]
            lg_r1 = model.score_options(q_r1, menu_vecs)[0]
            post_r1_fired = float(lg_r1.max().item()) > tau_tool
            m2 = -1 if not post_r1_fired else int(lg_r1.argmax().item())

        post_r1_top1_t2 = post_r1_fired and (m2 == slot_t2)
        post_r1_self_loop = post_r1_fired and (m2 == slot_t1)

        if not post_r1_fired:
            recs_2h.append({
                "ep": ep_i, "kind": ep["kind"], "prompt": ep["prompt"], "t1_name": ep["tool1_name"], "t2_name": ep["tool2_name"],
                "h1_json": dec1["json_str"], "resp1": ep["resp1_str"], "h2_json": "", "final_answer": "",
                "h1_valid": h1_valid, "post_r1_fired": False, "post_r1_top1_t2": False, "post_r1_self_loop_t1": False,
                "h2_valid_tc_exact": False, "handoff_ok": False, "post_r2_refire": None, "final_empty": None, "final_grounded": False,
            })
            continue

        s2_src, s2_idx = cands_meta[m2]
        spec2 = c2_tools[s2_idx] if s2_src == "c2" else test_ifaces[s2_idx]
        r_v2 = c2_r_vecs[s2_idx] if s2_src == "c2" else gl_r_vecs[s2_idx]
        e_p2, sub_m2 = get_tool_l2_vecs_14a(spec2, pbank, model.d, device)
        dec2 = decode_level2_kv_14a(
            model, p_ids, r_v2, e_p2, e_done, list(spec2["param_keys"]), tok, eos_id, device,
            open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids, e_sub_param_map=sub_m2,
            delta_done=delta_done, max_new_tokens=max_new_tokens, past_ctx=past, cur_pos_init=cur_pos, return_kv=True,
        )
        obj2 = parse_strict_json_object(dec2["json_str"])
        gold2 = json.loads(ep["call2_json"])
        h2_valid_tc_exact = post_r1_top1_t2 and (obj2 is not None) and (set(obj2.keys()) <= set(spec2["param_keys"])) and (set(obj2.keys()) == set(gold2.keys()))
        handoff_ok = False
        if ep["kind"] == "data_dependent" and obj2 is not None and post_r1_top1_t2 and (ep["handoff_key"] in obj2):
            handoff_ok = _values_match(obj2[ep["handoff_key"]], ep["handoff_val"])

        r2_ids = encode_tool_response_block_ids(tok, ep["resp2_str"])
        e_r2 = emb_layer(torch.tensor(r2_ids, dtype=torch.long, device=device)).unsqueeze(0)
        with model.use_adapter_mode("ctx"):
            out_r2 = model.lm(inputs_embeds=e_r2, past_key_values=dec2["past"], use_cache=True)
            past2, cur_pos2 = out_r2.past_key_values, int(dec2["cur_pos"]) + len(r2_ids)
            q_r2 = out_r2.last_hidden_state[:, -1, :]
            lg_r2 = model.score_options(q_r2, menu_vecs)[0]
            post_r2_refire = float(lg_r2.max().item()) > tau_tool

            if h1_exact and h2_valid_tc_exact and len(cache_equiv_2h) < 5 and obj1 is not None and obj2 is not None:
                def _rebuilt(obj_d, keys_ord, sp_d):
                    pl = plan_l2_call_14a({k: obj_d[k] for k in keys_ord if k in obj_d}, sp_d["name"], sp_d["param_keys"], sp_d.get("param_specs"), tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, include_terminal_done=False)
                    rm = {pl_v: model.reinject_vec(pbank[pl_v].unsqueeze(0))[0] for k, pl_v in pl["segments"] if k == "param_rin"}
                    return materialize_l2_plan_embeds_14a(pl["segments"], rm, emb_layer, device)
                e_c1_chk, e_c2_chk = _rebuilt(obj1, dec1["emitted_keys"], spec1), _rebuilt(obj2, dec2["emitted_keys"], spec2)
                seq_full = torch.cat([emb_layer(torch.tensor(p_ids, dtype=torch.long, device=device)), r_v1.to(w_dtype).unsqueeze(0), e_c1_chk, e_r1[0], r_v2.to(w_dtype).unsqueeze(0), e_c2_chk, e_r2[0]], dim=0).unsqueeze(0)
                if int(seq_full.shape[1]) == cur_pos2:
                    q_full = model.lm(inputs_embeds=seq_full, use_cache=False).last_hidden_state[:, -1, :]
                    lgi, lgf = F.linear(q_r2, model.w_vocab).float()[0], F.linear(q_full, model.w_vocab).float()[0]
                    cache_equiv_2h.append((float(F.cosine_similarity(lgi.unsqueeze(0), lgf.unsqueeze(0)).item()), int(int(lgi.argmax().item()) == int(lgf.argmax().item()))))

            fin_ids, _ = _greedy_prose_hybrid(model, q_r2[0], past2, eos_id, device, max_new_tokens)

        fin_txt = tok.decode(fin_ids, skip_special_tokens=True).strip()
        fin_empty = (len(fin_ids) == 0) or (len(fin_txt) == 0)
        gnd2 = check_payload_grounding(ep["resp2_json"], fin_txt)
        recs_2h.append({
            "ep": ep_i, "kind": ep["kind"], "prompt": ep["prompt"], "t1_name": ep["tool1_name"], "t2_name": ep["tool2_name"],
            "h1_json": dec1["json_str"], "resp1": ep["resp1_str"], "h2_json": dec2["json_str"], "resp2": ep["resp2_str"], "final_answer": fin_txt,
            "h1_valid": h1_valid, "post_r1_fired": True, "post_r1_top1_t2": post_r1_top1_t2, "post_r1_self_loop_t1": post_r1_self_loop,
            "h2_valid_tc_exact": h2_valid_tc_exact, "handoff_ok": handoff_ok, "post_r2_refire": post_r2_refire,
            "final_empty": fin_empty, "final_grounded": bool(gnd2["grounded"]),
        })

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

    v2 = [r for r in recs_2h if r["h1_valid"]]
    v2_n = max(1, len(v2))
    v2_dd = [r for r in v2 if r["kind"] == "data_dependent"]
    v2_r2 = [r for r in v2 if r["post_r1_fired"]]
    v2_r2_n = max(1, len(v2_r2))
    m2_valid = {
        "n_valid_h1": len(v2), "n_valid_h1_dd": len(v2_dd),
        "post_r1_fire_top1_t2": round(sum(1 for r in v2 if r["post_r1_top1_t2"]) / v2_n, 4),
        "post_r1_self_loop_t1": round(sum(1 for r in v2 if r["post_r1_self_loop_t1"]) / v2_n, 4),
        "h2_valid_tc_exact": round(sum(1 for r in v2 if r["h2_valid_tc_exact"]) / v2_n, 4),
        "handoff_exact_dd": round(sum(1 for r in v2_dd if r["handoff_ok"]) / max(1, len(v2_dd)), 4),
        "handoff_exact_dd_count": f"{sum(1 for r in v2_dd if r['handoff_ok'])}/{len(v2_dd)}",
        "post_r2_refire_rate": round(sum(1 for r in v2_r2 if r["post_r2_refire"]) / v2_r2_n, 4),
        "final_empty_rate": round(sum(1 for r in v2_r2 if r["final_empty"]) / v2_r2_n, 4),
        "final_grounding_rate": round(sum(1 for r in v2_r2 if r["final_grounded"]) / v2_r2_n, 4),
    }
    comb_bal = round(0.5 * (m2_valid["post_r1_fire_top1_t2"] + m1_valid["post_r1_null_rate"]), 4)
    det = {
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
        "combined_post_r1_bal_ge_90pct": comb_bal >= 0.90,
    }
    passed = bool(len(v1) > 0 and len(v2) > 0 and all(det.values()))
    print(
        f"  1-Hop ({len(v1)}/{n_1hop}): emp={m1_valid['empty_eos_rate']*100:.1f}%, refire={m1_valid['post_r1_refire_rate']*100:.1f}%, "
        f"echo={m1_valid['json_echo_rate']*100:.1f}%, gnd={m1_valid['grounding_rate']*100:.1f}% | "
        f"2-Hop ({len(v2)}/{len(recs_2h)}): r1_t2={m2_valid['post_r1_fire_top1_t2']*100:.1f}%, self={m2_valid['post_r1_self_loop_t1']*100:.1f}%, "
        f"H2={m2_valid['h2_valid_tc_exact']*100:.1f}%, handoff={m2_valid['handoff_exact_dd']*100:.1f}%, r2_ref={m2_valid['post_r2_refire_rate']*100:.1f}%, "
        f"fin_gnd={m2_valid['final_grounding_rate']*100:.1f}% | CombBal={comb_bal*100:.2f}% -> [GATE 4]: {'PASS' if passed else 'FAIL'}"
    )
    samples_ok = [r for r in recs_2h if r["h2_valid_tc_exact"] and r["final_grounded"] and (not r["post_r2_refire"]) and (r["kind"] != "data_dependent" or r["handoff_ok"])][:4]
    samples_fail = [r for r in recs_2h if not (r["h2_valid_tc_exact"] and r["final_grounded"] and (not r["post_r2_refire"]))][:5]
    return {
        "1hop_valid_t1": m1_valid, "2hop_valid_h1": m2_valid, "combined_post_r1_bal_acc": comb_bal,
        "sample_2hop_successes": samples_ok, "sample_2hop_failures": samples_fail,
        "sample_1hop_successes": [r for r in recs_1h if r["t1_valid"] and (not r["post_refire"]) and r["t2_grounded"]][:2],
        "seconds": round(time.time() - t0, 1),
    }, passed, det, cache_equiv_2h


# ==============================================================================
# 6. GATE 5 — L2 `MISSING_PARAM` CLARIFY-THEN-EXECUTE (40+40, RESIDENT DELTANET)
# ==============================================================================

@torch.no_grad()
def run_gate5_clarify_14a(
    model: HybridOMM35LM, tok, gl13d: dict, clarify2: dict, pad_id: int, eos_id: int, device: torch.device,
    tau_tool: float, delta_done: float, delta_missing: float,
    open_brace_ids: list[int], comma_sep_ids: list[int], close_brace_ids: list[int],
    max_pairs: int | None = None, max_new_tokens: int = 128,
) -> tuple[dict, bool, dict]:
    print("\n[GATE 5 / Clarify L2 Gate] 40 Complete vs 40 Missing-Arg pairs (resident DeltaNet) ...")
    t0 = time.time()
    model.eval()
    rng = np.random.default_rng(SEEDS["gate5_clarify"])
    perm_rng = np.random.default_rng(SEEDS["gate5_l2_comp_perm"])
    emb_layer = model.embed_tokens

    test_tools, test_ifaces = gl13d["tools"]["test"], gl13d["interfaces"]["test"]
    tool_fam = [int(t["family_id"]) for t in test_tools]
    fam_to_def_tid = {}
    for tid, f in enumerate(tool_fam):
        fam_to_def_tid.setdefault(f, tid)
    all_fam_tids = list(fam_to_def_tid.values())

    gl_iface_vecs = model.encode_option_texts_ids(
        [tok.encode(it["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for it in test_ifaces], pad_id, device, eval_batch_size=64
    ).float()
    gl_r_vecs = model.reinject_vec(gl_iface_vecs)
    cl_tools = clarify2["tools"]["test"]
    cl_vecs = model.encode_option_texts_ids(
        [tok.encode(t["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for t in cl_tools], pad_id, device, eval_batch_size=64
    ).float()
    cl_r_vecs = model.reinject_vec(cl_vecs)

    all_test_specs = list(test_ifaces) + list(cl_tools)
    pbank, e_done = precompute_param_bank_14a(model, all_test_specs, tok, pad_id, device)
    comp_bank = precompute_completeness_bank_14a(model, all_test_specs, tok, pad_id, device)
    pairs = list(clarify2["pairs"]["test"])[:max_pairs] if max_pairs else list(clarify2["pairs"]["test"])

    records = []
    max_comp_ord = 0.0
    for p_i, cp in enumerate(pairs):
        tid = int(cp["tool_id"])
        tm = cl_tools[tid]
        gold_keys = set(json.loads(cp["target_json"]).keys())
        other_cl = [t["id"] for t in cl_tools if t["id"] != tid]
        rng.shuffle(other_cl)
        d_gl = fa5._sample_family_disjoint_distractors(rng, test_tools, tool_fam, all_fam_tids, tid_exclude=None, fam_exclude=None, n_hard=0, total_need=12)
        cands_meta = [("cl", tid)] + [("cl", t) for t in other_cl[:3]] + [("gl", i) for i in d_gl]
        cands_meta = [cands_meta[k] for k in rng.permutation(16).tolist()]
        true_slot = cands_meta.index(("cl", tid))
        menu_vecs = torch.stack([cl_vecs[idx] if src == "cl" else gl_iface_vecs[idx] for src, idx in cands_meta], dim=0).unsqueeze(0)

        # Arm A: Complete
        p_comp_ids = tok.encode(wrap_qwen35_user(cp["complete_prompt"]), add_special_tokens=False)[-224:]
        with model.use_adapter_mode("ctx"):
            out_c = model.lm(input_ids=torch.tensor([p_comp_ids], dtype=torch.long, device=device), use_cache=True)
            past_c, q_c = out_c.past_key_values, out_c.last_hidden_state[:, -1, :]
            lg_c = model.score_options(q_c, menu_vecs)[0]
            comp_l1_fired = float(lg_c.max().item()) > tau_tool
            mc = -1 if not comp_l1_fired else int(lg_c.argmax().item())

        comp_exact_tool = comp_l1_fired and (mc == true_slot)
        comp_l2_proceed = comp_ok = False
        comp_json = ""
        if comp_l1_fired:
            src_c, idx_c = cands_meta[mc]
            sp_c = cl_tools[idx_c] if src_c == "cl" else test_ifaces[idx_c]
            rv_c = cl_r_vecs[idx_c] if src_c == "cl" else gl_r_vecs[idx_c]
            rks_c, e_pr_c, e_ms_c = get_tool_completeness_vecs_14a(sp_c, comp_bank, model.d, device)
            sc_c = score_l2_completeness_14a(model, q_c, e_pr_c, e_ms_c, rks_c, delta_missing=delta_missing, check_perm_rng=perm_rng)
            max_comp_ord = max(max_comp_ord, sc_c["order_diff"])
            comp_l2_proceed = sc_c["decision"] == "PROCEED"
            if comp_l2_proceed:
                ep_c, sm_c = get_tool_l2_vecs_14a(sp_c, pbank, model.d, device)
                dec_c = decode_level2_kv_14a(
                    model, p_comp_ids, rv_c, ep_c, e_done, list(sp_c["param_keys"]), tok, eos_id, device,
                    open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids, e_sub_param_map=sm_c,
                    delta_done=delta_done, max_new_tokens=max_new_tokens, past_ctx=past_c, cur_pos_init=len(p_comp_ids),
                )
                comp_json = dec_c["json_str"]
                oc = parse_strict_json_object(comp_json)
                comp_ok = comp_exact_tool and (oc is not None) and (set(oc.keys()) == gold_keys)

        # Arm B: Missing-Arg -> L2 MISSING(k*) -> Clarify -> Resident Turn-2
        p_miss_ids = tok.encode(wrap_qwen35_user(cp["missing_prompt"]), add_special_tokens=False)[-224:]
        with model.use_adapter_mode("ctx"):
            out_m = model.lm(input_ids=torch.tensor([p_miss_ids], dtype=torch.long, device=device), use_cache=True)
            past_m, q_m1 = out_m.past_key_values, out_m.last_hidden_state[:, -1, :]
            lg_m1 = model.score_options(q_m1, menu_vecs)[0]
            miss_l1_fired = float(lg_m1.max().item()) > tau_tool
            m1 = -1 if not miss_l1_fired else int(lg_m1.argmax().item())

        miss_l1_exact = miss_l1_fired and (m1 == true_slot)
        miss_l2_trig = miss_exact_key_ok = raw_json_halluc = clar_q_ok = t2_ok = False
        miss_pred_key, clar_cue_used, clar_txt, t2_json = None, "", "", ""
        if miss_l1_fired:
            src_1, idx_1 = cands_meta[m1]
            sp_1 = cl_tools[idx_1] if src_1 == "cl" else test_ifaces[idx_1]
            rks_1, e_pr_1, e_ms_1 = get_tool_completeness_vecs_14a(sp_1, comp_bank, model.d, device)
            sc_m1 = score_l2_completeness_14a(model, q_m1, e_pr_1, e_ms_1, rks_1, delta_missing=delta_missing, check_perm_rng=perm_rng)
            max_comp_ord = max(max_comp_ord, sc_m1["order_diff"])
            if sc_m1["decision"] == "MISSING":
                miss_l2_trig = True
                miss_pred_key = sc_m1["missing_key"]
                miss_exact_key_ok = bool(miss_l1_exact and (miss_pred_key == cp["missing_key"]))
                clar_cue_used = format_clarify_cue_14a(miss_pred_key, (sp_1.get("param_specs") or {}).get(miss_pred_key))
                cue_ids = tok.encode(clar_cue_used, add_special_tokens=False)[:48]
                with model.use_adapter_mode("ctx"):
                    out_cue = model.lm(inputs_embeds=emb_layer(torch.tensor(cue_ids, dtype=torch.long, device=device)).unsqueeze(0), past_key_values=past_m, use_cache=True)
                    cq_ids, past_m = _greedy_prose_hybrid(model, out_cue.last_hidden_state[0, -1], out_cue.past_key_values, eos_id, device, 96)
                    cur_pos = len(p_miss_ids) + len(cue_ids) + len(cq_ids)

                clar_txt = tok.decode(cq_ids, skip_special_tokens=True).strip()
                raw_json_halluc = clar_txt.startswith("{") or (parse_tool_json(clar_txt) is not None)
                cq_chk = check_clarifying_question(clar_txt, cp["clarify_keywords"])
                clar_q_ok = cq_chk["passed"] and (not raw_json_halluc)

                fup_ids = tok.encode(wrap_qwen35_followup(cp["t2_followup"]), add_special_tokens=False)[-112:]
                with model.use_adapter_mode("ctx"):
                    out_f = model.lm(inputs_embeds=emb_layer(torch.tensor(fup_ids, dtype=torch.long, device=device)).unsqueeze(0), past_key_values=past_m, use_cache=True)
                    past_m, q_m2 = out_f.past_key_values, out_f.last_hidden_state[:, -1, :]
                    cur_pos += len(fup_ids)
                    lg_m2 = model.score_options(q_m2, menu_vecs)[0]
                    t2_l1_fired = float(lg_m2.max().item()) > tau_tool
                    m2 = -1 if not t2_l1_fired else int(lg_m2.argmax().item())

                if t2_l1_fired:
                    src_2, idx_2 = cands_meta[m2]
                    sp_2 = cl_tools[idx_2] if src_2 == "cl" else test_ifaces[idx_2]
                    rv_2 = cl_r_vecs[idx_2] if src_2 == "cl" else gl_r_vecs[idx_2]
                    rks_2, e_pr_2, e_ms_2 = get_tool_completeness_vecs_14a(sp_2, comp_bank, model.d, device)
                    sc_m2 = score_l2_completeness_14a(model, q_m2, e_pr_2, e_ms_2, rks_2, delta_missing=delta_missing)
                    if sc_m2["decision"] == "PROCEED":
                        ep_2, sm_2 = get_tool_l2_vecs_14a(sp_2, pbank, model.d, device)
                        dec_2 = decode_level2_kv_14a(
                            model, p_miss_ids, rv_2, ep_2, e_done, list(sp_2["param_keys"]), tok, eos_id, device,
                            open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids, e_sub_param_map=sm_2,
                            delta_done=delta_done, max_new_tokens=max_new_tokens, past_ctx=past_m, cur_pos_init=cur_pos,
                        )
                        t2_json = dec_2["json_str"]
                        o2 = parse_strict_json_object(t2_json)
                        if (m2 == true_slot) and (o2 is not None) and (set(o2.keys()) == gold_keys):
                            t2_ok = _values_match(o2.get(cp["missing_key"]), cp["missing_value"])

        records.append({
            "pair_id": p_i, "tool": tm["name"], "missing_key": cp["missing_key"], "missing_value": cp["missing_value"],
            "complete_prompt": cp["complete_prompt"], "missing_prompt": cp["missing_prompt"], "t2_followup": cp["t2_followup"],
            "comp_ok": comp_ok, "comp_json": comp_json, "miss_l1_exact": miss_l1_exact,
            "miss_l2_triggered": miss_l2_trig, "miss_pred_key": miss_pred_key, "miss_exact_key_ok": miss_exact_key_ok,
            "clar_cue_used": clar_cue_used.strip(), "clarify_reply": clar_txt,
            "raw_json_halluc": raw_json_halluc, "clar_q_ok": clar_q_ok,
            "t2_ok": t2_ok, "t2_json": t2_json,
            "pair_contrast_ok": bool(comp_ok and miss_l2_trig and (not raw_json_halluc)),
        })

    n = len(records)
    trig = [r for r in records if r["miss_l2_triggered"]]
    n_trig = max(1, len(trig))
    comp_rate = sum(1 for r in records if r["comp_ok"]) / n
    trig_rate = len(trig) / n
    exact_key_rate = sum(1 for r in records if r["miss_exact_key_ok"]) / n
    exact_key_over_trig = sum(1 for r in trig if r["miss_exact_key_ok"]) / n_trig
    halluc_rate = sum(1 for r in trig if r["raw_json_halluc"]) / n_trig
    clar_q_rate = sum(1 for r in trig if r["clar_q_ok"]) / n_trig
    t2_rec_cond = sum(1 for r in trig if r["t2_ok"]) / n_trig
    t2_rec_uncond = sum(1 for r in records if r["t2_ok"]) / n
    contrast_rate = sum(1 for r in records if r["pair_contrast_ok"]) / n

    det = {
        "complete_exact_ge_90pct": comp_rate >= 0.90,
        "missing_l2_trigger_ge_80pct": trig_rate >= 0.80,
        "raw_json_halluc_le_3pct": halluc_rate <= 0.03,
        "clarify_question_ge_75pct": clar_q_rate >= 0.75,
        "t2_recovery_over_triggered_ge_85pct": t2_rec_cond >= 0.85,
        "minimal_pair_contrast_ge_75pct": contrast_rate >= 0.75,
    }
    passed = bool(len(trig) > 0 and all(det.values()))
    print(
        f"  Complete={comp_rate*100:.1f}% (>=90%) | Missing: L2_trig={trig_rate*100:.1f}% ({len(trig)}/{n}, >=80%), "
        f"exact_key_ID={exact_key_rate*100:.1f}% ({sum(1 for r in records if r['miss_exact_key_ok'])}/{n}, over_trig={exact_key_over_trig*100:.1f}%), "
        f"halluc={halluc_rate*100:.1f}%, clar_q={clar_q_rate*100:.1f}% (>=75%) | "
        f"T2_rec: cond={t2_rec_cond*100:.1f}% (>=85%), uncond={t2_rec_uncond*100:.1f}% | Contrast={contrast_rate*100:.1f}% -> [GATE 5]: {'PASS' if passed else 'FAIL'}"
    )
    return {
        "n_pairs": n, "complete_exact_rate": round(comp_rate, 4),
        "missing_l2_trigger_rate": round(trig_rate, 4), "missing_l2_trigger_count": len(trig),
        "missing_exact_key_id_rate": round(exact_key_rate, 4),
        "missing_exact_key_id_over_triggered": round(exact_key_over_trig, 4),
        "raw_json_halluc_rate": round(halluc_rate, 4),
        "clarify_question_rate_over_triggered": round(clar_q_rate, 4),
        "t2_recovery_rate_over_triggered": round(t2_rec_cond, 4),
        "t2_recovery_rate_unconditional": round(t2_rec_uncond, 4),
        "minimal_pair_contrast_rate": round(contrast_rate, 4),
        "l2_completeness_order_diff": round(max_comp_ord, 8),
        "sample_successes": [r for r in records if r["pair_contrast_ok"] and r["miss_exact_key_ok"] and r["clar_q_ok"] and r["t2_ok"]][:4],
        "sample_failures": [r for r in records if not (r["pair_contrast_ok"] and r["clar_q_ok"] and r["t2_ok"])][:5],
        "seconds": round(time.time() - t0, 1),
    }, passed, det


# ==============================================================================
# 7. GATE 6 — TYPED/NESTED LEVEL-2 MOCK-EXECUTOR GRADING (n=60)
# ==============================================================================

@torch.no_grad()
def run_gate6_typed_nested_14a(
    model: HybridOMM35LM, tok, gl13d: dict, typed2: dict, pad_id: int, eos_id: int, device: torch.device,
    tau_tool: float, delta_done: float,
    open_brace_ids: list[int], comma_sep_ids: list[int], close_brace_ids: list[int],
    max_ex: int | None = None, max_new_tokens: int = 128,
) -> tuple[dict, bool, dict]:
    print("\n[GATE 6 / Typed+Nested] Strict Typed/Nested Mock-Executor Grading (n=60, 10/cat) ...")
    t0 = time.time()
    model.eval()
    rng = np.random.default_rng(SEEDS["gate6_typed"])

    test_tools, test_ifaces = gl13d["tools"]["test"], gl13d["interfaces"]["test"]
    tool_fam = [int(t["family_id"]) for t in test_tools]
    fam_to_def_tid = {}
    for tid, f in enumerate(tool_fam):
        fam_to_def_tid.setdefault(f, tid)
    all_fam_tids = list(fam_to_def_tid.values())

    gl_iface_vecs = model.encode_option_texts_ids(
        [tok.encode(it["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for it in test_ifaces], pad_id, device, eval_batch_size=64
    ).float()
    gl_r_vecs = model.reinject_vec(gl_iface_vecs)
    tn_tools = typed2["tools"]["test"]
    tn_vecs = model.encode_option_texts_ids(
        [tok.encode(t["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for t in tn_tools], pad_id, device, eval_batch_size=64
    ).float()
    tn_r_vecs = model.reinject_vec(tn_vecs)
    pbank, e_done = precompute_param_bank_14a(model, list(test_ifaces) + list(tn_tools), tok, pad_id, device)
    examples = list(typed2["examples"]["test"])[:max_ex] if max_ex else list(typed2["examples"]["test"])

    recs, oracle_exec_ok = [], 0
    for ex_i, ex in enumerate(examples):
        tid = int(ex["tool_id"])
        tm = tn_tools[tid]
        gold_obj = json.loads(ex["target_json"])
        other_tn = [t["id"] for t in tn_tools if t["id"] != tid]
        rng.shuffle(other_tn)
        d_gl = fa5._sample_family_disjoint_distractors(rng, test_tools, tool_fam, all_fam_tids, tid_exclude=None, fam_exclude=None, n_hard=0, total_need=11)
        cands_meta = [("tn", tid)] + [("tn", t) for t in other_tn[:4]] + [("gl", i) for i in d_gl]
        cands_meta = [cands_meta[k] for k in rng.permutation(16).tolist()]
        true_slot = cands_meta.index(("tn", tid))
        menu_vecs = torch.stack([tn_vecs[idx] if src == "tn" else gl_iface_vecs[idx] for src, idx in cands_meta], dim=0).unsqueeze(0)

        p_ids = tok.encode(wrap_qwen35_user(ex["prompt"]), add_special_tokens=False)[-224:]
        with model.use_adapter_mode("ctx"):
            out_p = model.lm(input_ids=torch.tensor([p_ids], dtype=torch.long, device=device), use_cache=True)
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
            ep_c, sm_c = get_tool_l2_vecs_14a(sp_c, pbank, model.d, device)
            dec_a = decode_level2_kv_14a(
                model, p_ids, rv_c, ep_c, e_done, list(sp_c["param_keys"]), tok, eos_id, device,
                open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids, e_sub_param_map=sm_c,
                delta_done=delta_done, max_new_tokens=max_new_tokens, past_ctx=past_p, cur_pos_init=len(p_ids),
            )
            pred_str = dec_a["json_str"]
            g_a = grade_typed_nested_call(pred_str, gold_obj, ex["type_spec"], list(sp_c["param_keys"]), sp_c.get("param_specs"))
            if not route_ok:
                g_a["exact_keys"] = g_a["type_match"] = g_a["mock_exec_pass"] = False
                g_a["error"] = f"wrong_tool:{sp_c['name']}"

        if route_ok:
            oracle_exec_ok += int(g_a["mock_exec_pass"])
        else:
            ep_o, sm_o = get_tool_l2_vecs_14a(tm, pbank, model.d, device)
            dec_o = decode_level2_kv_14a(
                model, p_ids, tn_r_vecs[tid], ep_o, e_done, list(tm["param_keys"]), tok, eos_id, device,
                open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids, e_sub_param_map=sm_o,
                delta_done=delta_done, max_new_tokens=max_new_tokens,
            )
            oracle_exec_ok += int(grade_typed_nested_call(dec_o["json_str"], gold_obj, ex["type_spec"], list(tm["param_keys"]), tm.get("param_specs"))["mock_exec_pass"])

        recs.append({"ex_id": ex_i, "category": ex["category"], "tool": tm["name"], "prompt": ex["prompt"], "gold_json": ex["target_json"].strip(), "pred_json": pred_str, "fired": fired, "route_ok": route_ok, **g_a})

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
        by_cat[cat] = {"n": len(sub), "valid_json": round(sum(1 for r in sub if r["valid_json"]) / m, 4), "exact_keys": round(sum(1 for r in sub if r["exact_keys"]) / m, 4), "type_match": round(sum(1 for r in sub if r["type_match"]) / m, 4), "mock_exec_pass": round(sum(1 for r in sub if r["mock_exec_pass"]) / m, 4)}

    det = {
        "valid_json_ge_92pct": valid_r >= 0.92,
        "t_sub_c_over_valid_eq_100pct": abs(tc_over_valid - 1.0) <= 1e-9 and n_valid > 0,
        "exact_keys_ge_90pct": exact_r >= 0.90,
        "type_match_ge_88pct": type_r >= 0.88,
        "mock_exec_pass_ge_85pct": exec_r >= 0.85,
    }
    passed = bool(all(det.values()))
    print(
        f"  Arm-(a) (n={n}): valid={valid_r*100:.1f}%, T<=C/val={tc_over_valid*100:.1f}%, exact={exact_r*100:.1f}%, "
        f"type={type_r*100:.1f}%, exec={exec_r*100:.1f}% | Arm-(c) exec={oracle_exec_ok/n*100:.1f}% -> [GATE 6]: {'PASS' if passed else 'FAIL'}"
    )
    print("  Per-cat exec: " + " | ".join(f"{c}={by_cat[c]['mock_exec_pass']*100:.0f}%" for c in by_cat))
    samples_ok = [next((r for r in recs if r["category"] == c and r["mock_exec_pass"]), None) for c in ("object", "enum", "array", "boolean")]
    samples_ok = [s for s in samples_ok if s is not None]
    return {
        "n": n,
        "arm_a_closed_loop": {"route_top1": round(sum(1 for r in recs if r["route_ok"]) / n, 4), "valid_json_no_dup": round(valid_r, 4), "t_sub_c_over_valid": round(tc_over_valid, 4), "exact_keys": round(exact_r, 4), "type_match": round(type_r, 4), "mock_exec_pass": round(exec_r, 4)},
        "arm_c_oracle_mock_exec": round(oracle_exec_ok / n, 4),
        "by_category": by_cat, "sample_successes": samples_ok, "sample_failures": [r for r in recs if not r["mock_exec_pass"]][:5],
        "seconds": round(time.time() - t0, 1),
    }, passed, det


# ==============================================================================
# 8. GATE 7 — QWEN3.5 HYBRID PARITY (7A POST-THINK, 7B VISION VLM, 7C CACHE EQUIV)
# ==============================================================================

@torch.no_grad()
def run_gate7_qwen35_hybrid_parity(
    model: HybridOMM35LM,
    ctx_merged: MergedHybridCtxServer14a,
    tok,
    gl13d: dict,
    pt14a: dict,
    pad_id: int,
    eos_id: int,
    device: torch.device,
    tau_tool: float,
    delta_done: float,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    cache_equiv_steer: list[tuple[float, int]],
    cache_equiv_2hop: list[tuple[float, int]],
    max_new_tokens: int = 128,
) -> tuple[dict, bool, dict]:
    print("\n[GATE 7 / Qwen3.5 Hybrid Parity] 7A Post-</think> (n=40) + 7B Vision Non-Regression (n=10) + 7C Hybrid Cache Equiv (n=10) ...")
    t0 = time.time()
    model.eval()
    ctx_merged.eval()

    # ---- 7A: Post-</think> Tool Dispatch (n=40: 20 unseen tool-present + 20 absent) ----
    rng = np.random.default_rng(SEEDS["gate7_post_think"])
    test_tools, test_ifaces = gl13d["tools"]["test"], gl13d["interfaces"]["test"]
    tool_fam = [int(t["family_id"]) for t in test_tools]
    fam_to_def_tid = {}
    for tid, f in enumerate(tool_fam):
        fam_to_def_tid.setdefault(f, tid)
    all_fam_tids = list(fam_to_def_tid.values())

    gl_iface_vecs = model.encode_option_texts_ids(
        [tok.encode(it["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for it in test_ifaces], pad_id, device, eval_batch_size=64
    ).float()
    gl_r_vecs = model.reinject_vec(gl_iface_vecs)
    pbank, e_done = precompute_param_bank_14a(model, test_ifaces, tok, pad_id, device)

    pt_test = pt14a["splits"]["test"]
    assert len(pt_test) == 40
    pos_recs, neg_recs = [], []
    for r_i, r in enumerate(pt_test):
        p_ids = tok.encode(r["prompt_qwen35"], add_special_tokens=False)[-224:]
        if r["kind"] == "tool_present":
            tid, pos_iid = int(r["tool_id"]), int(r["interface_id"])
            dist_iids = fa5._sample_family_disjoint_distractors(
                rng, test_tools, tool_fam, all_fam_tids, tid_exclude=tid, fam_exclude=tool_fam[tid], n_hard=7, total_need=15
            )
            cands = [pos_iid] + dist_iids
            cands = [cands[k] for k in rng.permutation(16).tolist()]
            true_slot = cands.index(pos_iid)
            menu_vecs = gl_iface_vecs[torch.tensor(cands, device=device)].unsqueeze(0)
            with model.use_adapter_mode("ctx"):
                out_p = model.lm(input_ids=torch.tensor([p_ids], dtype=torch.long, device=device), use_cache=True)
                past_p = out_p.past_key_values
                lg = model.score_options(out_p.last_hidden_state[:, -1, :], menu_vecs)[0]
                fired = float(lg.max().item()) > tau_tool
                m_star = -1 if not fired else int(lg.argmax().item())
            route_ok = fired and (m_star == true_slot)
            pred_json, ok = "", False
            if fired:
                ciid = cands[m_star]
                ciface = test_ifaces[ciid]
                e_p, sub_m = get_tool_l2_vecs_14a(ciface, pbank, model.d, device)
                dec = decode_level2_kv_14a(
                    model, p_ids, gl_r_vecs[ciid], e_p, e_done, list(ciface["param_keys"]), tok, eos_id, device,
                    open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids, e_sub_param_map=sub_m,
                    delta_done=delta_done, max_new_tokens=max_new_tokens, past_ctx=past_p, cur_pos_init=len(p_ids),
                )
                pred_json = dec["json_str"]
                obj = parse_strict_json_object(pred_json)
                gold_keys = set(json.loads(r["target_json"]).keys())
                ok = route_ok and (obj is not None) and (set(obj.keys()) <= set(ciface["param_keys"])) and (set(obj.keys()) == gold_keys)
            pos_recs.append({"idx": r_i, "tool": r["tool_name"], "user_body": r["user_body"], "thought": r["thought"], "fired": fired, "route_ok": route_ok, "pred_json": pred_json, "gold_json": r["target_json"], "ok": ok})
        else:
            if r["kind"] == "deleted_tool_absent":
                tid = int(r["tool_id"])
                cands = fa5._sample_family_disjoint_distractors(rng, test_tools, tool_fam, all_fam_tids, tid_exclude=tid, fam_exclude=tool_fam[tid], n_hard=8, total_need=16)
            else:
                cands = fa5._sample_family_disjoint_distractors(rng, test_tools, tool_fam, all_fam_tids, tid_exclude=None, fam_exclude=None, n_hard=0, total_need=16)
            rng.shuffle(cands)
            menu_vecs = gl_iface_vecs[torch.tensor(cands, device=device)].unsqueeze(0)
            q_p = model.encode_prompt_last_q([p_ids], pad_id, device)
            lg = model.score_options(q_p, menu_vecs)[0]
            abstain = float(lg.max().item()) <= tau_tool
            neg_recs.append({"idx": r_i, "kind": r["kind"], "user_body": r["user_body"], "thought": r["thought"], "abstain": abstain, "max_lg": round(float(lg.max().item()), 3)})

    pt_pos_rate = sum(1 for r in pos_recs if r["ok"]) / len(pos_recs)
    pt_neg_rate = sum(1 for r in neg_recs if r["abstain"]) / len(neg_recs)
    pt_bal = 0.5 * (pt_pos_rate + pt_neg_rate)

    # ---- 7B: Vision Non-Regression (n=10 deterministic synthetic RGB VQA) ----
    # 1) Assert bitwise frozen `model.visual` between stock base and merged ctx-LoRA server!
    vis_max_delta = 0.0
    for (n1, p1), (n2, p2) in zip(model.base.model.visual.named_parameters(), ctx_merged.base.model.visual.named_parameters()):
        assert n1 == n2
        vis_max_delta = max(vis_max_delta, float((p1.detach() - p2.detach()).abs().max().item()))
    assert vis_max_delta == 0.0, f"model.visual weights mutated: max|Δ|={vis_max_delta}"

    def _make_10_synthetic_vqa() -> list[tuple[str, np.ndarray, str]]:
        H, W = 128, 128
        imgs = []
        solids = [
            ("solid_red", [255, 0, 0], "What is the main color of this image? Reply in one short sentence."),
            ("solid_blue", [0, 0, 255], "What color fills this image? Reply briefly."),
            ("solid_green", [0, 200, 0], "Name the dominant color shown in this image."),
            ("solid_yellow", [255, 255, 0], "What color is this image? Answer concisely."),
            ("solid_white", [255, 255, 255], "Describe the color of this image in a few words."),
            ("solid_black", [0, 0, 0], "What color is shown in this image?"),
        ]
        for tag, rgb, q in solids:
            arr = np.zeros((H, W, 3), dtype=np.uint8)
            arr[:, :, :] = rgb
            imgs.append((tag, arr, q))
        lr = np.zeros((H, W, 3), dtype=np.uint8); lr[:, : W // 2] = [255, 0, 0]; lr[:, W // 2 :] = [0, 0, 255]
        imgs.append(("split_red_blue", lr, "What two colors appear on the left and right sides of this image?"))
        tb = np.zeros((H, W, 3), dtype=np.uint8); tb[: H // 2, :] = [0, 200, 0]; tb[H // 2 :, :] = [255, 255, 0]
        imgs.append(("split_green_yellow", tb, "What colors are in the top half and bottom half of this image?"))
        sq1 = np.zeros((H, W, 3), dtype=np.uint8); sq1[32:96, 32:96] = [255, 0, 0]
        imgs.append(("red_square_on_black", sq1, "What shape and color do you see in the center of this image?"))
        sq2 = np.full((H, W, 3), 255, dtype=np.uint8); sq2[32:96, 32:96] = [0, 0, 255]
        imgs.append(("blue_square_on_white", sq2, "What is in the center of this white image?"))
        return imgs

    vqa_items = _make_10_synthetic_vqa()
    vqa_rows, vqa_top1k_cos, vqa_top100_cos, vqa_full_cos = [], [], [], []
    vqa_nans = vqa_empty = 0
    for tag, rgb, q_txt in vqa_items:
        ids, pv, grid, mm_type = encode_rgb_for_qwen35(rgb, q_txt, tok, device)
        with model.use_adapter_mode("base"):
            lg_stock = model.base(input_ids=ids, pixel_values=pv, image_grid_thw=grid, mm_token_type_ids=mm_type, use_cache=False).logits[0, -1].float()
        lg_merged = ctx_merged.base(input_ids=ids, pixel_values=pv, image_grid_thw=grid, mm_token_type_ids=mm_type, use_cache=False).logits[0, -1].float()
        has_nan = bool((~torch.isfinite(lg_merged)).any().item())
        vqa_nans += int(has_nan)
        if not has_nan:
            top1k = lg_stock.topk(1000).indices
            top100 = lg_stock.topk(100).indices
            c_top1k = float(F.cosine_similarity(lg_stock[top1k].unsqueeze(0), lg_merged[top1k].unsqueeze(0)).item())
            c_top100 = float(F.cosine_similarity(lg_stock[top100].unsqueeze(0), lg_merged[top100].unsqueeze(0)).item())
            c_full = float(F.cosine_similarity(lg_stock.unsqueeze(0), lg_merged.unsqueeze(0)).item())
        else:
            c_top1k = c_top100 = c_full = 0.0
        vqa_top1k_cos.append(c_top1k)
        vqa_top100_cos.append(c_top100)
        vqa_full_cos.append(c_full)
        gen = ctx_merged.base.generate(input_ids=ids, pixel_values=pv, image_grid_thw=grid, mm_token_type_ids=mm_type, max_new_tokens=24, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_id)
        ans = tok.decode(gen[0, ids.shape[1] :], skip_special_tokens=True).strip()
        is_emp = (len(ans) == 0) or has_nan
        vqa_empty += int(is_emp)
        vqa_rows.append({"tag": tag, "prompt": q_txt, "top1k_cos": round(c_top1k, 5), "top100_cos": round(c_top100, 5), "full_cos": round(c_full, 5), "nan": has_nan, "answer": ans})
    vqa_mean_cos = float(np.mean(vqa_top1k_cos))
    vqa_mean_top100 = float(np.mean(vqa_top100_cos))
    vqa_mean_full = float(np.mean(vqa_full_cos))

    # ---- 7C: Hybrid DynamicCache Equivalence (n=10 multi-turn episodes with R_in resident!) ----
    # Combine up to 5 2-hop episodes + remaining from Gate 3 steered episodes to form exact n=10!
    comb_cache = list(cache_equiv_2hop[:5]) + list(cache_equiv_steer[: max(0, 10 - len(cache_equiv_2hop[:5]))])
    comb_cache = comb_cache[:10]
    assert len(comb_cache) == 10, f"Expected 10 cache equiv episodes, got {len(comb_cache)}"
    c7_mean_cos = float(np.mean([c for c, _ in comb_cache]))
    c7_min_cos = float(np.min([c for c, _ in comb_cache]))
    c7_top1_rate = float(np.mean([ft for _, ft in comb_cache]))

    det = {
        "7A_post_think_pos_ge_85pct": pt_pos_rate >= 0.85,
        "7A_post_think_abs_ge_85pct": pt_neg_rate >= 0.85,
        "7A_post_think_bal_ge_85pct": pt_bal >= 0.85,
        "7B_visual_bitwise_frozen": vis_max_delta == 0.0,
        "7B_vision_zero_nans": vqa_nans == 0,
        "7B_vision_logit_cos_ge_098": vqa_mean_top100 >= 0.98,
        "7B_vision_zero_empty": vqa_empty == 0,
        "7C_cache_equiv_cos_ge_0995": c7_mean_cos >= 0.995,
        "7C_cache_equiv_top1_ge_90pct": c7_top1_rate >= 0.90,
    }
    passed = bool(all(det.values()))
    print(
        f"  7A Post-</think> (n=40): pos={pt_pos_rate*100:.1f}%, abs={pt_neg_rate*100:.1f}%, bal={pt_bal*100:.1f}% (>=85%)"
    )
    print(
        f"  7B Vision VLM (n=10): max|Δvis|={vis_max_delta:.1e}, nans={vqa_nans}, "
        f"top100_cos={vqa_mean_top100:.5f} (>=0.98; top1k={vqa_mean_cos:.5f}, full={vqa_mean_full:.5f}), empty={vqa_empty}/10"
    )
    print(
        f"  7C Hybrid Cache (n=10): mean_cos={c7_mean_cos:.6f} (min={c7_min_cos:.6f}, >=0.995), top1={c7_top1_rate*100:.1f}% (>=90%) -> [GATE 7]: {'PASS' if passed else 'FAIL'}"
    )
    return {
        "7A_post_think_dispatch": {
            "n_pos": len(pos_recs), "n_abs": len(neg_recs),
            "pos_fire_valid_exact": round(pt_pos_rate, 4), "absent_null": round(pt_neg_rate, 4), "combined_bal": round(pt_bal, 4),
            "sample_pos_successes": [r for r in pos_recs if r["ok"]][:4],
            "sample_pos_failures": [r for r in pos_recs if not r["ok"]][:4],
            "sample_neg_examples": neg_recs[:4],
        },
        "7B_vision_non_regression": {
            "n": len(vqa_rows), "visual_weights_max_abs_delta": vis_max_delta,
            "n_nans": vqa_nans, "n_empty": vqa_empty,
            "mean_top_logit_cos": round(vqa_mean_cos, 6),
            "mean_top100_logit_cos": round(vqa_mean_top100, 6),
            "mean_full_logit_cos": round(vqa_mean_full, 6),
            "rows": vqa_rows,
        },
        "7C_hybrid_cache_equivalence": {
            "n": len(comb_cache), "n_from_2hop": len(cache_equiv_2hop[:5]), "n_from_steer_mt": len(comb_cache) - len(cache_equiv_2hop[:5]),
            "mean_logit_cos": round(c7_mean_cos, 6), "min_logit_cos": round(c7_min_cos, 6), "first_tok_agree_rate": round(c7_top1_rate, 4),
        },
        "seconds": round(time.time() - t0, 1),
    }, passed, det


# ==============================================================================
# 9. THREE DESCRIPTIVE BONUS DIAGNOSTICS (MERGED-CTX, FP8+2s RECAL, COS AUDIT)
# ==============================================================================

@torch.no_grad()
def run_bonus_qhat_cos_audit_14a(
    model: HybridOMM35LM, gl13d: dict, pt14a: dict, chains2: dict, clarify2: dict, typed2: dict,
    tok, pad_id: int, eos_id: int, open_brace_ids: list[int], comma_sep_ids: list[int], close_brace_ids: list[int],
    device: torch.device,
) -> dict:
    print("\n[BONUS 3 / Seen vs Unseen cos(q_hat, e_opt) Audit] ...")
    model.eval()
    rng = np.random.default_rng(SEEDS["bonus_qhat_audit"])
    emb_layer = model.embed_tokens
    w_dtype = emb_layer.weight.dtype

    def stats_qe(qs_raw: torch.Tensor, es: torch.Tensor) -> dict:
        qh = rms_norm_q(qs_raw)
        cos = F.cosine_similarity(qh, es.float(), dim=-1)
        lg = model.score_options(qs_raw, es.unsqueeze(1)).squeeze(1)
        return {
            "n": int(qs_raw.shape[0]),
            "q_raw_l2_mean": round(float(qs_raw.float().norm(dim=-1).mean().item()), 2),
            "q_hat_rms_max_err": round(float((qh.pow(2).mean(dim=-1).sqrt() - 1.0).abs().max().item()), 6),
            "cos_mean": round(float(cos.mean().item()), 4),
            "logit_mean": round(float(lg.mean().item()), 3),
        }

    out = {"b_opt": round(float(model.opt_head.b_opt.item()), 4), "menu_scale": round(float(model.effective_menu_scale().item()), 4)}
    for sp, key in (("train", "glaive_seen"), ("test", "glaive_unseen")):
        rows, ifaces = gl13d["pos_examples"][sp], gl13d["interfaces"][sp]
        sel = [rows[int(i)] for i in rng.choice(len(rows), size=min(40, len(rows)), replace=False)]
        qs = model.encode_prompt_last_q([tok.encode(wrap_qwen35_user(r["prompt"]), add_special_tokens=False)[-224:] for r in sel], pad_id, device)
        es = model.encode_option_texts_ids([tok.encode(ifaces[int(r["interface_id"])]["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for r in sel], pad_id, device)
        out[key] = stats_qe(qs, es)

    for sp, key in (("train", "post_think_seen"), ("test", "post_think_unseen")):
        rows = [r for r in pt14a["splits"][sp] if r["kind"] == "tool_present"]
        ifaces = gl13d["interfaces"][sp]
        sel = [rows[int(i)] for i in rng.choice(len(rows), size=min(20, len(rows)), replace=False)]
        qs = model.encode_prompt_last_q([tok.encode(r["prompt_qwen35"], add_special_tokens=False)[-224:] for r in sel], pad_id, device)
        es = model.encode_option_texts_ids([tok.encode(ifaces[int(r["interface_id"])]["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for r in sel], pad_id, device)
        out[key] = stats_qe(qs, es)

    for sp, key in (("train", "chains2_r1_seen"), ("test", "chains2_r1_unseen")):
        eps, tools = chains2["episodes"][sp], chains2["tools"][sp]
        pbank, _ = precompute_param_bank_14a(model, tools, tok, pad_id, device)
        tvecs = model.encode_option_texts_ids([tok.encode(t["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for t in tools], pad_id, device).float()
        q_l, e2_l, e1_l = [], [], []
        with model.use_adapter_mode("ctx"):
            for i in rng.choice(len(eps), size=min(20, len(eps)), replace=False):
                ep = eps[int(i)]
                t1, t2 = int(ep["tool1_id"]), int(ep["tool2_id"])
                tm1 = tools[t1]
                r1 = model.reinject_vec(tvecs[t1 : t1 + 1])[0]
                pl1 = plan_l2_call_14a(json.loads(ep["call1_json"]), tm1["name"], tm1["param_keys"], tm1.get("param_specs"), tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, include_terminal_done=False)
                rmap = {pl: model.reinject_vec(pbank[pl].unsqueeze(0))[0] for k, pl in pl1["segments"] if k == "param_rin"}
                seq = torch.cat([emb_layer(torch.tensor(tok.encode(wrap_qwen35_user(ep["prompt"]), add_special_tokens=False)[-192:], dtype=torch.long, device=device)), r1.to(w_dtype).unsqueeze(0), materialize_l2_plan_embeds_14a(pl1["segments"], rmap, emb_layer, device), emb_layer(torch.tensor(encode_tool_response_block_ids(tok, ep["resp1_str"]), dtype=torch.long, device=device))], dim=0).unsqueeze(0)
                q_l.append(model.hidden_from_embeds(seq)[:, -1, :])
                e2_l.append(tvecs[t2]); e1_l.append(tvecs[t1])
        qr = torch.cat(q_l, dim=0)
        out[key + "_e2"] = stats_qe(qr, torch.stack(e2_l, dim=0))
        out[key + "_e1"] = stats_qe(qr, torch.stack(e1_l, dim=0))

    print(
        f"  Glaive cos(seen/unseen)={out['glaive_seen']['cos_mean']:.3f}/{out['glaive_unseen']['cos_mean']:.3f} | "
        f"PostThink cos(seen/unseen)={out['post_think_seen']['cos_mean']:.3f}/{out['post_think_unseen']['cos_mean']:.3f} | "
        f"2Hop r1 e2 cos(seen/unseen)={out['chains2_r1_seen_e2']['cos_mean']:.3f}/{out['chains2_r1_unseen_e2']['cos_mean']:.3f}"
    )
    return out


@torch.no_grad()
def run_bonus_fp8_recal_14a(unmerged: HybridOMM35LM, device: torch.device, is_smoke: bool = False) -> dict:
    print("\n[BONUS 2 / FP8 E4M3 + 2s b(q_t) Ridge Recalibration] ...")
    t0 = time.time()
    srv = QuantizableHybridCtxServer14a(unmerged, QWEN35_MODEL_ID, device)
    q_info = srv.apply_fp8_e4m3_trunk(device)

    z = np.load(CORPORA_14A_PATH)
    rng = np.random.default_rng(SEEDS["bonus_fp8_recal"])
    cal_chunks = torch.cat([
        torch.from_numpy(z[k][rng.choice(len(z[k]), size=(2 if is_smoke else 4), replace=False)].astype(np.int64))
        for k in ("wt103_train_chunks", "ts_train_chunks", "chat_train_chunks", "think_train_chunks")
    ], dim=0)
    recal_info = fit_b_head_ridge_exact_s2(srv, cal_chunks, device, adapter_mode=None, batch_size=4)

    wt_val = torch.from_numpy(z["wt103_val_chunks"][: (16 if is_smoke else None)].astype(np.int32))
    ts_val = torch.from_numpy(z["ts_val_chunks"][: (16 if is_smoke else 196)].astype(np.int32))
    wt_m = eval_corpus_s2_and_ban_14a(srv, wt_val, None, None, device, is_p0=False, adapter_mode=None, batch_size=4, chunk_size=32)
    ts_m = eval_corpus_s2_and_ban_14a(srv, ts_val, None, None, device, is_p0=False, adapter_mode=None, batch_size=4, chunk_size=32)
    del srv
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"  FP8+recal ({recal_info['recal_b_seconds']:.2f}s): WT103 NLL={wt_m['norm_nll']:.4f} sp={wt_m['mean_prob_sum']:.4f} | "
        f"TS NLL={ts_m['norm_nll']:.4f} sp={ts_m['mean_prob_sum']:.4f}"
    )
    return {
        "quant_info": q_info, "recal_info": recal_info,
        "wt103": {"norm_nll": round(wt_m["norm_nll"], 4), "mean_prob_sum": round(wt_m["mean_prob_sum"], 4)},
        "tinystories": {"norm_nll": round(ts_m["norm_nll"], 4), "mean_prob_sum": round(ts_m["mean_prob_sum"], 4)},
        "both_sum_p_in_097_103": bool(0.97 <= wt_m["mean_prob_sum"] <= 1.03 and 0.97 <= ts_m["mean_prob_sum"] <= 1.03),
        "seconds": round(time.time() - t0, 1),
    }


@torch.no_grad()
def run_bonus_merged_serving_14a(
    ctx_merged: MergedHybridCtxServer14a,
    all_iface_vecs: torch.Tensor,
    iface_l2_bank: list,
    e_done: torch.Tensor,
    test_ifaces: list[dict],
    pos_test: list[dict],
    tok,
    eos_id: int,
    device: torch.device,
    delta_done: float,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    parity_meta: dict,
    n_warmup: int = 10,
    n_timed: int = 50,
    max_new_tokens: int = 128,
) -> dict:
    """Serving-only peak VRAM & Batch-1 timing (M=16, n=50 timed) AFTER unloading training model & opt encoder."""
    print(f"\n[BONUS 1 / Merged-ctx Serving Parity & Latency] M=16, warmup={n_warmup}, timed={n_timed} ...")
    rng = np.random.default_rng(SEEDS["bonus_sec8_latency"])
    sel = rng.choice(len(pos_test), size=min(n_warmup + n_timed, len(pos_test)), replace=False)

    prefill_ms, route_ms, l2_ms, e2e_ms, tok_lens = [], [], [], [], []
    n_if = len(test_ifaces)
    for k, idx in enumerate(sel):
        ex = pos_test[int(idx)]
        pos_iid = int(ex["interface_id"])
        others = [j for j in rng.choice(n_if, size=24, replace=False).tolist() if j != pos_iid][:15]
        cands = [pos_iid] + others
        menu_vecs = all_iface_vecs[torch.tensor(cands, device=device)].unsqueeze(0)
        p_ids = tok.encode(wrap_qwen35_user(ex["prompt"]), add_special_tokens=False)[-224:]

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        out_p = ctx_merged.lm(input_ids=torch.tensor([p_ids], dtype=torch.long, device=device), use_cache=True)
        q_p = out_p.last_hidden_state[:, -1, :]
        torch.cuda.synchronize(device)
        t1 = time.perf_counter()

        lg = ctx_merged.score_options(q_p, menu_vecs)[0]
        m_star = int(lg.argmax().item())
        ciid = cands[m_star]
        r_tool = ctx_merged.reinject_vec(all_iface_vecs[ciid : ciid + 1])[0]
        torch.cuda.synchronize(device)
        t2 = time.perf_counter()

        e_p, sub_m = iface_l2_bank[ciid]
        dec = decode_level2_kv_14a(
            ctx_merged, p_ids, r_tool, e_p, e_done, list(test_ifaces[ciid]["param_keys"]), tok, eos_id, device,
            open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids, e_sub_param_map=sub_m,
            delta_done=delta_done, max_new_tokens=max_new_tokens, past_ctx=out_p.past_key_values, cur_pos_init=len(p_ids),
        )
        torch.cuda.synchronize(device)
        t3 = time.perf_counter()

        if k >= n_warmup:
            prefill_ms.append((t1 - t0) * 1000.0)
            route_ms.append((t2 - t1) * 1000.0)
            l2_ms.append((t3 - t2) * 1000.0)
            e2e_ms.append((t3 - t0) * 1000.0)
            tok_lens.append(dec["n_val_tokens"])

    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    res = {
        "parity": parity_meta,
        "serving_only_peak_vram_mb": round(peak_vram, 1),
        "n_timed": len(e2e_ms),
        "prefill_ms_mean": round(float(np.mean(prefill_ms)), 2),
        "warm_route_ms_mean": round(float(np.mean(route_ms)), 3),
        "l2_decode_ms_mean": round(float(np.mean(l2_ms)), 2),
        "e2e_ms_mean": round(float(np.mean(e2e_ms)), 2),
        "e2e_ms_p50": round(float(np.median(e2e_ms)), 2),
        "e2e_ms_p95": round(float(np.percentile(e2e_ms, 95)), 2),
        "mean_val_tokens": round(float(np.mean(tok_lens)), 2),
        "hydrated_schema_tokens": 0.0,
    }
    print(
        f"  Merged-ctx (186 fused): parity_max_diff={parity_meta['max_abs_menu_logit_diff']:.5f} (<1e-2={parity_meta['passed_lt_1e2']}) | "
        f"Peak VRAM={peak_vram:.1f} MiB | prefill={res['prefill_ms_mean']:.1f}ms, route={res['warm_route_ms_mean']:.2f}ms, "
        f"L2={res['l2_decode_ms_mean']:.1f}ms, E2E={res['e2e_ms_mean']:.1f}ms (p50={res['e2e_ms_p50']:.1f}ms)"
    )
    return res


# ==============================================================================
# 10. MAIN
# ==============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=str(HERE / "runs" / "v2_14a_qwen35_08b" / "model.pt"))
    ap.add_argument("--p1-audit", default=str(HERE / "runs" / "p1_qwen35_08b_s2" / "p1_audit.json"))
    ap.add_argument("--out", default=str(RESULTS_DIR / "eval_14a_qwen35_08b_hybrid.json"))
    ap.add_argument("--dry-run-smoke", action="store_true")
    ap.add_argument("--allow-dirty-dryrun", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out_path = Path(args.out)
    git_info = check_clean_git(allow_dirty_smoke=(args.allow_dirty_dryrun and args.dry_run_smoke), out_path=out_path, mode="eval")
    t0 = time.time()
    device = torch.device(args.device)
    print(f"=== PRE-REGISTERED 7-GATE AUDIT: 14a_qwen35_08b_hybrid [git={git_info['git_sha_short']} clean={not git_info['git_dirty']}] ===")

    tok = AutoTokenizer.from_pretrained(QWEN35_MODEL_ID, local_files_only=True)
    eos_id = int(tok.eos_token_id)
    pad_id = int(tok.pad_token_id)
    open_brace_ids = tok.encode(" {", add_special_tokens=False)
    comma_sep_ids = tok.encode(", ", add_special_tokens=False)
    close_brace_ids = tok.encode("}", add_special_tokens=False)

    p1_audit = json.loads(Path(args.p1_audit).read_text(encoding="utf-8"))
    st_data = json.loads((EXP12A_DIR / "data" / "steering_splits.json").read_text(encoding="utf-8"))
    fr_model = json.loads((EXP12A_DIR / "data" / "fr_verifier.json").read_text(encoding="utf-8"))
    gl13d = json.loads(GL_13D_PATH.read_text(encoding="utf-8"))
    pt14a = json.loads(POST_THINK_14A_PATH.read_text(encoding="utf-8"))
    cues13d = json.loads(STEER_CUES_13D_PATH.read_text(encoding="utf-8"))
    chains2 = json.loads(CHAINS_2HOP_13D_PATH.read_text(encoding="utf-8"))
    clarify2 = json.loads(CLARIFY_PAIRS_13D_PATH.read_text(encoding="utf-8"))
    typed2 = json.loads(TYPED_NESTED_13D_PATH.read_text(encoding="utf-8"))

    model = HybridOMM35LM(
        model_id=QWEN35_MODEL_ID, opt_split_layer=16,
        ctx_lora_r=32, ctx_lora_alpha=64.0, opt_lora_r=16, opt_lora_alpha=32.0,
        opt_grad_ckpt=False, ctx_grad_ckpt=False, device=device,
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
        "wrap_counts": ck.get("wrap_counts", model.wrap_counts),
        "learned_scalars": ck.get("learned_scalars", {}),
    }
    del ck

    if args.dry_run_smoke:
        print("\n[DRY-RUN SMOKE] Verifying ALL 4 dev calibrations + ALL 7 Gates + 3 Bonus diagnostics on small slices ...")
        cal_t = fit_tau_tool_dev_unified_14a(model, gl13d, pt14a, st_data, chains2, clarify2, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, device, max_per_sub=8)
        cal_s = fit_tau_steer_dev_multicue_14a(model, tok, st_data, cues13d, pad_id, device)
        cal_d = fit_delta_done_dev_14a(model, gl13d, typed2, tok, pad_id, eos_id, device, open_brace_ids, comma_sep_ids, close_brace_ids, n_dev_gl=6, n_dev_tn_per_cat=1, max_new_tokens=24)
        cal_m = fit_delta_missing_dev_14a(model, gl13d, clarify2, typed2, tok, pad_id, device, n_dev_gl=10, max_pairs=8)
        _, _, _ = run_gate1_m1_14a(model, p1_audit, device, is_smoke=True)
        _, _, _, _ = run_m3_and_sec5_14a(model, tok, st_data, fr_model, pad_id, eos_id, device, n_prompts=6, max_new_tokens=24)
        _, _, _, ce_st = run_gate3_resident_steering_14a(model, tok, st_data, fr_model, pad_id, eos_id, device, n_prompts=4, max_new_tokens=24)
        _, _, _, ce_2h = run_gate4_chaining_14a(model, tok, gl13d, chains2, pad_id, eos_id, device, cal_t["tau_tool_star"], cal_d["delta_done_star"], open_brace_ids, comma_sep_ids, close_brace_ids, n_1hop=3, n_2hop_dd=2, n_2hop_dual=2, max_new_tokens=24)
        _, _, _ = run_gate5_clarify_14a(model, tok, gl13d, clarify2, pad_id, eos_id, device, cal_t["tau_tool_star"], cal_d["delta_done_star"], cal_m["delta_missing_star"], open_brace_ids, comma_sep_ids, close_brace_ids, max_pairs=4, max_new_tokens=24)
        _, _, _ = run_gate6_typed_nested_14a(model, tok, gl13d, typed2, pad_id, eos_id, device, cal_t["tau_tool_star"], cal_d["delta_done_star"], open_brace_ids, comma_sep_ids, close_brace_ids, max_ex=6, max_new_tokens=24)
        ctx_m = MergedHybridCtxServer14a(model, QWEN35_MODEL_ID, device)
        opt_f = FusedHybridOptEncoder14a(model, QWEN35_MODEL_ID, device)
        g7_r, _, _ = run_gate7_qwen35_hybrid_parity(model, ctx_m, tok, gl13d, pt14a, pad_id, eos_id, device, cal_t["tau_tool_star"], cal_d["delta_done_star"], open_brace_ids, comma_sep_ids, close_brace_ids, ce_st, ce_2h, max_new_tokens=24)

        p_t = tok.encode(wrap_qwen35_user(gl13d["pos_examples"]["test"][0]["prompt"]), add_special_tokens=False)[-224:]
        o_t = [tok.encode(it["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for it in gl13d["interfaces"]["test"][:16]]
        q_u = model.encode_prompt_last_q([p_t], pad_id, device)
        q_m = ctx_m.lm(input_ids=torch.tensor([p_t], dtype=torch.long, device=device)).last_hidden_state[:, -1, :]
        e_u = model.encode_option_texts_ids(o_t, pad_id, device)
        e_f = opt_f.encode_option_texts_ids(o_t, pad_id, device)
        q_cos = float(F.cosine_similarity(q_u.float(), q_m.float()).item())
        e_cos = float(F.cosine_similarity(e_u.float(), e_f.float(), dim=-1).min().item())
        lg_u = model.score_options(q_u, e_u.unsqueeze(0))[0]
        lg_m = ctx_m.score_options(q_m, e_f.unsqueeze(0))[0]
        m_diff = float((lg_u - lg_m).abs().max().item())
        assert q_cos >= 0.999 and e_cos >= 0.9999 and m_diff < 0.25, f"Merged parity drift: q_cos={q_cos}, e_cos={e_cos}, m_diff={m_diff}"
        del ctx_m, opt_f
        _ = run_bonus_fp8_recal_14a(model, device, is_smoke=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({
            "dry_run_ok": True, "q_cos": round(q_cos, 6), "e_cos": round(e_cos, 6),
            "merged_logit_max_diff": round(m_diff, 5),
            "g7_vision_rows": g7_r["7B_vision_non_regression"]["rows"],
            "g7_vision_top1k_cos": g7_r["7B_vision_non_regression"]["mean_top_logit_cos"],
            "g7_vision_top100_cos": g7_r["7B_vision_non_regression"]["mean_top100_logit_cos"],
            "g7_cache_cos": g7_r["7C_hybrid_cache_equivalence"]["mean_logit_cos"],
        }, indent=2) + "\n")
        print(f"[DRY-RUN SMOKE PASS] All 14a eval helpers verified (q_cos={q_cos:.6f}, e_cos={e_cos:.6f}, merge_diff={m_diff:.5f}) in {time.time() - t0:.1f}s -> {out_path}")
        return

    # 1) STRICTLY DEV-ONLY 4-SCALAR CALIBRATION
    print("\n[DEV CALIBRATION] Fitting 4 scalars (tau_tool*, tau_steer*, delta_done*, delta_missing*) strictly on dev ...")
    dev_tool_cal = fit_tau_tool_dev_unified_14a(model, gl13d, pt14a, st_data, chains2, clarify2, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, device)
    dev_steer_cal = fit_tau_steer_dev_multicue_14a(model, tok, st_data, cues13d, pad_id, device)
    dev_done_cal = fit_delta_done_dev_14a(model, gl13d, typed2, tok, pad_id, eos_id, device, open_brace_ids, comma_sep_ids, close_brace_ids)
    dev_miss_cal = fit_delta_missing_dev_14a(model, gl13d, clarify2, typed2, tok, pad_id, device)

    tau_tool = float(dev_tool_cal["tau_tool_star"])
    tau_steer = float(dev_steer_cal["tau_steer_star"])
    delta_done = float(dev_done_cal["delta_done_star"])
    delta_missing = float(dev_miss_cal["delta_missing_star"])
    print(
        f"  Frozen DEV scalars: tau_tool*={tau_tool:.2f} (bal={dev_tool_cal['dev_states_at_tau_star']['unified_bal']*100:.1f}%), "
        f"tau_steer*={tau_steer:.2f} (bal={dev_steer_cal['dev_steer_bal_acc']*100:.1f}%), "
        f"delta_done*={delta_done:+.2f} (dev200={dev_done_cal['dev_at_delta_star']['exact_key_match']*100:.1f}%), "
        f"delta_missing*={delta_missing:+.2f} (comp={dev_miss_cal['dev_at_delta_star']['dev_complete_proceed']*100:.1f}%, "
        f"key={dev_miss_cal['dev_at_delta_star']['dev_missing_exact_key_detect']*100:.1f}%)"
    )

    # 2) GATES 1..6
    g1_res, g1_pass, g1_det = run_gate1_m1_14a(model, p1_audit, device)
    m3_res, sec5_res, m3_pass, m3_det = run_m3_and_sec5_14a(model, tok, st_data, fr_model, pad_id, eos_id, device)
    m4_res, sec2_res = run_m4_and_sec2_14a(model, tok, gl13d, st_data, fr_model, pad_id, eos_id, device, tau_tool, tau_steer, delta_done, open_brace_ids, comma_sep_ids, close_brace_ids)
    la, lc = m4_res["oracle_ladder_100_unseen_tools"]["a_actual_closed_loop"], m4_res["oracle_ladder_100_unseen_tools"]["c_oracle_option"]
    g2_det = {
        **m3_det,
        "m4_overall_ge_90": m4_res["overall_joint_success"] >= 0.90,
        "m4_tool_pos_ge_94": m4_res["breakdown"]["tool_pos"]["joint_success"] >= 0.94,
        "m4_null_all_ge_80": m4_res["breakdown"]["null_all"]["joint_success"] >= 0.80,
        "m4_steer_cued_ge_92": m4_res["breakdown"]["steer_cued"]["joint_success"] >= 0.92,
        "l1_order_diff_eq_0": m4_res["order_invariance_l1_max_diff"] == 0.0,
        "l2_order_diff_eq_0": m4_res["order_invariance_l2_max_diff"] == 0.0,
        "t_sub_c_over_valid_eq_100": abs(la["schema_compliant_T_sub_C_over_valid_chosen"] - 1.0) <= 1e-9 and abs(lc["schema_compliant_T_sub_C_over_valid_true"] - 1.0) <= 1e-9,
        "valid_json_ge_94": la["valid_json_no_dup"] >= 0.94,
        "exact_key_match_ge_93": la["exact_key_match"] >= 0.93,
        "key_f1_ge_96": la["key_f1_micro"] >= 0.96,
        "sec2_ab_switched_eq_12": sec2_res["ab_switched_count"] == 12,
        "sec2_ab_key_hits_eq_24": sec2_res["ab_key_hits_count"] == 24,
        "sec2_ap_keyset_ge_11": sec2_res["a_vs_aprime_exact_keyset_count"] >= 11,
    }
    g2_pass = bool(m3_pass and all(g2_det.values()))
    print(f"  [GATE 2 / Core v1.1 Parity]: {'PASS' if g2_pass else 'FAIL'}")

    g3_res, g3_pass, g3_det, ce_steer = run_gate3_resident_steering_14a(model, tok, st_data, fr_model, pad_id, eos_id, device)
    g4_res, g4_pass, g4_det, ce_2hop = run_gate4_chaining_14a(model, tok, gl13d, chains2, pad_id, eos_id, device, tau_tool, delta_done, open_brace_ids, comma_sep_ids, close_brace_ids)
    g5_res, g5_pass, g5_det = run_gate5_clarify_14a(model, tok, gl13d, clarify2, pad_id, eos_id, device, tau_tool, delta_done, delta_missing, open_brace_ids, comma_sep_ids, close_brace_ids)
    g6_res, g6_pass, g6_det = run_gate6_typed_nested_14a(model, tok, gl13d, typed2, pad_id, eos_id, device, tau_tool, delta_done, open_brace_ids, comma_sep_ids, close_brace_ids)

    # 3) BONUS 3 (Cosine audit) & BONUS 2 (FP8) BEFORE merging/unloading unmerged model
    bonus_cos = run_bonus_qhat_cos_audit_14a(model, gl13d, pt14a, chains2, clarify2, typed2, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, device)
    bonus_fp8 = run_bonus_fp8_recal_14a(model, device)

    # 4) Build MergedHybridCtxServer14a & FusedHybridOptEncoder14a -> GATE 7 + Merged Parity Check
    ctx_merged = MergedHybridCtxServer14a(model, QWEN35_MODEL_ID, device)
    opt_fused = FusedHybridOptEncoder14a(model, QWEN35_MODEL_ID, device)

    g7_res, g7_pass, g7_det = run_gate7_qwen35_hybrid_parity(
        model, ctx_merged, tok, gl13d, pt14a, pad_id, eos_id, device, tau_tool, delta_done,
        open_brace_ids, comma_sep_ids, close_brace_ids, ce_steer, ce_2hop,
    )

    # Merged-ctx vs unmerged parity across 16 prompts x M=16 menus!
    test_ifaces = gl13d["interfaces"]["test"]
    pos_test = gl13d["pos_examples"]["test"]
    o_16 = [tok.encode(it["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for it in test_ifaces[:16]]
    e_u16 = model.encode_option_texts_ids(o_16, pad_id, device)
    e_f16 = opt_fused.encode_option_texts_ids(o_16, pad_id, device)
    e_cos_min = float(F.cosine_similarity(e_u16.float(), e_f16.float(), dim=-1).min().item())
    e_max_diff = float((e_u16.float() - e_f16.float()).abs().max().item())
    max_menu_diff = max_ctx_only_diff = max_q_diff = 0.0
    q_cos_min = 1.0
    top1_agree = 0
    for ex in pos_test[:16]:
        p_t = tok.encode(wrap_qwen35_user(ex["prompt"]), add_special_tokens=False)[-224:]
        q_u = model.encode_prompt_last_q([p_t], pad_id, device)
        q_m = ctx_merged.lm(input_ids=torch.tensor([p_t], dtype=torch.long, device=device)).last_hidden_state[:, -1, :]
        max_q_diff = max(max_q_diff, float((q_u.float() - q_m.float()).abs().max().item()))
        q_cos_min = min(q_cos_min, float(F.cosine_similarity(q_u.float(), q_m.float()).item()))
        lg_u = model.score_options(q_u, e_u16.unsqueeze(0))[0]
        lg_ctx_only = ctx_merged.score_options(q_m, e_u16.unsqueeze(0))[0]
        lg_m = ctx_merged.score_options(q_m, e_f16.unsqueeze(0))[0]
        max_ctx_only_diff = max(max_ctx_only_diff, float((lg_u - lg_ctx_only).abs().max().item()))
        max_menu_diff = max(max_menu_diff, float((lg_u - lg_m).abs().max().item()))
        top1_agree += int(int(lg_u.argmax().item()) == int(lg_m.argmax().item()))
    parity_meta = {
        "n_fused_ctx_linears": ctx_merged.merge_meta["n_fused_linears"],
        "n_fused_opt_linears": opt_fused.merge_meta["n_fused_linears"],
        "q_hidden_cos_min": round(q_cos_min, 6),
        "e_opt_cos_min": round(e_cos_min, 6),
        "max_abs_e_opt_diff": round(e_max_diff, 6),
        "max_abs_hidden_diff": round(max_q_diff, 6),
        "max_abs_ctx_only_logit_diff": round(max_ctx_only_diff, 6),
        "max_abs_menu_logit_diff": round(max_menu_diff, 6),
        "top1_agreement": f"{top1_agree}/16",
        "passed_lt_1e2": bool(max_menu_diff < 1e-2),
    }

    # Precompute test banks on opt_fused, THEN unload `model` & `opt_fused` for true serving-only VRAM!
    all_iface_vecs = opt_fused.encode_option_texts_ids(
        [tok.encode(it["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for it in test_ifaces], pad_id, device, eval_batch_size=64
    ).float()
    pbank_m, e_done_m = precompute_param_bank_14a(opt_fused, test_ifaces, tok, pad_id, device)
    iface_l2_bank = [get_tool_l2_vecs_14a(it, pbank_m, ctx_merged.d, device) for it in test_ifaces]

    del model, opt_fused, pbank_m, e_u16, e_f16
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    bonus_merged = run_bonus_merged_serving_14a(
        ctx_merged, all_iface_vecs, iface_l2_bank, e_done_m, test_ifaces, pos_test,
        tok, eos_id, device, delta_done, open_brace_ids, comma_sep_ids, close_brace_ids, parity_meta,
    )

    all_7_pass = bool(g1_pass and g2_pass and g3_pass and g4_pass and g5_pass and g6_pass and g7_pass)
    out = {
        **git_info, "ckpt_meta": ckpt_meta, "seeds": SEEDS,
        "dev_calibration": {
            "tau_tool_dev_unified": dev_tool_cal, "tau_steer_dev_multicue": dev_steer_cal,
            "delta_done_dev": dev_done_cal, "delta_missing_dev": dev_miss_cal,
        },
        "Gate1_M1_zero_tax": g1_res,
        "Gate2_M3_silent_steering": m3_res,
        "Gate2_M3_suffix_cue_2x2": sec5_res,
        "Gate2_M4_autonomous_and_level2": m4_res,
        "Gate2_Sec2_paraphrase_vs_keyswap": sec2_res,
        "Gate3_resident_deltanet_turn2_steering": g3_res,
        "Gate4_conditional_1hop_2hop_chaining": g4_res,
        "Gate5_l2_missing_clarify_execute": g5_res,
        "Gate6_typed_nested_mock_executor": g6_res,
        "Gate7_qwen35_hybrid_parity": g7_res,
        "Bonus1_merged_ctx_serving_latency": bonus_merged,
        "Bonus2_fp8_e4m3_2s_ridge_recal": bonus_fp8,
        "Bonus3_seen_unseen_cosine_audit": bonus_cos,
        "references": REF_BASELINES,
        "gates": {
            "Gate1_M1_zero_tax": g1_pass,
            "Gate2_Core_v11_parity": g2_pass,
            "Gate3_resident_deltanet_turn2": g3_pass,
            "Gate4_conditional_1hop_2hop": g4_pass,
            "Gate5_l2_missing_clarify": g5_pass,
            "Gate6_typed_nested_mock_exec": g6_pass,
            "Gate7_qwen35_hybrid_parity": g7_pass,
            "all_7_pass": all_7_pass,
            "details": {
                "Gate1": g1_det, "Gate2": g2_det, "Gate3": g3_det,
                "Gate4": g4_det, "Gate5": g5_det, "Gate6": g6_det, "Gate7": g7_det,
            },
        },
        "total_seconds": round(time.time() - t0, 1),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {out_path}")
    print("\n" + "=" * 96)
    print(f"SUMMARY — 7 PRE-REGISTERED GATES (14a_qwen35_08b_hybrid) [git={git_info['git_sha_short']}, {out['total_seconds']}s]")
    print("=" * 96)
    for k in (
        "Gate1_M1_zero_tax", "Gate2_Core_v11_parity", "Gate3_resident_deltanet_turn2",
        "Gate4_conditional_1hop_2hop", "Gate5_l2_missing_clarify",
        "Gate6_typed_nested_mock_exec", "Gate7_qwen35_hybrid_parity",
    ):
        print(f"  {k:36s}: {'PASS' if out['gates'][k] else 'FAIL'}")
    print(f"  {'ALL_7_PASS':36s}: {all_7_pass}")


if __name__ == "__main__":
    main()
