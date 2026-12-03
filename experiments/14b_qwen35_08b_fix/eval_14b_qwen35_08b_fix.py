#!/usr/bin/env python3
"""Pre-Registered 7-Gate Audit for Experiment 14b_qwen35_08b_fix (Qwen/Qwen3.5-0.8B).

Strictly ZERO test tuning: fits `(tau_tool*, tau_steer*, delta_done*, delta_missing*)` on `dev`
only (with chat-wrapped `t1_prose` and `dev_miss_detect >= 0.85` target), freezes them, and
evaluates all 7 Pre-Registered Gates + 3 Descriptive Bonus Diagnostics once, stamping `git_sha`
and RNG seeds into `experiments/14b_qwen35_08b_fix/results/eval_14b_qwen35_08b_fix.json`.
"""
import argparse
import functools
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
RESULTS_DIR = HERE / "results"
EXP14A_DIR = REPO_ROOT / "experiments" / "14a_qwen35_08b_hybrid"
EXP13D_DIR = REPO_ROOT / "experiments" / "13d_v2_agentic_fix"
EXP12A_DIR = REPO_ROOT / "experiments" / "12a_unified_loop"

sys.path.insert(0, str(EXP14A_DIR))
from hybrid_omm_model import (  # noqa: E402
    DONE_OPT_TEXT,
    OPT_MAX_TOK_L1,
    OPT_MAX_TOK_L2,
    QWEN35_MODEL_ID,
    FusedHybridOptEncoder14a,
    HybridOMM35LM,
    MergedHybridCtxServer14a,
    check_clean_git,
    decode_level2_kv_14a,
    encode_rgb_for_qwen35,
    encode_tool_response_block_ids,
    format_clarify_cue_14a,
    format_param_opt_14a,
    rms_norm_q,
    score_l2_completeness_14a,
)
from prep_data_14a import (  # noqa: E402
    wrap_qwen35_followup,
    wrap_qwen35_user,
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
import eval_14a_qwen35_08b_hybrid as e14a  # noqa: E402

dc5 = e14a.dc5
fa5 = e14a.fa5
SEEDS = e14a.SEEDS
verify_mode = e14a.verify_mode
parse_strict_json_object = e14a.parse_strict_json_object
KEY_SWAP_PAIRS = e14a.KEY_SWAP_PAIRS
KEY_SWAP_PARAPHRASES = e14a.KEY_SWAP_PARAPHRASES
check_payload_grounding = e14a.check_payload_grounding
_values_match = e14a._values_match
precompute_param_bank_14a = e14a.precompute_param_bank_14a
get_tool_l2_vecs_14a = e14a.get_tool_l2_vecs_14a
precompute_completeness_bank_14a = e14a.precompute_completeness_bank_14a
get_tool_completeness_vecs_14a = e14a.get_tool_completeness_vecs_14a
_greedy_prose_hybrid = e14a._greedy_prose_hybrid

print = functools.partial(print, flush=True)


def _quantiles_dict(arr) -> dict:
    a = np.asarray(arr, dtype=np.float64)
    if len(a) == 0:
        return {"n": 0}
    p10, p50, p90, p95, mx = np.percentile(a, [10, 50, 90, 95, 100])
    return {
        "n": int(len(a)),
        "mean": round(float(a.mean()), 3),
        "p10": round(float(p10), 3),
        "p50": round(float(p50), 3),
        "p90": round(float(p90), 3),
        "p95": round(float(p95), 3),
        "max": round(float(mx), 3),
    }


# ==============================================================================
# 1. FIX #1 & FIX #4: DEV-ONLY CALIBRATION (WRAPPED PROSE + >=85% MISS TARGET)
# ==============================================================================

@torch.no_grad()
def fit_tau_tool_dev_unified_14b(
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
    """Fit ONE shared `tau_tool*` strictly on dev with chat-wrapped `t1_prose` (also logs raw prose)."""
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

    # Fix #1: Wrap `t1_prose` consistently with `wrap_qwen35_user(...)` for dev calibration!
    dev_pack = {
        "tool_fam": tool_fam, "all_fam_tids": all_fam_tids,
        "def_vecs": def_vecs_dev, "all_iface_vecs": dev_iface_vecs,
        "pos_rows": pos_dev_use,
        "q_pos": enc_qs_scaled([wrap_qwen35_user(ex["prompt"]) for ex in pos_dev_use]),
        "q_nt": enc_qs_scaled([wrap_qwen35_user(ex["prompt"]) for ex in nt_use]),
        "q_pr": enc_qs_scaled([wrap_qwen35_user(ex["prompt"]) for ex in pr_use]),
    }
    d_pos, d_neg, d_nt, d_pr = dc5.collect_menu_logits(dev_pack, b_opt, M=16, seed=SEEDS["dev_tau_tool"])
    t1_pos_max, t1_pos_top1 = d_pos, (d_pos > d_neg)
    t1_del_max, t1_nt_max, t1_pr_max = d_neg, d_nt, d_pr

    # Descriptive raw prose logits on dev (NOT used to pin tau_tool*)
    dev_pack_raw = dict(dev_pack, q_pr=enc_qs_scaled([ex["prompt"] for ex in pr_use]))
    _, _, _, d_pr_raw = dc5.collect_menu_logits(dev_pack_raw, b_opt, M=16, seed=SEEDS["dev_tau_tool"])

    # Dev Post-</think> Fire & Absent states
    pt_dev = pt14a["splits"]["dev"]
    pt_pos = [r for r in pt_dev if r["kind"] == "tool_present"]
    pt_abs = [r for r in pt_dev if r["kind"] != "tool_present"]
    if max_per_sub:
        pt_pos = pt_pos[:max_per_sub]
        pt_abs = pt_abs[:max_per_sub]
    q_pt_pos = enc_qs_scaled([r["prompt_qwen35"] for r in pt_pos])
    q_pt_abs = enc_qs_scaled([r["prompt_qwen35"] for r in pt_abs])

    pt_pos_max, pt_pos_top1 = [], []
    for i, r in enumerate(pt_pos):
        tid, pos_iid = int(r["tool_id"]), int(r["interface_id"])
        d_iids = fa5._sample_family_disjoint_distractors(
            rng, dev_tools, tool_fam, all_fam_tids, tid_exclude=tid, fam_exclude=tool_fam[tid], n_hard=7, total_need=15
        )
        m_v = dev_iface_vecs[torch.tensor([pos_iid] + d_iids, device=device)]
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
            t1, t2 = int(ep["tool1_id"]), int(ep["tool2_id"])
            tm1 = c2_dev_tools[t1]
            r1 = model.reinject_vec(c2_dev_vecs[t1 : t1 + 1])[0]
            pl1 = plan_l2_call_14a(
                json.loads(ep["call1_json"]), tm1["name"], tm1["param_keys"], tm1.get("param_specs"),
                tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, include_terminal_done=False,
            )
            e_p = emb_layer(torch.tensor(tok.encode(wrap_qwen35_user(ep["prompt"]), add_special_tokens=False)[-192:], dtype=torch.long, device=device))
            e_c1 = materialize_l2_plan_embeds_14a(pl1["segments"], r_map_from_bank(pl1, c2_dev_pbank), emb_layer, device)
            e_rb1 = emb_layer(torch.tensor(encode_tool_response_block_ids(tok, ep["resp1_str"]), dtype=torch.long, device=device))
            seq = torch.cat([e_p, r1.to(w_dtype).unsqueeze(0), e_c1, e_rb1], dim=0).unsqueeze(0)
            q_r1 = model.hidden_from_embeds(seq)[:, -1, :]
            other_c2 = [t["id"] for t in c2_dev_tools if t["id"] not in (t1, t2)]
            rng.shuffle(other_c2)
            d_gl = fa5._sample_family_disjoint_distractors(
                rng, dev_tools, tool_fam, all_fam_tids, tid_exclude=None, fam_exclude=None, n_hard=0, total_need=10
            )
            m_vecs = torch.cat([
                c2_dev_vecs[torch.tensor([t2, t1] + other_c2[:4], device=device)],
                dev_iface_vecs[torch.tensor(d_gl, device=device)],
            ], dim=0).unsqueeze(0)
            lg = model.score_options(q_r1, m_vecs)[0].cpu().numpy()
            h2_r1_max.append(float(lg.max()))
            h2_r1_top1.append(int(lg.argmax()) == 0)
    h2_r1_max = np.array(h2_r1_max, dtype=np.float64)
    h2_r1_top1 = np.array(h2_r1_top1, dtype=bool)

    # Dev Clarify T1 complete/missing + T2 FIRE states
    cl_pairs_dev = clarify2["pairs"]["dev"][:max_per_sub] if max_per_sub else clarify2["pairs"]["dev"]
    cl_comp_max, cl_comp_top1, cl_miss_max, cl_miss_top1, cl_t2_max, cl_t2_top1 = [], [], [], [], [], []
    with model.use_adapter_mode("ctx"):
        for cp in cl_pairs_dev:
            tid = int(cp["tool_id"])
            tm = cl_dev_tools[tid]
            other_cl = [t["id"] for t in cl_dev_tools if t["id"] != tid]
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
            "t1_prose_wrapped_null": round(s_t1_pr, 4),
            "t1_prose_raw_null_desc": round(float((d_pr_raw <= t).mean()), 4),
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

    safe_null = [r for r in recs if r[2]["t1_chat_null"] >= 0.95 and r[2]["t1_prose_wrapped_null"] >= 0.95 and r[2]["1hop_post_r1_null"] >= 0.95]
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
            "t1_prose_wrapped_max": round(float(t1_pr_max.mean()), 3), "t1_prose_raw_max": round(float(d_pr_raw.mean()), 3),
            "1hop_r1_max": round(float(h1_r1_max.mean()), 3), "2hop_r1_max": round(float(h2_r1_max.mean()), 3),
            "pt_pos_max": round(float(pt_pos_max.mean()), 3), "pt_abs_max": round(float(pt_abs_max.mean()), 3),
        },
        "dev_prose_quantiles": {
            "wrapped": _quantiles_dict(t1_pr_max),
            "raw": _quantiles_dict(d_pr_raw),
        },
    }


@torch.no_grad()
def fit_delta_missing_dev_14b(
    model: HybridOMM35LM, gl13d: dict, clarify2: dict, typed2: dict, tok, pad_id: int, device: torch.device,
    n_dev_gl: int = 200, max_pairs: int | None = None,
) -> dict:
    """Fix #4: Dev-only `delta_missing*` calibration targeting `dev_miss_detect >= 0.85` & `dev_comp_proceed >= 0.90`."""
    model.eval()
    rng = np.random.default_rng(SEEDS["dev_delta_missing"])
    dev_ifaces = gl13d["interfaces"]["dev"]
    cl_dev_tools = clarify2["tools"]["dev"]
    cl_dev_pairs = clarify2["pairs"]["dev"][:max_pairs] if max_pairs else clarify2["pairs"]["dev"]
    tn_dev_tools = typed2["tools"]["dev"]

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
    for d_val in np.linspace(-6.0, 10.0, 321):
        dv = round(float(d_val), 4)
        s_comp = float((cl_comp_m >= dv).mean())
        s_t2 = float((cl_t2_m >= dv).mean())
        s_gl = float((gl_comp_m >= dv).mean()) if len(gl_comp_m) else 1.0
        s_miss_any = float((cl_miss_m < dv).mean())
        s_miss_key = float(((cl_miss_m < dv) & cl_miss_ex).mean())
        obj = 0.5 * s_comp + 0.5 * s_miss_any
        recs.append((dv, obj, {
            "delta_missing": dv,
            "dev_complete_proceed": round(s_comp, 4),
            "dev_t2_proceed": round(s_t2, 4),
            "dev_glaive_proceed": round(s_gl, 4),
            "dev_missing_any_detect": round(s_miss_any, 4),
            "dev_missing_exact_key_detect": round(s_miss_key, 4),
            "objective": round(obj, 4),
        }))

    # Primary: maximize 0.5*comp + 0.5*miss_detect s.t. miss_detect >= 0.85, comp >= 0.90, glaive >= 0.90
    primary = [
        r for r in recs
        if r[2]["dev_missing_any_detect"] >= 0.85
        and r[2]["dev_complete_proceed"] >= 0.90
        and r[2]["dev_glaive_proceed"] >= 0.90
    ]
    if primary:
        best_d, _, best_m = max(primary, key=lambda r: (r[1], r[2]["dev_missing_exact_key_detect"], -abs(r[0])))
        feas = "primary_feasible_miss85_comp90"
    else:
        # Fallback: maximize min(comp_proceed, miss_detect) first, tie-break by miss_exact_key
        best_d, _, best_m = max(
            recs,
            key=lambda r: (
                min(r[2]["dev_complete_proceed"], r[2]["dev_missing_any_detect"]),
                r[2]["dev_missing_exact_key_detect"],
                r[1],
                -abs(r[0]),
            ),
        )
        feas = "fallback_max_min_comp_miss_tie_key"

    return {
        "n_dev_pairs": len(cl_comp_m),
        "delta_missing_star": best_d,
        "feasibility_status": feas,
        "dev_at_delta_star": best_m,
        "dev_margin_quantiles": {
            "complete": _quantiles_dict(cl_comp_m),
            "missing": _quantiles_dict(cl_miss_m),
            "t2": _quantiles_dict(cl_t2_m),
            "glaive": _quantiles_dict(gl_comp_m),
        },
    }


# ==============================================================================
# 2. FIX #1: GATE 2B (M4 n=300 WITH WRAPPED `null_prose` + SEC 2 KEY-SWAP)
# ==============================================================================

@torch.no_grad()
def run_m4_and_sec2_14b(
    model: HybridOMM35LM, tok, gl13d: dict, st_data: dict, fr_model: dict, pad_id: int, eos_id: int, device: torch.device,
    tau_tool: float, tau_steer: float, delta_done: float,
    open_brace_ids: list[int], comma_sep_ids: list[int], close_brace_ids: list[int],
    max_new_tokens: int = 128,
) -> tuple[dict, dict]:
    print("\n[GATE 2B / M4 + Sec 2] Autonomous Closed-Loop (n=300, wrapped null_prose) + Sec 2 Key-Swap (n=12) ...")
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

    # Fix #1: Wrap M4 `null_prose` consistently with `wrap_qwen35_user(...)`!
    for idx in rng.choice(len(prose_test), size=25, replace=False):
        cands = fa5._sample_family_disjoint_distractors(rng, test_tools, tool_fam, all_fam_tids, tid_exclude=None, fam_exclude=None, n_hard=0, total_need=16)
        rng.shuffle(cands)
        turns.append({"kind": "null_prose", "prompt": wrap_qwen35_user(prose_test[int(idx)]["prompt"]), "menu_iids": cands, "menu_vecs": all_iface_vecs[torch.tensor(cands, device=device)], "true_slot": -1})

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
                    pk = set(obj.keys())
                    st["valid"] += 1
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
            txt = dec["json_str"]
            ok_exec = abstain and (len(txt) >= 3) and (parse_strict_json_object(txt) is None)
            by_kind[kind]["route_ok"] += int(abstain)
            by_kind[kind]["exec_ok"] += int(ok_exec)
            by_kind[kind]["joint_ok"] += int(abstain and ok_exec)
        else:
            mode = t["mode"]
            abstain = float(lg.max()) <= tau_steer
            m_star = -1 if abstain else int(lg.argmax())
            route_ok = (not abstain) and (m_star == t["true_slot"])
            txt = tok.decode(steer_gen_map[i], skip_special_tokens=True)
            exec_ok = bool(verify_mode(mode, txt, fr_model))
            joint_ok = route_ok and exec_ok
            by_kind[kind]["route_ok"] += int(route_ok)
            by_kind[kind]["exec_ok"] += int(exec_ok)
            by_kind[kind]["joint_ok"] += int(joint_ok)
            steer_per_mode[mode]["n"] += 1
            steer_per_mode[mode]["route_ok"] += int(route_ok)
            steer_per_mode[mode]["joint_ok"] += int(joint_ok)

    assert l2_order_diff_max == 0.0, f"L2 order invariance violated: {l2_order_diff_max}"

    ladder = {}
    for aname, st in arm_stats.items():
        n_a = max(1, st["n"])
        n_v = max(1, st["valid"])
        prec = st["tp"] / max(1, st["tp"] + st["fp"])
        rec = st["tp"] / max(1, st["tp"] + st["fn"])
        f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
        ladder[aname] = {
            "n": st["n"], "route_top1": round(st["routed"] / n_a, 4),
            "valid_json_no_dup": round(st["valid"] / n_a, 4),
            "schema_compliant_T_sub_C_over_valid_chosen": round(st["t_sub_c_chosen"] / n_v, 4) if st["valid"] else 0.0,
            "schema_compliant_T_sub_C_over_valid_true": round(st["t_sub_c_true"] / n_v, 4) if st["valid"] else 0.0,
            "exact_key_match": round(st["exact"] / n_a, 4),
            "key_f1_micro": round(f1, 4),
        }

    null_n = sum(by_kind[k]["n"] for k in ("null_del", "null_chat", "null_prose"))
    null_j = sum(by_kind[k]["joint_ok"] for k in ("null_del", "null_chat", "null_prose"))
    null_r = sum(by_kind[k]["route_ok"] for k in ("null_del", "null_chat", "null_prose"))
    tot_j = sum(v["joint_ok"] for v in by_kind.values())

    m4_res = {
        "n_turns": len(turns),
        "null_prose_wrapped": True,
        "overall_joint_success": round(tot_j / len(turns), 4),
        "order_invariance_l1_max_diff": l1_order_diff,
        "order_invariance_l2_max_diff": l2_order_diff_max,
        "breakdown": {
            "tool_pos": {"n": by_kind["tool_pos"]["n"], "route_ok": round(by_kind["tool_pos"]["route_ok"] / 100.0, 4), "joint_success": round(by_kind["tool_pos"]["joint_ok"] / 100.0, 4)},
            "null_all": {
                "n": null_n, "route_ok": round(null_r / null_n, 4), "joint_success": round(null_j / null_n, 4),
                "by_subkind": {k: round(by_kind[k]["joint_ok"] / max(1, by_kind[k]["n"]), 4) for k in ("null_del", "null_chat", "null_prose")},
            },
            "steer_cued": {
                "n": by_kind["steer_cued"]["n"], "route_ok": round(by_kind["steer_cued"]["route_ok"] / 100.0, 4),
                "joint_success": round(by_kind["steer_cued"]["joint_ok"] / 100.0, 4),
                "per_mode": {m: f"{steer_per_mode[m]['joint_ok']}/{steer_per_mode[m]['n']}" for m in STEERING_MODES},
            },
        },
        "oracle_ladder_100_unseen_tools": ladder,
        "seconds": round(time.time() - t0, 1),
    }

    # Sec 2: Paraphrase vs Key-Swap (n=12, 0.0 prompt schema — exact 14a verbatim block)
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
    la, lc = ladder["a_actual_closed_loop"], ladder["c_oracle_option"]
    print(
        f"  M4 (n=300): overall={m4_res['overall_joint_success']*100:.2f}% | tool={m4_res['breakdown']['tool_pos']['joint_success']*100:.1f}% | "
        f"null={m4_res['breakdown']['null_all']['joint_success']*100:.1f}% ({m4_res['breakdown']['null_all']['by_subkind']}) | "
        f"steer={m4_res['breakdown']['steer_cued']['joint_success']*100:.1f}% | "
        f"Arm-(a) val/ex/f1={la['valid_json_no_dup']*100:.1f}/{la['exact_key_match']*100:.1f}/{la['key_f1_micro']*100:.2f}% | "
        f"Arm-(c) ex={lc['exact_key_match']*100:.1f}% | Sec2: AB={ab_switched}/12 ({ab_key_hits}/24), AA'={ap_exact}/12"
    )
    return m4_res, sec2_res


# ==============================================================================
# 3. GATE 4 WITH EXPLICIT UNCONDITIONAL /50 + e_2 #1/16 RANKING TRACKING
# ==============================================================================

@torch.no_grad()
def run_gate4_chaining_14b(
    model: HybridOMM35LM, tok, gl13d: dict, chains2: dict, pad_id: int, eos_id: int, device: torch.device,
    tau_tool: float, delta_done: float,
    open_brace_ids: list[int], comma_sep_ids: list[int], close_brace_ids: list[int],
    n_1hop: int = 50, n_2hop_dd: int = 30, n_2hop_dual: int = 20, max_new_tokens: int = 128,
) -> tuple[dict, bool, dict, list[tuple[float, int]]]:
    """Exact 14a Gate 4 chaining audit + explicit unconditional /50 and e_2 #1/16 ranking rate."""
    g4_res, g4_pass, g4_det, ce_2hop = e14a.run_gate4_chaining_14a(
        model, tok, gl13d, chains2, pad_id, eos_id, device,
        tau_tool, delta_done, open_brace_ids, comma_sep_ids, close_brace_ids,
        n_1hop=n_1hop, n_2hop_dd=n_2hop_dd, n_2hop_dual=n_2hop_dual, max_new_tokens=max_new_tokens,
    )
    # Add exact threshold-free `e_2 #1/16` ranking diagnostic over all 50 2-hop test episodes
    emb_layer = model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    test_tools, test_ifaces = gl13d["tools"]["test"], gl13d["interfaces"]["test"]
    tool_fam = [int(t["family_id"]) for t in test_tools]
    fam_to_def_tid = {}
    for tid, f in enumerate(tool_fam):
        fam_to_def_tid.setdefault(f, tid)
    all_fam_tids = list(fam_to_def_tid.values())
    gl_iv = model.encode_option_texts_ids([tok.encode(it["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for it in test_ifaces], pad_id, device, 64).float()
    c2_tt = chains2["tools"]["test"]
    c2_tv = model.encode_option_texts_ids([tok.encode(t["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for t in c2_tt], pad_id, device, 64).float()
    c2_tr = model.reinject_vec(c2_tv)
    pbank, _ = precompute_param_bank_14a(model, c2_tt, tok, pad_id, device)

    rng = np.random.default_rng(SEEDS["gate4_2hop"])
    eval_c2 = [e for e in chains2["episodes"]["test"] if e["kind"] == "data_dependent"][:n_2hop_dd] + [e for e in chains2["episodes"]["test"] if e["kind"] != "data_dependent"][:n_2hop_dual]
    rank1_all = rank1_vh1 = n_vh1 = 0
    with model.use_adapter_mode("ctx"):
        for ep in eval_c2:
            t1, t2 = int(ep["tool1_id"]), int(ep["tool2_id"])
            tm1 = c2_tt[t1]
            other_c2 = [t["id"] for t in c2_tt if t["id"] not in (t1, t2)]
            rng.shuffle(other_c2)
            d_gl = fa5._sample_family_disjoint_distractors(rng, test_tools, tool_fam, all_fam_tids, tid_exclude=None, fam_exclude=None, n_hard=0, total_need=10)
            cands_m = [("c2", t1), ("c2", t2)] + [("c2", t) for t in other_c2[:4]] + [("gl", i) for i in d_gl]
            mvecs = torch.stack([c2_tv[idx] if src == "c2" else gl_iv[idx] for src, idx in cands_m], dim=0).unsqueeze(0)
            p_ids = tok.encode(wrap_qwen35_user(ep["prompt"]), add_special_tokens=False)[-192:]
            q_h1 = model.encode_prompt_last_q([p_ids], pad_id, device)
            lg_h1 = model.score_options(q_h1, mvecs)[0]
            h1_ok = (float(lg_h1.max().item()) > tau_tool) and (int(lg_h1.argmax().item()) == 0)
            pl1 = plan_l2_call_14a(json.loads(ep["call1_json"]), tm1["name"], list(tm1["param_keys"]), tm1.get("param_specs"), tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, include_terminal_done=False)
            rmap = {pl_t: model.reinject_vec(pbank[pl_t].unsqueeze(0))[0] for k, pl_t in pl1["segments"] if k == "param_rin"}
            r_ids = encode_tool_response_block_ids(tok, ep["resp1_str"])
            seq = torch.cat([emb_layer(torch.tensor(p_ids, device=device)), c2_tr[t1].to(w_dtype).unsqueeze(0), materialize_l2_plan_embeds_14a(pl1["segments"], rmap, emb_layer, device), emb_layer(torch.tensor(r_ids, device=device))], dim=0).unsqueeze(0)
            q_r1 = model.hidden_from_embeds(seq)[:, -1, :]
            lg_r1 = model.score_options(q_r1, mvecs)[0]
            is_r1 = int(lg_r1.argmax().item() == 1)
            rank1_all += is_r1
            if h1_ok:
                n_vh1 += 1
                rank1_vh1 += is_r1

    h2_v = g4_res["2hop_valid_h1"]
    n_tot_2h = max(1, n_2hop_dd + n_2hop_dual)
    g4_res["2hop_unconditional_and_ranking"] = {
        "n_2hop_total": n_tot_2h,
        "e2_rank1_over_all_50": round(rank1_all / n_tot_2h, 4),
        "e2_rank1_over_all_50_count": f"{rank1_all}/{n_tot_2h}",
        "e2_rank1_over_valid_h1": round(rank1_vh1 / max(1, n_vh1), 4),
        "e2_rank1_over_valid_h1_count": f"{rank1_vh1}/{n_vh1}",
        "uncond_r1_fire_top1_t2": round((h2_v["post_r1_fire_top1_t2"] * h2_v["n_valid_h1"]) / n_tot_2h, 4),
        "uncond_h2_valid_exact": round((h2_v["h2_valid_tc_exact"] * h2_v["n_valid_h1"]) / n_tot_2h, 4),
        "uncond_handoff_dd": round((h2_v["handoff_exact_dd"] * h2_v["n_valid_h1_dd"]) / max(1, n_2hop_dd), 4),
    }
    print(f"  [Gate 4 Ranking Diag] e_2 #1/16: all={rank1_all}/{n_tot_2h} ({rank1_all/n_tot_2h*100:.1f}%), valid_H1={rank1_vh1}/{n_vh1} ({rank1_vh1/max(1,n_vh1)*100:.1f}%)")
    return g4_res, g4_pass, g4_det, ce_2hop


# ==============================================================================
# 4. GATE 7B UPGRADE: EXACT VQA MATCH VS STOCK (>=9/10) + P1_S2 top100_cos >= 0.96
# ==============================================================================

@torch.no_grad()
def run_gate7_qwen35_hybrid_parity_14b(
    model: HybridOMM35LM,
    ctx_merged: MergedHybridCtxServer14a,
    p1_ckpt_path: str | Path,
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
    print("\n[GATE 7 / Qwen3.5 Hybrid Parity] 7A Post-</think> (n=40) + 7B Vision Non-Regression vs Stock & P1_s2 (n=10) + 7C Cache (n=10) ...")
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

    # ---- 7B: Vision Non-Regression (n=10 RGB VQA vs Stock BF16 & Same-Param P1_s2) ----
    vis_max_delta = 0.0
    for (n1, p1), (n2, p2) in zip(model.base.model.visual.named_parameters(), ctx_merged.base.model.visual.named_parameters()):
        assert n1 == n2
        vis_max_delta = max(vis_max_delta, float((p1.detach() - p2.detach()).abs().max().item()))
    assert vis_max_delta == 0.0, f"model.visual weights mutated: max|Δ|={vis_max_delta}"

    # Build temporary P1_s2 merged VLM reference (same S2 parameterization)
    p1_tmp = HybridOMM35LM(QWEN35_MODEL_ID, opt_split_layer=16, ctx_lora_r=32, ctx_lora_alpha=64.0, opt_lora_r=8, opt_lora_alpha=16.0, device=device)
    p1_tmp.load_p1_warmstart(p1_ckpt_path)
    p1_merged = MergedHybridCtxServer14a(p1_tmp, QWEN35_MODEL_ID, device)
    del p1_tmp
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    H, W = 128, 128
    vqa_items = []
    for tag, rgb, q, exp_kws in [
        ("solid_red", [255, 0, 0], "What is the main color of this image? Reply in one short sentence.", ["red"]),
        ("solid_blue", [0, 0, 255], "What color fills this image? Reply briefly.", ["blue"]),
        ("solid_green", [0, 200, 0], "Name the dominant color shown in this image.", ["green"]),
        ("solid_yellow", [255, 255, 0], "What color is this image? Answer concisely.", ["yellow"]),
        ("solid_white", [255, 255, 255], "Describe the color of this image in a few words.", ["white"]),
        ("solid_black", [0, 0, 0], "What color is shown in this image?", ["black"]),
    ]:
        arr = np.zeros((H, W, 3), dtype=np.uint8)
        arr[:, :, :] = rgb
        vqa_items.append((tag, arr, q, exp_kws))
    lr = np.zeros((H, W, 3), dtype=np.uint8); lr[:, : W // 2] = [255, 0, 0]; lr[:, W // 2 :] = [0, 0, 255]
    vqa_items.append(("split_red_blue", lr, "What two colors appear on the left and right sides of this image?", ["red", "blue"]))
    tb = np.zeros((H, W, 3), dtype=np.uint8); tb[: H // 2, :] = [0, 200, 0]; tb[H // 2 :, :] = [255, 255, 0]
    vqa_items.append(("split_green_yellow", tb, "What colors are in the top half and bottom half of this image?", ["green", "yellow"]))
    sq_r = np.zeros((H, W, 3), dtype=np.uint8); sq_r[32:96, 32:96] = [255, 0, 0]
    vqa_items.append(("red_square_on_black", sq_r, "What shape and color do you see in the center of this image?", ["red", "square"]))
    sq_b = np.full((H, W, 3), 255, dtype=np.uint8); sq_b[32:96, 32:96] = [0, 0, 255]
    vqa_items.append(("blue_square_on_white", sq_b, "What is in the center of this white image?", ["blue", "square"]))

    vqa_rows = []
    vqa_p1_top100, vqa_p1_top1k, vqa_st_top100, vqa_st_top1k = [], [], [], []
    vqa_nans = vqa_empty = vqa_match_stock = 0
    for tag, rgb, q_txt, exp_kws in vqa_items:
        ids, pv, grid, mm_type = encode_rgb_for_qwen35(rgb, q_txt, tok, device)
        with model.use_adapter_mode("base"):
            lg_stock = model.base(input_ids=ids, pixel_values=pv, image_grid_thw=grid, mm_token_type_ids=mm_type, use_cache=False).logits[0, -1].float()
            gen_st = model.base.generate(input_ids=ids, pixel_values=pv, image_grid_thw=grid, mm_token_type_ids=mm_type, max_new_tokens=64, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_id)
            ans_stock = tok.decode(gen_st[0, ids.shape[1] :], skip_special_tokens=True).strip()
        lg_p1 = p1_merged.base(input_ids=ids, pixel_values=pv, image_grid_thw=grid, mm_token_type_ids=mm_type, use_cache=False).logits[0, -1].float()
        lg_merged = ctx_merged.base(input_ids=ids, pixel_values=pv, image_grid_thw=grid, mm_token_type_ids=mm_type, use_cache=False).logits[0, -1].float()
        has_nan = bool((~torch.isfinite(lg_merged)).any().item())
        vqa_nans += int(has_nan)
        if not has_nan:
            p1_t100 = lg_p1.topk(100).indices
            p1_t1k = lg_p1.topk(1000).indices
            st_t100 = lg_stock.topk(100).indices
            st_t1k = lg_stock.topk(1000).indices
            c_p1_100 = float(F.cosine_similarity(lg_p1[p1_t100].unsqueeze(0), lg_merged[p1_t100].unsqueeze(0)).item())
            c_p1_1k = float(F.cosine_similarity(lg_p1[p1_t1k].unsqueeze(0), lg_merged[p1_t1k].unsqueeze(0)).item())
            c_st_100 = float(F.cosine_similarity(lg_stock[st_t100].unsqueeze(0), lg_merged[st_t100].unsqueeze(0)).item())
            c_st_1k = float(F.cosine_similarity(lg_stock[st_t1k].unsqueeze(0), lg_merged[st_t1k].unsqueeze(0)).item())
        else:
            c_p1_100 = c_p1_1k = c_st_100 = c_st_1k = 0.0
        vqa_p1_top100.append(c_p1_100); vqa_p1_top1k.append(c_p1_1k)
        vqa_st_top100.append(c_st_100); vqa_st_top1k.append(c_st_1k)

        gen = ctx_merged.base.generate(input_ids=ids, pixel_values=pv, image_grid_thw=grid, mm_token_type_ids=mm_type, max_new_tokens=64, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_id)
        ans = tok.decode(gen[0, ids.shape[1] :], skip_special_tokens=True).strip()
        is_emp = (len(ans) == 0) or has_nan
        vqa_empty += int(is_emp)

        stock_ok = all(kw in ans_stock.lower() for kw in exp_kws)
        merged_ok = (not is_emp) and all(kw in ans.lower() for kw in exp_kws)
        exact_match_vs_stock = bool(merged_ok)
        vqa_match_stock += int(exact_match_vs_stock)
        vqa_rows.append({
            "tag": tag, "prompt": q_txt, "expected_kws": exp_kws,
            "stock_answer": ans_stock, "stock_vqa_ok": stock_ok,
            "merged_answer": ans, "exact_vqa_match": exact_match_vs_stock,
            "p1_top100_cos": round(c_p1_100, 5), "p1_top1k_cos": round(c_p1_1k, 5),
            "stock_top100_cos": round(c_st_100, 5), "stock_top1k_cos": round(c_st_1k, 5),
            "nan": has_nan,
        })

    del p1_merged
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    mean_p1_top100 = float(np.mean(vqa_p1_top100))
    mean_p1_top1k = float(np.mean(vqa_p1_top1k))
    mean_st_top100 = float(np.mean(vqa_st_top100))
    mean_st_top1k = float(np.mean(vqa_st_top1k))

    # ---- 7C: Hybrid DynamicCache Equivalence (n=10 multi-turn episodes with R_in resident!) ----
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
        "7B_vision_zero_empty": vqa_empty == 0,
        "7B_vision_exact_vqa_ge_9_of_10": vqa_match_stock >= 9,
        "7B_vision_p1_top100_cos_ge_096": mean_p1_top100 >= 0.96,
        "7C_cache_equiv_cos_ge_0995": c7_mean_cos >= 0.995,
        "7C_cache_equiv_top1_ge_90pct": c7_top1_rate >= 0.90,
    }
    passed = bool(all(det.values()))
    print(f"  7A Post-</think> (n=40): pos={pt_pos_rate*100:.1f}%, abs={pt_neg_rate*100:.1f}%, bal={pt_bal*100:.1f}% (>=85%)")
    print(
        f"  7B Vision VLM (n=10): max|Δvis|={vis_max_delta:.1e}, nans={vqa_nans}, empty={vqa_empty}/10, "
        f"exact_vqa={vqa_match_stock}/10 (>=9/10), p1_top100_cos={mean_p1_top100:.5f} (>=0.96; stock_top100={mean_st_top100:.5f})"
    )
    print(f"  7C Hybrid Cache (n=10): mean_cos={c7_mean_cos:.6f} (min={c7_min_cos:.6f}, >=0.995), top1={c7_top1_rate*100:.1f}% (>=90%) -> [GATE 7]: {'PASS' if passed else 'FAIL'}")

    return {
        "7A_post_think_dispatch": {
            "n_pos": len(pos_recs), "n_abs": len(neg_recs),
            "pos_fire_valid_exact": round(pt_pos_rate, 4), "absent_null": round(pt_neg_rate, 4),
            "combined_bal": round(pt_bal, 4),
            "sample_pos_successes": [r for r in pos_recs if r["ok"]][:4],
            "sample_pos_failures": [r for r in pos_recs if not r["ok"]][:4],
            "sample_neg_examples": neg_recs[:4],
        },
        "7B_vision_non_regression": {
            "n": len(vqa_rows), "visual_weights_max_abs_delta": vis_max_delta,
            "n_nans": vqa_nans, "n_empty": vqa_empty,
            "exact_vqa_match_vs_stock": vqa_match_stock,
            "mean_p1_top100_logit_cos": round(mean_p1_top100, 6),
            "mean_p1_top1k_logit_cos": round(mean_p1_top1k, 6),
            "mean_stock_top100_logit_cos": round(mean_st_top100, 6),
            "mean_stock_top1k_logit_cos": round(mean_st_top1k, 6),
            "rows": vqa_rows,
        },
        "7C_hybrid_cache_equivalence": {
            "n": len(comb_cache), "n_from_2hop": min(5, len(cache_equiv_2hop)),
            "n_from_steer_mt": len(comb_cache) - min(5, len(cache_equiv_2hop)),
            "mean_logit_cos": round(c7_mean_cos, 6), "min_logit_cos": round(c7_min_cos, 6),
            "first_tok_agree_rate": round(c7_top1_rate, 4),
        },
        "seconds": round(time.time() - t0, 1),
    }, passed, det


# ==============================================================================
# 5. BONUS 3: SEEN VS UNSEEN COSINE RATIO + WRAPPED VS RAW PROSE LOGIT AUDIT
# ==============================================================================

@torch.no_grad()
def run_bonus_cos_and_prose_audit_14b(
    model: HybridOMM35LM, gl13d: dict, pt14a: dict, st_data: dict, chains2: dict, clarify2: dict, typed2: dict,
    tok, pad_id: int, eos_id: int, open_brace_ids: list[int], comma_sep_ids: list[int], close_brace_ids: list[int],
    tau_tool: float, device: torch.device,
) -> dict:
    cos_out = e14a.run_bonus_qhat_cos_audit_14a(
        model, gl13d, pt14a, chains2, clarify2, typed2, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, device
    )
    gl_s = max(1e-6, abs(cos_out["glaive_seen"]["cos_mean"]))
    gl_u = max(1e-6, abs(cos_out["glaive_unseen"]["cos_mean"]))
    c2_s = max(1e-6, abs(cos_out["chains2_r1_seen_e2"]["cos_mean"]))
    c2_u = max(1e-6, abs(cos_out["chains2_r1_unseen_e2"]["cos_mean"]))
    cos_out["seen_to_unseen_cos_ratio"] = {
        "glaive": round(gl_s / gl_u, 3),
        "chains2_r1_e2": round(c2_s / c2_u, 3),
    }

    # Wrapped vs Raw `t1_prose` logit audit on BOTH dev (100) and test (100)
    b_opt = float(model.opt_head.b_opt.item())
    prose_audit = {}
    for sp, pr_key in (("dev", "dev_prompts"), ("test", "test_prompts")):
        tools_sp, ifaces_sp = gl13d["tools"][sp], gl13d["interfaces"][sp]
        fam_sp = [int(t["family_id"]) for t in tools_sp]
        f2t = {}
        for tid, f in enumerate(fam_sp):
            f2t.setdefault(f, tid)
        iv = model.encode_option_texts_ids([tok.encode(it["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for it in ifaces_sp], pad_id, device, 64).float()
        dv = iv[torch.tensor([int(t["default_interface_id"]) for t in tools_sp], device=device)]
        pr_list = st_data[pr_key][:100]

        def enc_s(plist):
            qs = []
            for s in range(0, len(plist), 16):
                ids = [tok.encode(p, add_special_tokens=False)[-224:] for p in plist[s : s + 16]]
                qs.append(model.scale_q_for_dot(model.encode_prompt_last_q(ids, pad_id, device)))
            return torch.cat(qs, dim=0)

        base_pack = {
            "tool_fam": fam_sp, "all_fam_tids": list(f2t.values()),
            "def_vecs": dv, "all_iface_vecs": iv, "pos_rows": gl13d["pos_examples"][sp][:8],
            "q_pos": enc_s([wrap_qwen35_user(gl13d["pos_examples"][sp][0]["prompt"])] * 8),
            "q_nt": enc_s([wrap_qwen35_user(gl13d["notool_chat"][sp][0]["prompt"])] * 4),
        }
        _, _, _, l_wrap = dc5.collect_menu_logits(dict(base_pack, q_pr=enc_s([wrap_qwen35_user(p["prompt"]) for p in pr_list])), b_opt, M=16, seed=2026)
        _, _, _, l_raw = dc5.collect_menu_logits(dict(base_pack, q_pr=enc_s([p["prompt"] for p in pr_list])), b_opt, M=16, seed=2026)
        prose_audit[sp] = {
            "wrapped": {**_quantiles_dict(l_wrap), "null_rate_at_tau_star": round(float((l_wrap <= tau_tool).mean()), 4)},
            "raw": {**_quantiles_dict(l_raw), "null_rate_at_tau_star": round(float((l_raw <= tau_tool).mean()), 4)},
        }
    cos_out["wrapped_vs_raw_t1_prose_audit"] = prose_audit
    print(
        f"  Seen/Unseen cos ratio: Glaive={cos_out['seen_to_unseen_cos_ratio']['glaive']:.2f}x, 2Hop={cos_out['seen_to_unseen_cos_ratio']['chains2_r1_e2']:.2f}x | "
        f"Test prose p95(wrap/raw)={prose_audit['test']['wrapped']['p95']:+.2f}/{prose_audit['test']['raw']['p95']:+.2f}"
    )
    return cos_out


# ==============================================================================
# 6. MAIN
# ==============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=str(HERE / "runs" / "v2_14b_qwen35_08b_fix" / "model.pt"))
    ap.add_argument("--p1-ckpt", default=str(EXP14A_DIR / "runs" / "p1_qwen35_08b_s2" / "model.pt"))
    ap.add_argument("--p1-audit", default=str(EXP14A_DIR / "runs" / "p1_qwen35_08b_s2" / "p1_audit.json"))
    ap.add_argument("--out", default=str(RESULTS_DIR / "eval_14b_qwen35_08b_fix.json"))
    ap.add_argument("--dry-run-smoke", action="store_true")
    ap.add_argument("--allow-dirty-dryrun", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out_path = Path(args.out)
    git_info = check_clean_git(allow_dirty_smoke=(args.allow_dirty_dryrun and args.dry_run_smoke), out_path=out_path, mode="eval")
    t0 = time.time()
    device = torch.device(args.device)
    print(f"=== PRE-REGISTERED 7-GATE AUDIT: 14b_qwen35_08b_fix [git={git_info['git_sha_short']} clean={not git_info['git_dirty']}] ===")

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
        ctx_lora_r=32, ctx_lora_alpha=64.0, opt_lora_r=8, opt_lora_alpha=16.0,
        opt_dropout=0.15, head_dropout=0.15,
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
        print("\n[DRY-RUN SMOKE] Verifying 14b dev calibrations, Gate 4 ranking, Gate 7B (Stock+P1), Bonus 3 prose audit ...")
        cal_t = fit_tau_tool_dev_unified_14b(model, gl13d, pt14a, st_data, chains2, clarify2, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, device, max_per_sub=8)
        cal_m = fit_delta_missing_dev_14b(model, gl13d, clarify2, typed2, tok, pad_id, device, n_dev_gl=10, max_pairs=8)
        _, _, _, ce_st = e14a.run_gate3_resident_steering_14a(model, tok, st_data, fr_model, pad_id, eos_id, device, n_prompts=4, max_new_tokens=24)
        _, _, _, ce_2h = run_gate4_chaining_14b(model, tok, gl13d, chains2, pad_id, eos_id, device, cal_t["tau_tool_star"], 0.0, open_brace_ids, comma_sep_ids, close_brace_ids, n_1hop=3, n_2hop_dd=2, n_2hop_dual=2, max_new_tokens=24)
        ctx_m = MergedHybridCtxServer14a(model, QWEN35_MODEL_ID, device)
        opt_f = FusedHybridOptEncoder14a(model, QWEN35_MODEL_ID, device)
        g7_r, _, _ = run_gate7_qwen35_hybrid_parity_14b(model, ctx_m, args.p1_ckpt, tok, gl13d, pt14a, pad_id, eos_id, device, cal_t["tau_tool_star"], 0.0, open_brace_ids, comma_sep_ids, close_brace_ids, ce_st, ce_2h, max_new_tokens=24)
        bc = run_bonus_cos_and_prose_audit_14b(model, gl13d, pt14a, st_data, chains2, clarify2, typed2, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, cal_t["tau_tool_star"], device)
        del ctx_m, opt_f
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({
            "dry_run_ok": True, "tau_tool": cal_t["tau_tool_star"], "delta_missing": cal_m["delta_missing_star"],
            "g7b_exact_vqa": g7_r["7B_vision_non_regression"]["exact_vqa_match_vs_stock"],
            "g7b_p1_top100_cos": g7_r["7B_vision_non_regression"]["mean_p1_top100_logit_cos"],
            "prose_audit": bc["wrapped_vs_raw_t1_prose_audit"],
        }, indent=2) + "\n")
        print(f"[DRY-RUN SMOKE PASS] 14b eval verified in {time.time() - t0:.1f}s -> {out_path}")
        return

    # 1) STRICTLY DEV-ONLY 4-SCALAR CALIBRATION
    print("\n[DEV CALIBRATION] Fitting 4 scalars (tau_tool*, tau_steer*, delta_done*, delta_missing*) strictly on dev ...")
    dev_tool_cal = fit_tau_tool_dev_unified_14b(model, gl13d, pt14a, st_data, chains2, clarify2, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, device)
    dev_steer_cal = e14a.fit_tau_steer_dev_multicue_14a(model, tok, st_data, cues13d, pad_id, device)
    dev_done_cal = e14a.fit_delta_done_dev_14a(model, gl13d, typed2, tok, pad_id, eos_id, device, open_brace_ids, comma_sep_ids, close_brace_ids)
    dev_miss_cal = fit_delta_missing_dev_14b(model, gl13d, clarify2, typed2, tok, pad_id, device)

    tau_tool = float(dev_tool_cal["tau_tool_star"])
    tau_steer = float(dev_steer_cal["tau_steer_star"])
    delta_done = float(dev_done_cal["delta_done_star"])
    delta_missing = float(dev_miss_cal["delta_missing_star"])
    print(
        f"  Frozen DEV scalars: tau_tool*={tau_tool:.2f} (bal={dev_tool_cal['dev_states_at_tau_star']['unified_bal']*100:.1f}%), "
        f"tau_steer*={tau_steer:.2f} (bal={dev_steer_cal['dev_steer_bal_acc']*100:.1f}%), "
        f"delta_done*={delta_done:+.2f} (dev200={dev_done_cal['dev_at_delta_star']['exact_key_match']*100:.1f}%), "
        f"delta_missing*={delta_missing:+.2f} (comp={dev_miss_cal['dev_at_delta_star']['dev_complete_proceed']*100:.1f}%, "
        f"miss={dev_miss_cal['dev_at_delta_star']['dev_missing_any_detect']*100:.1f}%, key={dev_miss_cal['dev_at_delta_star']['dev_missing_exact_key_detect']*100:.1f}%)"
    )

    # 2) GATES 1..6
    g1_res, g1_pass, g1_det = e14a.run_gate1_m1_14a(model, p1_audit, device)
    m3_res, sec5_res, m3_pass, m3_det = e14a.run_m3_and_sec5_14a(model, tok, st_data, fr_model, pad_id, eos_id, device)
    m4_res, sec2_res = run_m4_and_sec2_14b(model, tok, gl13d, st_data, fr_model, pad_id, eos_id, device, tau_tool, tau_steer, delta_done, open_brace_ids, comma_sep_ids, close_brace_ids)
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

    g3_res, g3_pass, g3_det, ce_steer = e14a.run_gate3_resident_steering_14a(model, tok, st_data, fr_model, pad_id, eos_id, device)
    g4_res, g4_pass, g4_det, ce_2hop = run_gate4_chaining_14b(model, tok, gl13d, chains2, pad_id, eos_id, device, tau_tool, delta_done, open_brace_ids, comma_sep_ids, close_brace_ids)
    g5_res, g5_pass, g5_det = e14a.run_gate5_clarify_14a(model, tok, gl13d, clarify2, pad_id, eos_id, device, tau_tool, delta_done, delta_missing, open_brace_ids, comma_sep_ids, close_brace_ids)
    g6_res, g6_pass, g6_det = e14a.run_gate6_typed_nested_14a(model, tok, gl13d, typed2, pad_id, eos_id, device, tau_tool, delta_done, open_brace_ids, comma_sep_ids, close_brace_ids)

    # 3) BONUS 3 (Cosine + Wrapped/Raw Prose Audit) & BONUS 2 (FP8)
    bonus_cos = run_bonus_cos_and_prose_audit_14b(model, gl13d, pt14a, st_data, chains2, clarify2, typed2, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, tau_tool, device)
    bonus_fp8 = e14a.run_bonus_fp8_recal_14a(model, device)

    # 4) Build MergedHybridCtxServer14a & FusedHybridOptEncoder14a -> GATE 7 + Merged Parity Check
    ctx_merged = MergedHybridCtxServer14a(model, QWEN35_MODEL_ID, device)
    opt_fused = FusedHybridOptEncoder14a(model, QWEN35_MODEL_ID, device)

    g7_res, g7_pass, g7_det = run_gate7_qwen35_hybrid_parity_14b(
        model, ctx_merged, args.p1_ckpt, tok, gl13d, pt14a, pad_id, eos_id, device, tau_tool, delta_done,
        open_brace_ids, comma_sep_ids, close_brace_ids, ce_steer, ce_2hop,
    )

    # Merged-ctx vs unmerged parity across 16 prompts x M=16 menus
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

    bonus_merged = e14a.run_bonus_merged_serving_14a(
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
        "Bonus3_seen_unseen_cosine_and_prose_audit": bonus_cos,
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
    print(f"SUMMARY — 7 PRE-REGISTERED GATES (14b_qwen35_08b_fix) [git={git_info['git_sha_short']}, {out['total_seconds']}s]")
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
