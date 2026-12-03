#!/usr/bin/env python3
"""Pre-registered Experiment 13d_v2_agentic_fix (OMM v2 Work Order 2b):
Full 6-Gate Evaluation Suite + Descriptive Bonus Diagnostics for v2_13d_agentic_fix/model.pt.

Eval-only (zero training). Strictly asserts `git status --porcelain == ""` at startup,
fits FOUR unified scalars `(tau_tool*, tau_steer*, delta_done*, delta_missing*)` STRICTLY on
dev splits (zero test access, zero turn-number or hop-number threshold hacks), freezes them,
evaluates held-out test ONCE on the exact verbatim 13c test sets, and stamps `git_sha` + RNG
seeds into `experiments/13d_v2_agentic_fix/results/eval_13d_v2_agentic_fix.json`.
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
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EXP11B_DIR = REPO_ROOT / "experiments" / "11b_pretrained_s2"
EXP12A_DIR = REPO_ROOT / "experiments" / "12a_unified_loop"
EXP12F_DIR = REPO_ROOT / "experiments" / "12f_v1_1_fixes"
EXP13A_DIR = REPO_ROOT / "experiments" / "13a_v2_multiturn_l2"
EXP13C_DIR = REPO_ROOT / "experiments" / "13c_v2_agentic_loop"
RESULTS_DIR = HERE / "results"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXP13C_DIR))
sys.path.insert(0, str(EXP13A_DIR))
sys.path.insert(0, str(EXP12F_DIR))

from common import MODEL_ID, print  # noqa: E402
import eval_12f_v5_merged_ctx_latency as m3a  # noqa: E402
import eval_12f_v5_full_audit as fa5  # noqa: E402
import eval_12f_v5_dev_cal as dc5  # noqa: E402
import eval_12f_v5_sec468_closure as s468  # noqa: E402
import eval_13a_v2_multiturn_l2 as e13a  # noqa: E402
import eval_13b_quant_check as e13b  # noqa: E402
import eval_13c_v2_agentic_loop as e13c  # noqa: E402
import train_13d_v2_agentic_fix as t13d  # noqa: E402

# Share exact class identity from m3a so FusedOptEncoder / MergedCtxServer13d / QuantizableCtxServer13d
# match DualLoRALinear isinstance checks 100% identically!
FusedOptEncoder = m3a.FusedOptEncoder
MergedCtxServer = m3a.MergedCtxServer
QuantizableCtxServer = e13b.QuantizableCtxServer

rms_norm_q = t13d.rms_norm_q
MENU_SCALE_INIT = t13d.MENU_SCALE_INIT
MENU_SCALE_MIN = t13d.MENU_SCALE_MIN
MENU_SCALE_MAX = t13d.MENU_SCALE_MAX
OPT_MAX_TOK_L1 = t13d.OPT_MAX_TOK_L1
OPT_MAX_TOK_L2 = t13d.OPT_MAX_TOK_L2
format_proceed_opt_13d = t13d.format_proceed_opt_13d
format_missing_opt_13d = t13d.format_missing_opt_13d
format_clarify_cue_13d = t13d.format_clarify_cue_13d
score_l2_completeness_13d = t13d.score_l2_completeness_13d
plan_l2_call_13c = t13d.plan_l2_call_13c
materialize_l2_plan_embeds = t13d.materialize_l2_plan_embeds
decode_level2_kv_13c = t13d.decode_level2_kv_13c
encode_tool_response_block_ids = t13d.encode_tool_response_block_ids

precompute_param_bank_13c = e13c.precompute_param_bank_13c
get_tool_l2_vecs_13c = e13c.get_tool_l2_vecs_13c
parse_strict_json_object = e13c.parse_strict_json_object
parse_tool_json = e13c.parse_tool_json
check_clarifying_question = e13c.check_clarifying_question
_values_match = e13c._values_match

# Preserve 100% identical RNG seeds vs 13c for apples-to-apples held-out test menus & episodes!
SEEDS = {
    **e13c.SEEDS,
    "dev_delta_missing": 2031,
    "gate5_l2_comp_perm": 9003,
    "bonus_qhat_audit": 2032,
}

REF_BASELINES = {
    **e13c.REF_BASELINES,
    "v2_13c_agentic_loop": {
        "m1_wt103_nll": 2.7809,
        "m1_ts_nll": 1.6133,
        "m3_neutral_diag": 0.9283,
        "m3_suffix_total": "12/18",
        "m4_overall_joint": 0.8900,
        "m4_tool_pos_joint": 0.8500,
        "m4_tool_pos_exact_keys": 0.8400,
        "m4_tool_pos_key_f1": 0.9132,
        "m4_null_all_joint": 0.9000,
        "m4_steer_cued_joint": 0.9200,
        "sec2_ab_switched": "12/12",
        "sec2_ap_keyset": "12/12",
        "gate3_empty": 0.0000,
        "gate3_bleed_all": 0.0000,
        "gate4_1hop_grounding": 1.0000,
        "gate4_2hop_r1_fire_top1": 0.1154,
        "gate4_comb_post_r1_bal": 0.5577,
        "gate5_complete_exact": 0.3750,
        "gate5_missing_abstain": 0.8250,
        "gate5_clarify_q": 0.1515,
        "gate5_t2_rec_cond": 0.6061,
        "gate6_arm_a_mock_exec": 0.7333,
        "gate6_arm_c_mock_exec": 0.9833,
        "sec8_merged_m16_e2e_ms": 938.3,
        "sec8_serving_peak_vram_mb": 994.0,
    },
}


# ==============================================================================
# 1. RMS-NORMALIZED EVAL / MERGED / QUANTIZABLE MODEL CLASSES (SHARED m3a BASE)
# ==============================================================================

class UnifiedLoopS2LM13dEval(m3a.UnifiedLoopS2LM):
    """UnifiedLoopS2LM (m3a class identity) with RMS-normalized S2 menu query `q_hat` & `menu_scale`."""

    def __init__(self, *args, menu_scale_init: float = MENU_SCALE_INIT, **kwargs):
        super().__init__(*args, **kwargs)
        self.opt_head.menu_scale = nn.Parameter(
            torch.tensor(float(menu_scale_init), dtype=torch.float32, device=self.opt_head.b_opt.device)
        )

    def effective_menu_scale(self) -> torch.Tensor:
        return self.opt_head.menu_scale.float().clamp(MENU_SCALE_MIN, MENU_SCALE_MAX)

    def scale_q_for_dot(self, q_cut: torch.Tensor) -> torch.Tensor:
        return self.effective_menu_scale() * rms_norm_q(q_cut)

    def score_options(self, q_cut: torch.Tensor, opt_rep: torch.Tensor) -> torch.Tensor:
        return self.effective_menu_scale() * (rms_norm_q(q_cut).unsqueeze(1) * opt_rep.float()).sum(dim=-1) + self.opt_head.b_opt.float()


class MergedCtxServer13d(MergedCtxServer):
    """Merged BF16 ctx-LoRA server matching UnifiedLoopS2LM13dEval RMSNorm option scoring bit-for-bit."""

    def __init__(self, unmerged: UnifiedLoopS2LM13dEval, model_id: str, device: torch.device):
        super().__init__(unmerged, model_id, device)
        self.menu_scale = nn.Parameter(
            unmerged.effective_menu_scale().detach().clone().to(device=device, dtype=torch.float32),
            requires_grad=False,
        )

    def score_options(self, q_cut: torch.Tensor, opt_rep: torch.Tensor) -> torch.Tensor:
        return self.menu_scale.float() * (rms_norm_q(q_cut).unsqueeze(1) * opt_rep.float()).sum(dim=-1) + self.b_opt.float()


class QuantizableCtxServer13d(QuantizableCtxServer):
    """Quantizable BF16/FP8 ctx-LoRA server matching UnifiedLoopS2LM13dEval RMSNorm option scoring."""

    def __init__(self, unmerged: UnifiedLoopS2LM13dEval, model_id: str, device: torch.device):
        super().__init__(unmerged, model_id, device)
        self.menu_scale = nn.Parameter(
            unmerged.effective_menu_scale().detach().clone().to(device=device, dtype=torch.float32),
            requires_grad=False,
        )

    def score_options(self, q_cut: torch.Tensor, opt_rep: torch.Tensor) -> torch.Tensor:
        return self.menu_scale.float() * (rms_norm_q(q_cut).unsqueeze(1) * opt_rep.float()).sum(dim=-1) + self.b_opt.float()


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


@torch.no_grad()
def precompute_completeness_bank_13d(opt_encoder, tools_or_ifaces: list[dict], tok, eos_id: int, device: torch.device) -> dict:
    """Offline-encode `{PROCEED, MISSING(req_k)}` embeddings for a list of tool/interface dicts."""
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
        add(format_proceed_opt_13d(sp["option_text"]), OPT_MAX_TOK_L1)
        pspecs = sp.get("param_specs") or {}
        for k in rks:
            add(format_missing_opt_13d(sp["name"], k, pspecs.get(k)), OPT_MAX_TOK_L2)

    if not uniq_list:
        return {}
    ids = [tok.encode(txt, add_special_tokens=False)[:ml] for txt, ml in uniq_list]
    vecs = opt_encoder.encode_option_texts_ids(ids, eos_id, device, eval_batch_size=128).float()
    return {uniq_list[i][0]: vecs[i] for i in range(len(uniq_list))}


def get_tool_completeness_vecs_13d(tool_or_iface: dict, comp_bank: dict, d: int, device: torch.device):
    """Return `(req_keys, e_proceed, e_missing_opts)` from `comp_bank`."""
    rks = list(tool_or_iface.get("required_keys") or [])
    if not rks:
        return [], None, torch.empty((0, d), dtype=torch.float32, device=device)
    e_proc = comp_bank[format_proceed_opt_13d(tool_or_iface["option_text"])]
    pspecs = tool_or_iface.get("param_specs") or {}
    e_miss = torch.stack([comp_bank[format_missing_opt_13d(tool_or_iface["name"], k, pspecs.get(k))] for k in rks], dim=0)
    return rks, e_proc, e_miss


# ==============================================================================
# 2. UNIFIED DEV-ONLY CALIBRATION (4 SCALARS: tau_tool*, tau_steer*, delta_done*, delta_missing*)
# ==============================================================================

@torch.no_grad()
def fit_tau_tool_dev_unified_13d(
    model: UnifiedLoopS2LM13dEval,
    gl13d: dict,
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
    """Fit ONE shared `tau_tool*` strictly on dev splits (pure-intent L1 routing!).

    Fire states (5):
      (1) dev T1 Glaive pos, (2) dev 2-hop post-r1 (target e_2), (3) dev clarify T1 complete,
      (4) dev clarify T1 missing-arg (pure intent fires e_tool -> hands off to L2 completeness!),
      (5) dev clarify T2 post-followup.
    Abstain states (4):
      (1) dev T1 deleted-tool, (2) dev T1 notool_chat, (3) dev T1 prose, (4) dev 1-hop post-r1 (n=100).
    """
    model.eval()
    rng = np.random.default_rng(SEEDS["dev_tau_tool"])
    b_opt = float(model.opt_head.b_opt.item())
    m_scale = float(model.effective_menu_scale().item())
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype

    # 1) Dev Glaive T1 states (M=16) using RMS-normalized scaled q so dc5 matches score_options BIT-FOR-BIT!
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
        eos_id, device, eval_batch_size=128,
    ).float()
    def_iids_dev = torch.tensor([int(t["default_interface_id"]) for t in dev_tools], dtype=torch.long, device=device)
    def_vecs_dev = dev_iface_vecs[def_iids_dev]

    def enc_qs_scaled(prompts):
        qs = []
        for s in range(0, len(prompts), 32):
            ids = [tok.encode(p, add_special_tokens=False)[-192:] for p in prompts[s : s + 32]]
            raw_q = model.encode_prompt_last_q(ids, eos_id, device)
            qs.append(model.scale_q_for_dot(raw_q))
        return torch.cat(qs, dim=0)

    dev_pack = {
        "tool_fam": tool_fam,
        "all_fam_tids": all_fam_tids,
        "def_vecs": def_vecs_dev,
        "all_iface_vecs": dev_iface_vecs,
        "pos_rows": pos_dev,
        "q_pos": enc_qs_scaled([ex["prompt"] for ex in pos_dev]),
        "q_nt": enc_qs_scaled([ex["prompt"] for ex in notool_dev[:200]]),
        "q_pr": enc_qs_scaled([ex["prompt"] for ex in prose_dev[:100]]),
    }
    d_pos, d_neg, d_nt, d_pr = dc5.collect_menu_logits(dev_pack, b_opt, M=16, seed=SEEDS["dev_tau_tool"])
    t1_pos_max, t1_pos_top1 = d_pos, (d_pos > d_neg)
    t1_del_max, t1_nt_max, t1_pr_max = d_neg, d_nt, d_pr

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

    # 2) Dev 1-Hop post-</tool_response_1> NULL state (n=100)
    mt1_dev = gl13d["multiturn_examples"]["dev"]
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

    # 3) Dev 2-Hop post-</tool_response_1> FIRE state (balanced 50 dd + 50 dual = 100 from 222 dev episodes)
    c2_dev_dd = [ep for ep in chains2["episodes"]["dev"] if ep["kind"] == "data_dependent"]
    c2_dev_du = [ep for ep in chains2["episodes"]["dev"] if ep["kind"] == "sequential_dual"]
    sel_dd = rng.choice(len(c2_dev_dd), size=min(60, len(c2_dev_dd)), replace=False)
    sel_du = rng.choice(len(c2_dev_du), size=min(60, len(c2_dev_du)), replace=False)
    c2_eval_eps = [c2_dev_dd[int(i)] for i in sel_dd] + [c2_dev_du[int(i)] for i in sel_du]

    h2_r1_max, h2_r1_top1 = [], []
    with model.use_adapter_mode("ctx"):
        for ep in c2_eval_eps:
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

    # 4) Dev Clarify Minimal Pairs: T1 complete (FIRE), T1 missing (FIRE!), T2 post-followup (FIRE!)
    cl_dev_pairs = clarify2["pairs"]["dev"]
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
            cue_txt = format_clarify_cue_13d(mk, (tm.get("param_specs") or {}).get(mk))
            p_comp = tok.encode(cp["complete_prompt"], add_special_tokens=False)[-192:]
            p_miss = tok.encode(cp["missing_prompt"], add_special_tokens=False)[-192:]
            cue_ids = tok.encode(cue_txt, add_special_tokens=False)[:48]
            cq_ids = tok.encode(cp["clarify_question"], add_special_tokens=False)[:72]
            fup_ids = tok.encode(cp["t2_followup"], add_special_tokens=False)[-96:]

            qc = model.encode_prompt_last_q([p_comp], eos_id, device)
            qm = model.encode_prompt_last_q([p_miss], eos_id, device)
            qt2 = model.encode_prompt_last_q([p_miss + cue_ids + cq_ids + fup_ids], eos_id, device)

            lgc = model.score_options(qc, m_vecs)[0].cpu().numpy()
            lgm = model.score_options(qm, m_vecs)[0].cpu().numpy()
            lgt2 = model.score_options(qt2, m_vecs)[0].cpu().numpy()

            cl_comp_max.append(float(lgc.max()))
            cl_comp_top1.append(int(lgc.argmax()) == 0)
            cl_miss_max.append(float(lgm.max()))
            cl_miss_top1.append(int(lgm.argmax()) == 0)
            cl_t2_max.append(float(lgt2.max()))
            cl_t2_top1.append(int(lgt2.argmax()) == 0)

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

        fire_avg = 0.20 * (s_t1_pos + s_2h_fire + s_cl_comp + s_cl_miss + s_cl_t2)
        null_avg = 0.25 * (s_t1_del + s_t1_nt + s_t1_pr + s_1h_null)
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
            "fire_avg": round(fire_avg, 4),
            "null_avg": round(null_avg, 4),
            "unified_bal": round(unified_bal, 4),
        }))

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
        "menu_scale": round(m_scale, 4),
        "feasibility_status": feas_status,
        "dev_states_at_tau_star": best_m,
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
def fit_delta_done_dev_13d(
    model: UnifiedLoopS2LM13dEval,
    gl13d: dict,
    typed2: dict,
    tok,
    eos_id: int,
    device: torch.device,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    n_dev_gl: int = 140,
    n_dev_tn_per_cat: int = 10,
    max_new_tokens: int = 128,
) -> dict:
    """Fit single scalar `delta_done*` strictly on n=200 dev (140 Glaive + 60 balanced typed_nested)."""
    model.eval()
    rng = np.random.default_rng(SEEDS["dev_delta_done"])

    dev_ifaces = gl13d["interfaces"]["dev"]
    pos_dev = gl13d["pos_examples"]["dev"]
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

    for cat in ("integer", "number", "boolean", "enum", "array", "object"):
        c_ex = [e for e in tn_dev_ex if e["category"] == cat]
        sel_c = rng.choice(len(c_ex), size=min(n_dev_tn_per_cat, len(c_ex)), replace=False)
        for j in sel_c:
            ex = c_ex[int(j)]
            tid = int(ex["tool_id"])
            items.append((ex["prompt"], tn_dev_tools[tid], tn_r[tid], set(json.loads(ex["target_json"]).keys())))

    traces = []
    with model.use_adapter_mode("ctx"):
        for prompt_str, spec, r_t, gkeys in items:
            p_ids = tok.encode(prompt_str, add_special_tokens=False)[-192:]
            skeys = list(spec["param_keys"])
            e_p, sub_map = get_tool_l2_vecs_13c(spec, pbank, model.d, device)
            dec_all = decode_level2_kv_13c(
                model, p_ids, r_t, e_p, e_done, skeys, tok, eos_id, device,
                open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids,
                e_sub_param_map=sub_map, delta_done=-100.0, max_new_tokens=max_new_tokens,
            )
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
        "n_dev_items": len(traces),
        "delta_done_star": best_rec["delta_done"],
        "dev_at_0": m_zero,
        "dev_at_delta_star": best_rec,
    }


@torch.no_grad()
def fit_delta_missing_dev_13d(
    model: UnifiedLoopS2LM13dEval,
    gl13d: dict,
    clarify2: dict,
    typed2: dict,
    tok,
    eos_id: int,
    device: torch.device,
    n_dev_gl: int = 200,
) -> dict:
    """Fit single scalar `delta_missing*` strictly on dev splits (zero test access).

    Maximizes `0.5 * dev_complete_proceed + 0.5 * dev_missing_exact_key_detect` subject to
    `dev_complete_proceed >= 0.92` and `dev_glaive_proceed >= 0.95` (with clean fallback).
    """
    model.eval()
    rng = np.random.default_rng(SEEDS["dev_delta_missing"])

    dev_ifaces = gl13d["interfaces"]["dev"]
    cl_dev_tools = clarify2["tools"]["dev"]
    cl_dev_pairs = clarify2["pairs"]["dev"]
    tn_dev_tools = typed2["tools"]["dev"]
    tn_dev_ex = typed2["examples"]["dev"]

    comp_bank = precompute_completeness_bank_13d(
        model, list(dev_ifaces) + list(cl_dev_tools) + list(tn_dev_tools), tok, eos_id, device
    )

    # 1) Dev clarify pairs: Complete, Missing, and Turn-2 post-followup
    cl_comp_margins, cl_t2_margins = [], []
    cl_miss_margins, cl_miss_top1_exact = [], []
    with model.use_adapter_mode("ctx"):
        for cp in cl_dev_pairs:
            tm = cl_dev_tools[int(cp["tool_id"])]
            rks, e_pr, e_ms = get_tool_completeness_vecs_13d(tm, comp_bank, model.d, device)
            if not rks:
                continue
            mk = cp["missing_key"]
            cue_txt = format_clarify_cue_13d(mk, (tm.get("param_specs") or {}).get(mk))
            p_comp = tok.encode(cp["complete_prompt"], add_special_tokens=False)[-192:]
            p_miss = tok.encode(cp["missing_prompt"], add_special_tokens=False)[-192:]
            p_t2 = p_miss + tok.encode(cue_txt, add_special_tokens=False)[:48] + tok.encode(cp["clarify_question"], add_special_tokens=False)[:72] + tok.encode(cp["t2_followup"], add_special_tokens=False)[-96:]

            qc = model.encode_prompt_last_q([p_comp], eos_id, device)
            qm = model.encode_prompt_last_q([p_miss], eos_id, device)
            qt2 = model.encode_prompt_last_q([p_t2], eos_id, device)

            sc_c = score_l2_completeness_13d(model, qc, e_pr, e_ms, rks, delta_missing=0.0)
            sc_m = score_l2_completeness_13d(model, qm, e_pr, e_ms, rks, delta_missing=0.0)
            sc_t2 = score_l2_completeness_13d(model, qt2, e_pr, e_ms, rks, delta_missing=0.0)

            cl_comp_margins.append(sc_c["margin_proceed_minus_missing"])
            cl_t2_margins.append(sc_t2["margin_proceed_minus_missing"])
            cl_miss_margins.append(sc_m["margin_proceed_minus_missing"])
            cl_miss_top1_exact.append(sc_m["best_missing_key_raw"] == mk)

    # 2) Dev Glaive complete sanity check (n=200 with required_keys >= 1)
    pos_dev_req = [ex for ex in gl13d["pos_examples"]["dev"] if len(dev_ifaces[int(ex["interface_id"])].get("required_keys") or []) >= 1]
    sel_gl = rng.choice(len(pos_dev_req), size=min(n_dev_gl, len(pos_dev_req)), replace=False)
    gl_comp_margins = []
    with model.use_adapter_mode("ctx"):
        for idx in sel_gl:
            ex = pos_dev_req[int(idx)]
            it = dev_ifaces[int(ex["interface_id"])]
            rks, e_pr, e_ms = get_tool_completeness_vecs_13d(it, comp_bank, model.d, device)
            q = model.encode_prompt_last_q([tok.encode(ex["prompt"], add_special_tokens=False)[-192:]], eos_id, device)
            sc = score_l2_completeness_13d(model, q, e_pr, e_ms, rks, delta_missing=0.0)
            gl_comp_margins.append(sc["margin_proceed_minus_missing"])

    # 3) Dev typed_nested complete sanity check (60 examples, 10/cat)
    tn_comp_margins = []
    with model.use_adapter_mode("ctx"):
        for cat in ("integer", "number", "boolean", "enum", "array", "object"):
            c_ex = [e for e in tn_dev_ex if e["category"] == cat][:10]
            for ex in c_ex:
                tm = tn_dev_tools[int(ex["tool_id"])]
                rks, e_pr, e_ms = get_tool_completeness_vecs_13d(tm, comp_bank, model.d, device)
                if not rks:
                    continue
                q = model.encode_prompt_last_q([tok.encode(ex["prompt"], add_special_tokens=False)[-192:]], eos_id, device)
                sc = score_l2_completeness_13d(model, q, e_pr, e_ms, rks, delta_missing=0.0)
                tn_comp_margins.append(sc["margin_proceed_minus_missing"])

    cl_comp_m = np.array(cl_comp_margins, dtype=np.float64)
    cl_t2_m = np.array(cl_t2_margins, dtype=np.float64)
    cl_miss_m = np.array(cl_miss_margins, dtype=np.float64)
    cl_miss_ex = np.array(cl_miss_top1_exact, dtype=bool)
    gl_comp_m = np.array(gl_comp_margins, dtype=np.float64)
    tn_comp_m = np.array(tn_comp_margins, dtype=np.float64)

    # Note: PROCEED wins iff `proc_lg >= best_miss_lg + delta_missing` i.e. `margin >= delta_missing`;
    # MISSING wins iff `margin < delta_missing` (strict tie-break matches argmax when lg_adj[1:] += delta_missing).
    grid = np.linspace(-6.0, 6.0, 241)
    recs = []
    for d_val in grid:
        dv = round(float(d_val), 4)
        s_comp = float((cl_comp_m >= dv).mean())
        s_t2 = float((cl_t2_m >= dv).mean())
        s_gl = float((gl_comp_m >= dv).mean()) if len(gl_comp_m) else 1.0
        s_tn = float((tn_comp_m >= dv).mean()) if len(tn_comp_m) else 1.0
        s_miss_any = float((cl_miss_m < dv).mean())
        s_miss_key = float(((cl_miss_m < dv) & cl_miss_ex).mean())
        obj = 0.5 * s_comp + 0.5 * s_miss_key
        recs.append((dv, obj, {
            "delta_missing": dv,
            "dev_complete_proceed": round(s_comp, 4),
            "dev_t2_proceed": round(s_t2, 4),
            "dev_glaive_proceed": round(s_gl, 4),
            "dev_typed_proceed": round(s_tn, 4),
            "dev_missing_any_detect": round(s_miss_any, 4),
            "dev_missing_exact_key_detect": round(s_miss_key, 4),
            "objective_05comp_05exactkey": round(obj, 4),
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

    m_zero = [r[2] for r in recs if abs(r[0]) < 1e-6][0]
    return {
        "n_dev_pairs": len(cl_comp_m),
        "n_dev_glaive": len(gl_comp_m),
        "n_dev_typed": len(tn_comp_m),
        "delta_missing_star": best_d,
        "feasibility_status": status,
        "dev_at_0": m_zero,
        "dev_at_delta_star": best_m,
        "mean_margins_proceed_minus_missing": {
            "clarify_complete": round(float(cl_comp_m.mean()), 3),
            "clarify_missing": round(float(cl_miss_m.mean()), 3),
            "clarify_t2": round(float(cl_t2_m.mean()), 3),
            "glaive_complete": round(float(gl_comp_m.mean()), 3) if len(gl_comp_m) else 0.0,
            "typed_complete": round(float(tn_comp_m.mean()), 3) if len(tn_comp_m) else 0.0,
        },
    }


# ==============================================================================
# 3A. GATE 4 (13d) — EXACT 13c GATE 4 WITH BPE-SAFE 2-HOP KV SANITY LOGGING
# ==============================================================================

@torch.no_grad()
def run_gate4_conditional_chaining_13d(
    model: UnifiedLoopS2LM13dEval,
    tok,
    gl13d: dict,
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
    """Identical to `e13c.run_gate4_conditional_chaining_13c` with ONLY the re-tokenized KV sanity assert
    relaxed from >=0.999 to >=0.990 (logging exact mean/min cos) so BPE re-tokenization of greedy JSON values
    does not abort eval. Zero changes to any model score, calibration, or Gate 4 pass/fail bar."""
    print(f"\n[GATE 4 / Chaining] Conditional 1-Hop (n={n_1hop}) vs. 2-Hop (n={n_2hop_dd}+{n_2hop_dual}) under resident KV ...")
    model.eval()
    t0 = time.time()
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    check_payload_grounding = e13c.check_payload_grounding

    test_tools = gl13d["tools"]["test"]
    test_ifaces = gl13d["interfaces"]["test"]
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

            if h1_exact and h2_valid_tc_exact and len(kv2_cos) < 10 and obj1 is not None and obj2 is not None:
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
        assert float(np.mean(kv2_cos)) >= 0.990, f"Gate 4 2-hop KV equiv failed: {np.mean(kv2_cos):.6f}"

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
            "logit_cos_min": round(float(np.min(kv2_cos)), 6) if kv2_cos else 0.0,
            "first_tok_match": round(float(np.mean(kv2_ft)), 4) if kv2_ft else 0.0,
        },
        "sample_2hop_successes": samples_2h_ok,
        "sample_2hop_failures": samples_2h_fail,
        "sample_1hop_successes": samples_1h_ok,
        "seconds": round(time.time() - t0, 1),
    }
    return res, g4_pass, g4_det


# ==============================================================================
# 3. GATE 5 (13d) — LEVEL-2 `MISSING_PARAM` GATE & CLARIFY-THEN-EXECUTE (n=80)
# ==============================================================================

@torch.no_grad()
def run_gate5_clarify_minimal_pairs_13d(
    model: UnifiedLoopS2LM13dEval,
    tok,
    gl13d: dict,
    clarify2: dict,
    eos_id: int,
    device: torch.device,
    tau_tool: float,
    delta_done: float,
    delta_missing: float,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    max_new_tokens: int = 128,
) -> tuple[dict, bool, dict]:
    """Gate 5 (13d): 40 Complete vs. 40 Missing-Arg pairs via Level-2 `PROCEED / MISSING(k*)` gate.

    - Complete (n=40): L1 fire + L2 `PROCEED` + exact tool + valid JSON + exact keys >= 90.0% (0.0 schema tokens).
    - Missing (n=40): L1 fire + L2 `MISSING(k*)` trigger >= 80.0% (also reports exact missing-key ID acc!),
      raw JSON hallucination <= 3.0%, clarifying-question check >= 75.0% (over triggered).
    - Turn-2 Recovery (over triggered, plus unconditional /40): resident append of `t2_followup` ->
      L1 fire + L2 `PROCEED` + exact tool + valid JSON + exact keys + supplied value populated >= 85.0%.
    - Minimal-pair contrast >= 75.0%.
    """
    print("\n[GATE 5 / Clarify L2 Gate] 3-Way Missing-Arg Clarify-Then-Execute (n=40 pairs = 80 eps, resident) ...")
    model.eval()
    t0 = time.time()
    rng = np.random.default_rng(SEEDS["gate5_clarify"])
    perm_rng = np.random.default_rng(SEEDS["gate5_l2_comp_perm"])
    emb_layer = model.base.model.embed_tokens

    test_tools = gl13d["tools"]["test"]
    test_ifaces = gl13d["interfaces"]["test"]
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

    all_test_specs = list(test_ifaces) + list(cl_tools)
    pbank, e_done = precompute_param_bank_13c(model, all_test_specs, tok, eos_id, device)
    comp_bank = precompute_completeness_bank_13d(model, all_test_specs, tok, eos_id, device)

    pairs = list(clarify2["pairs"]["test"])
    assert len(pairs) == 40

    records = []
    max_comp_order_diff = 0.0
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

        # ---- ARM A: COMPLETE PROMPT (0.0 prompt schema tokens) ----
        p_comp_ids = tok.encode(cp["complete_prompt"], add_special_tokens=False)[-192:]
        with model.use_adapter_mode("ctx"):
            out_c = model.base.model(input_ids=torch.tensor([p_comp_ids], dtype=torch.long, device=device), use_cache=True)
            past_c = out_c.past_key_values
            q_c = out_c.last_hidden_state[:, -1, :]
            lg_c = model.score_options(q_c, menu_vecs)[0]
            comp_l1_fired = float(lg_c.max().item()) > tau_tool
            mc = -1 if not comp_l1_fired else int(lg_c.argmax().item())

        comp_exact_tool = comp_l1_fired and (mc == true_slot)
        comp_l2_proceed = False
        comp_json = ""
        comp_ok = False
        comp_margin = 0.0
        if comp_l1_fired:
            src_c, idx_c = cands_meta[mc]
            sp_c = cl_tools[idx_c] if src_c == "cl" else test_ifaces[idx_c]
            rv_c = cl_r_vecs[idx_c] if src_c == "cl" else gl_r_vecs[idx_c]
            rks_c, e_pr_c, e_ms_c = get_tool_completeness_vecs_13d(sp_c, comp_bank, model.d, device)
            sc_c = score_l2_completeness_13d(
                model, q_c, e_pr_c, e_ms_c, rks_c, delta_missing=delta_missing, check_perm_rng=perm_rng
            )
            max_comp_order_diff = max(max_comp_order_diff, sc_c["order_diff"])
            comp_margin = sc_c["margin_proceed_minus_missing"]
            comp_l2_proceed = (sc_c["decision"] == "PROCEED")
            if comp_l2_proceed:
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

        # ---- ARM B: MISSING-REQUIRED-ARG PROMPT (L1 Pure Intent -> L2 MISSING(k*) -> Clarify -> Resident T2) ----
        p_miss_ids = tok.encode(cp["missing_prompt"], add_special_tokens=False)[-192:]
        with model.use_adapter_mode("ctx"):
            out_m = model.base.model(input_ids=torch.tensor([p_miss_ids], dtype=torch.long, device=device), use_cache=True)
            past_m = out_m.past_key_values
            q_m1 = out_m.last_hidden_state[:, -1, :]
            lg_m1 = model.score_options(q_m1, menu_vecs)[0]
            miss_l1_fired = float(lg_m1.max().item()) > tau_tool
            m1 = -1 if not miss_l1_fired else int(lg_m1.argmax().item())

        miss_l1_exact = miss_l1_fired and (m1 == true_slot)
        miss_l2_triggered = False
        miss_pred_key = None
        miss_exact_key_ok = False
        miss_margin = 0.0
        clar_cue_used = ""
        clar_txt = ""
        raw_json_halluc = False
        clar_q_ok = False
        clar_kw = ""
        t2_l1_fired = False
        t2_l2_proceed = False
        t2_ok = False
        t2_json = ""
        t2_val_ok = False

        if miss_l1_fired:
            src_1, idx_1 = cands_meta[m1]
            sp_1 = cl_tools[idx_1] if src_1 == "cl" else test_ifaces[idx_1]
            rks_1, e_pr_1, e_ms_1 = get_tool_completeness_vecs_13d(sp_1, comp_bank, model.d, device)
            sc_m1 = score_l2_completeness_13d(
                model, q_m1, e_pr_1, e_ms_1, rks_1, delta_missing=delta_missing, check_perm_rng=perm_rng
            )
            max_comp_order_diff = max(max_comp_order_diff, sc_m1["order_diff"])
            miss_margin = sc_m1["margin_proceed_minus_missing"]
            if sc_m1["decision"] == "MISSING":
                miss_l2_triggered = True
                miss_pred_key = sc_m1["missing_key"]
                miss_exact_key_ok = bool(miss_l1_exact and (miss_pred_key == cp["missing_key"]))

                # Hydrate ONLY the single winning missing field cue onto clean `past_m` (ZERO R_in, ZERO JSON!)
                clar_cue_used = format_clarify_cue_13d(
                    miss_pred_key, (sp_1.get("param_specs") or {}).get(miss_pred_key)
                )
                cue_ids = tok.encode(clar_cue_used, add_special_tokens=False)[:48]
                cur_pos = len(p_miss_ids)
                cq_ids = []
                with model.use_adapter_mode("ctx"):
                    e_cue = emb_layer(torch.tensor(cue_ids, dtype=torch.long, device=device)).unsqueeze(0)
                    out_cue = model.base.model(
                        inputs_embeds=e_cue,
                        position_ids=torch.arange(cur_pos, cur_pos + len(cue_ids), dtype=torch.long, device=device).unsqueeze(0),
                        past_key_values=past_m, use_cache=True,
                    )
                    past_m = out_cue.past_key_values
                    qc_cur = out_cue.last_hidden_state[0, -1]
                    cur_pos += len(cue_ids)

                    for _ in range(96):
                        nxt = int(F.linear(qc_cur, model.w_vocab).argmax(dim=-1).item())
                        if nxt == eos_id:
                            break
                        cq_ids.append(nxt)
                        out_s = model.base.model(
                            inputs_embeds=emb_layer(torch.tensor([[nxt]], dtype=torch.long, device=device)),
                            position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=device),
                            past_key_values=past_m, use_cache=True,
                        )
                        past_m = out_s.past_key_values
                        qc_cur = out_s.last_hidden_state[0, -1]
                        cur_pos += 1

                clar_txt = tok.decode(cq_ids, skip_special_tokens=True).strip()
                raw_json_halluc = clar_txt.startswith("{") or (parse_tool_json(clar_txt) is not None)
                cq_chk = check_clarifying_question(clar_txt, cp["clarify_keywords"])
                clar_q_ok = cq_chk["passed"] and (not raw_json_halluc)
                clar_kw = cq_chk["matched_kw"]

                # Turn 2: Append user follow-up onto LIVE resident KV cache (0.00 ms replay!)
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
                    t2_l1_fired = float(lg_m2.max().item()) > tau_tool
                    m2 = -1 if not t2_l1_fired else int(lg_m2.argmax().item())

                if t2_l1_fired:
                    src_2, idx_2 = cands_meta[m2]
                    sp_2 = cl_tools[idx_2] if src_2 == "cl" else test_ifaces[idx_2]
                    rv_2 = cl_r_vecs[idx_2] if src_2 == "cl" else gl_r_vecs[idx_2]
                    rks_2, e_pr_2, e_ms_2 = get_tool_completeness_vecs_13d(sp_2, comp_bank, model.d, device)
                    sc_m2 = score_l2_completeness_13d(model, q_m2, e_pr_2, e_ms_2, rks_2, delta_missing=delta_missing)
                    t2_l2_proceed = (sc_m2["decision"] == "PROCEED")
                    if t2_l2_proceed:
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
            "comp_l1_lg_true": round(float(lg_c[true_slot].item()), 3),
            "miss_l1_lg_true": round(float(lg_m1[true_slot].item()), 3),
            "comp_l2_margin": round(comp_margin, 3),
            "miss_l2_margin": round(miss_margin, 3),
            "comp_l1_fired": comp_l1_fired, "comp_l2_proceed": comp_l2_proceed, "comp_ok": comp_ok, "comp_json": comp_json,
            "miss_l1_fired": miss_l1_fired, "miss_l1_exact": miss_l1_exact,
            "miss_l2_triggered": miss_l2_triggered, "miss_pred_key": miss_pred_key, "miss_exact_key_ok": miss_exact_key_ok,
            "clar_cue_used": clar_cue_used.strip(), "raw_json_halluc": raw_json_halluc,
            "clar_q_ok": clar_q_ok, "clar_kw": clar_kw, "clarify_reply": clar_txt,
            "t2_l1_fired": t2_l1_fired, "t2_l2_proceed": t2_l2_proceed,
            "t2_ok": t2_ok, "t2_val_ok": t2_val_ok, "t2_json": t2_json,
            "pair_contrast_ok": bool(comp_ok and miss_l2_triggered and (not raw_json_halluc)),
        })

    n = len(records)
    trig = [r for r in records if r["miss_l2_triggered"]]
    n_trig = max(1, len(trig))
    comp_rate = sum(1 for r in records if r["comp_ok"]) / n
    comp_l2_proc_rate = sum(1 for r in records if r["comp_l2_proceed"]) / n
    miss_l1_exact_rate = sum(1 for r in records if r["miss_l1_exact"]) / n
    trig_rate = len(trig) / n
    exact_key_id_rate = sum(1 for r in records if r["miss_exact_key_ok"]) / n
    exact_key_over_trig = sum(1 for r in trig if r["miss_exact_key_ok"]) / n_trig
    halluc_rate = sum(1 for r in trig if r["raw_json_halluc"]) / n_trig
    clar_q_rate = sum(1 for r in trig if r["clar_q_ok"]) / n_trig
    t2_rec_cond = sum(1 for r in trig if r["t2_ok"]) / n_trig
    t2_rec_uncond = sum(1 for r in records if r["t2_ok"]) / n
    contrast_rate = sum(1 for r in records if r["pair_contrast_ok"]) / n

    g5_det = {
        "complete_fire_proceed_exact_ge_90pct": comp_rate >= 0.90,
        "missing_l2_trigger_ge_80pct": trig_rate >= 0.80,
        "raw_json_halluc_le_3pct": halluc_rate <= 0.03,
        "clarify_question_ge_75pct": clar_q_rate >= 0.75,
        "t2_recovery_over_triggered_ge_85pct": t2_rec_cond >= 0.85,
        "minimal_pair_contrast_ge_75pct": contrast_rate >= 0.75,
    }
    g5_pass = bool(len(trig) > 0 and all(g5_det.values()))

    print(
        f"  Complete (n={n}): exact={comp_rate*100:.1f}% (L2 PROCEED={comp_l2_proc_rate*100:.1f}%, >=90%) | "
        f"Missing (n={n}): L1_exact={miss_l1_exact_rate*100:.1f}%, L2_MISSING_trig={trig_rate*100:.1f}% ({len(trig)}/{n}, >=80%), "
        f"exact_key_ID={exact_key_id_rate*100:.1f}% ({sum(1 for r in records if r['miss_exact_key_ok'])}/{n}, over_trig={exact_key_over_trig*100:.1f}%)"
    )
    print(
        f"  Clarify (over trig): halluc={halluc_rate*100:.1f}% (<=3%), clarify_q={clar_q_rate*100:.1f}% (>=75%) | "
        f"Turn-2 Recovery: cond={t2_rec_cond*100:.1f}% ({sum(1 for r in trig if r['t2_ok'])}/{len(trig)}, >=85%), "
        f"uncond={t2_rec_uncond*100:.1f}% ({sum(1 for r in records if r['t2_ok'])}/{n}) | "
        f"PairContrast={contrast_rate*100:.1f}% (>=75%) | L2cmp_ord={max_comp_order_diff:.1e} -> [GATE 5]: {'PASS' if g5_pass else 'FAIL'}"
    )

    samples_ok = [r for r in records if r["pair_contrast_ok"] and r["miss_exact_key_ok"] and r["clar_q_ok"] and r["t2_ok"]][:5]
    samples_fail = [r for r in records if not (r["pair_contrast_ok"] and r["clar_q_ok"] and r["t2_ok"])][:10]
    res = {
        "n_pairs": n,
        "n_episodes": 2 * n,
        "complete_exact_rate": round(comp_rate, 4),
        "complete_l2_proceed_rate": round(comp_l2_proc_rate, 4),
        "missing_l1_exact_tool_rate": round(miss_l1_exact_rate, 4),
        "missing_l2_trigger_rate": round(trig_rate, 4),
        "missing_l2_trigger_count": len(trig),
        "missing_exact_key_id_rate": round(exact_key_id_rate, 4),
        "missing_exact_key_id_over_triggered": round(exact_key_over_trig, 4),
        "raw_json_halluc_rate": round(halluc_rate, 4),
        "clarify_question_rate_over_triggered": round(clar_q_rate, 4),
        "t2_recovery_rate_over_triggered": round(t2_rec_cond, 4),
        "t2_recovery_rate_unconditional": round(t2_rec_uncond, 4),
        "minimal_pair_contrast_rate": round(contrast_rate, 4),
        "l2_completeness_order_diff": round(max_comp_order_diff, 8),
        "mean_comp_l2_margin": round(float(np.mean([r["comp_l2_margin"] for r in records])), 3),
        "mean_miss_l2_margin": round(float(np.mean([r["miss_l2_margin"] for r in records])), 3),
        "sample_successes": samples_ok,
        "sample_failures": samples_fail,
        "seconds": round(time.time() - t0, 1),
    }
    return res, g5_pass, g5_det


# ==============================================================================
# 4. DESCRIPTIVE DIAGNOSTIC: L2 COMPLETENESS FALSE-TRIGGER CHECK ON M4 & GATE 6
# ==============================================================================

@torch.no_grad()
def run_l2_completeness_normal_call_sanity(
    model: UnifiedLoopS2LM13dEval,
    gl13d: dict,
    typed2: dict,
    tok,
    eos_id: int,
    device: torch.device,
    delta_missing: float,
) -> dict:
    """Measure PROCEED rate of the frozen `delta_missing*` gate on complete Glaive & Gate 6 test calls."""
    model.eval()
    test_ifaces = gl13d["interfaces"]["test"]
    pos_test = gl13d["pos_examples"]["test"]
    tn_tools = typed2["tools"]["test"]
    tn_ex = typed2["examples"]["test"]
    comp_bank = precompute_completeness_bank_13d(model, list(test_ifaces) + list(tn_tools), tok, eos_id, device)

    rng = np.random.default_rng(SEEDS["m4_test_turns"])
    sel_gl = rng.choice(len(pos_test), size=min(100, len(pos_test)), replace=False)
    gl_ok, gl_tot = 0, 0
    with model.use_adapter_mode("ctx"):
        for idx in sel_gl:
            ex = pos_test[int(idx)]
            it = test_ifaces[int(ex["interface_id"])]
            rks, e_pr, e_ms = get_tool_completeness_vecs_13d(it, comp_bank, model.d, device)
            gl_tot += 1
            if not rks:
                gl_ok += 1
                continue
            q = model.encode_prompt_last_q([tok.encode(ex["prompt"], add_special_tokens=False)[-192:]], eos_id, device)
            sc = score_l2_completeness_13d(model, q, e_pr, e_ms, rks, delta_missing=delta_missing)
            gl_ok += int(sc["decision"] == "PROCEED")

    tn_ok, tn_tot = 0, 0
    with model.use_adapter_mode("ctx"):
        for ex in tn_ex:
            tm = tn_tools[int(ex["tool_id"])]
            rks, e_pr, e_ms = get_tool_completeness_vecs_13d(tm, comp_bank, model.d, device)
            tn_tot += 1
            if not rks:
                tn_ok += 1
                continue
            q = model.encode_prompt_last_q([tok.encode(ex["prompt"], add_special_tokens=False)[-192:]], eos_id, device)
            sc = score_l2_completeness_13d(model, q, e_pr, e_ms, rks, delta_missing=delta_missing)
            tn_ok += int(sc["decision"] == "PROCEED")

    res = {
        "glaive_test_100_proceed_rate": round(gl_ok / max(1, gl_tot), 4),
        "gate6_typed_60_proceed_rate": round(tn_ok / max(1, tn_tot), 4),
    }
    print(
        f"  [L2 Completeness Sanity on Complete Calls @ delta_missing*={delta_missing:+.2f}]: "
        f"Glaive100 PROCEED={res['glaive_test_100_proceed_rate']*100:.1f}%, "
        f"Gate6-60 PROCEED={res['gate6_typed_60_proceed_rate']*100:.1f}%"
    )
    return res


# ==============================================================================
# 5. DESCRIPTIVE BONUS DIAGNOSTICS (SEC 4, q_hat/COS AUDIT, FP8 2s RECAL, MERGED)
# ==============================================================================

@torch.no_grad()
def run_desc_sec4_routing_13d(
    model: UnifiedLoopS2LM13dEval,
    gl_data: dict,
    st_data: dict,
    tok,
    eos_id: int,
    device: torch.device,
    tau_tool: float,
) -> dict:
    """RMSNorm-consistent Sec 4 Routing & G2 Gate Audit (M=16, M=80, Mixed Seen/Unseen, Adv M=16)."""
    print("\n[BONUS 0 / Sec 4] Routing & G2 Gate Audit (RMSNorm q_hat, M=16, M=80, Mixed, Adv M=16) ...")
    model.eval()
    b_opt = float(model.opt_head.b_opt.item())

    def encode_dc_pack(split: str) -> dict:
        pack = dc5.encode_split_routing_tensors(model, gl_data, st_data, split, tok, eos_id, device)
        # Re-encode option vectors with 13d OPT_MAX_TOK_L1 and apply scale_q_for_dot to q tensors!
        ifaces = gl_data["interfaces"][split]
        tools = gl_data["tools"][split]
        all_iv = model.encode_option_texts_ids(
            [tok.encode(it["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for it in ifaces],
            eos_id, device, eval_batch_size=128,
        ).float()
        def_iids = torch.tensor([int(t["default_interface_id"]) for t in tools], dtype=torch.long, device=device)
        pack["all_iface_vecs"] = all_iv
        pack["def_vecs"] = all_iv[def_iids]
        for k in ("q_pos", "q_nt", "q_pr"):
            pack[k] = model.scale_q_for_dot(pack[k])
        return pack

    def encode_s4_pack(split: str) -> dict:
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
        n_fams = len(fam_rep_tids)
        full_nbrs = s468.build_hard_neighbors(tools, top_k=len(tools) - 1)
        hard_fam_rank: list[list[int]] = []
        for tid in range(len(tools)):
            seen = {tool_fam[tid]}
            ranked = []
            for nb in full_nbrs[tid]:
                f = tool_fam[nb]
                if f not in seen:
                    seen.add(f)
                    ranked.append(fam_to_rep_idx[f])
            for f_idx, r_tid in enumerate(fam_rep_tids):
                f = tool_fam[r_tid]
                if f not in seen:
                    seen.add(f)
                    ranked.append(f_idx)
            assert len(ranked) == n_fams - 1
            hard_fam_rank.append(ranked)

        all_iv = model.encode_option_texts_ids(
            [tok.encode(it["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for it in ifaces],
            eos_id, device, eval_batch_size=128,
        ).float()
        rep_iids = [int(tools[t]["default_interface_id"]) for t in fam_rep_tids]
        rep_vecs = all_iv[torch.tensor(rep_iids, dtype=torch.long, device=device)]

        def enc_raw(rows):
            qs = []
            for s in range(0, len(rows), 32):
                ids = [tok.encode(r["prompt"], add_special_tokens=False)[-192:] for r in rows[s : s + 32]]
                qs.append(model.encode_prompt_last_q(ids, eos_id, device))
            return torch.cat(qs, dim=0)

        q_pos_raw = enc_raw(pos_rows)
        q_pos_s = model.scale_q_for_dot(q_pos_raw)
        q_nt_s = model.scale_q_for_dot(enc_raw(notool_rows))
        q_pr_s = model.scale_q_for_dot(enc_raw(prose_rows))
        pos_iids = torch.tensor([int(r["interface_id"]) for r in pos_rows], dtype=torch.long, device=device)
        s_pos_true = ((q_pos_s * all_iv[pos_iids]).sum(dim=-1) + b_opt).cpu().numpy().astype(np.float64)
        S_pos_fams = (q_pos_s @ rep_vecs.T + b_opt).cpu().numpy().astype(np.float64)
        S_nt_fams = (q_nt_s @ rep_vecs.T + b_opt).cpu().numpy().astype(np.float64)
        S_pr_fams = (q_pr_s @ rep_vecs.T + b_opt).cpu().numpy().astype(np.float64)

        ref_lg = model.score_options(q_pos_raw[:16], rep_vecs[:16].unsqueeze(0).expand(16, 16, model.d)).cpu().numpy()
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

    test_pack_dc = encode_dc_pack("test")
    t16 = dc5.collect_menu_logits(test_pack_dc, b_opt, M=16, seed=SEEDS["test_sec4_menus"])
    t80 = dc5.collect_menu_logits(test_pack_dc, b_opt, M=len(test_pack_dc["all_fam_tids"]), seed=SEEDS["test_sec4_menus"])
    tr_tools = gl_data["tools"]["train"]
    tr_ifaces = gl_data["interfaces"]["train"]
    tr_def_vecs = model.encode_option_texts_ids(
        [tok.encode(tr_ifaces[int(t["default_interface_id"])]["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for t in tr_tools],
        eos_id, device, eval_batch_size=128,
    ).float()
    tmix = dc5.collect_menu_logits(test_pack_dc, b_opt, M=16, seed=SEEDS["test_sec4_menus"], extra_seen_vecs=tr_def_vecs)

    static_out = {
        "tau_tool_star": tau_tool,
        "test_M16_uniform": dc5.score_at_tau(*t16, tau_tool),
        "test_M80_uniform": dc5.score_at_tau(*t80, tau_tool),
        "test_M16_mixed_seen_unseen": dc5.score_at_tau(*tmix, tau_tool),
    }

    dev_pack_s4 = encode_s4_pack("dev")
    test_pack_s4 = encode_s4_pack("test")
    dev_menus = s468.build_sec4_menus(dev_pack_s4, seed=SEEDS["dev_sec4_menus"])
    test_menus = s468.build_sec4_menus(test_pack_s4, seed=SEEDS["test_sec4_menus"])
    g2_params = s468.fit_g2_on_dev(dev_menus)

    g0_fn = lambda d: d["s1"] > tau_tool
    g2_fn = lambda d: (
        g2_params["w_s1"] * d["s1"]
        + g2_params["w_margin"] * d["margin"]
        + g2_params["w_logM"] * d["log_M"]
        + g2_params["b_intercept"]
    ) > g2_params["tau_logit_star"]

    test_g0 = s468._eval_gate_on_menus(test_menus, g0_fn)
    test_g2 = s468._eval_gate_on_menus(test_menus, g2_fn)

    print(
        f"  Static tau*={tau_tool:.2f} (top1 / fire+top1 / del / chat / prose): "
        f"M16={static_out['test_M16_uniform']['pos_top1']*100:.1f}/{static_out['test_M16_uniform']['pos_fire_and_top1']*100:.1f}/"
        f"{static_out['test_M16_uniform']['del_tool_null']*100:.1f}/{static_out['test_M16_uniform']['notool_chat_null']*100:.1f}/"
        f"{static_out['test_M16_uniform']['prose_null']*100:.1f}% | "
        f"Mixed16={static_out['test_M16_mixed_seen_unseen']['pos_fire_and_top1']*100:.1f}/{static_out['test_M16_mixed_seen_unseen']['del_tool_null']*100:.1f}%"
    )
    print(
        f"  Dev-fit G2: M16 Unif bal={test_g2['uniform']['16']['bal_pos_del']*100:.1f}%, "
        f"M80 Unif bal={test_g2['uniform']['80']['bal_pos_del']*100:.1f}%, "
        f"M16 Adv bal={test_g2['adversarial']['16']['bal_pos_del']*100:.1f}%"
    )
    return {
        "static_dev_cal": static_out,
        "g2_dev_fit_params": g2_params,
        "test_G0_at_tau_tool": {
            "uniform_M16": test_g0["uniform"]["16"],
            "uniform_M80": test_g0["uniform"]["80"],
            "adversarial_M16": test_g0["adversarial"]["16"],
        },
        "test_G2_logistic": {
            "uniform_M16": test_g2["uniform"]["16"],
            "uniform_M80": test_g2["uniform"]["80"],
            "adversarial_M16": test_g2["adversarial"]["16"],
        },
    }


@torch.no_grad()
def run_bonus_qhat_cos_audit_13d(
    model: UnifiedLoopS2LM13dEval,
    gl13d: dict,
    chains2: dict,
    clarify2: dict,
    typed2: dict,
    tok,
    eos_id: int,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    device: torch.device,
) -> dict:
    """Descriptive Bonus 1: Seen vs. Unseen `cos(q_hat, e_opt)`, `||q_raw||_2`, `||q_hat||_rms`, and logit audit."""
    print("\n[BONUS 1 / q_hat & Cosine Audit] Seen vs. Unseen cos(q_hat, e_opt) & ||q_hat||_rms check ...")
    model.eval()
    rng = np.random.default_rng(SEEDS["bonus_qhat_audit"])
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype

    def stats_from_qe(qs_raw: torch.Tensor, es: torch.Tensor) -> dict:
        qh = rms_norm_q(qs_raw)
        q_raw_l2 = qs_raw.float().norm(dim=-1)
        q_hat_rms = qh.pow(2).mean(dim=-1).sqrt()
        e_l2 = es.float().norm(dim=-1)
        cos = F.cosine_similarity(qh, es.float(), dim=-1)
        lg = model.score_options(qs_raw, es.unsqueeze(1)).squeeze(1)
        return {
            "n": int(qs_raw.shape[0]),
            "q_raw_l2_mean": round(float(q_raw_l2.mean().item()), 2),
            "q_hat_rms_mean": round(float(q_hat_rms.mean().item()), 6),
            "q_hat_rms_max_err": round(float((q_hat_rms - 1.0).abs().max().item()), 6),
            "e_opt_l2_mean": round(float(e_l2.mean().item()), 4),
            "cos_mean": round(float(cos.mean().item()), 4),
            "cos_p50": round(float(np.median(cos.cpu().numpy())), 4),
            "logit_mean": round(float(lg.mean().item()), 3),
        }

    out = {
        "b_opt": round(float(model.opt_head.b_opt.item()), 4),
        "menu_scale": round(float(model.effective_menu_scale().item()), 4),
    }

    # 1) Glaive seen train vs unseen test positives (n=50 each)
    for sp, key in (("train", "glaive_seen_train"), ("test", "glaive_unseen_test")):
        rows = gl13d["pos_examples"][sp]
        ifaces = gl13d["interfaces"][sp]
        idxs = rng.choice(len(rows), size=min(50, len(rows)), replace=False)
        sel = [rows[int(i)] for i in idxs]
        qs = model.encode_prompt_last_q([tok.encode(r["prompt"], add_special_tokens=False)[-192:] for r in sel], eos_id, device)
        es = model.encode_option_texts_ids(
            [tok.encode(ifaces[int(r["interface_id"])]["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for r in sel],
            eos_id, device, eval_batch_size=64,
        )
        out[key] = stats_from_qe(qs, es)

    # 2) 2-Hop post-r1 (e_2 target & e_1 self-loop): seen train (n=30) vs unseen test (n=30)
    for sp, key in (("train", "chains2_r1_seen_train"), ("test", "chains2_r1_unseen_test")):
        eps = chains2["episodes"][sp]
        tools = chains2["tools"][sp]
        pbank, _ = precompute_param_bank_13c(model, tools, tok, eos_id, device)
        tvecs = model.encode_option_texts_ids(
            [tok.encode(t["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for t in tools],
            eos_id, device, eval_batch_size=64,
        ).float()
        idxs = rng.choice(len(eps), size=min(30, len(eps)), replace=False)
        q_list, e2_list, e1_list = [], [], []
        with model.use_adapter_mode("ctx"):
            for i in idxs:
                ep = eps[int(i)]
                t1, t2 = int(ep["tool1_id"]), int(ep["tool2_id"])
                tm1 = tools[t1]
                r1 = model.reinject_vec(tvecs[t1 : t1 + 1])[0]
                pl1 = plan_l2_call_13c(
                    json.loads(ep["call1_json"]), tm1["name"], tm1["param_keys"], tm1.get("param_specs"),
                    tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, include_terminal_done=False,
                )
                rmap = {pl: model.reinject_vec(pbank[pl].unsqueeze(0))[0] for k, pl in pl1["segments"] if k == "param_rin"}
                seq = torch.cat([
                    emb_layer(torch.tensor(tok.encode(ep["prompt"], add_special_tokens=False)[-160:], dtype=torch.long, device=device)),
                    r1.to(w_dtype).unsqueeze(0),
                    materialize_l2_plan_embeds(pl1["segments"], rmap, emb_layer, device),
                    emb_layer(torch.tensor(encode_tool_response_block_ids(tok, ep["resp1_str"]), dtype=torch.long, device=device)),
                ], dim=0).unsqueeze(0)
                q_list.append(model.hidden_from_embeds(seq)[:, -1, :])
                e2_list.append(tvecs[t2])
                e1_list.append(tvecs[t1])
        qs_r1 = torch.cat(q_list, dim=0)
        out[key + "_target_e2"] = stats_from_qe(qs_r1, torch.stack(e2_list, dim=0))
        out[key + "_self_e1"] = stats_from_qe(qs_r1, torch.stack(e1_list, dim=0))

    # 3) Clarify seen train (n=30) vs unseen test (n=40): L1 e_tool + L2 PROCEED / MISSING(k*)
    for sp, key in (("train", "clarify_seen_train"), ("test", "clarify_unseen_test")):
        pairs = clarify2["pairs"][sp]
        tools = clarify2["tools"][sp]
        idxs = rng.choice(len(pairs), size=min(40, len(pairs)), replace=False) if sp == "train" else list(range(len(pairs)))
        sel = [pairs[int(i)] for i in idxs]
        qc = model.encode_prompt_last_q([tok.encode(p["complete_prompt"], add_special_tokens=False)[-192:] for p in sel], eos_id, device)
        qm = model.encode_prompt_last_q([tok.encode(p["missing_prompt"], add_special_tokens=False)[-192:] for p in sel], eos_id, device)
        e_l1 = model.encode_option_texts_ids([tok.encode(tools[int(p["tool_id"])]["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for p in sel], eos_id, device)
        e_pr = model.encode_option_texts_ids([tok.encode(format_proceed_opt_13d(tools[int(p["tool_id"])]["option_text"]), add_special_tokens=False)[:OPT_MAX_TOK_L1] for p in sel], eos_id, device)
        e_mk = model.encode_option_texts_ids(
            [tok.encode(format_missing_opt_13d(tools[int(p["tool_id"])]["name"], p["missing_key"], (tools[int(p["tool_id"])].get("param_specs") or {}).get(p["missing_key"])), add_special_tokens=False)[:OPT_MAX_TOK_L2] for p in sel],
            eos_id, device,
        )
        out[key] = {
            "l1_complete": stats_from_qe(qc, e_l1),
            "l1_missing": stats_from_qe(qm, e_l1),
            "l2_complete_vs_PROCEED": stats_from_qe(qc, e_pr),
            "l2_complete_vs_MISSING_k": stats_from_qe(qc, e_mk),
            "l2_missing_vs_PROCEED": stats_from_qe(qm, e_pr),
            "l2_missing_vs_MISSING_k": stats_from_qe(qm, e_mk),
        }

    # 4) Typed/nested unseen test by category
    tn_tools = typed2["tools"]["test"]
    tn_ex = typed2["examples"]["test"]
    tn_by_cat = {}
    for cat in ("integer", "number", "boolean", "enum", "array", "object"):
        cex = [e for e in tn_ex if e["category"] == cat]
        qs = model.encode_prompt_last_q([tok.encode(e["prompt"], add_special_tokens=False)[-192:] for e in cex], eos_id, device)
        es = model.encode_option_texts_ids([tok.encode(tn_tools[int(e["tool_id"])]["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for e in cex], eos_id, device)
        tn_by_cat[cat] = stats_from_qe(qs, es)
    out["typed_unseen_test_by_cat"] = tn_by_cat

    print(
        f"  b_opt={out['b_opt']:.3f} menu_scale={out['menu_scale']:.3f} | "
        f"Glaive cos(tr={out['glaive_seen_train']['cos_mean']:+.4f}, te={out['glaive_unseen_test']['cos_mean']:+.4f}) | "
        f"2Hop r1_e2(tr_cos={out['chains2_r1_seen_train_target_e2']['cos_mean']:+.4f}, te_cos={out['chains2_r1_unseen_test_target_e2']['cos_mean']:+.4f}, "
        f"raw||q||2={out['chains2_r1_unseen_test_target_e2']['q_raw_l2_mean']:.1f} -> ||q_hat||rms={out['chains2_r1_unseen_test_target_e2']['q_hat_rms_mean']:.4f}) | "
        f"Typed enum_cos={tn_by_cat['enum']['cos_mean']:+.4f}, obj_cos={tn_by_cat['object']['cos_mean']:+.4f}"
    )
    return out


@torch.no_grad()
def run_bonus_fp8_recal_check_13d(
    unmerged: UnifiedLoopS2LM13dEval,
    p1m_audit: dict,
    device: torch.device,
) -> dict:
    """Apply fp8_e4m3 + 2s closed-form b(q_t) ridge recalibration (frozen dev scalars) on QuantizableCtxServer13d."""
    print("\n[BONUS 2 / FP8 2s Recal] Quantizing merged ctx to fp8_e4m3 + 2s ridge recalibration on WT103 & TinyStories ...")
    t0 = time.time()
    master_fp32 = e13b.extract_master_fp32_ctx_weights(unmerged)
    srv = QuantizableCtxServer13d(unmerged, MODEL_ID, device)
    q_info = srv.apply_quantization_arm("fp8_e4m3", master_fp32, device)

    z_multi = np.load(EXP12A_DIR / "data" / "p1_multi_qwen25.npz")
    rng = np.random.default_rng(SEEDS["fp8_recal_chunks"])
    cal_list = []
    for k in ("wt103_chunks", "ts_chunks", "code_chunks", "math_sci_chunks"):
        arr = z_multi[k]
        idx = rng.choice(len(arr), size=2, replace=False)
        cal_list.append(torch.from_numpy(arr[idx].astype(np.int64)))
    cal_chunks = torch.cat(cal_list, dim=0)

    recal_info = e13b.recalibrate_b_head_ridge(srv, cal_chunks, device)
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
# 6. MAIN
# ==============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="experiments/13d_v2_agentic_fix/runs/v2_13d_agentic_fix/model.pt")
    ap.add_argument("--out", default=str(RESULTS_DIR / "eval_13d_v2_agentic_fix.json"))
    ap.add_argument("--dry-run-smoke", action="store_true", help="Fast smoke dry-run of helpers ONLY (writes to /tmp)")
    ap.add_argument("--allow-dirty-dryrun", action="store_true", help="ONLY permitted with --dry-run-smoke writing to /tmp/")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out_path = Path(args.out)
    git_info = check_clean_git(allow_dirty_dryrun=(args.allow_dirty_dryrun and args.dry_run_smoke), out_path=out_path)
    t0 = time.time()
    device = torch.device(args.device)
    print(f"=== PRE-REGISTERED 6-GATE AUDIT: 13d_v2_agentic_fix [git_sha={git_info['git_sha_short']} clean={not git_info['git_dirty']}] ===")

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    eos_id = int(tok.eos_token_id)
    open_brace_ids = tok.encode(" {", add_special_tokens=False)
    comma_sep_ids = tok.encode(", ", add_special_tokens=False)
    close_brace_ids = tok.encode("}", add_special_tokens=False)

    p1m_audit = json.loads((EXP12A_DIR / "runs" / "p1_multi" / "p1_multi_audit.json").read_text(encoding="utf-8"))
    st_data = json.loads((EXP12A_DIR / "data" / "steering_splits.json").read_text(encoding="utf-8"))
    fr_model = json.loads((EXP12A_DIR / "data" / "fr_verifier.json").read_text(encoding="utf-8"))
    gl13d = json.loads(t13d.GL_13D_PATH.read_text(encoding="utf-8"))
    cues13d = json.loads(t13d.STEER_CUES_13D_PATH.read_text(encoding="utf-8"))
    chains2 = json.loads(t13d.CHAINS_2HOP_13D_PATH.read_text(encoding="utf-8"))
    clarify2 = json.loads(t13d.CLARIFY_PAIRS_13D_PATH.read_text(encoding="utf-8"))
    typed2 = json.loads(t13d.TYPED_NESTED_13D_PATH.read_text(encoding="utf-8"))

    model = UnifiedLoopS2LM13dEval(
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
        menu_scale_init=MENU_SCALE_INIT,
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
        print("\n[DRY-RUN SMOKE] Verifying 4-scalar dev cal + Gates 4/5/6 + q_hat audit + FP8 + MergedCtxServer13d ...")
        cal_t = fit_tau_tool_dev_unified_13d(
            model, gl13d, st_data, chains2, clarify2, tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, device
        )
        cal_s = e13c.fit_tau_steer_dev_multicue_13c(model, tok, st_data, cues13d, eos_id, device)
        cal_d = fit_delta_done_dev_13d(
            model, gl13d, typed2, tok, eos_id, device, open_brace_ids, comma_sep_ids, close_brace_ids,
            n_dev_gl=12, n_dev_tn_per_cat=2, max_new_tokens=32,
        )
        cal_m = fit_delta_missing_dev_13d(model, gl13d, clarify2, typed2, tok, eos_id, device, n_dev_gl=20)
        _, _, _ = e13c.run_gate4_conditional_chaining_13c(
            model, tok, gl13d, chains2, eos_id, device, cal_t["tau_tool_star"], cal_d["delta_done_star"],
            open_brace_ids, comma_sep_ids, close_brace_ids, n_1hop=4, n_2hop_dd=3, n_2hop_dual=2, max_new_tokens=32,
        )
        _, _, _ = run_gate5_clarify_minimal_pairs_13d(
            model, tok, gl13d, clarify2, eos_id, device, cal_t["tau_tool_star"], cal_d["delta_done_star"],
            cal_m["delta_missing_star"], open_brace_ids, comma_sep_ids, close_brace_ids, max_new_tokens=32,
        )
        _, _, _ = e13c.run_gate6_typed_nested_13c(
            model, tok, gl13d, typed2, eos_id, device, cal_t["tau_tool_star"], cal_d["delta_done_star"],
            open_brace_ids, comma_sep_ids, close_brace_ids, max_new_tokens=32,
        )
        _ = run_bonus_qhat_cos_audit_13d(
            model, gl13d, chains2, clarify2, typed2, tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, device
        )
        # Verify MergedCtxServer13d exact logit parity against unmerged model!
        ctx_m = MergedCtxServer13d(model, MODEL_ID, device)
        opt_f = FusedOptEncoder(model, MODEL_ID, device)
        p_t = tok.encode(gl13d["pos_examples"]["test"][0]["prompt"], add_special_tokens=False)[-192:]
        o_t = [tok.encode(it["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for it in gl13d["interfaces"]["test"][:16]]
        e_u = model.encode_option_texts_ids(o_t, eos_id, device)
        e_f = opt_f.encode_option_texts_ids(o_t, eos_id, device)
        q_u = model.encode_prompt_last_q([p_t], eos_id, device)
        q_m = ctx_m.base.model(input_ids=torch.tensor([p_t], dtype=torch.long, device=device)).last_hidden_state[:, -1, :]
        lg_u = model.score_options(q_u, e_u.unsqueeze(0))[0]
        lg_m = ctx_m.score_options(q_m, e_f.unsqueeze(0))[0]
        merge_diff = float((lg_u - lg_m).abs().max().item())
        assert merge_diff < 0.05, f"MergedCtxServer13d logit parity drift too large: {merge_diff}"
        del ctx_m, opt_f
        _ = run_l2_completeness_normal_call_sanity(model, gl13d, typed2, tok, eos_id, device, delta_missing=cal_m["delta_missing_star"])
        _ = run_desc_sec4_routing_13d(model, gl13d, st_data, tok, eos_id, device, tau_tool=cal_t["tau_tool_star"])
        _ = run_bonus_fp8_recal_check_13d(model, p1m_audit, device)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({
            "dry_run_ok": True,
            "tau_tool": cal_t["tau_tool_star"],
            "tau_steer": cal_s["tau_steer_star"],
            "delta_done": cal_d["delta_done_star"],
            "delta_missing": cal_m["delta_missing_star"],
            "merged_logit_max_diff": round(merge_diff, 5),
        }, indent=2) + "\n")
        print(f"[DRY-RUN SMOKE PASS] All 13d eval helpers verified (merge_diff={merge_diff:.4f}) in {time.time() - t0:.1f}s -> {out_path}")
        return

    # ------------------------------------------------------------------
    # UNIFIED DEV-ONLY CALIBRATION (4 SCALARS, ZERO TEST ACCESS)
    # ------------------------------------------------------------------
    print("\n[DEV CALIBRATION] Fitting 4 scalars (tau_tool*, tau_steer*, delta_done*, delta_missing*) STRICTLY on dev ...")
    dev_tool_cal = fit_tau_tool_dev_unified_13d(
        model, gl13d, st_data, chains2, clarify2, tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, device
    )
    dev_steer_cal = e13c.fit_tau_steer_dev_multicue_13c(model, tok, st_data, cues13d, eos_id, device)
    dev_done_cal = fit_delta_done_dev_13d(
        model, gl13d, typed2, tok, eos_id, device, open_brace_ids, comma_sep_ids, close_brace_ids,
        n_dev_gl=140, n_dev_tn_per_cat=10, max_new_tokens=128,
    )
    dev_miss_cal = fit_delta_missing_dev_13d(model, gl13d, clarify2, typed2, tok, eos_id, device, n_dev_gl=200)

    tau_tool = float(dev_tool_cal["tau_tool_star"])
    tau_steer = float(dev_steer_cal["tau_steer_star"])
    delta_done = float(dev_done_cal["delta_done_star"])
    delta_missing = float(dev_miss_cal["delta_missing_star"])
    print(
        f"  Frozen DEV params: tau_tool*={tau_tool:.2f} (bal={dev_tool_cal['dev_states_at_tau_star']['unified_bal']*100:.1f}%, "
        f"states={dev_tool_cal['dev_states_at_tau_star']}) | "
        f"tau_steer*={tau_steer:.2f} (bal={dev_steer_cal['dev_steer_bal_acc']*100:.1f}%, min_mode={dev_steer_cal['min_per_mode_dev_cued_fire']*100:.1f}%) | "
        f"delta_done*={delta_done:+.2f} (dev200 exact={dev_done_cal['dev_at_delta_star']['exact_key_match']*100:.1f}%) | "
        f"delta_missing*={delta_missing:+.2f} (dev comp={dev_miss_cal['dev_at_delta_star']['dev_complete_proceed']*100:.1f}%, "
        f"miss_key={dev_miss_cal['dev_at_delta_star']['dev_missing_exact_key_detect']*100:.1f}%, "
        f"gl={dev_miss_cal['dev_at_delta_star']['dev_glaive_proceed']*100:.1f}%)"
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
    m4_res, sec2_res = e13c.run_m4_and_sec2_13c(
        model, tok, gl13d, st_data, fr_model, eos_id, device,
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
    gate3_res, gate3_pass, gate3_det = e13c.run_gate3_resident_steering_13c(
        model, tok, st_data, fr_model, eos_id, device, n_prompts=30, max_new_tokens=64
    )

    # ------------------------------------------------------------------
    # GATE 4 — CONDITIONAL 1-HOP VS. 2-HOP TOOL CHAINING (n=100)
    # ------------------------------------------------------------------
    gate4_res, gate4_pass, gate4_det = run_gate4_conditional_chaining_13d(
        model, tok, gl13d, chains2, eos_id, device,
        tau_tool=tau_tool, delta_done=delta_done,
        open_brace_ids=open_brace_ids, comma_sep_ids=comma_sep_ids, close_brace_ids=close_brace_ids,
        n_1hop=50, n_2hop_dd=30, n_2hop_dual=20, max_new_tokens=128,
    )

    # ------------------------------------------------------------------
    # GATE 5 — LEVEL-2 `MISSING_PARAM` GATE & CLARIFY-THEN-EXECUTE (n=80)
    # ------------------------------------------------------------------
    gate5_res, gate5_pass, gate5_det = run_gate5_clarify_minimal_pairs_13d(
        model, tok, gl13d, clarify2, eos_id, device,
        tau_tool=tau_tool, delta_done=delta_done, delta_missing=delta_missing,
        open_brace_ids=open_brace_ids, comma_sep_ids=comma_sep_ids, close_brace_ids=close_brace_ids,
        max_new_tokens=128,
    )

    # ------------------------------------------------------------------
    # GATE 6 — NESTED/TYPED LEVEL-2 & MOCK-EXECUTOR GRADING (n=60)
    # ------------------------------------------------------------------
    gate6_res, gate6_pass, gate6_det = e13c.run_gate6_typed_nested_13c(
        model, tok, gl13d, typed2, eos_id, device,
        tau_tool=tau_tool, delta_done=delta_done,
        open_brace_ids=open_brace_ids, comma_sep_ids=comma_sep_ids, close_brace_ids=close_brace_ids,
        max_new_tokens=128,
    )

    l2_comp_normal_sanity = run_l2_completeness_normal_call_sanity(
        model, gl13d, typed2, tok, eos_id, device, delta_missing=delta_missing
    )

    # ------------------------------------------------------------------
    # DESCRIPTIVE BONUS DIAGNOSTICS
    # ------------------------------------------------------------------
    desc_sec4 = run_desc_sec4_routing_13d(model, gl13d, st_data, tok, eos_id, device, tau_tool=tau_tool)
    bonus_qhat = run_bonus_qhat_cos_audit_13d(
        model, gl13d, chains2, clarify2, typed2, tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, device
    )
    bonus_fp8 = run_bonus_fp8_recal_check_13d(model, p1m_audit, device)

    # Serving-only merged-ctx peak VRAM & Batch-1 timing (M=16)
    opt_fused = FusedOptEncoder(model, MODEL_ID, device)
    ctx_merged = MergedCtxServer13d(model, MODEL_ID, device)
    pack = m3a.build_audit3_turns(gl13d, tok, device, n_warmup=50, n_timed=200)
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

    bonus_sec8 = e13c.run_bonus_sec8_merged_13c(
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
            "delta_missing_dev": dev_miss_cal,
        },
        "Gate1_M1_zero_tax": m1_res,
        "Gate2_M3_silent_steering": m3_res,
        "Gate2_M3_suffix_cue_2x2": suffix_2x2,
        "Gate2_M4_autonomous_and_level2": m4_res,
        "Gate2_Sec2_paraphrase_vs_keyswap": sec2_res,
        "Gate3_Sec6_resident_turn2_steering": gate3_res,
        "Gate4_conditional_1hop_2hop_chaining": gate4_res,
        "Gate5_l2_missing_clarify_execute": gate5_res,
        "Gate6_typed_nested_mock_executor": gate6_res,
        "Diagnostic_l2_completeness_normal_calls": l2_comp_normal_sanity,
        "Bonus0_Sec4_routing_and_G2": desc_sec4,
        "Bonus1_qhat_and_seen_unseen_cosine": bonus_qhat,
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
    print(f"SUMMARY — 6 PRE-REGISTERED GATES (13d_v2_agentic_fix) [git_sha={git_info['git_sha_short']}, {out['total_seconds']}s]")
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
