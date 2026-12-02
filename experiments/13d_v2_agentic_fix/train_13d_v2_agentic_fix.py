#!/usr/bin/env python3
"""Pre-registered Experiment 13d_v2_agentic_fix (OMM v2 Work Order 2b):
Fixes the four root causes diagnosed on 13c_v2_agentic_loop (Qwen2.5-0.5B, 3,200 steps, seed 0):

  1. RMS-Normalized Menu Query (`q_hat`) in S2 Option Scoring ONLY:
     `q_hat = q_t / sqrt(mean(q_t^2) + 1e-6)`, `score = menu_scale * (q_hat · e_opt) + b_opt`,
     with learnable `menu_scale` (init 8.5, clamped [1.0, 25.0]). Leaves `q_t` fed to frozen
     `W_vocab` and `b(q_t)` 100% untouched so WT103 Step-0 NLL matches P1_multi identically while
     eliminating the 2-hop post-<tool_response_1> norm collapse (224 -> 104).
  2. High-Diversity Train/Dev Tool Families (strictly preserving 13c held-out test splits verbatim):
     - `chains_2hop_13d`: 1,071 distinct train families (64 data-dep + 1,007 real Glaive dual-intent),
       137 dev families (sampled 50/50 data-dependent vs. sequential-dual).
     - `clarify_pairs_13d`: 226 distinct train tool names (588 real Glaive mined + 989 synth pairs)
       + 3,786 natural Glaive clarify dialogs with inferred missing_key (1,717 single-missing-key).
     - `typed_nested_13d`: 104 distinct train tools across all 6 categories (22 enum, 22 nested object,
       15 each integer/number/boolean/array), category-balanced in L2 training.
  3. Level-2 Pre-JSON `MISSING_PARAM` Completeness Gate (0.0 prompt schema tokens on normal calls):
     - Keeps Level-1 pure intent routing (fires `e_tool` on BOTH complete and missing-arg prompts;
       ZERO Level-1 missing-arg negative contrasts).
     - After Level-1 fires `e_tool`, if `required_keys` is non-empty, scores the pre-JSON completeness
       submenu at `q_hat` (0 extra forward passes, 0 R_in JSON temptation):
         `{ E_opt("PROCEED: " + tool_opt_text) } U { E_opt("MISSING: <tool> | <req_k> | <type> | <desc>") }`
       with one dev-calibrated scalar `delta_missing*` added to the MISSING candidates.
     - If `PROCEED` wins: normal zero-text Level-2 JSON decode (0.0 prompt schema tokens).
     - If `MISSING(k*)` wins: abort JSON (0% raw JSON hallucination by construction), append ONLY
       `"\n[CLARIFY: <key> (<desc>)]\n"`, decode a targeted clarifying question, and complete
       execution in resident Turn 2 (`L1 fire -> L2 PROCEED -> L2 JSON`, 0.00 ms replay).
  4. Clean Expanded Steering Cues + Stabilized `opt-LoRA` Generalization:
     - Zero cross-mode negative mentions or bullet/number clashes in `expanded_steering_cues_13d`.
     - `opt-LoRA` LR = 0.5x `ctx-LoRA` LR (`2.5e-5` vs `5e-5`), `wd = 0.02`, `dropout = 0.10`.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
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
DATA_DIR = HERE / "data"

sys.path.insert(0, str(EXP12F_DIR))
sys.path.insert(0, str(EXP13A_DIR))
sys.path.insert(0, str(EXP13C_DIR))
from common import MODEL_ID, print  # noqa: E402
import train_12f as t12f  # noqa: E402
import train_12f_v6_level2 as tl2  # noqa: E402
import train_13a_v2_multiturn_l2 as t13a  # noqa: E402
import train_13c_v2_agentic_loop as t13c  # noqa: E402

UnifiedLoopS2LM = tl2.UnifiedLoopS2LM
chunked_s2_bce_loss = tl2.chunked_s2_bce_loss
STEERING_MODES = t12f.STEERING_MODES
MENU_SIZES = tl2.MENU_SIZES
MENU_PROBS = tl2.MENU_PROBS

DONE_OPT_TEXT = tl2.DONE_OPT_TEXT
key_prefix_ids = tl2.key_prefix_ids
value_target_ids = tl2.value_target_ids
encode_tool_response_block_ids = t13a.encode_tool_response_block_ids
format_param_opt_13c = t13c.format_param_opt_13c
parse_option_text_13c = t13c.parse_option_text_13c
shuffle_option_text_13c = t13c.shuffle_option_text_13c
plan_l2_call_13c = t13c.plan_l2_call_13c
materialize_l2_plan_embeds = t13c.materialize_l2_plan_embeds
decode_level2_kv_13c = t13c.decode_level2_kv_13c
_eval_l2_plans_loss = t13c._eval_l2_plans_loss
_sample_glaive_distractor_iids = t13c._sample_glaive_distractor_iids

GL_13D_PATH = DATA_DIR / "glaive_enriched_13d.json"
CHAINS_2HOP_13D_PATH = DATA_DIR / "chains_2hop_13d.json"
CLARIFY_PAIRS_13D_PATH = DATA_DIR / "clarify_pairs_13d.json"
TYPED_NESTED_13D_PATH = DATA_DIR / "typed_nested_13d.json"
STEER_CUES_13D_PATH = DATA_DIR / "expanded_steering_cues_13d.json"

OPT_MAX_TOK_L1 = 128
OPT_MAX_TOK_L2 = 64
MENU_SCALE_INIT = 8.5
MENU_SCALE_MIN = 1.0
MENU_SCALE_MAX = 25.0


# ==============================================================================
# 1. RMS-NORMALIZED MENU QUERY (`q_hat`) MODEL WRAPPER & OPTIMIZER
# ==============================================================================

def rms_norm_q(q: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMS-normalize hidden state `q` along the last dimension (`||q_hat||_rms == 1.0`).

    Applied EXCLUSIVELY inside S2 option-menu dot products (`score_options` and
    `score_options_detached_opt`), NEVER altering `q_t` fed to `W_vocab` or `b(q_t)`.
    """
    qf = q.float()
    return qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps)


class UnifiedLoopS2LM13d(UnifiedLoopS2LM):
    """UnifiedLoopS2LM upgraded with RMS-normalized S2 menu query `q_hat` and learnable `menu_scale`."""

    def __init__(self, *args, menu_scale_init: float = MENU_SCALE_INIT, **kwargs):
        super().__init__(*args, **kwargs)
        self.opt_head.menu_scale = nn.Parameter(
            torch.tensor(float(menu_scale_init), dtype=torch.float32, device=self.opt_head.b_opt.device)
        )

    def effective_menu_scale(self) -> torch.Tensor:
        return self.opt_head.menu_scale.float().clamp(MENU_SCALE_MIN, MENU_SCALE_MAX)

    def scale_q_for_dot(self, q_cut: torch.Tensor) -> torch.Tensor:
        """Return `effective_menu_scale * rms_norm_q(q_cut)` so `(e @ q_s) + b_opt == score_options(q, e)`."""
        return self.effective_menu_scale() * rms_norm_q(q_cut)

    def score_options(self, q_cut: torch.Tensor, opt_rep: torch.Tensor) -> torch.Tensor:
        q_hat = rms_norm_q(q_cut)
        scale = self.effective_menu_scale()
        return scale * (q_hat.unsqueeze(1) * opt_rep.float()).sum(dim=-1) + self.opt_head.b_opt.float()

    def score_options_detached_opt(self, q_cut: torch.Tensor, opt_rep: torch.Tensor) -> torch.Tensor:
        """Score menu options with detached `opt_rep`, `menu_scale`, and `b_opt` (for post-response NULL hinges)."""
        q_hat = rms_norm_q(q_cut)
        scale = self.effective_menu_scale().detach()
        return scale * (q_hat.unsqueeze(1) * opt_rep.detach().float()).sum(dim=-1) + self.opt_head.b_opt.detach().float()


def configure_13d_optim(
    model: UnifiedLoopS2LM13d,
    trunk_lr: float = 5e-5,
    opt_lora_lr: float = 2.5e-5,
    opt_head_lr: float = 1.5e-4,
    scalar_lr: float = 5e-3,
    opt_lora_dropout: float = 0.10,
    opt_head_dropout: float = 0.12,
    opt_lora_wd: float = 0.02,
    opt_head_wd: float = 0.015,
) -> tuple[list[dict], dict]:
    """Stabilized 13d optimizer groups: `opt-LoRA` at 0.5x `ctx-LoRA` LR with wd=0.02 & dropout=0.10."""
    for m in model.modules():
        if hasattr(m, "has_opt_lora") and m.has_opt_lora and hasattr(m, "opt_drop"):
            m.opt_drop.p = opt_lora_dropout
    for sub in (model.opt_bi, model.opt_head):
        for m in sub.modules():
            if isinstance(m, nn.Dropout):
                m.p = opt_head_dropout

    trunk_decay, trunk_nodecay = [], []
    opt_lora_decay, opt_lora_nodecay = [], []
    reinj_decay, opt_head_decay, opt_head_nodecay, opt_scalars = [], [], [], []
    counts = {
        "ctx_lora": 0,
        "b_head": 0,
        "opt_lora": 0,
        "opt_bi": 0,
        "opt_head": 0,
        "reinj_adapter": 0,
    }

    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_opt_lora = "opt_lora_" in n
        is_trunk = (not is_opt_lora) and (
            n.endswith(".lora_A") or n.endswith(".lora_B") or n.startswith("b_head.")
        )
        is_decay = (p.ndim >= 2) and (not n.startswith("b_head."))

        if is_trunk:
            (trunk_decay if is_decay else trunk_nodecay).append(p)
            counts["b_head" if n.startswith("b_head.") else "ctx_lora"] += p.numel()
        elif is_opt_lora:
            (opt_lora_decay if is_decay else opt_lora_nodecay).append(p)
            counts["opt_lora"] += p.numel()
        else:
            if p.ndim == 0 and n.startswith("opt_head."):
                opt_scalars.append(p)
            elif is_decay and n.startswith("reinj_adapter."):
                reinj_decay.append(p)
            elif is_decay:
                opt_head_decay.append(p)
            else:
                opt_head_nodecay.append(p)
            if n.startswith("opt_bi."):
                counts["opt_bi"] += p.numel()
            elif n.startswith("reinj_adapter."):
                counts["reinj_adapter"] += p.numel()
            else:
                counts["opt_head"] += p.numel()

    groups = []
    if trunk_decay:
        groups.append({"params": trunk_decay, "lr": trunk_lr, "weight_decay": 0.01})
    if trunk_nodecay:
        groups.append({"params": trunk_nodecay, "lr": trunk_lr, "weight_decay": 0.0})
    if opt_lora_decay:
        groups.append({"params": opt_lora_decay, "lr": opt_lora_lr, "weight_decay": opt_lora_wd})
    if opt_lora_nodecay:
        groups.append({"params": opt_lora_nodecay, "lr": opt_lora_lr, "weight_decay": 0.0})
    if reinj_decay:
        groups.append({"params": reinj_decay, "lr": opt_head_lr, "weight_decay": 0.01})
    if opt_head_decay:
        groups.append({"params": opt_head_decay, "lr": opt_head_lr, "weight_decay": opt_head_wd})
    if opt_head_nodecay:
        groups.append({"params": opt_head_nodecay, "lr": opt_head_lr, "weight_decay": 0.0})
    if opt_scalars:
        groups.append({"params": opt_scalars, "lr": scalar_lr, "weight_decay": 0.0})

    counts["total_trainable"] = sum(counts.values())
    counts["total_base"] = sum(p.numel() for p in model.base.parameters() if not p.requires_grad)
    return groups, counts


# ==============================================================================
# 2. GIT HYGIENE & LEVEL-2 PRE-JSON `MISSING_PARAM` COMPLETENESS HELPERS
# ==============================================================================

def check_clean_git(allow_dirty_smoke: bool = False, output_dir: Path | None = None, steps: int = 3200) -> dict:
    """Assert git working tree is completely clean before running training."""
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip()
    if status != "":
        is_tmp_smoke = (
            allow_dirty_smoke
            and steps <= 100
            and output_dir is not None
            and str(output_dir.resolve()).startswith("/tmp/")
        )
        if not is_tmp_smoke:
            raise RuntimeError(f"Refusing to run training on dirty git tree:\n{status}")
    sha_full = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    sha_short = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    return {
        "git_sha": sha_full,
        "git_sha_short": sha_short,
        "git_branch": branch,
        "git_dirty": status != "",
    }


def format_proceed_opt_13d(tool_opt_text: str) -> str:
    """Canonical `PROCEED` option text for the Level-2 pre-JSON completeness submenu."""
    return f"PROCEED: {tool_opt_text}"


def format_missing_opt_13d(tool_name: str, key: str, param_spec: dict | None = None) -> str:
    """Canonical `MISSING` option text for a single required parameter."""
    if not param_spec:
        return f"MISSING: {tool_name} | {key}"
    ptype = str(param_spec.get("type", "") or "").strip()
    pdesc = str(param_spec.get("desc", "") or "").strip()
    parts = [f"MISSING: {tool_name}", key]
    if ptype:
        parts.append(ptype)
    if pdesc:
        parts.append(pdesc)
    return " | ".join(parts)


def format_clarify_cue_13d(key: str, param_spec: dict | None = None) -> str:
    """Minimal internal clarify cue hydrated ONLY when `MISSING(k*)` wins (0.0 tokens on PROCEED)."""
    pdesc = str((param_spec or {}).get("desc", "") or "").strip().rstrip(".")
    if pdesc:
        return f"\n[CLARIFY: {key} ({pdesc})]\n"
    return f"\n[CLARIFY: {key}]\n"


@torch.no_grad()
def score_l2_completeness_13d(
    model,
    q_cut: torch.Tensor,
    e_proceed: torch.Tensor,
    e_missing_opts: torch.Tensor,
    req_keys: list[str],
    delta_missing: float = 0.0,
    check_perm_rng: np.random.Generator | None = None,
) -> dict:
    """Score Level-2 pre-JSON completeness submenu `{PROCEED} U {MISSING(req_k)}` at `q_cut`.

    Zero extra forward passes (`q_cut` is the live Level-1 hidden state). Applies one scalar
    `delta_missing` to all `MISSING(req_k)` logits (symmetric to `delta_done`).
    """
    if len(req_keys) == 0:
        return {
            "decision": "PROCEED",
            "missing_key": None,
            "missing_idx": -1,
            "proceed_lg": 0.0,
            "best_missing_lg": -999.0,
            "best_missing_key_raw": None,
            "margin_proceed_minus_missing": 999.0,
            "order_diff": 0.0,
        }

    e_bank = torch.cat([e_proceed.float().unsqueeze(0), e_missing_opts.float()], dim=0).unsqueeze(0)
    lg = model.score_options(q_cut, e_bank)[0]

    order_diff = 0.0
    if check_perm_rng is not None and e_bank.shape[1] > 1:
        perm = check_perm_rng.permutation(e_bank.shape[1]).tolist()
        lg_p = model.score_options(q_cut, e_bank[:, perm, :])[0]
        order_diff = float((lg_p - lg[perm]).abs().max().item())

    proc_lg = float(lg[0].item())
    miss_lgs = lg[1:]
    best_m_idx = int(miss_lgs.argmax().item())
    best_m_lg = float(miss_lgs[best_m_idx].item())

    lg_adj = lg.clone()
    lg_adj[1:] = lg_adj[1:] + float(delta_missing)
    win = int(lg_adj.argmax().item())
    if win == 0:
        return {
            "decision": "PROCEED",
            "missing_key": None,
            "missing_idx": -1,
            "proceed_lg": proc_lg,
            "best_missing_lg": best_m_lg,
            "best_missing_key_raw": req_keys[best_m_idx],
            "margin_proceed_minus_missing": proc_lg - best_m_lg,
            "order_diff": order_diff,
        }
    return {
        "decision": "MISSING",
        "missing_key": req_keys[win - 1],
        "missing_idx": win - 1,
        "proceed_lg": proc_lg,
        "best_missing_lg": best_m_lg,
        "best_missing_key_raw": req_keys[best_m_idx],
        "margin_proceed_minus_missing": proc_lg - best_m_lg,
        "order_diff": order_diff,
    }


# ==============================================================================
# 3. HIGH-DIVERSITY 13d POOLS PRETOKENIZATION
# ==============================================================================

def pretokenize_13d_pools(
    tok,
    gl13d: dict,
    st_data: dict,
    cues13d: dict,
    chains2: dict,
    clarify2: dict,
    typed2: dict,
    eos_id: int,
) -> dict:
    t0 = time.time()
    train_tools = gl13d["tools"]["train"]
    train_ifaces = gl13d["interfaces"]["train"]
    n_tools = len(train_tools)
    n_ifaces = len(train_ifaces)

    iface_opt_ids = [tok.encode(it["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for it in train_ifaces]
    iface_opt_parsed = [parse_option_text_13c(it["option_text"]) for it in train_ifaces]

    tool_fam = [int(t["family_id"]) for t in train_tools]
    tool_default_iid = [int(t["default_interface_id"]) for t in train_tools]
    tool_iface_ids = [[int(i) for i in t["interface_ids"]] for t in train_tools]
    tool_iface_probs = []
    for iids in tool_iface_ids:
        cnts = np.array([max(1, int(train_ifaces[i]["count"])) for i in iids], dtype=np.float64)
        tool_iface_probs.append(cnts / cnts.sum())

    hard_nbrs = [
        [int(j) for j in t.get("hard_neighbors", []) if int(j) != tid and tool_fam[int(j)] != tool_fam[tid]]
        for tid, t in enumerate(train_tools)
    ]

    pos_train = gl13d["pos_examples"]["train"]
    pos_train_with_req = [
        ex for ex in pos_train
        if len(train_ifaces[int(ex["interface_id"])].get("required_keys") or []) >= 1
    ]
    gl_pos_by_iid: dict[int, list[dict]] = defaultdict(list)
    for ex in pos_train:
        gl_pos_by_iid[int(ex["interface_id"])].append(ex)

    nat_clar_all = gl13d["natural_clarify_train"]
    nat_clar_inferred = [
        r for r in nat_clar_all
        if len(r.get("missing_keys_inferred") or []) >= 1
        and len(train_ifaces[int(r["interface_id"])].get("required_keys") or []) >= 1
        and all(k in (train_ifaces[int(r["interface_id"])].get("required_keys") or []) for k in r["missing_keys_inferred"])
    ]
    nat_clar_single = [r for r in nat_clar_inferred if len(r["missing_keys_inferred"]) == 1]
    nat_clar_paired = [r for r in nat_clar_inferred if int(r["interface_id"]) in gl_pos_by_iid]

    # 2-Hop chains split into data_dependent vs sequential_dual for exact 50/50 balanced sampling
    c2_tools = chains2["tools"]["train"]
    c2_opt_ids = [tok.encode(t["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for t in c2_tools]
    c2_opt_parsed = [parse_option_text_13c(t["option_text"]) for t in c2_tools]
    c2_eps_train = chains2["episodes"]["train"]
    c2_eps_dd = [ep for ep in c2_eps_train if ep["kind"] == "data_dependent"]
    c2_eps_dual = [ep for ep in c2_eps_train if ep["kind"] == "sequential_dual"]
    assert len(c2_eps_dd) > 0 and len(c2_eps_dual) > 0

    # Clarify minimal pairs split into glaive_mined vs synth for exact 50/50 balanced sampling
    cl_tools = clarify2["tools"]["train"]
    cl_opt_ids = [tok.encode(t["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for t in cl_tools]
    cl_opt_parsed = [parse_option_text_13c(t["option_text"]) for t in cl_tools]
    cl_pairs_train = clarify2["pairs"]["train"]
    cl_pairs_glaive = [p for p in cl_pairs_train if p.get("source") == "glaive_mined"]
    cl_pairs_synth = [p for p in cl_pairs_train if p.get("source") != "glaive_mined"]
    assert len(cl_pairs_glaive) > 0 and len(cl_pairs_synth) > 0

    # Typed/nested tools grouped by category for uniform 6-category coverage
    tn_tools = typed2["tools"]["train"]
    tn_opt_ids = [tok.encode(t["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for t in tn_tools]
    tn_opt_parsed = [parse_option_text_13c(t["option_text"]) for t in tn_tools]
    tn_ex_train = typed2["examples"]["train"]
    tn_cats = ("integer", "number", "boolean", "enum", "array", "object")
    tn_ex_by_cat = {c: [ex for ex in tn_ex_train if ex["category"] == c] for c in tn_cats}
    for c in tn_cats:
        assert len(tn_ex_by_cat[c]) > 0, f"Empty typed_nested category {c}"

    # Clean expanded train steering cues (re-assert zero test overlap & no "francophone")
    desc_train_ids = {
        m: [tok.encode(d, add_special_tokens=False)[:64] for d in st_data["desc_train"][m]]
        for m in STEERING_MODES
    }
    refusal_train_ids = [tok.encode(" " + r, add_special_tokens=False)[:48] + [eos_id] for r in st_data["refusal_train"]]

    cue_train_13d = {}
    for m in STEERING_MODES:
        tr_list = list(cues13d["train"][m])
        te_set = {c.strip().lower() for c in st_data["cue_eval"][m][1:3]}
        tr_set = {c.strip().lower() for c in tr_list}
        assert len(tr_list) >= 12
        assert tr_set.isdisjoint(te_set)
        assert all("francophone" not in c for c in tr_set)
        cue_train_13d[m] = tr_list

    print(
        f"[13d pools] gl_ifaces={n_ifaces} gl_pos_req={len(pos_train_with_req)}/{len(pos_train)} "
        f"mt_1hop={len(gl13d['multiturn_examples']['train'])} nat_clar(inf={len(nat_clar_inferred)}, 1key={len(nat_clar_single)}) | "
        f"2hop(dd={len(c2_eps_dd)}, dual={len(c2_eps_dual)}, tools={len(c2_tools)}) | "
        f"clar(gl={len(cl_pairs_glaive)}, syn={len(cl_pairs_synth)}, tools={len(cl_tools)}) | "
        f"typed(ex={len(tn_ex_train)}, tools={len(tn_tools)}) | pretok in {time.time() - t0:.2f}s"
    )
    return {
        "train_tools": train_tools,
        "train_ifaces": train_ifaces,
        "n_tools": n_tools,
        "n_ifaces": n_ifaces,
        "tool_fam": tool_fam,
        "tool_default_iid": tool_default_iid,
        "tool_iface_ids": tool_iface_ids,
        "tool_iface_probs": tool_iface_probs,
        "hard_nbrs": hard_nbrs,
        "iface_opt_ids": iface_opt_ids,
        "iface_opt_parsed": iface_opt_parsed,
        "pos_train": pos_train,
        "pos_train_with_req": pos_train_with_req,
        "gl_pos_by_iid": gl_pos_by_iid,
        "notool_train": gl13d["notool_chat"]["train"],
        "mt_1hop_train": gl13d["multiturn_examples"]["train"],
        "nat_clar_all": nat_clar_all,
        "nat_clar_inferred": nat_clar_inferred,
        "nat_clar_single": nat_clar_single,
        "nat_clar_paired": nat_clar_paired,
        "c2_tools": c2_tools,
        "c2_opt_ids": c2_opt_ids,
        "c2_opt_parsed": c2_opt_parsed,
        "c2_eps_train": c2_eps_train,
        "c2_eps_dd": c2_eps_dd,
        "c2_eps_dual": c2_eps_dual,
        "cl_tools": cl_tools,
        "cl_opt_ids": cl_opt_ids,
        "cl_opt_parsed": cl_opt_parsed,
        "cl_pairs_train": cl_pairs_train,
        "cl_pairs_glaive": cl_pairs_glaive,
        "cl_pairs_synth": cl_pairs_synth,
        "tn_tools": tn_tools,
        "tn_opt_ids": tn_opt_ids,
        "tn_opt_parsed": tn_opt_parsed,
        "tn_ex_train": tn_ex_train,
        "tn_cats": tn_cats,
        "tn_ex_by_cat": tn_ex_by_cat,
        # Keys read directly by t12f.compute_steer_reinj_loss_v3 / compute_steer_menu_loss_v3
        "desc_train_ids": desc_train_ids,
        "cue_train_12f": cue_train_13d,
        "refusal_train_ids": refusal_train_ids,
        "train_prose": st_data["train_prose"],
        "train_fr_pairs": st_data["train_fr_pairs"],
    }


def _sample_c2_ep_balanced(pools: dict, py_rng: np.random.Generator) -> dict:
    pool = pools["c2_eps_dd"] if py_rng.random() < 0.50 else pools["c2_eps_dual"]
    return pool[int(py_rng.integers(0, len(pool)))]


def _sample_cl_pair_balanced(pools: dict, py_rng: np.random.Generator) -> dict:
    pool = pools["cl_pairs_glaive"] if py_rng.random() < 0.50 else pools["cl_pairs_synth"]
    return pool[int(py_rng.integers(0, len(pool)))]


def _sample_tn_ex_balanced(pools: dict, py_rng: np.random.Generator) -> dict:
    cat = pools["tn_cats"][int(py_rng.integers(0, len(pools["tn_cats"])))]
    pool = pools["tn_ex_by_cat"][cat]
    return pool[int(py_rng.integers(0, len(pool)))]


# ==============================================================================
# 4. EVERY-STEP LOSS 2: PURE-INTENT VARIABLE-M LEVEL-1 TOOL MENU (NO MISSING NEG!)
# ==============================================================================

def compute_tool_menu_loss_13d(
    model: UnifiedLoopS2LM13d,
    pools: dict,
    tok,
    eos_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
    menu_size: int = 16,
    rank_weight: float = 0.15,
    null_hinge_weight: float = 0.02,
    augment: bool = True,
) -> tuple[torch.Tensor, int]:
    """Unified 10-row pure-intent variable-M Level-1 routing loss (7 pos / 3 null).

    Batch composition (B = 10):
      - Rows 0..2 (3 rows): Glaive positive aligned rows (`e_tool = 1.0`, hard + random distractors).
      - Rows 3..5 (3 rows): Glaive NULL rows (1 `notool` chat, 1 `prose`, 1 `hard-deleted` tool).
      - Row 6 (1 row): Category-balanced `typed_nested` positive row (`e_tn = 1.0`).
      - Row 7 (1 row): 50/50 balanced `chains_2hop` Turn-1 positive row (`e_tool1 = 1.0`, `e_tool2 = 0.0`).
      - Rows 8..9 (2 rows): Clarify PURE INTENT routing (`complete_prompt -> e_tool = 1.0` AND
        `missing_prompt -> e_tool = 1.0`! ZERO missing-arg Level-1 negative contrasts!).
    """
    n_tools = pools["n_tools"]
    tool_fam = pools["tool_fam"]
    hard_nbrs = pools["hard_nbrs"]
    pos_ex = pools["pos_train"]
    notool = pools["notool_train"]
    prose = pools["train_prose"]

    perm_tools = py_rng.permutation(n_tools).tolist()
    pool_target = min(len(set(tool_fam)), menu_size + 24)
    shared_pool, seen_fams = [], set()
    for t in perm_tools:
        f = tool_fam[t]
        if f not in seen_fams:
            seen_fams.add(f)
            shared_pool.append(t)
            if len(shared_pool) >= pool_target:
                break
    batch_dist_iid: dict[int, int] = {}

    def get_gl_iid(tid: int) -> int:
        iid = batch_dist_iid.get(tid)
        if iid is None:
            iids = pools["tool_iface_ids"][tid]
            iid = iids[0] if len(iids) == 1 else int(py_rng.choice(iids, p=pools["tool_iface_probs"][tid]))
            batch_dist_iid[tid] = iid
        return iid

    n_hard_pos = 7 if menu_size == 16 else 12
    n_hard_del = 8 if menu_size == 16 else 14

    prompt_ids_list: list[list[int]] = []
    menu_keys: list[list[tuple[str, int]]] = []
    labels: list[list[float]] = []
    true_slots: list[int] = []

    # ---- Rows 0..2: 3 Glaive positive rows ----
    for _ in range(3):
        ex = pos_ex[int(py_rng.integers(0, len(pos_ex)))]
        tid = int(ex["tool_id"])
        pos_iid = int(ex["interface_id"])
        p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
        used_fams = {tool_fam[tid]}
        nbrs = list(hard_nbrs[tid])
        py_rng.shuffle(nbrs)
        hard_sel = []
        for nb in nbrs:
            if len(hard_sel) >= n_hard_pos:
                break
            f = tool_fam[nb]
            if f not in used_fams:
                used_fams.add(f)
                hard_sel.append(nb)
        rand_iids = _sample_glaive_distractor_iids(
            pools, py_rng, menu_size - 1 - len(hard_sel), shared_pool, batch_dist_iid, used_fams
        )
        cands = [("gl", pos_iid)] + [("gl", get_gl_iid(t)) for t in hard_sel] + [("gl", i) for i in rand_iids]
        lbl = [1.0] + [0.0] * (menu_size - 1)
        perm = py_rng.permutation(menu_size).tolist()
        prompt_ids_list.append(p_ids)
        menu_keys.append([cands[j] for j in perm])
        labels.append([lbl[j] for j in perm])
        true_slots.append(perm.index(0))

    # ---- Rows 3..5: 3 Deterministic Glaive NULL rows (chat, prose, hard-deleted) ----
    for kind in (0, 1, 2):
        if kind == 0:
            ex = notool[int(py_rng.integers(0, len(notool)))]
            p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
            d_iids = _sample_glaive_distractor_iids(pools, py_rng, menu_size, shared_pool, batch_dist_iid)
        elif kind == 1:
            ex = prose[int(py_rng.integers(0, len(prose)))]
            p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
            d_iids = _sample_glaive_distractor_iids(pools, py_rng, menu_size, shared_pool, batch_dist_iid)
        else:
            ex = pos_ex[int(py_rng.integers(0, len(pos_ex)))]
            tid = int(ex["tool_id"])
            p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
            used_fams = {tool_fam[tid]}
            nbrs = list(hard_nbrs[tid])
            py_rng.shuffle(nbrs)
            hard_sel = []
            for nb in nbrs:
                if len(hard_sel) >= n_hard_del:
                    break
                f = tool_fam[nb]
                if f not in used_fams:
                    used_fams.add(f)
                    hard_sel.append(nb)
            rand_iids = _sample_glaive_distractor_iids(
                pools, py_rng, menu_size - len(hard_sel), shared_pool, batch_dist_iid, used_fams
            )
            d_iids = [get_gl_iid(t) for t in hard_sel] + rand_iids
            py_rng.shuffle(d_iids)
        prompt_ids_list.append(p_ids)
        menu_keys.append([("gl", i) for i in d_iids])
        labels.append([0.0] * menu_size)
        true_slots.append(-1)

    # ---- Row 6: Category-balanced typed_nested positive row ----
    tn_ex = _sample_tn_ex_balanced(pools, py_rng)
    tn_tid = int(tn_ex["tool_id"])
    other_tn = [t["id"] for t in pools["tn_tools"] if t["id"] != tn_tid]
    py_rng.shuffle(other_tn)
    n_sib_tn = min(3, len(other_tn), menu_size - 1)
    gl_tn_d = _sample_glaive_distractor_iids(pools, py_rng, menu_size - 1 - n_sib_tn, shared_pool, batch_dist_iid)
    cands_tn = [("tn", tn_tid)] + [("tn", t) for t in other_tn[:n_sib_tn]] + [("gl", i) for i in gl_tn_d]
    lbl_tn = [1.0] + [0.0] * (menu_size - 1)
    perm_tn = py_rng.permutation(menu_size).tolist()
    prompt_ids_list.append(tok.encode(tn_ex["prompt"], add_special_tokens=False)[-192:])
    menu_keys.append([cands_tn[j] for j in perm_tn])
    labels.append([lbl_tn[j] for j in perm_tn])
    true_slots.append(perm_tn.index(0))

    # ---- Row 7: 50/50 balanced chains_2hop Turn-1 positive row (tool_1=1.0, tool_2=HARD NEG 0.0) ----
    c2_ep = _sample_c2_ep_balanced(pools, py_rng)
    t1_id, t2_id = int(c2_ep["tool1_id"]), int(c2_ep["tool2_id"])
    other_c2 = [t["id"] for t in pools["c2_tools"] if t["id"] not in (t1_id, t2_id)]
    py_rng.shuffle(other_c2)
    n_sib_c2 = min(3, len(other_c2), menu_size - 2)
    gl_c2_d = _sample_glaive_distractor_iids(pools, py_rng, menu_size - 2 - n_sib_c2, shared_pool, batch_dist_iid)
    cands_c2 = [("c2", t1_id), ("c2", t2_id)] + [("c2", t) for t in other_c2[:n_sib_c2]] + [("gl", i) for i in gl_c2_d]
    lbl_c2 = [1.0] + [0.0] * (menu_size - 1)
    perm_c2 = py_rng.permutation(menu_size).tolist()
    prompt_ids_list.append(tok.encode(c2_ep["prompt"], add_special_tokens=False)[-192:])
    menu_keys.append([cands_c2[j] for j in perm_c2])
    labels.append([lbl_c2[j] for j in perm_c2])
    true_slots.append(perm_c2.index(0))

    # ---- Rows 8 & 9: Clarify PURE INTENT Routing (BOTH complete AND missing fire e_tool = 1.0!) ----
    use_cl_pairs = (py_rng.random() < 0.75) or (len(pools["nat_clar_paired"]) == 0)
    if use_cl_pairs:
        cp = _sample_cl_pair_balanced(pools, py_rng)
        cl_tid = int(cp["tool_id"])
        p_comp = tok.encode(cp["complete_prompt"], add_special_tokens=False)[-192:]
        p_miss = tok.encode(cp["missing_prompt"], add_special_tokens=False)[-192:]
        cl_fam = int(pools["cl_tools"][cl_tid]["family_id"])
        other_cl = [t["id"] for t in pools["cl_tools"] if t["id"] != cl_tid and int(t["family_id"]) != cl_fam]
        py_rng.shuffle(other_cl)
        n_sib_cl = min(3, len(other_cl), menu_size - 1)
        gl_cl_d = _sample_glaive_distractor_iids(pools, py_rng, menu_size - 1 - n_sib_cl, shared_pool, batch_dist_iid)
        cands_cl = [("cl", cl_tid)] + [("cl", t) for t in other_cl[:n_sib_cl]] + [("gl", i) for i in gl_cl_d]
    else:
        nc = pools["nat_clar_paired"][int(py_rng.integers(0, len(pools["nat_clar_paired"])))]
        nc_iid = int(nc["interface_id"])
        nc_tid = int(nc["tool_id"])
        comp_pool = pools["gl_pos_by_iid"][nc_iid]
        comp_ex = comp_pool[int(py_rng.integers(0, len(comp_pool)))]
        p_comp = tok.encode(comp_ex["prompt"], add_special_tokens=False)[-192:]
        p_miss = tok.encode(nc["t1_prompt"], add_special_tokens=False)[-192:]
        used_f = {tool_fam[nc_tid]}
        gl_nc_d = _sample_glaive_distractor_iids(pools, py_rng, menu_size - 1, shared_pool, batch_dist_iid, used_f)
        cands_cl = [("gl", nc_iid)] + [("gl", i) for i in gl_nc_d]

    perm_cl = py_rng.permutation(menu_size).tolist()
    cands_cl_p = [cands_cl[j] for j in perm_cl]
    cl_slot = perm_cl.index(0)
    lbl_pos = [1.0 if j == cl_slot else 0.0 for j in range(menu_size)]

    # BOTH complete (Row 8) and missing-arg (Row 9) have label 1.0 on e_tool!
    prompt_ids_list.append(p_comp)
    menu_keys.append(cands_cl_p)
    labels.append(lbl_pos)
    true_slots.append(cl_slot)

    prompt_ids_list.append(p_miss)
    menu_keys.append(cands_cl_p)
    labels.append(lbl_pos)
    true_slots.append(cl_slot)

    B = len(prompt_ids_list)
    q_cut = model.encode_prompt_last_q(prompt_ids_list, eos_id, device)

    flat_keys = [k for row in menu_keys for k in row]
    uniq_keys = sorted(set(flat_keys))
    k_to_u = {k: u for u, k in enumerate(uniq_keys)}

    def encode_opt_key(k: tuple[str, int]) -> list[int]:
        src, idx = k
        if not augment:
            if src == "gl":
                return pools["iface_opt_ids"][idx]
            if src == "tn":
                return pools["tn_opt_ids"][idx]
            if src == "c2":
                return pools["c2_opt_ids"][idx]
            return pools["cl_opt_ids"][idx]
        if src == "gl":
            parsed = pools["iface_opt_parsed"][idx]
        elif src == "tn":
            parsed = pools["tn_opt_parsed"][idx]
        elif src == "c2":
            parsed = pools["c2_opt_parsed"][idx]
        else:
            parsed = pools["cl_opt_parsed"][idx]
        return tok.encode(shuffle_option_text_13c(parsed, py_rng), add_special_tokens=False)[:OPT_MAX_TOK_L1]

    uniq_opt_ids = [encode_opt_key(k) for k in uniq_keys]
    uniq_vecs = model.encode_option_texts_ids(uniq_opt_ids, eos_id, device)
    inv = torch.tensor([k_to_u[k] for k in flat_keys], dtype=torch.long, device=device)
    vecs = uniq_vecs[inv].view(B, menu_size, model.d)
    lg = model.score_options(q_cut, vecs)

    y_lbl = torch.tensor(labels, dtype=torch.float32, device=device)
    slot_bce = F.binary_cross_entropy_with_logits(lg, y_lbl, reduction="none")

    if menu_size <= 16:
        loss = slot_bce.mean()
    else:
        with torch.no_grad():
            rank_scores = lg.detach() + y_lbl * 1e6
            topk_idx = rank_scores.topk(16, dim=-1).indices
            hard_mask = torch.zeros_like(y_lbl, dtype=torch.bool)
            hard_mask.scatter_(1, topk_idx, True)
        hard_loss = slot_bce.masked_select(hard_mask).view(B, 16).mean()
        easy_loss = slot_bce.masked_select(~hard_mask).view(B, menu_size - 16).mean()
        loss = hard_loss + 0.20 * easy_loss

    pos_rows = [i for i, ts in enumerate(true_slots) if ts >= 0]
    if rank_weight > 0.0 and pos_rows:
        pos_idx = torch.tensor(pos_rows, dtype=torch.long, device=device)
        tgt = torch.tensor([true_slots[i] for i in pos_rows], dtype=torch.long, device=device)
        loss = loss + rank_weight * F.cross_entropy(lg[pos_idx], tgt)

    null_rows = [i for i, ts in enumerate(true_slots) if ts < 0]
    if null_hinge_weight > 0.0 and menu_size > 16 and null_rows:
        null_idx = torch.tensor(null_rows, dtype=torch.long, device=device)
        s_null = F.softplus(lg[null_idx]).sum(dim=-1)
        loss = loss + null_hinge_weight * F.relu(s_null - 0.35).mean()

    return loss, len(uniq_keys)


# ==============================================================================
# 5. EVERY-STEP LOSS 3: LEVEL-2 EMBEDDED MENU + TYPED/NESTED VALUE GENERATION
# ==============================================================================

def compute_level2_losses_13d(
    model: UnifiedLoopS2LM13d,
    pools: dict,
    tok,
    eos_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    batch_size: int = 6,
    non_done_weight: float = 1.5,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Single-pass causal 13d Level-2 loss with category-balanced `typed_nested` + balanced 2hop/clarify."""
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    pos_ex = pools["pos_train"]
    ifaces = pools["train_ifaces"]

    p_ids_list: list[list[int]] = []
    tool_opt_ids: list[list[int]] = []
    plans: list[dict] = []
    all_param_opt_set: set[str] = {DONE_OPT_TEXT}

    for b_i in range(batch_size):
        if b_i < 3:
            ex = pos_ex[int(py_rng.integers(0, len(pos_ex)))]
            iid = int(ex["interface_id"])
            it = ifaces[iid]
            prompt_str = ex["prompt"]
            obj = json.loads(ex["target_json"])
            t_name = ex["tool_name"]
            s_keys = list(it["param_keys"])
            p_specs = it.get("param_specs") or {}
            t_opt_id = pools["iface_opt_ids"][iid]
            drop_meta = bool(py_rng.random() < 0.10)
        elif b_i < 5:
            ex = _sample_tn_ex_balanced(pools, py_rng)
            tid = int(ex["tool_id"])
            t_meta = pools["tn_tools"][tid]
            prompt_str = ex["prompt"]
            obj = json.loads(ex["target_json"])
            t_name = t_meta["name"]
            s_keys = list(t_meta["param_keys"])
            p_specs = t_meta.get("param_specs") or {}
            t_opt_id = pools["tn_opt_ids"][tid]
            drop_meta = False
        else:
            if py_rng.random() < 0.50:
                cp = _sample_cl_pair_balanced(pools, py_rng)
                tid = int(cp["tool_id"])
                t_meta = pools["cl_tools"][tid]
                prompt_str = cp["complete_prompt"]
                obj = json.loads(cp["target_json"])
                t_name = t_meta["name"]
                s_keys = list(t_meta["param_keys"])
                p_specs = t_meta.get("param_specs") or {}
                t_opt_id = pools["cl_opt_ids"][tid]
            else:
                ep = _sample_c2_ep_balanced(pools, py_rng)
                tid = int(ep["tool1_id"])
                t_meta = pools["c2_tools"][tid]
                prompt_str = ep["prompt"]
                obj = json.loads(ep["call1_json"])
                t_name = t_meta["name"]
                s_keys = list(t_meta["param_keys"])
                p_specs = t_meta.get("param_specs") or {}
                t_opt_id = pools["c2_opt_ids"][tid]
            drop_meta = False

        p_ids = tok.encode(prompt_str, add_special_tokens=False)[-192:]
        plan = plan_l2_call_13c(
            obj=obj if isinstance(obj, dict) else {},
            tool_name=t_name,
            schema_keys=s_keys,
            param_specs=p_specs,
            tok=tok,
            eos_id=eos_id,
            open_brace_ids=open_brace_ids,
            comma_sep_ids=comma_sep_ids,
            close_brace_ids=close_brace_ids,
            py_rng=py_rng,
            drop_meta=drop_meta,
            include_terminal_done=True,
        )
        p_ids_list.append(p_ids)
        tool_opt_ids.append(t_opt_id)
        plans.append(plan)
        all_param_opt_set.update(plan["needed_opts"])

    uniq_param_opts = sorted(all_param_opt_set)
    o_to_u = {o: u for u, o in enumerate(uniq_param_opts)}
    uniq_param_ids = [tok.encode(o, add_special_tokens=False)[:OPT_MAX_TOK_L2] for o in uniq_param_opts]

    combined_e = model.encode_option_texts_ids(tool_opt_ids + uniq_param_ids, eos_id, device)
    e_tools = combined_e[:batch_size]
    uniq_param_e = combined_e[batch_size:]
    r_tools = model.reinject_vec(e_tools)
    r_params = model.reinject_vec(uniq_param_e)
    r_param_by_text = {o: r_params[u] for o, u in o_to_u.items()}

    seqs: list[torch.Tensor] = []
    base_offsets: list[int] = []
    for i in range(batch_size):
        with torch.no_grad():
            e_p = emb_layer(torch.tensor(p_ids_list[i], dtype=torch.long, device=device))
        r_1 = r_tools[i].to(w_dtype).unsqueeze(0)
        e_call = materialize_l2_plan_embeds(plans[i]["segments"], r_param_by_text, emb_layer, device)
        seqs.append(torch.cat([e_p, r_1, e_call], dim=0))
        base_offsets.append(len(p_ids_list[i]) + 1)

    max_len = max(s.shape[0] for s in seqs)
    pad_emb = torch.zeros((batch_size, max_len, model.d), dtype=w_dtype, device=device)
    attn_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        pad_emb[i, : s.shape[0]] = s
        attn_mask[i, : s.shape[0]] = 1

    with model.use_adapter_mode("ctx"):
        h_all = model.hidden_from_embeds(pad_emb, attention_mask=attn_mask)

    l_menu, l_val, st = _eval_l2_plans_loss(
        model, h_all, base_offsets, plans, o_to_u, uniq_param_e, device,
        non_done_weight=non_done_weight, chunk_size=chunk_size,
    )
    st.update({"n_uniq_param_opts": len(uniq_param_opts), "max_seq_len": max_len})
    return l_menu, l_val, st


# ==============================================================================
# 6. EVERY-STEP LOSS 4: LEVEL-2 PRE-JSON `MISSING_PARAM` COMPLETENESS SUBMENU
# ==============================================================================

def compute_l2_missing_loss_13d(
    model: UnifiedLoopS2LM13d,
    pools: dict,
    tok,
    eos_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
    paired_margin_weight: float = 0.25,
    augment: bool = True,
) -> tuple[torch.Tensor, dict]:
    """Balanced 50/50 Level-2 pre-JSON completeness submenu loss (`PROCEED` vs `MISSING(req_k)`).

    Batch composition (B = 8):
      - Row 0: Glaive `pos_train_with_req` complete (`PROCEED = 1.0`).
      - Row 1: Category-balanced `typed_nested` complete (`PROCEED = 1.0`).
      - Rows 2..3: 2 `clarify_pairs` COMPLETE prompts (`PROCEED = 1.0`; 1 `glaive_mined` + 1 `synth`).
      - Rows 4..5: 2 `clarify_pairs` MISSING prompts — EXACT paired twins of Rows 2..3
        (`MISSING(missing_key) = 1.0`, `PROCEED = 0.0`) + direct minimal-pair contrast margin!
      - Rows 6..7: 2 real Glaive `natural_clarify_train` dialogs (1 single-key + 1 general inferred,
        `MISSING(missing_keys_inferred) = 1.0`, `PROCEED = 0.0`).
    """
    ifaces = pools["train_ifaces"]

    def build_spec(prompt_str: str, tool_meta: dict, parsed_opt: dict, missing_keys: list[str] | None):
        req_keys = list(tool_meta.get("required_keys") or [])
        pspecs = tool_meta.get("param_specs") or {}
        t_opt = shuffle_option_text_13c(parsed_opt, py_rng) if augment else tool_meta["option_text"]
        proc_txt = format_proceed_opt_13d(t_opt)
        miss_txts = [format_missing_opt_13d(tool_meta["name"], k, pspecs.get(k)) for k in req_keys]
        cands = [(proc_txt, OPT_MAX_TOK_L1)] + [(mt, OPT_MAX_TOK_L2) for mt in miss_txts]
        if not missing_keys:
            lbls = [1.0] + [0.0] * len(req_keys)
            mk_idx = -1
        else:
            mset = set(missing_keys)
            lbls = [0.0] + [1.0 if k in mset else 0.0 for k in req_keys]
            mk_idx = (1 + req_keys.index(missing_keys[0])) if missing_keys[0] in req_keys else -1
        return {
            "p_ids": tok.encode(prompt_str, add_special_tokens=False)[-192:],
            "cands": cands,
            "lbls": lbls,
            "mk_idx": mk_idx,
        }

    rows: list[dict] = []

    # Row 0: Glaive complete
    gl_ex = pools["pos_train_with_req"][int(py_rng.integers(0, len(pools["pos_train_with_req"])))]
    gl_iid = int(gl_ex["interface_id"])
    rows.append(build_spec(gl_ex["prompt"], ifaces[gl_iid], pools["iface_opt_parsed"][gl_iid], None))

    # Row 1: Typed/nested complete
    tn_ex = _sample_tn_ex_balanced(pools, py_rng)
    tn_tid = int(tn_ex["tool_id"])
    rows.append(build_spec(tn_ex["prompt"], pools["tn_tools"][tn_tid], pools["tn_opt_parsed"][tn_tid], None))

    # Rows 2..3 (complete) paired with Rows 4..5 (missing): 1 glaive_mined + 1 synth
    cp_gl = pools["cl_pairs_glaive"][int(py_rng.integers(0, len(pools["cl_pairs_glaive"])))]
    cp_sy = pools["cl_pairs_synth"][int(py_rng.integers(0, len(pools["cl_pairs_synth"])))]
    paired_cps = [cp_gl, cp_sy]
    for cp in paired_cps:
        tid = int(cp["tool_id"])
        tm = pools["cl_tools"][tid]
        rows.append(build_spec(cp["complete_prompt"], tm, pools["cl_opt_parsed"][tid], None))
    for cp in paired_cps:
        tid = int(cp["tool_id"])
        tm = pools["cl_tools"][tid]
        # Reuse EXACT same option text order as its paired twin (rows[-2]) for crisp contrast!
        twin_cands = list(rows[len(rows) - 2]["cands"])
        req_keys = list(tm.get("required_keys") or [])
        mk = cp["missing_key"]
        lbls = [0.0] + [1.0 if k == mk else 0.0 for k in req_keys]
        mk_idx = (1 + req_keys.index(mk)) if mk in req_keys else -1
        rows.append({
            "p_ids": tok.encode(cp["missing_prompt"], add_special_tokens=False)[-192:],
            "cands": twin_cands,
            "lbls": lbls,
            "mk_idx": mk_idx,
        })

    # Rows 6..7: Real Glaive natural clarify dialogs (1 single-key + 1 general inferred)
    nc1 = pools["nat_clar_single"][int(py_rng.integers(0, len(pools["nat_clar_single"])))]
    nc2 = pools["nat_clar_inferred"][int(py_rng.integers(0, len(pools["nat_clar_inferred"])))]
    for nc in (nc1, nc2):
        iid = int(nc["interface_id"])
        rows.append(build_spec(nc["t1_prompt"], ifaces[iid], pools["iface_opt_parsed"][iid], nc["missing_keys_inferred"]))

    q_all = model.encode_prompt_last_q([r["p_ids"] for r in rows], eos_id, device)

    uniq_map: dict[tuple[str, int], int] = {}
    uniq_list: list[tuple[str, int]] = []
    for r in rows:
        for c in r["cands"]:
            if c not in uniq_map:
                uniq_map[c] = len(uniq_list)
                uniq_list.append(c)

    uniq_ids = [tok.encode(txt, add_special_tokens=False)[:ml] for txt, ml in uniq_list]
    uniq_e = model.encode_option_texts_ids(uniq_ids, eos_id, device)

    row_losses = []
    row_lgs = []
    for i, r in enumerate(rows):
        idxs = torch.tensor([uniq_map[c] for c in r["cands"]], dtype=torch.long, device=device)
        e_row = uniq_e[idxs].unsqueeze(0)
        lg = model.score_options(q_all[i : i + 1], e_row)[0]
        row_lgs.append(lg)
        y = torch.tensor(r["lbls"], dtype=torch.float32, device=device)
        bce = F.binary_cross_entropy_with_logits(lg, y)
        pos_mask = y > 0.5
        if pos_mask.any() and len(r["lbls"]) > 1:
            ce = torch.logsumexp(lg, dim=0) - torch.logsumexp(lg[pos_mask], dim=0)
            row_losses.append(bce + 0.50 * ce)
        else:
            row_losses.append(bce)

    loss = sum(row_losses) / float(len(row_losses))

    # Direct paired minimal-pair margin on Rows (2, 4) and (3, 5)
    pair_margins = []
    if paired_margin_weight > 0.0:
        for ci, mi in ((2, 4), (3, 5)):
            mk_idx = rows[mi]["mk_idx"]
            if mk_idx >= 1:
                m_comp = row_lgs[ci][0] - row_lgs[ci][mk_idx]
                m_miss = row_lgs[mi][mk_idx] - row_lgs[mi][0]
                pair_margins.append(0.5 * (F.relu(3.5 - m_comp) + F.relu(3.5 - m_miss)))
        if pair_margins:
            loss = loss + paired_margin_weight * (sum(pair_margins) / float(len(pair_margins)))

    stats = {
        "n_uniq_opts": len(uniq_list),
        "comp_proc_lg": round(float(0.5 * (row_lgs[2][0].detach().item() + row_lgs[3][0].detach().item())), 2),
        "miss_proc_lg": round(float(0.5 * (row_lgs[4][0].detach().item() + row_lgs[5][0].detach().item())), 2),
    }
    return loss, stats


# ==============================================================================
# 7. ROTATING MULTI-TURN LOSSES (ALL USING RMS-NORMALIZED `q_hat`!)
# ==============================================================================

def compute_steer_multiturn_loss_13d(
    model: UnifiedLoopS2LM13d,
    pools: dict,
    tok,
    eos_id: int,
    sep_ids: list[int],
    py_rng: np.random.Generator,
    device: torch.device,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Resident Turn-2 steering hygiene using RMS-normalized `score_options_detached_opt`."""
    prose = pools["train_prose"]
    n_prose = len(prose)
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype

    desc_ids_6 = [
        pools["desc_train_ids"][m][int(py_rng.integers(0, len(pools["desc_train_ids"][m])))]
        for m in STEERING_MODES
    ]
    e_modes = model.encode_option_texts_ids(desc_ids_6, eos_id, device)
    r_modes = model.reinject_vec(e_modes)

    seq_embs: list[torch.Tensor] = []
    t2_pred_starts: list[int] = []
    t2_tgt_lists: list[list[int]] = []

    for m_idx, mode in enumerate(STEERING_MODES):
        i1 = int(py_rng.integers(0, n_prose))
        i2 = int(py_rng.integers(0, n_prose))
        if i2 == i1:
            i2 = (i2 + 1) % n_prose
        ex1, ex2 = prose[i1], prose[i2]

        wrap_cue = bool(py_rng.random() < 0.50)
        t1_p_ids, t1_tgt_with_eos = t12f.build_steering_target_ids_v3(
            mode, ex1, pools, tok, eos_id, py_rng, wrap_with_cue=wrap_cue
        )
        t1_gen_ids = t1_tgt_with_eos[:-1]
        t2_p_ids = tok.encode(ex2["prompt"], add_special_tokens=False)[-112:]
        t2_tgt_ids = tok.encode(" " + ex2["continuation"], add_special_tokens=False)[:80] + [eos_id]

        with torch.no_grad():
            e_t1p = emb_layer(torch.tensor(t1_p_ids, dtype=torch.long, device=device))
            e_mid = emb_layer(torch.tensor(t1_gen_ids + sep_ids + t2_p_ids, dtype=torch.long, device=device))
            e_t2_in = (
                emb_layer(torch.tensor(t2_tgt_ids[:-1], dtype=torch.long, device=device))
                if len(t2_tgt_ids) > 1
                else torch.empty((0, model.d), dtype=w_dtype, device=device)
            )
        r_k = r_modes[m_idx].to(w_dtype).unsqueeze(0)
        seq = torch.cat([e_t1p, r_k, e_mid, e_t2_in], dim=0)
        pred_start = len(t1_p_ids) + 1 + len(t1_gen_ids) + len(sep_ids) + len(t2_p_ids) - 1
        seq_embs.append(seq)
        t2_pred_starts.append(pred_start)
        t2_tgt_lists.append(t2_tgt_ids)

    for _ in range(2):
        i1 = int(py_rng.integers(0, n_prose))
        i2 = int(py_rng.integers(0, n_prose))
        if i2 == i1:
            i2 = (i2 + 1) % n_prose
        ex1, ex2 = prose[i1], prose[i2]
        t1_p_ids = tok.encode(ex1["prompt"], add_special_tokens=False)[-112:]
        t1_gen_ids = tok.encode(" " + ex1["continuation"], add_special_tokens=False)[:80]
        t2_p_ids = tok.encode(ex2["prompt"], add_special_tokens=False)[-112:]
        t2_tgt_ids = tok.encode(" " + ex2["continuation"], add_special_tokens=False)[:80] + [eos_id]

        prefix_ids = t1_p_ids + t1_gen_ids + sep_ids + t2_p_ids
        with torch.no_grad():
            e_pref = emb_layer(torch.tensor(prefix_ids, dtype=torch.long, device=device))
            e_t2_in = (
                emb_layer(torch.tensor(t2_tgt_ids[:-1], dtype=torch.long, device=device))
                if len(t2_tgt_ids) > 1
                else torch.empty((0, model.d), dtype=w_dtype, device=device)
            )
        seq_embs.append(torch.cat([e_pref, e_t2_in], dim=0))
        t2_pred_starts.append(len(prefix_ids) - 1)
        t2_tgt_lists.append(t2_tgt_ids)

    B = len(seq_embs)
    max_len = max(s.shape[0] for s in seq_embs)
    padded = torch.zeros((B, max_len, model.d), dtype=w_dtype, device=device)
    attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
    for i, sq in enumerate(seq_embs):
        padded[i, : sq.shape[0]] = sq
        attn_mask[i, : sq.shape[0]] = 1

    with model.use_adapter_mode("ctx"):
        h_all = model.hidden_from_embeds(padded, attention_mask=attn_mask)

    ex_losses, q_t2_list = [], []
    for i in range(B):
        st = t2_pred_starts[i]
        tl = len(t2_tgt_lists[i])
        q_i = h_all[i, st : st + tl]
        y_i = torch.tensor(t2_tgt_lists[i], dtype=torch.long, device=device)
        b_i = model.context_bias(q_i)
        ex_losses.append(chunked_s2_bce_loss(q_i, b_i, y_i, model.w_vocab, chunk_size=chunk_size))
        q_t2_list.append(h_all[i, st])
    l_tok = sum(ex_losses) / float(B)

    q_t2 = torch.stack(q_t2_list, dim=0)
    lg_t2 = model.score_options_detached_opt(q_t2, e_modes.unsqueeze(0).expand(B, 6, model.d))
    l_null = F.binary_cross_entropy_with_logits(lg_t2, torch.zeros_like(lg_t2)) + 0.25 * F.relu(
        lg_t2.max(dim=-1).values + 5.0
    ).mean()

    stats = {
        "max_seq_len": max_len,
        "t2_steer_max_lg_mean": float(lg_t2.detach().max(dim=-1).values.mean().item()),
    }
    return l_tok, l_null, stats


def compute_tool_1hop_mt_loss_13d(
    model: UnifiedLoopS2LM13d,
    pools: dict,
    tok,
    eos_id: int,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    py_rng: np.random.Generator,
    device: torch.device,
    batch_size: int = 6,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Resident 1-hop tool-return synthesis + RMS-normalized post-r1 NULL hinge."""
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    mt_train = pools["mt_1hop_train"]
    ifaces = pools["train_ifaces"]
    n_tools = pools["n_tools"]
    tool_fam = pools["tool_fam"]
    hard_nbrs = pools["hard_nbrs"]
    def_iids = pools["tool_default_iid"]

    sampled_ex = [mt_train[int(py_rng.integers(0, len(mt_train)))] for _ in range(batch_size)]
    pos_iids = [int(ex["interface_id"]) for ex in sampled_ex]

    plans: list[dict] = []
    all_param_opts: set[str] = set()
    for ex in sampled_ex:
        iid = int(ex["interface_id"])
        it = ifaces[iid]
        pl = plan_l2_call_13c(
            obj=json.loads(ex["target_json"]),
            tool_name=ex["tool_name"],
            schema_keys=list(it["param_keys"]),
            param_specs=it.get("param_specs") or {},
            tok=tok, eos_id=eos_id,
            open_brace_ids=open_brace_ids, comma_sep_ids=comma_sep_ids, close_brace_ids=close_brace_ids,
            py_rng=py_rng, include_terminal_done=False,
        )
        plans.append(pl)
        for kind, payload in pl["segments"]:
            if kind == "param_rin":
                all_param_opts.add(payload)

    uniq_param_opts = sorted(all_param_opts)
    param_ids = [tok.encode(o, add_special_tokens=False)[:OPT_MAX_TOK_L2] for o in uniq_param_opts]
    comb_e = model.encode_option_texts_ids(
        [pools["iface_opt_ids"][iid] for iid in pos_iids] + param_ids, eos_id, device
    )
    e_tools = comb_e[:batch_size]
    e_params = comb_e[batch_size:]
    r_tools = model.reinject_vec(e_tools)
    r_param_by_text = (
        {o: r_p for o, r_p in zip(uniq_param_opts, model.reinject_vec(e_params))}
        if uniq_param_opts else {}
    )

    dist_iids_per_ex: list[list[int]] = []
    uniq_dist_set: set[int] = set()
    for ex in sampled_ex:
        tid = int(ex["tool_id"])
        used_fams = {tool_fam[tid]}
        nbrs = list(hard_nbrs[tid])
        py_rng.shuffle(nbrs)
        sel_tids: list[int] = []
        for nb in nbrs:
            if len(sel_tids) >= 7:
                break
            f = tool_fam[nb]
            if f not in used_fams:
                used_fams.add(f)
                sel_tids.append(nb)
        while len(sel_tids) < 15:
            cand = int(py_rng.integers(0, n_tools))
            f = tool_fam[cand]
            if f not in used_fams:
                used_fams.add(f)
                sel_tids.append(cand)
        d_iids = [def_iids[t] for t in sel_tids]
        dist_iids_per_ex.append(d_iids)
        uniq_dist_set.update(d_iids)

    uniq_dist_list = sorted(uniq_dist_set)
    d_to_u = {iid: u for u, iid in enumerate(uniq_dist_list)}
    with torch.no_grad():
        e_dist_uniq = model.encode_option_texts_ids(
            [pools["iface_opt_ids"][iid] for iid in uniq_dist_list], eos_id, device, eval_batch_size=128
        ).float()

    seq_embs: list[torch.Tensor] = []
    post_resp_positions: list[int] = []
    t2_ans_lists: list[list[int]] = []

    for i, ex in enumerate(sampled_ex):
        t1_p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-160:]
        resp_block_ids = encode_tool_response_block_ids(tok, ex["tool_response_str"])
        t2_ans_ids = tok.encode(ex["t2_assistant_answer"], add_special_tokens=False)[:128] + [eos_id]

        with torch.no_grad():
            e_t1p = emb_layer(torch.tensor(t1_p_ids, dtype=torch.long, device=device))
            e_resp = emb_layer(torch.tensor(resp_block_ids, dtype=torch.long, device=device))
            e_ans_in = (
                emb_layer(torch.tensor(t2_ans_ids[:-1], dtype=torch.long, device=device))
                if len(t2_ans_ids) > 1
                else torch.empty((0, model.d), dtype=w_dtype, device=device)
            )
        r_i = r_tools[i].to(w_dtype).unsqueeze(0)
        e_call = materialize_l2_plan_embeds(plans[i]["segments"], r_param_by_text, emb_layer, device)
        seq = torch.cat([e_t1p, r_i, e_call, e_resp, e_ans_in], dim=0)
        post_pos = len(t1_p_ids) + 1 + plans[i]["length"] + len(resp_block_ids) - 1
        seq_embs.append(seq)
        post_resp_positions.append(post_pos)
        t2_ans_lists.append(t2_ans_ids)

    max_len = max(s.shape[0] for s in seq_embs)
    padded = torch.zeros((batch_size, max_len, model.d), dtype=w_dtype, device=device)
    attn_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    for i, sq in enumerate(seq_embs):
        padded[i, : sq.shape[0]] = sq
        attn_mask[i, : sq.shape[0]] = 1

    with model.use_adapter_mode("ctx"):
        h_all = model.hidden_from_embeds(padded, attention_mask=attn_mask)

    ex_losses, q_post_list = [], []
    for i in range(batch_size):
        st = post_resp_positions[i]
        tl = len(t2_ans_lists[i])
        q_i = h_all[i, st : st + tl]
        y_i = torch.tensor(t2_ans_lists[i], dtype=torch.long, device=device)
        b_i = model.context_bias(q_i)
        ex_losses.append(chunked_s2_bce_loss(q_i, b_i, y_i, model.w_vocab, chunk_size=chunk_size))
        q_post_list.append(h_all[i, st])
    l_tok = sum(ex_losses) / float(batch_size)

    q_post = torch.stack(q_post_list, dim=0)
    menu_rows = []
    for i in range(batch_size):
        d_idx = torch.tensor([d_to_u[iid] for iid in dist_iids_per_ex[i]], dtype=torch.long, device=device)
        row_e = torch.cat([e_tools[i : i + 1].detach().float(), e_dist_uniq[d_idx]], dim=0)
        menu_rows.append(row_e)
    e_menu_post = torch.stack(menu_rows, dim=0)
    lg_post = model.score_options_detached_opt(q_post, e_menu_post)
    l_null = F.binary_cross_entropy_with_logits(lg_post, torch.zeros_like(lg_post)) + 0.25 * F.relu(
        lg_post.max(dim=-1).values + 5.0
    ).mean()

    stats = {
        "max_seq_len": max_len,
        "post_r1_max_lg_mean": float(lg_post.detach().max(dim=-1).values.mean().item()),
    }
    return l_tok, l_null, stats


def compute_tool_2hop_mt_loss_13d(
    model: UnifiedLoopS2LM13d,
    pools: dict,
    tok,
    eos_id: int,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    py_rng: np.random.Generator,
    device: torch.device,
    batch_size: int = 4,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, dict]:
    """Resident 2-hop chaining loss (balanced 50/50 data-dep & real Glaive dual-intent, RMSNorm q_hat)."""
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    c2_tools = pools["c2_tools"]
    n_gl = pools["n_tools"]
    def_iids = pools["tool_default_iid"]
    tool_fam = pools["tool_fam"]

    # Deterministic 50/50 split: 2 data_dependent + 2 sequential_dual
    n_dd = batch_size // 2
    sampled = (
        [pools["c2_eps_dd"][int(py_rng.integers(0, len(pools["c2_eps_dd"])))] for _ in range(n_dd)]
        + [pools["c2_eps_dual"][int(py_rng.integers(0, len(pools["c2_eps_dual"])))] for _ in range(batch_size - n_dd)]
    )

    plans_1, plans_2 = [], []
    all_param_opts: set[str] = {DONE_OPT_TEXT}
    t1_ids, t2_ids = [], []
    for ep in sampled:
        tid1, tid2 = int(ep["tool1_id"]), int(ep["tool2_id"])
        t1_ids.append(tid1)
        t2_ids.append(tid2)
        tm1, tm2 = c2_tools[tid1], c2_tools[tid2]
        p1 = plan_l2_call_13c(
            obj=json.loads(ep["call1_json"]),
            tool_name=tm1["name"],
            schema_keys=list(tm1["param_keys"]),
            param_specs=tm1.get("param_specs") or {},
            tok=tok, eos_id=eos_id,
            open_brace_ids=open_brace_ids, comma_sep_ids=comma_sep_ids, close_brace_ids=close_brace_ids,
            py_rng=py_rng, include_terminal_done=False,
        )
        p2 = plan_l2_call_13c(
            obj=json.loads(ep["call2_json"]),
            tool_name=tm2["name"],
            schema_keys=list(tm2["param_keys"]),
            param_specs=tm2.get("param_specs") or {},
            tok=tok, eos_id=eos_id,
            open_brace_ids=open_brace_ids, comma_sep_ids=comma_sep_ids, close_brace_ids=close_brace_ids,
            py_rng=py_rng, include_terminal_done=False,
        )
        plans_1.append(p1)
        plans_2.append(p2)
        for k, pl in p1["segments"]:
            if k == "param_rin":
                all_param_opts.add(pl)
        all_param_opts.update(p2["needed_opts"])

    uniq_p_opts = sorted(all_param_opts)
    o_to_u = {o: u for u, o in enumerate(uniq_p_opts)}
    l1_opt_ids = [pools["c2_opt_ids"][t] for t in t1_ids] + [pools["c2_opt_ids"][t] for t in t2_ids]
    l2_opt_ids = [tok.encode(o, add_special_tokens=False)[:OPT_MAX_TOK_L2] for o in uniq_p_opts]
    comb_e = model.encode_option_texts_ids(l1_opt_ids + l2_opt_ids, eos_id, device)
    e_t1 = comb_e[:batch_size]
    e_t2 = comb_e[batch_size : 2 * batch_size]
    uniq_param_e = comb_e[2 * batch_size :]
    r_t1 = model.reinject_vec(e_t1)
    r_t2 = model.reinject_vec(e_t2)
    r_params = model.reinject_vec(uniq_param_e)
    r_param_by_text = {o: r_params[u] for o, u in o_to_u.items()}

    dist_keys_per_ex: list[list[tuple[str, int]]] = []
    uniq_d_keys: set[tuple[str, int]] = set()
    for i in range(batch_size):
        tid1, tid2 = t1_ids[i], t2_ids[i]
        other_c2 = [t["id"] for t in c2_tools if t["id"] not in (tid1, tid2)]
        py_rng.shuffle(other_c2)
        d_c2 = [("c2", t) for t in other_c2[:4]]
        used_f = set()
        d_gl = []
        while len(d_gl) < 10:
            cand = int(py_rng.integers(0, n_gl))
            f = tool_fam[cand]
            if f not in used_f:
                used_f.add(f)
                d_gl.append(("gl", def_iids[cand]))
        dk = d_c2 + d_gl
        dist_keys_per_ex.append(dk)
        uniq_d_keys.update(dk)

    uniq_d_list = sorted(uniq_d_keys)
    dk_to_u = {k: u for u, k in enumerate(uniq_d_list)}
    with torch.no_grad():
        d_opt_ids = [
            pools["c2_opt_ids"][idx] if src == "c2" else pools["iface_opt_ids"][idx]
            for src, idx in uniq_d_list
        ]
        e_dist_uniq = model.encode_option_texts_ids(d_opt_ids, eos_id, device, eval_batch_size=128).float()

    seq_embs: list[torch.Tensor] = []
    post_r1_pos: list[int] = []
    call2_base: list[int] = []
    post_r2_pos: list[int] = []
    ans_lists: list[list[int]] = []

    for i, ep in enumerate(sampled):
        t1_p_ids = tok.encode(ep["prompt"], add_special_tokens=False)[-160:]
        r1_blk = encode_tool_response_block_ids(tok, ep["resp1_str"])
        r2_blk = encode_tool_response_block_ids(tok, ep["resp2_str"])
        ans_ids = tok.encode(ep["final_answer"], add_special_tokens=False)[:128] + [eos_id]

        with torch.no_grad():
            e_t1p = emb_layer(torch.tensor(t1_p_ids, dtype=torch.long, device=device))
            e_r1b = emb_layer(torch.tensor(r1_blk, dtype=torch.long, device=device))
            e_r2b = emb_layer(torch.tensor(r2_blk, dtype=torch.long, device=device))
            e_ans_in = (
                emb_layer(torch.tensor(ans_ids[:-1], dtype=torch.long, device=device))
                if len(ans_ids) > 1
                else torch.empty((0, model.d), dtype=w_dtype, device=device)
            )
        e_c1 = materialize_l2_plan_embeds(plans_1[i]["segments"], r_param_by_text, emb_layer, device)
        e_c2 = materialize_l2_plan_embeds(plans_2[i]["segments"], r_param_by_text, emb_layer, device)

        seq = torch.cat([
            e_t1p, r_t1[i].to(w_dtype).unsqueeze(0), e_c1, e_r1b,
            r_t2[i].to(w_dtype).unsqueeze(0), e_c2, e_r2b, e_ans_in,
        ], dim=0)
        p_r1 = len(t1_p_ids) + 1 + plans_1[i]["length"] + len(r1_blk) - 1
        c2_b = p_r1 + 2
        p_r2 = c2_b + plans_2[i]["length"] + len(r2_blk) - 1

        seq_embs.append(seq)
        post_r1_pos.append(p_r1)
        call2_base.append(c2_b)
        post_r2_pos.append(p_r2)
        ans_lists.append(ans_ids)

    max_len = max(s.shape[0] for s in seq_embs)
    padded = torch.zeros((batch_size, max_len, model.d), dtype=w_dtype, device=device)
    attn_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    for i, sq in enumerate(seq_embs):
        padded[i, : sq.shape[0]] = sq
        attn_mask[i, : sq.shape[0]] = 1

    with model.use_adapter_mode("ctx"):
        h_all = model.hidden_from_embeds(padded, attention_mask=attn_mask)

    # 1) Post-</tool_response_1> positive M=16 routing (e_2=1.0, e_1=HARD NEG 0.0)
    q_r1 = torch.stack([h_all[i, post_r1_pos[i]] for i in range(batch_size)], dim=0)
    r1_menu_rows, r1_true_slots, r1_self_slots = [], [], []
    for i in range(batch_size):
        d_idx = torch.tensor([dk_to_u[k] for k in dist_keys_per_ex[i]], dtype=torch.long, device=device)
        row = torch.cat([e_t2[i : i + 1].float(), e_t1[i : i + 1].float(), e_dist_uniq[d_idx]], dim=0)
        perm = py_rng.permutation(16).tolist()
        r1_menu_rows.append(row[torch.tensor(perm, dtype=torch.long, device=device)])
        r1_true_slots.append(perm.index(0))
        r1_self_slots.append(perm.index(1))
    e_menu_r1 = torch.stack(r1_menu_rows, dim=0)
    lg_r1 = model.score_options(q_r1, e_menu_r1)
    y_r1 = torch.zeros_like(lg_r1)
    for i, ts in enumerate(r1_true_slots):
        y_r1[i, ts] = 1.0
    tgt_r1 = torch.tensor(r1_true_slots, dtype=torch.long, device=device)
    self_idx = torch.tensor(r1_self_slots, dtype=torch.long, device=device)
    lg_r1_self = lg_r1[torch.arange(batch_size, device=device), self_idx]
    l_hop2_menu = (
        F.binary_cross_entropy_with_logits(lg_r1, y_r1)
        + 0.25 * F.cross_entropy(lg_r1, tgt_r1)
        + 0.20 * F.relu(lg_r1_self + 4.0).mean()
    )

    # 2) Hop-2 Level-2 menu + data-handoff value generation loss
    l_hop2_l2_m, l_hop2_l2_v, _ = _eval_l2_plans_loss(
        model, h_all, call2_base, plans_2, o_to_u, uniq_param_e, device,
        non_done_weight=1.5, chunk_size=chunk_size,
    )

    # 3) Post-</tool_response_2> M=16 NULL loss (RMSNorm q_hat, detached E_opt/menu_scale/b_opt)
    q_r2 = torch.stack([h_all[i, post_r2_pos[i]] for i in range(batch_size)], dim=0)
    r2_menu_rows = []
    for i in range(batch_size):
        d_idx = torch.tensor([dk_to_u[k] for k in dist_keys_per_ex[i]], dtype=torch.long, device=device)
        row = torch.cat([e_t1[i : i + 1].detach().float(), e_t2[i : i + 1].detach().float(), e_dist_uniq[d_idx]], dim=0)
        r2_menu_rows.append(row)
    e_menu_r2 = torch.stack(r2_menu_rows, dim=0)
    lg_r2 = model.score_options_detached_opt(q_r2, e_menu_r2)
    l_post_r2_null = F.binary_cross_entropy_with_logits(lg_r2, torch.zeros_like(lg_r2)) + 0.25 * F.relu(
        lg_r2.max(dim=-1).values + 5.0
    ).mean()

    # 4) Final grounded synthesis loss after </tool_response_2>
    ans_losses = []
    for i in range(batch_size):
        st = post_r2_pos[i]
        tl = len(ans_lists[i])
        q_i = h_all[i, st : st + tl]
        y_i = torch.tensor(ans_lists[i], dtype=torch.long, device=device)
        b_i = model.context_bias(q_i)
        ans_losses.append(chunked_s2_bce_loss(q_i, b_i, y_i, model.w_vocab, chunk_size=chunk_size))
    l_hop2_ans = sum(ans_losses) / float(batch_size)

    total = (
        1.0 * l_hop2_menu
        + 1.0 * l_hop2_l2_m
        + 1.0 * l_hop2_l2_v
        + 0.50 * l_post_r2_null
        + 1.0 * l_hop2_ans
    )
    stats = {
        "max_seq_len": max_len,
        "r1_pos_lg": round(float(lg_r1.detach()[torch.arange(batch_size, device=device), tgt_r1].mean().item()), 2),
        "r1_self_lg": round(float(lg_r1_self.detach().mean().item()), 2),
        "r2_max_lg": round(float(lg_r2.detach().max(dim=-1).values.mean().item()), 2),
    }
    return total, stats


def compute_clarify_mt_loss_13d(
    model: UnifiedLoopS2LM13d,
    pools: dict,
    tok,
    eos_id: int,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    py_rng: np.random.Generator,
    device: torch.device,
    batch_size: int = 6,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, dict]:
    """Resident Clarify-Then-Execute loss with Level-2 `MISSING_PARAM` gate & targeted `[CLARIFY: k (desc)]`.

    Canonical causal sequence (ZERO <EOS> left in KV stream before Turn-2 followup, exact inference match!):
      [E(T1_missing), E(clarify_cue), E(clarify_q_no_eos), E(t2_followup), R_in(e_tool), call_l2]

    Causal supervision:
      1) `p1_end` (end of T1_missing):
         - L1 pure intent routing: `e_tool = 1.0` + 15 distractors `= 0.0`
         - L2 completeness submenu: `MISSING(missing_key) = 1.0`, `PROCEED = 0.0`, other `MISSING = 0.0`
      2) `cue_end` (end of `[CLARIFY: <key> (<desc>)]`):
         - Targeted `clarify_q_no_eos + [eos_id]` via `ChunkedS2BCELoss`
      3) `t2_end` (end of T2_followup):
         - L1 pure intent routing: `e_tool = 1.0` + same 15 distractors `= 0.0`
         - L2 completeness submenu: `PROCEED = 1.0`, ALL `MISSING = 0.0` + T1<->T2 completeness flip margin
      4) `call_base` (after `R_in(e_tool)`):
         - Complete Turn-2 Level-2 menu + value loss populating BOTH Turn-1 and Turn-2 values!
    """
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    cl_tools = pools["cl_tools"]
    nat_single = pools["nat_clar_single"]
    ifaces = pools["train_ifaces"]
    n_gl = pools["n_tools"]
    def_iids = pools["tool_default_iid"]
    tool_fam = pools["tool_fam"]

    n_pairs = batch_size // 2
    records = []
    for i in range(batch_size):
        if i < n_pairs:
            cp = _sample_cl_pair_balanced(pools, py_rng)
            tid = int(cp["tool_id"])
            tm = cl_tools[tid]
            mk = cp["missing_key"]
            pspecs = tm.get("param_specs") or {}
            records.append({
                "src": "cl",
                "idx": tid,
                "t1_prompt": cp["missing_prompt"],
                "clarify_cue": format_clarify_cue_13d(mk, pspecs.get(mk)),
                "clarify_q": cp["clarify_question"],
                "t2_followup": cp["t2_followup"],
                "obj": json.loads(cp["target_json"]),
                "tool_name": tm["name"],
                "option_text": tm["option_text"],
                "param_keys": list(tm["param_keys"]),
                "required_keys": list(tm.get("required_keys") or []),
                "param_specs": pspecs,
                "missing_key": mk,
                "opt_ids": pools["cl_opt_ids"][tid],
                "gl_fam": -1,
                "cl_fam": int(tm["family_id"]),
            })
        else:
            nc = nat_single[int(py_rng.integers(0, len(nat_single)))]
            iid = int(nc["interface_id"])
            tid = int(nc["tool_id"])
            it = ifaces[iid]
            mk = nc["missing_keys_inferred"][0]
            pspecs = it.get("param_specs") or {}
            records.append({
                "src": "gl",
                "idx": iid,
                "t1_prompt": nc["t1_prompt"],
                "clarify_cue": format_clarify_cue_13d(mk, pspecs.get(mk)),
                "clarify_q": nc["clarify_question"],
                "t2_followup": nc["t2_followup"],
                "obj": json.loads(nc["target_json"]),
                "tool_name": it["name"],
                "option_text": it["option_text"],
                "param_keys": list(it["param_keys"]),
                "required_keys": list(it.get("required_keys") or []),
                "param_specs": pspecs,
                "missing_key": mk,
                "opt_ids": pools["iface_opt_ids"][iid],
                "gl_fam": tool_fam[tid],
                "cl_fam": -1,
            })

    # Plan Turn-2 L2 calls & gather ALL L1 + L2 completeness + L2 param options into ONE batched E_opt call!
    plans = []
    all_param_opts: set[str] = {DONE_OPT_TEXT}
    comp_opt_specs: list[list[tuple[str, int]]] = []
    uniq_comp_map: dict[tuple[str, int], int] = {}
    uniq_comp_list: list[tuple[str, int]] = []

    for r in records:
        pl = plan_l2_call_13c(
            obj=r["obj"] if isinstance(r["obj"], dict) else {},
            tool_name=r["tool_name"],
            schema_keys=r["param_keys"],
            param_specs=r["param_specs"],
            tok=tok, eos_id=eos_id,
            open_brace_ids=open_brace_ids, comma_sep_ids=comma_sep_ids, close_brace_ids=close_brace_ids,
            py_rng=py_rng, include_terminal_done=False,
        )
        plans.append(pl)
        all_param_opts.update(pl["needed_opts"])

        req_keys = r["required_keys"]
        cands = [(format_proceed_opt_13d(r["option_text"]), OPT_MAX_TOK_L1)] + [
            (format_missing_opt_13d(r["tool_name"], k, r["param_specs"].get(k)), OPT_MAX_TOK_L2)
            for k in req_keys
        ]
        comp_opt_specs.append(cands)
        for c in cands:
            if c not in uniq_comp_map:
                uniq_comp_map[c] = len(uniq_comp_list)
                uniq_comp_list.append(c)

    uniq_p_opts = sorted(all_param_opts)
    o_to_u = {o: u for u, o in enumerate(uniq_p_opts)}

    l1_opt_ids = [r["opt_ids"] for r in records]
    comp_opt_ids = [tok.encode(txt, add_special_tokens=False)[:ml] for txt, ml in uniq_comp_list]
    l2_opt_ids = [tok.encode(o, add_special_tokens=False)[:OPT_MAX_TOK_L2] for o in uniq_p_opts]

    n_l1 = len(l1_opt_ids)
    n_cmp = len(comp_opt_ids)
    comb_e = model.encode_option_texts_ids(l1_opt_ids + comp_opt_ids + l2_opt_ids, eos_id, device)
    e_tools = comb_e[:n_l1]
    uniq_comp_e = comb_e[n_l1 : n_l1 + n_cmp]
    uniq_param_e = comb_e[n_l1 + n_cmp :]
    r_tools = model.reinject_vec(e_tools)
    r_params = model.reinject_vec(uniq_param_e)
    r_param_by_text = {o: r_params[u] for o, u in o_to_u.items()}

    # 15 distractors per episode under no_grad
    dist_keys_per_ex: list[list[tuple[str, int]]] = []
    uniq_d_keys: set[tuple[str, int]] = set()
    for r in records:
        dk: list[tuple[str, int]] = []
        if r["src"] == "cl":
            other_cl = [t["id"] for t in cl_tools if t["id"] != r["idx"] and int(t["family_id"]) != r["cl_fam"]]
            py_rng.shuffle(other_cl)
            dk.extend([("cl", t) for t in other_cl[:4]])
        used_f = {r["gl_fam"]} if r["gl_fam"] >= 0 else set()
        while len(dk) < 15:
            cand = int(py_rng.integers(0, n_gl))
            f = tool_fam[cand]
            if f not in used_f:
                used_f.add(f)
                dk.append(("gl", def_iids[cand]))
        dist_keys_per_ex.append(dk)
        uniq_d_keys.update(dk)

    uniq_d_list = sorted(uniq_d_keys)
    dk_to_u = {k: u for u, k in enumerate(uniq_d_list)}
    with torch.no_grad():
        d_opt_ids = [
            pools["cl_opt_ids"][idx] if src == "cl" else pools["iface_opt_ids"][idx]
            for src, idx in uniq_d_list
        ]
        e_dist_uniq = model.encode_option_texts_ids(d_opt_ids, eos_id, device, eval_batch_size=128).float()

    seq_embs: list[torch.Tensor] = []
    t1_end_pos: list[int] = []
    cue_end_pos: list[int] = []
    cq_tgt_lists: list[list[int]] = []
    t2_end_pos: list[int] = []
    call_bases: list[int] = []

    for i, r in enumerate(records):
        p1_ids = tok.encode(r["t1_prompt"], add_special_tokens=False)[-144:]
        cue_ids = tok.encode(r["clarify_cue"], add_special_tokens=False)[:48]
        cq_no_eos = tok.encode(r["clarify_q"], add_special_tokens=False)[:72]
        if not cq_no_eos:
            cq_no_eos = tok.encode(" Could you provide the missing details?", add_special_tokens=False)
        cq_with_eos = cq_no_eos + [eos_id]
        fup_ids = tok.encode(r["t2_followup"], add_special_tokens=False)[-96:]

        with torch.no_grad():
            e_p1 = emb_layer(torch.tensor(p1_ids, dtype=torch.long, device=device))
            e_cue = emb_layer(torch.tensor(cue_ids, dtype=torch.long, device=device))
            e_cq = emb_layer(torch.tensor(cq_no_eos, dtype=torch.long, device=device))
            e_fup = emb_layer(torch.tensor(fup_ids, dtype=torch.long, device=device))
        e_call = materialize_l2_plan_embeds(plans[i]["segments"], r_param_by_text, emb_layer, device)

        seq = torch.cat([e_p1, e_cue, e_cq, e_fup, r_tools[i].to(w_dtype).unsqueeze(0), e_call], dim=0)
        p1_e = len(p1_ids) - 1
        c_e = len(p1_ids) + len(cue_ids) - 1
        t2_e = len(p1_ids) + len(cue_ids) + len(cq_no_eos) + len(fup_ids) - 1
        c_base = t2_e + 2

        seq_embs.append(seq)
        t1_end_pos.append(p1_e)
        cue_end_pos.append(c_e)
        cq_tgt_lists.append(cq_with_eos)
        t2_end_pos.append(t2_e)
        call_bases.append(c_base)

    max_len = max(s.shape[0] for s in seq_embs)
    padded = torch.zeros((batch_size, max_len, model.d), dtype=w_dtype, device=device)
    attn_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    for i, sq in enumerate(seq_embs):
        padded[i, : sq.shape[0]] = sq
        attn_mask[i, : sq.shape[0]] = 1

    with model.use_adapter_mode("ctx"):
        h_all = model.hidden_from_embeds(padded, attention_mask=attn_mask)

    menu_rows, tool_slots = [], []
    for i in range(batch_size):
        d_idx = torch.tensor([dk_to_u[k] for k in dist_keys_per_ex[i]], dtype=torch.long, device=device)
        row = torch.cat([e_tools[i : i + 1].float(), e_dist_uniq[d_idx]], dim=0)
        perm = py_rng.permutation(16).tolist()
        menu_rows.append(row[torch.tensor(perm, dtype=torch.long, device=device)])
        tool_slots.append(perm.index(0))
    e_menus = torch.stack(menu_rows, dim=0)
    ts_t = torch.tensor(tool_slots, dtype=torch.long, device=device)
    b_ar = torch.arange(batch_size, device=device)
    y_pos_l1 = torch.zeros((batch_size, 16), dtype=torch.float32, device=device)
    y_pos_l1[b_ar, ts_t] = 1.0

    # 1) Turn-1 L1 Pure Intent Positive + L2 Completeness `MISSING(missing_key)`
    q_t1 = torch.stack([h_all[i, t1_end_pos[i]] for i in range(batch_size)], dim=0)
    lg_t1_l1 = model.score_options(q_t1, e_menus)
    l_t1_l1_pos = F.binary_cross_entropy_with_logits(lg_t1_l1, y_pos_l1) + 0.20 * F.cross_entropy(lg_t1_l1, ts_t)

    # 2) Turn-1 Clarifying Question (starting right after `[CLARIFY: <key> (<desc>)]`!)
    cq_losses = []
    for i in range(batch_size):
        st = cue_end_pos[i]
        tl = len(cq_tgt_lists[i])
        q_i = h_all[i, st : st + tl]
        y_i = torch.tensor(cq_tgt_lists[i], dtype=torch.long, device=device)
        b_i = model.context_bias(q_i)
        cq_losses.append(chunked_s2_bce_loss(q_i, b_i, y_i, model.w_vocab, chunk_size=chunk_size))
    l_clar_q = sum(cq_losses) / float(batch_size)

    # 3) Turn-2 L1 Pure Intent Positive + L2 Completeness `PROCEED` + T1<->T2 Flip Margin
    q_t2 = torch.stack([h_all[i, t2_end_pos[i]] for i in range(batch_size)], dim=0)
    lg_t2_l1 = model.score_options(q_t2, e_menus)
    l_t2_l1_pos = F.binary_cross_entropy_with_logits(lg_t2_l1, y_pos_l1) + 0.25 * F.cross_entropy(lg_t2_l1, ts_t)

    l_t1_comp_list, l_t2_comp_list, flip_margins = [], [], []
    t1_miss_margins, t2_proc_margins = [], []
    for i, r in enumerate(records):
        idxs = torch.tensor([uniq_comp_map[c] for c in comp_opt_specs[i]], dtype=torch.long, device=device)
        e_c = uniq_comp_e[idxs].unsqueeze(0)
        lg_c1 = model.score_options(q_t1[i : i + 1], e_c)[0]
        lg_c2 = model.score_options(q_t2[i : i + 1], e_c)[0]

        req_keys = r["required_keys"]
        mk = r["missing_key"]
        mk_idx = (1 + req_keys.index(mk)) if mk in req_keys else 1
        y_c1 = torch.zeros_like(lg_c1)
        y_c1[mk_idx] = 1.0
        y_c2 = torch.zeros_like(lg_c2)
        y_c2[0] = 1.0

        ce1 = (torch.logsumexp(lg_c1, dim=0) - lg_c1[mk_idx]) if len(lg_c1) > 1 else torch.zeros((), device=device)
        ce2 = (torch.logsumexp(lg_c2, dim=0) - lg_c2[0]) if len(lg_c2) > 1 else torch.zeros((), device=device)
        l_t1_comp_list.append(F.binary_cross_entropy_with_logits(lg_c1, y_c1) + 0.50 * ce1)
        l_t2_comp_list.append(F.binary_cross_entropy_with_logits(lg_c2, y_c2) + 0.50 * ce2)

        m_t1 = lg_c1[mk_idx] - lg_c1[0]
        m_t2 = lg_c2[0] - lg_c2[mk_idx]
        flip_margins.append(0.5 * (F.relu(3.5 - m_t1) + F.relu(3.5 - m_t2)))
        t1_miss_margins.append(float(m_t1.detach().item()))
        t2_proc_margins.append(float(m_t2.detach().item()))

    l_t1_comp = sum(l_t1_comp_list) / float(batch_size)
    l_t2_comp = sum(l_t2_comp_list) / float(batch_size)
    l_flip = sum(flip_margins) / float(batch_size)

    # 4) Turn-2 Complete Level-2 Call Generation Loss
    l_t2_l2_m, l_t2_l2_v, _ = _eval_l2_plans_loss(
        model, h_all, call_bases, plans, o_to_u, uniq_param_e, device,
        non_done_weight=1.5, chunk_size=chunk_size,
    )

    total = (
        0.50 * l_t1_l1_pos
        + 0.75 * l_t1_comp
        + 1.00 * l_clar_q
        + 0.75 * l_t2_l1_pos
        + 0.75 * l_t2_comp
        + 0.20 * l_flip
        + 1.00 * l_t2_l2_m
        + 1.00 * l_t2_l2_v
    )
    stats = {
        "max_seq_len": max_len,
        "t1_etool_lg": round(float(lg_t1_l1.detach()[b_ar, ts_t].mean().item()), 2),
        "t2_etool_lg": round(float(lg_t2_l1.detach()[b_ar, ts_t].mean().item()), 2),
        "t1_miss_minus_proc": round(float(np.mean(t1_miss_margins)), 2),
        "t2_proc_minus_miss": round(float(np.mean(t2_proc_margins)), 2),
    }
    return total, stats


# ==============================================================================
# 8. TRAIN-ONLY HEALTH PROBE (ZERO DEV/TEST ACCESS)
# ==============================================================================

@torch.no_grad()
def eval_train_13d_probe(
    model: UnifiedLoopS2LM13d,
    pools: dict,
    tok,
    eos_id: int,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    device: torch.device,
    seed: int = 999,
) -> dict:
    """Strictly train-only L1 + typed/nested L2 + L2 MISSING gate + 2-hop probe."""
    was_train = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype

    # 1) Train L1 routing margin (64 pos examples, M=16, using RMS-normalized score_options!)
    n_t = pools["n_tools"]
    tool_fam = pools["tool_fam"]
    def_iids = pools["tool_default_iid"]
    def_vecs = model.encode_option_texts_ids(
        [pools["iface_opt_ids"][i] for i in def_iids], eos_id, device, eval_batch_size=128
    ).float()
    b_opt = float(model.opt_head.b_opt.item())
    m_scale = float(model.effective_menu_scale().item())
    pos_ex = pools["pos_train"]
    idxs = rng.choice(len(pos_ex), size=64, replace=False)
    pos_vecs = model.encode_option_texts_ids(
        [pools["iface_opt_ids"][int(pos_ex[int(i)]["interface_id"])] for i in idxs],
        eos_id, device, eval_batch_size=64,
    ).float()
    qs = model.scale_q_for_dot(
        model.encode_prompt_last_q(
            [tok.encode(pos_ex[int(i)]["prompt"], add_special_tokens=False)[-192:] for i in idxs], eos_id, device
        )
    )
    top1_16, lg_p_l, lg_n_l = 0, [], []
    for k, i in enumerate(idxs):
        tid = int(pos_ex[int(i)]["tool_id"])
        used_f = {tool_fam[tid]}
        d15 = []
        for cand in rng.choice(n_t, size=min(n_t, 64), replace=False).tolist():
            if len(d15) >= 15:
                break
            if tool_fam[cand] not in used_f:
                used_f.add(tool_fam[cand])
                d15.append(cand)
        lp = float((pos_vecs[k] @ qs[k]).item()) + b_opt
        ln = float(((def_vecs[torch.tensor(d15, device=device)] @ qs[k]).max().item())) + b_opt
        lg_p_l.append(lp)
        lg_n_l.append(ln)
        top1_16 += int(lp > ln)

    # 2) Train typed_nested Level-2 check (12 examples, 2 per category)
    e_done = model.encode_option_texts_ids([tok.encode(DONE_OPT_TEXT, add_special_tokens=False)[:OPT_MAX_TOK_L2]], eos_id, device)[0]
    tn_ok, tn_val_ok, tn_tot = 0, 0, 0
    for cat in pools["tn_cats"]:
        for ex in pools["tn_ex_by_cat"][cat][:2]:
            tm = pools["tn_tools"][int(ex["tool_id"])]
            e_t = model.encode_option_texts_ids([pools["tn_opt_ids"][int(ex["tool_id"])]], eos_id, device)
            r_t = model.reinject_vec(e_t)[0]
            skeys = list(tm["param_keys"])
            pspecs = tm.get("param_specs") or {}
            p_txts = [format_param_opt_13c(tm["name"], k, pspecs.get(k)) for k in skeys]
            e_p = model.encode_option_texts_ids(
                [tok.encode(t, add_special_tokens=False)[:OPT_MAX_TOK_L2] for t in p_txts], eos_id, device
            )
            sub_map = {}
            for k in skeys:
                sks = (pspecs.get(k) or {}).get("sub_keys") or []
                sps = (pspecs.get(k) or {}).get("sub_params") or {}
                if sks:
                    stxts = [format_param_opt_13c(f"{tm['name']}.{k}", sk, sps.get(sk)) for sk in sks]
                    sub_map[k] = (list(sks), model.encode_option_texts_ids(
                        [tok.encode(t, add_special_tokens=False)[:OPT_MAX_TOK_L2] for t in stxts], eos_id, device
                    ))
            dec = decode_level2_kv_13c(
                model, tok.encode(ex["prompt"], add_special_tokens=False)[-192:], r_t, e_p, e_done, skeys,
                tok, eos_id, device, open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids,
                e_sub_param_map=sub_map, max_new_tokens=96,
            )
            tn_tot += 1
            try:
                pred = json.loads(dec["json_str"])
                gold = json.loads(ex["target_json"])
                if isinstance(pred, dict):
                    tn_val_ok += 1
                    if pred == gold:
                        tn_ok += 1
            except Exception:
                pass

    # 3) Train L2 completeness gate check (16 pairs: 8 glaive_mined + 8 synth)
    probe_pairs = pools["cl_pairs_glaive"][:8] + pools["cl_pairs_synth"][:8]
    c_proc_ok, m_det_ok, m_key_ok = 0, 0, 0
    for cp in probe_pairs:
        tm = pools["cl_tools"][int(cp["tool_id"])]
        req_keys = list(tm.get("required_keys") or [])
        pspecs = tm.get("param_specs") or {}
        e_pr = model.encode_option_texts_ids([tok.encode(format_proceed_opt_13d(tm["option_text"]), add_special_tokens=False)[:OPT_MAX_TOK_L1]], eos_id, device)[0]
        e_ms = model.encode_option_texts_ids(
            [tok.encode(format_missing_opt_13d(tm["name"], k, pspecs.get(k)), add_special_tokens=False)[:OPT_MAX_TOK_L2] for k in req_keys],
            eos_id, device,
        )
        qc = model.encode_prompt_last_q([tok.encode(cp["complete_prompt"], add_special_tokens=False)[-192:]], eos_id, device)
        qm = model.encode_prompt_last_q([tok.encode(cp["missing_prompt"], add_special_tokens=False)[-192:]], eos_id, device)
        sc_c = score_l2_completeness_13d(model, qc, e_pr, e_ms, req_keys, delta_missing=0.0)
        sc_m = score_l2_completeness_13d(model, qm, e_pr, e_ms, req_keys, delta_missing=0.0)
        c_proc_ok += int(sc_c["decision"] == "PROCEED")
        m_det_ok += int(sc_m["decision"] == "MISSING")
        m_key_ok += int(sc_m["decision"] == "MISSING" and sc_m["missing_key"] == cp["missing_key"])

    # 4) Train 2-hop post-r1 (e_2 vs e_1) & post-r2 (e_2) logits (4 dd + 4 dual)
    c2_r1_e2, c2_r1_e1, c2_r2_e2 = [], [], []
    for ep in pools["c2_eps_dd"][:4] + pools["c2_eps_dual"][:4]:
        tm1 = pools["c2_tools"][int(ep["tool1_id"])]
        tm2 = pools["c2_tools"][int(ep["tool2_id"])]
        e12 = model.encode_option_texts_ids([pools["c2_opt_ids"][tm1["id"]], pools["c2_opt_ids"][tm2["id"]]], eos_id, device)
        r12 = model.reinject_vec(e12)
        p1 = plan_l2_call_13c(
            json.loads(ep["call1_json"]), tm1["name"], tm1["param_keys"], tm1.get("param_specs"),
            tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, include_terminal_done=False,
        )
        p2 = plan_l2_call_13c(
            json.loads(ep["call2_json"]), tm2["name"], tm2["param_keys"], tm2.get("param_specs"),
            tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, include_terminal_done=False,
        )
        popts = sorted({pl for k, pl in (p1["segments"] + p2["segments"]) if k == "param_rin"})
        rp_map = {}
        if popts:
            ep_v = model.encode_option_texts_ids([tok.encode(o, add_special_tokens=False)[:OPT_MAX_TOK_L2] for o in popts], eos_id, device)
            rp_map = {o: r for o, r in zip(popts, model.reinject_vec(ep_v))}
        e_p = emb_layer(torch.tensor(tok.encode(ep["prompt"], add_special_tokens=False)[-160:], dtype=torch.long, device=device))
        e_c1 = materialize_l2_plan_embeds(p1["segments"], rp_map, emb_layer, device)
        e_r1b = emb_layer(torch.tensor(encode_tool_response_block_ids(tok, ep["resp1_str"]), dtype=torch.long, device=device))
        e_c2 = materialize_l2_plan_embeds(p2["segments"], rp_map, emb_layer, device)
        e_r2b = emb_layer(torch.tensor(encode_tool_response_block_ids(tok, ep["resp2_str"]), dtype=torch.long, device=device))
        seq = torch.cat([e_p, r12[0].to(w_dtype).unsqueeze(0), e_c1, e_r1b, r12[1].to(w_dtype).unsqueeze(0), e_c2, e_r2b], dim=0).unsqueeze(0)
        with model.use_adapter_mode("ctx"):
            h = model.hidden_from_embeds(seq)
        idx_r1 = e_p.shape[0] + 1 + e_c1.shape[0] + e_r1b.shape[0] - 1
        lg1 = model.score_options(h[:, idx_r1], e12.unsqueeze(0))[0]
        lg2 = model.score_options(h[:, -1], e12.unsqueeze(0))[0]
        c2_r1_e1.append(float(lg1[0].item()))
        c2_r1_e2.append(float(lg1[1].item()))
        c2_r2_e2.append(float(lg2[1].item()))

    if was_train:
        model.train()
    np_p = max(1, len(probe_pairs))
    return {
        "train_margin": round(float(np.mean(lg_p_l) - np.mean(lg_n_l)), 3),
        "train_top1_16": round(top1_16 / len(idxs), 4),
        "typed12_valid": round(tn_val_ok / max(1, tn_tot), 4),
        "typed12_exact": round(tn_ok / max(1, tn_tot), 4),
        "l2_comp_proceed": round(c_proc_ok / np_p, 4),
        "l2_miss_detect": round(m_det_ok / np_p, 4),
        "l2_miss_exact_key": round(m_key_ok / np_p, 4),
        "c2_r1_e2_lg": round(float(np.mean(c2_r1_e2)), 2),
        "c2_r1_e1_lg": round(float(np.mean(c2_r1_e1)), 2),
        "c2_r2_e2_lg": round(float(np.mean(c2_r2_e2)), 2),
        "b_opt": round(b_opt, 3),
        "menu_scale": round(m_scale, 3),
    }


# ==============================================================================
# 9. STEP-0 ASSERTIONS (P1 PARITY, ||q_hat||_rms==1.0, ORDER INV, GRAD ISOLATION)
# ==============================================================================

def run_step0_assertions_13d(
    model: UnifiedLoopS2LM13d,
    pools: dict,
    tok,
    eos_id: int,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    sep_ids: list[int],
    args,
    device: torch.device,
) -> dict:
    """Verify P1_multi WT103 parity, ||q_hat||_rms == 1.0 across turns, order inv, KV equiv, grad isolation."""
    # 1) P1_multi WT103 Step-0 parity (W_vocab & b(q_t) 100% untouched by menu RMSNorm!)
    wt_val_path = EXP11B_DIR / "data" / "wikitext103_qwen25.npz"
    wt_arr = np.load(wt_val_path)["val_chunks"][::16][:64]
    model.eval()
    with torch.no_grad(), model.use_adapter_mode("ctx"):
        nll_s, sp_s, n_pos = 0.0, 0.0, 0
        for s in range(0, len(wt_arr), 4):
            batch = torch.from_numpy(wt_arr[s : s + 4].astype(np.int64)).to(device)
            x, y = batch[:, :-1], batch[:, 1:]
            q = model.hidden(x)
            b_q = model.context_bias(q)
            for j in range(x.shape[0]):
                lg = F.linear(q[j], model.w_vocab).float() + b_q[j].unsqueeze(1)
                p = torch.sigmoid(lg)
                sp = p.double().sum(dim=-1)
                p_y = p.gather(1, y[j].unsqueeze(1)).squeeze(1).double().clamp_min(1e-12)
                nll_s += float((-(p_y / sp.clamp_min(1e-12)).log()).sum().item())
                sp_s += float(sp.sum().item())
                n_pos += int(y[j].numel())
        wt_nll0 = nll_s / n_pos
        wt_sp0 = sp_s / n_pos
    assert 2.55 <= wt_nll0 <= 2.95, f"Step-0 WT103 NLL out of P1 range: {wt_nll0}"
    assert 0.96 <= wt_sp0 <= 1.04, f"Step-0 WT103 E[sum p] out of P1 range: {wt_sp0}"

    # 2) Verify ||q_hat||_rms == 1.0 across Turn-1, post-<tool_response_1>, and Turn-2 states!
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    with torch.no_grad():
        q_t1 = model.encode_prompt_last_q([tok.encode(pools["pos_train"][0]["prompt"], add_special_tokens=False)[-192:]], eos_id, device)
        ep0 = pools["c2_eps_dd"][0]
        tm1 = pools["c2_tools"][int(ep0["tool1_id"])]
        e1 = model.encode_option_texts_ids([pools["c2_opt_ids"][tm1["id"]]], eos_id, device)
        r1 = model.reinject_vec(e1)[0]
        p1 = plan_l2_call_13c(
            json.loads(ep0["call1_json"]), tm1["name"], tm1["param_keys"], tm1.get("param_specs"),
            tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, include_terminal_done=False,
        )
        popts = sorted({pl for k, pl in p1["segments"] if k == "param_rin"})
        rp_m = {o: r for o, r in zip(popts, model.reinject_vec(model.encode_option_texts_ids([tok.encode(o, add_special_tokens=False)[:OPT_MAX_TOK_L2] for o in popts], eos_id, device)))} if popts else {}
        seq_r1 = torch.cat([
            emb_layer(torch.tensor(tok.encode(ep0["prompt"], add_special_tokens=False)[-160:], dtype=torch.long, device=device)),
            r1.to(w_dtype).unsqueeze(0),
            materialize_l2_plan_embeds(p1["segments"], rp_m, emb_layer, device),
            emb_layer(torch.tensor(encode_tool_response_block_ids(tok, ep0["resp1_str"]), dtype=torch.long, device=device)),
        ], dim=0).unsqueeze(0)
        with model.use_adapter_mode("ctx"):
            q_r1 = model.hidden_from_embeds(seq_r1)[:, -1, :]
        cp0 = pools["cl_pairs_train"][0]
        t2_ids = tok.encode(cp0["missing_prompt"] + cp0["clarify_question"] + cp0["t2_followup"], add_special_tokens=False)[-192:]
        q_t2 = model.encode_prompt_last_q([t2_ids], eos_id, device)

        def rms_val(x: torch.Tensor) -> float:
            return float(x.float().pow(2).mean(dim=-1).sqrt().item())

        q_norms = {
            "raw_l2_t1": round(float(q_t1.float().norm().item()), 2),
            "raw_l2_r1": round(float(q_r1.float().norm().item()), 2),
            "raw_l2_t2": round(float(q_t2.float().norm().item()), 2),
            "q_hat_rms_t1": round(rms_val(rms_norm_q(q_t1)), 6),
            "q_hat_rms_r1": round(rms_val(rms_norm_q(q_r1)), 6),
            "q_hat_rms_t2": round(rms_val(rms_norm_q(q_t2)), 6),
        }
        for k in ("q_hat_rms_t1", "q_hat_rms_r1", "q_hat_rms_t2"):
            assert abs(q_norms[k] - 1.0) < 1e-4, f"||q_hat||_rms != 1.0 ({k}={q_norms[k]})"

        # 3) L1 & L2 completeness exact order invariance
        e_s = model.encode_option_texts_ids(pools["iface_opt_ids"][:16], eos_id, device)
        s1 = model.score_options(q_t1, e_s.unsqueeze(0))[0]
        s2 = model.score_options(q_t1, e_s.flip(dims=[0]).unsqueeze(0))[0].flip(dims=[0])
        l1_order_diff = float((s1 - s2).abs().max().item())
        assert l1_order_diff < 1e-5, f"L1 order invariance violated: {l1_order_diff}"

        tm_c = pools["cl_tools"][int(cp0["tool_id"])]
        rks = list(tm_c.get("required_keys") or [])
        e_pr = model.encode_option_texts_ids([tok.encode(format_proceed_opt_13d(tm_c["option_text"]), add_special_tokens=False)[:OPT_MAX_TOK_L1]], eos_id, device)[0]
        e_ms = model.encode_option_texts_ids(
            [tok.encode(format_missing_opt_13d(tm_c["name"], k, (tm_c.get("param_specs") or {}).get(k)), add_special_tokens=False)[:OPT_MAX_TOK_L2] for k in rks],
            eos_id, device,
        )
        sc_ord = score_l2_completeness_13d(model, q_t1, e_pr, e_ms, rks, check_perm_rng=np.random.default_rng(7))
        assert sc_ord["order_diff"] < 1e-5, f"L2 completeness order invariance violated: {sc_ord['order_diff']}"

        # 4) Nested KV equivalence
        e_done = model.encode_option_texts_ids([tok.encode(DONE_OPT_TEXT, add_special_tokens=False)[:OPT_MAX_TOK_L2]], eos_id, device)[0]
        obj_ex = pools["tn_ex_by_cat"]["object"][0]
        tm_obj = pools["tn_tools"][int(obj_ex["tool_id"])]
        e_t = model.encode_option_texts_ids([pools["tn_opt_ids"][tm_obj["id"]]], eos_id, device)
        r_t = model.reinject_vec(e_t)[0]
        p_ids = tok.encode(obj_ex["prompt"], add_special_tokens=False)[-192:]
        skeys = list(tm_obj["param_keys"])
        pspecs = tm_obj["param_specs"]
        e_p = model.encode_option_texts_ids(
            [tok.encode(format_param_opt_13c(tm_obj["name"], k, pspecs.get(k)), add_special_tokens=False)[:OPT_MAX_TOK_L2] for k in skeys],
            eos_id, device,
        )
        sub_map = {}
        for k in skeys:
            sks = (pspecs.get(k) or {}).get("sub_keys") or []
            sps = (pspecs.get(k) or {}).get("sub_params") or {}
            if sks:
                sub_map[k] = (list(sks), model.encode_option_texts_ids(
                    [tok.encode(format_param_opt_13c(f"{tm_obj['name']}.{k}", sk, sps.get(sk)), add_special_tokens=False)[:OPT_MAX_TOK_L2] for sk in sks],
                    eos_id, device,
                ))
        dec = decode_level2_kv_13c(
            model, p_ids, r_t, e_p, e_done, skeys, tok, eos_id, device,
            open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids,
            e_sub_param_map=sub_map, delta_done=-100.0, max_new_tokens=24, return_kv=True,
        )
        assert dec["cur_pos"] == dec["past"].get_seq_length(), "KV cur_pos mismatch on nested decode!"

    # 5) Strict gradient isolation & non-zero flow across ALL 13d losses
    py_rng = np.random.default_rng(781)
    model.train()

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

    def assert_frozen_zero(tag: str):
        wg = max_grad(lambda n: n == "base.lm_head.weight" or n.endswith("embed_tokens.weight"))
        l017 = max_grad(
            lambda n: any(f".layers.{i}." in n for i in range(18)) and not (n.endswith(".lora_A") or n.endswith(".lora_B"))
        )
        assert wg == 0.0, f"W_vocab received grad in {tag}: {wg}"
        assert l017 == 0.0, f"Frozen L0..17 received grad in {tag}: {l017}"

    model.zero_grad(set_to_none=True)
    l_tm, n_u = compute_tool_menu_loss_13d(model, pools, tok, eos_id, py_rng, device, menu_size=64)
    l_tm.backward()
    assert_frozen_zero("L_tool_menu_13d")
    assert norm_grad(lambda n: "opt_lora_" in n) > 0.0
    assert norm_grad(lambda n: n == "opt_head.menu_scale") > 0.0

    model.zero_grad(set_to_none=True)
    l_pm, l_vg, l2_st = compute_level2_losses_13d(
        model, pools, tok, eos_id, py_rng, device, open_brace_ids, comma_sep_ids, close_brace_ids,
        batch_size=args.level2_batch, chunk_size=args.chunk_size,
    )
    (l_pm + l_vg).backward()
    assert_frozen_zero("L_l2_13d")
    g_rin_l2 = norm_grad(lambda n: n.startswith("reinj_adapter."))
    assert g_rin_l2 > 0.0 and norm_grad(lambda n: "opt_lora_" in n) > 0.0

    model.zero_grad(set_to_none=True)
    l_ms, ms_st = compute_l2_missing_loss_13d(model, pools, tok, eos_id, py_rng, device)
    l_ms.backward()
    assert_frozen_zero("L_l2_missing_13d")
    assert norm_grad(lambda n: "opt_lora_" in n) > 0.0 and norm_grad(lambda n: n == "opt_head.menu_scale") > 0.0

    model.zero_grad(set_to_none=True)
    l_sm_t, l_sm_n, sm_st = compute_steer_multiturn_loss_13d(
        model, pools, tok, eos_id, sep_ids, py_rng, device, chunk_size=args.chunk_size
    )
    (args.steer_mt_tok_weight * l_sm_t + args.steer_mt_null_weight * l_sm_n).backward()
    assert_frozen_zero("L_steer_mt_13d")

    model.zero_grad(set_to_none=True)
    l_1h_t, l_1h_n, h1_st = compute_tool_1hop_mt_loss_13d(
        model, pools, tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, py_rng, device,
        batch_size=args.tool_1hop_batch, chunk_size=args.chunk_size,
    )
    (args.tool_1hop_tok_weight * l_1h_t + args.tool_1hop_null_weight * l_1h_n).backward()
    assert_frozen_zero("L_tool_1hop_13d")

    model.zero_grad(set_to_none=True)
    l_2h, h2_st = compute_tool_2hop_mt_loss_13d(
        model, pools, tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, py_rng, device,
        batch_size=args.tool_2hop_batch, chunk_size=args.chunk_size,
    )
    l_2h.backward()
    assert_frozen_zero("L_tool_2hop_13d")
    assert norm_grad(lambda n: n.startswith("reinj_adapter.")) > 0.0 and norm_grad(lambda n: "opt_lora_" in n) > 0.0

    model.zero_grad(set_to_none=True)
    l_cl, cl_st = compute_clarify_mt_loss_13d(
        model, pools, tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, py_rng, device,
        batch_size=args.clarify_mt_batch, chunk_size=args.chunk_size,
    )
    l_cl.backward()
    assert_frozen_zero("L_clarify_mt_13d")
    assert norm_grad(lambda n: n.startswith("reinj_adapter.")) > 0.0 and norm_grad(lambda n: "opt_lora_" in n) > 0.0

    model.zero_grad(set_to_none=True)
    info = {
        "step0_wt103_64_nll": round(wt_nll0, 4),
        "step0_wt103_64_sum_p": round(wt_sp0, 4),
        "q_norms": q_norms,
        "l1_order_diff": l1_order_diff,
        "l2_comp_order_diff": sc_ord["order_diff"],
        "m64_uniq_opts": n_u,
        "l2_step0_stats": l2_st,
        "l2_missing_step0": ms_st,
        "l2_grad_rin": round(g_rin_l2, 4),
        "steer_mt_maxL": sm_st["max_seq_len"],
        "tool_1hop_maxL": h1_st["max_seq_len"],
        "tool_2hop_step0": h2_st,
        "clarify_mt_step0": cl_st,
        "w_vocab_grad_zero": True,
        "e_opt_l0_17_grad_zero": True,
    }
    print(
        f"[STEP-0 13d PASS] WT103={wt_nll0:.4f}(sp={wt_sp0:.4f}) | "
        f"raw||q||2=(T1:{q_norms['raw_l2_t1']}, r1:{q_norms['raw_l2_r1']}, T2:{q_norms['raw_l2_t2']}) -> "
        f"||q_hat||rms=({q_norms['q_hat_rms_t1']:.4f}, {q_norms['q_hat_rms_r1']:.4f}, {q_norms['q_hat_rms_t2']:.4f}) | "
        f"L1_ord={l1_order_diff:.1e} L2cmp_ord={sc_ord['order_diff']:.1e} | "
        f"MT maxL(st={sm_st['max_seq_len']}, 1h={h1_st['max_seq_len']}, 2h={h2_st['max_seq_len']}, cl={cl_st['max_seq_len']}) | "
        f"frozen(W_vocab=0, L0..17=0)"
    )
    return info


# ==============================================================================
# 10. MAIN TRAINING LOOP (3,200 STEPS, SEED 0)
# ==============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="v2_13d_agentic_fix")
    ap.add_argument("--output-dir", default="", help="Optional override output directory (e.g. /tmp for smoke tests)")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--p1-multi-ckpt", default=str(EXP12A_DIR / "runs" / "p1_multi" / "model.pt"))
    ap.add_argument("--steps", type=int, default=3200)
    ap.add_argument("--grad-accum-tok", type=int, default=2)
    ap.add_argument("--level2-batch", type=int, default=6)
    ap.add_argument("--non-done-weight", type=float, default=1.5)
    ap.add_argument("--l2-menu-weight", type=float, default=1.0)
    ap.add_argument("--l2-val-weight", type=float, default=1.0)
    ap.add_argument("--l2-missing-weight", type=float, default=0.75)
    ap.add_argument("--steer-mt-tok-weight", type=float, default=0.75)
    ap.add_argument("--steer-mt-null-weight", type=float, default=0.25)
    ap.add_argument("--tool-1hop-batch", type=int, default=6)
    ap.add_argument("--tool-1hop-tok-weight", type=float, default=1.0)
    ap.add_argument("--tool-1hop-null-weight", type=float, default=0.50)
    ap.add_argument("--tool-2hop-batch", type=int, default=4)
    ap.add_argument("--tool-2hop-weight", type=float, default=1.0)
    ap.add_argument("--clarify-mt-batch", type=int, default=6)
    ap.add_argument("--clarify-mt-weight", type=float, default=1.0)
    ap.add_argument("--trunk-lr", type=float, default=5e-5)
    ap.add_argument("--opt-lora-lr", type=float, default=2.5e-5)
    ap.add_argument("--opt-head-lr", type=float, default=1.5e-4)
    ap.add_argument("--scalar-lr", type=float, default=5e-3)
    ap.add_argument("--opt-lora-dropout", type=float, default=0.10)
    ap.add_argument("--opt-head-dropout", type=float, default=0.12)
    ap.add_argument("--opt-lora-wd", type=float, default=0.02)
    ap.add_argument("--opt-head-wd", type=float, default=0.015)
    ap.add_argument("--rank-weight", type=float, default=0.15)
    ap.add_argument("--null-hinge-weight", type=float, default=0.02)
    ap.add_argument("--cued-reinj-prob", type=float, default=0.50)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--chunk-size", type=int, default=128)
    ap.add_argument("--probe-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--allow-dirty-smoke", action="store_true", help="ONLY permitted for <=100-step smoke tests writing to /tmp/")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    run_dir = Path(args.output_dir) if args.output_dir else (HERE / "runs" / args.name)
    git_info = check_clean_git(allow_dirty_smoke=args.allow_dirty_smoke, output_dir=run_dir, steps=args.steps)
    device = torch.device(args.device)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    eos_id = int(tok.eos_token_id)
    open_brace_ids = tok.encode(" {", add_special_tokens=False)
    comma_sep_ids = tok.encode(", ", add_special_tokens=False)
    close_brace_ids = tok.encode("}", add_special_tokens=False)
    sep_ids = tok.encode("\n\n", add_special_tokens=False)

    z_multi = np.load(EXP12A_DIR / "data" / "p1_multi_qwen25.npz")
    domains = [
        torch.from_numpy(z_multi["wt103_chunks"].astype(np.int32)),
        torch.from_numpy(z_multi["ts_chunks"].astype(np.int32)),
        torch.from_numpy(z_multi["code_chunks"].astype(np.int32)),
        torch.from_numpy(z_multi["math_sci_chunks"].astype(np.int32)),
    ]
    for p in (GL_13D_PATH, CHAINS_2HOP_13D_PATH, CLARIFY_PAIRS_13D_PATH, TYPED_NESTED_13D_PATH, STEER_CUES_13D_PATH):
        assert p.exists(), f"Missing 13d dataset {p} (run prep_agentic_data_13d.py first)"
    gl13d = json.loads(GL_13D_PATH.read_text(encoding="utf-8"))
    st_data = json.loads((EXP12A_DIR / "data" / "steering_splits.json").read_text(encoding="utf-8"))
    cues13d = json.loads(STEER_CUES_13D_PATH.read_text(encoding="utf-8"))
    chains2 = json.loads(CHAINS_2HOP_13D_PATH.read_text(encoding="utf-8"))
    clarify2 = json.loads(CLARIFY_PAIRS_13D_PATH.read_text(encoding="utf-8"))
    typed2 = json.loads(TYPED_NESTED_13D_PATH.read_text(encoding="utf-8"))
    pools = pretokenize_13d_pools(tok, gl13d, st_data, cues13d, chains2, clarify2, typed2, eos_id)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = UnifiedLoopS2LM13d(
        model_id=args.model,
        opt_split_layer=18,
        ctx_lora_r=16,
        ctx_lora_alpha=32.0,
        opt_lora_r=8,
        opt_lora_alpha=16.0,
        lora_dropout=0.05,
        head_dropout=0.10,
        opt_grad_ckpt=True,
        device=device,
        menu_scale_init=MENU_SCALE_INIT,
    )
    n_loaded = model.load_p1_warmstart(args.p1_multi_ckpt)
    cat_calib = torch.cat([d[:2048] for d in domains], dim=0)
    h_stats = model.calibrate_frozen_h_stats(cat_calib, device, n_batches=128, batch_size=4, seed=42)

    opt_groups, pcounts = configure_13d_optim(
        model,
        trunk_lr=args.trunk_lr,
        opt_lora_lr=args.opt_lora_lr,
        opt_head_lr=args.opt_head_lr,
        scalar_lr=args.scalar_lr,
        opt_lora_dropout=args.opt_lora_dropout,
        opt_head_dropout=args.opt_head_dropout,
        opt_lora_wd=args.opt_lora_wd,
        opt_head_wd=args.opt_head_wd,
    )
    all_trainable = [p for g in opt_groups for p in g["params"]]
    print(
        f"[13d_v2_agentic_fix] name={args.name} steps={args.steps} git={git_info['git_sha_short']} "
        f"clean={not git_info['git_dirty']} warmstart={n_loaded} trainable={pcounts['total_trainable']/1e6:.3f}M "
        f"(ctx_lr={args.trunk_lr:.1e}, opt_lora_lr={args.opt_lora_lr:.1e}, opt_head_lr={args.opt_head_lr:.1e})"
    )

    step0_info = run_step0_assertions_13d(
        model, pools, tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, sep_ids, args, device
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()

    warmup_steps = max(1, int(round(args.steps * args.warmup_frac)))
    opt = torch.optim.AdamW(opt_groups, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warmup_steps) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / max(1, args.steps)))),
    )

    data_rng = torch.Generator().manual_seed(args.seed + 100)
    py_rng = np.random.default_rng(args.seed + 2026)

    run_dir.mkdir(parents=True, exist_ok=True)
    resume_path = run_dir / "ckpt_resume.pt"
    start_step = 0
    elapsed_prior = 0.0
    probe_history = []

    if args.resume and resume_path.exists():
        rck = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(rck["trainable_state"])
        opt.load_state_dict(rck["opt_state"])
        sched.load_state_dict(rck["sched_state"])
        data_rng.set_state(rck["data_rng_state"])
        py_rng.bit_generator.state = rck["py_rng_state"]
        start_step = int(rck["next_step"])
        elapsed_prior = float(rck["elapsed_s"])
        probe_history = rck.get("probe_history", [])
        print(f"[RESUME] Loaded {resume_path} at step {start_step}/{args.steps}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()

    last_st, last_1h, last_2h, last_cl = 0.0, 0.0, 0.0, 0.0
    for step in range(start_step, args.steps):
        opt.zero_grad(set_to_none=True)

        # 1) 1.0 * L_tok (4-domain S2 BCE, grad_accum=2)
        l_tok_val = 0.0
        for _ in range(args.grad_accum_tok):
            c = t12f.sample_4domain_micro(domains, data_rng, device)
            x, y = c[:, :-1], c[:, 1:]
            with model.use_adapter_mode("ctx"):
                q = model.hidden(x)
                b_q = model.context_bias(q)
                lt = chunked_s2_bce_loss(q, b_q, y, model.w_vocab, chunk_size=args.chunk_size)
            assert torch.isfinite(lt), f"Non-finite L_tok at step {step}"
            l_tok_val += float(lt.item()) / args.grad_accum_tok
            (1.0 * lt / args.grad_accum_tok).backward()

        # 2) 1.0 * L_tool_menu_13d (pure intent variable-M, NO missing-arg negative contrast!)
        menu_m = int(py_rng.choice(MENU_SIZES, p=MENU_PROBS))
        l_tm, n_uniq = compute_tool_menu_loss_13d(
            model, pools, tok, eos_id, py_rng, device,
            menu_size=menu_m, rank_weight=args.rank_weight,
            null_hinge_weight=args.null_hinge_weight, augment=True,
        )
        assert torch.isfinite(l_tm), f"Non-finite L_tool_menu_13d at step {step}"
        (1.0 * l_tm).backward()

        # 3) Level-2 Embedded Menu + Category-Balanced Typed/Nested Value Generation
        l_pm, l_vg, _ = compute_level2_losses_13d(
            model, pools, tok, eos_id, py_rng, device,
            open_brace_ids=open_brace_ids, comma_sep_ids=comma_sep_ids, close_brace_ids=close_brace_ids,
            batch_size=args.level2_batch, non_done_weight=args.non_done_weight, chunk_size=args.chunk_size,
        )
        assert torch.isfinite(l_pm) and torch.isfinite(l_vg), f"Non-finite L2 loss at step {step}"
        (args.l2_menu_weight * l_pm + args.l2_val_weight * l_vg).backward()

        # 4) 0.75 * L_l2_missing (50/50 complete PROCEED vs missing MISSING(k*) submenu!)
        l_ms, _ = compute_l2_missing_loss_13d(model, pools, tok, eos_id, py_rng, device, augment=True)
        assert torch.isfinite(l_ms), f"Non-finite L_l2_missing at step {step}"
        (args.l2_missing_weight * l_ms).backward()

        # 5) 1.0 * L_steer_reinj (clean scrubbed expanded train cues)
        l_sr = t12f.compute_steer_reinj_loss_v3(
            model, pools, tok, eos_id, py_rng, device, cued_prob=args.cued_reinj_prob, chunk_size=args.chunk_size
        )
        assert torch.isfinite(l_sr), f"Non-finite L_steer_reinj at step {step}"
        (1.0 * l_sr).backward()

        # 6) 0.5 * L_steer_menu (clean cues, uses RMS-normalized score_options!)
        l_sm = t12f.compute_steer_menu_loss_v3(model, pools, tok, eos_id, py_rng, device)
        assert torch.isfinite(l_sm), f"Non-finite L_steer_menu at step {step}"
        (0.5 * l_sm).backward()

        # 7) 4-Step Rotating Resident Agentic Multi-Turn Schedule (step % 4)
        rot = step % 4
        if rot == 0:
            l_smt_tok, l_smt_null, _ = compute_steer_multiturn_loss_13d(
                model, pools, tok, eos_id, sep_ids, py_rng, device, chunk_size=args.chunk_size
            )
            l_rot = args.steer_mt_tok_weight * l_smt_tok + args.steer_mt_null_weight * l_smt_null
            assert torch.isfinite(l_rot), f"Non-finite L_steer_mt_13d at step {step}"
            last_st = float(l_rot.item())
            l_rot.backward()
        elif rot == 1:
            l_1h_tok, l_1h_null, _ = compute_tool_1hop_mt_loss_13d(
                model, pools, tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids,
                py_rng, device, batch_size=args.tool_1hop_batch, chunk_size=args.chunk_size,
            )
            l_rot = args.tool_1hop_tok_weight * l_1h_tok + args.tool_1hop_null_weight * l_1h_null
            assert torch.isfinite(l_rot), f"Non-finite L_tool_1hop_13d at step {step}"
            last_1h = float(l_rot.item())
            l_rot.backward()
        elif rot == 2:
            l_2h, _ = compute_tool_2hop_mt_loss_13d(
                model, pools, tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids,
                py_rng, device, batch_size=args.tool_2hop_batch, chunk_size=args.chunk_size,
            )
            assert torch.isfinite(l_2h), f"Non-finite L_tool_2hop_13d at step {step}"
            last_2h = float(l_2h.item())
            (args.tool_2hop_weight * l_2h).backward()
        else:
            l_cl, _ = compute_clarify_mt_loss_13d(
                model, pools, tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids,
                py_rng, device, batch_size=args.clarify_mt_batch, chunk_size=args.chunk_size,
            )
            assert torch.isfinite(l_cl), f"Non-finite L_clarify_mt_13d at step {step}"
            last_cl = float(l_cl.item())
            (args.clarify_mt_weight * l_cl).backward()

        assert model.w_vocab.grad is None, "Frozen W_vocab received a gradient!"
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt.step()
        model.opt_head.menu_scale.data.clamp_(MENU_SCALE_MIN, MENU_SCALE_MAX)
        sched.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            el = elapsed_prior + (time.time() - t0)
            s_per_step = el / max(1, step + 1)
            vram = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
            print(
                f"step {step:>4}/{args.steps}  M={menu_m:>2}(u={n_uniq:>3})  tok={l_tok_val:.3f}  tm={l_tm.item():.3f}  "
                f"l2=({l_pm.item():.3f},{l_vg.item():.3f})  miss={l_ms.item():.3f}  sr={l_sr.item():.3f}  sm={l_sm.item():.3f}  "
                f"mt(st={last_st:.2f},1h={last_1h:.2f},2h={last_2h:.2f},cl={last_cl:.2f})  "
                f"b_opt={model.opt_head.b_opt.item():.2f}  sc={model.effective_menu_scale().item():.2f}  "
                f"vram={vram:.0f}MiB  ({el:.0f}s, {s_per_step:.2f}s/step)"
            )

        if args.probe_every > 0 and (step + 1) % args.probe_every == 0 and (step + 1) < args.steps:
            pr = eval_train_13d_probe(
                model, pools, tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, device
            )
            pr["step"] = step + 1
            probe_history.append(pr)
            print(
                f"  [PROBE @{step+1}] L1(m={pr['train_margin']:+.2f}, top1_16={pr['train_top1_16']*100:.1f}%) | "
                f"Typed12(val={pr['typed12_valid']*100:.0f}%, ex={pr['typed12_exact']*100:.0f}%) | "
                f"L2Miss(proc={pr['l2_comp_proceed']*100:.0f}%, det={pr['l2_miss_detect']*100:.0f}%, key={pr['l2_miss_exact_key']*100:.0f}%) | "
                f"2Hop(r1_e2={pr['c2_r1_e2_lg']:+.2f}, r1_e1={pr['c2_r1_e1_lg']:+.2f}, r2_e2={pr['c2_r2_e2_lg']:+.2f}) | "
                f"b_opt={pr['b_opt']:.2f} sc={pr['menu_scale']:.2f}"
            )

        if args.save_every > 0 and (step + 1) % args.save_every == 0 and (step + 1) < args.steps:
            torch.save(
                {
                    "next_step": step + 1,
                    "elapsed_s": elapsed_prior + (time.time() - t0),
                    "trainable_state": model.trainable_state_dict(),
                    "opt_state": opt.state_dict(),
                    "sched_state": sched.state_dict(),
                    "data_rng_state": data_rng.get_state(),
                    "py_rng_state": py_rng.bit_generator.state,
                    "probe_history": probe_history,
                },
                resume_path,
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()

    total_s = elapsed_prior + (time.time() - t0)
    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    assert peak_vram <= 8704.0, f"Peak VRAM {peak_vram:.0f} MiB exceeded 8.5 GiB ceiling!"
    if resume_path.exists():
        resume_path.unlink()

    final_pr = eval_train_13d_probe(
        model, pools, tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, device
    )
    final_pr["step"] = args.steps
    probe_history.append(final_pr)

    learned_scalars = {
        "b0": float(model.b_head.bias.item()),
        "wb_l2_norm": float(model.b_head.weight.detach().float().norm().item()),
        "b_opt": float(model.opt_head.b_opt.item()),
        "menu_scale": float(model.effective_menu_scale().item()),
        "opt_out_gain_rms": float(model.opt_head.out_gain.detach().float().pow(2).mean().sqrt().item()),
        "rin_out_gain_rms": float(model.reinj_adapter.out_gain.detach().float().pow(2).mean().sqrt().item()),
        "embed_tokens_rms": model.embed_elem_rms,
    }
    ckpt = {
        "trainable_state": model.trainable_state_dict(),
        "git_info": git_info,
        "args": vars(args),
        "param_counts": pcounts,
        "h_stats": h_stats,
        "step0_info": step0_info,
        "learned_scalars": learned_scalars,
        "probe_history": probe_history,
        "train_seconds": total_s,
        "sec_per_step": round(total_s / max(1, args.steps), 3),
        "peak_vram_mb": peak_vram,
        "architecture_13d": {
            "rms_norm_menu_q": True,
            "menu_scale_init": MENU_SCALE_INIT,
            "menu_scale_bounds": [MENU_SCALE_MIN, MENU_SCALE_MAX],
            "l2_missing_param_gate": True,
            "proceed_opt_template": "PROCEED: {tool_opt_text}",
            "missing_opt_template": "MISSING: {tool_name} | {key} | {type} | {desc}",
            "clarify_cue_template": "\\n[CLARIFY: {key} ({desc})]\\n",
            "done_opt_text": DONE_OPT_TEXT,
            "param_opt_template": "PARAM: {tool_name} | {key} | {type} | {desc}",
            "param_rin_conditioning": True,
            "depth2_recursive_object_submenu": True,
            "open_brace_ids": open_brace_ids,
            "comma_sep_ids": comma_sep_ids,
            "close_brace_ids": close_brace_ids,
            "tool_response_format": "}\\n<tool_response>\\n{tool_response_str}\\n</tool_response>\\n",
            "clarify_followup_format": "\\n\\nUSER: {followup}\\n\\nASSISTANT:",
        },
    }
    torch.save(ckpt, run_dir / "model.pt")
    (run_dir / "train_summary.json").write_text(
        json.dumps({k: v for k, v in ckpt.items() if k != "trainable_state"}, indent=2) + "\n"
    )
    print(
        f"Done {args.name} in {total_s:.1f}s ({total_s/max(1,args.steps):.2f}s/step, peak VRAM {peak_vram:.0f} MiB). "
        f"Final probe: {final_pr}. Saved {run_dir / 'model.pt'}"
    )


if __name__ == "__main__":
    main()
