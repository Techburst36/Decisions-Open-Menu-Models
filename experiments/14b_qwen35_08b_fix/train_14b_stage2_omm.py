#!/usr/bin/env python3
"""Stage 2 of Experiment 14b_qwen35_08b_fix: Targeted Fix Run on Qwen/Qwen3.5-0.8B.

Warm-starts directly from verified Stage-1 `p1_qwen35_08b_s2/model.pt` (`8/8` PASS, zero Stage-1
retraining) and implements the four exact root-cause fixes surfaced by the `14a` diagnostic:
  1. Consistent Chat-Wrapped `t1_prose` (`75%` wrapped / `25%` raw in `L_tool_menu`, wrapped in
     `dev`/`test`), eliminating the `+2.08` logit upward shift that pinned `tau_tool* = -0.90`.
  2. Regularized `opt-LoRA` in the Goldilocks band (`L16..23`, `62` linears: `r=8, alpha=16,
     dropout=0.15, lr=5.0e-5, wd=0.03`, `head_dropout=0.15, opt_head_lr=1.0e-4, wd=0.03`),
     train-only RMS-scaled option-vector Gaussian noise (`std=0.015` in unit-RMS option space),
     and `1,600` steps (100-step linear warmup + cosine decay to `10%` of peak).
  3. Sharpened `M=16` unseen ranking: `0.50 * CE` in `L_tool_2hop` (`e_1 + e_2 + 14` distractors),
     `0.35 * CE` in `L_tool_menu` positive rows, and live batch hard-negative injection in `t1_del`.
  4. Gate 5/1/3/7B polish: explicit `+1.0` missing-over-proceed margin in `L_l2_missing`,
     `1.5x` Chat/Think weighting in `L_tok` (`[1.0, 1.0, 1.5, 1.5]`), and step-0 anti-empty-`<EOS>`
     hinge (`0.25 * relu(lg_eos - lg_gold_y0 + 2.0)`) in `L_steer_mt`.
"""
import argparse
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
EXP14A_DIR = REPO_ROOT / "experiments" / "14a_qwen35_08b_hybrid"
EXP13D_DIR = REPO_ROOT / "experiments" / "13d_v2_agentic_fix"
EXP12A_DIR = REPO_ROOT / "experiments" / "12a_unified_loop"

sys.path.insert(0, str(EXP14A_DIR))
from hybrid_omm_model import (  # noqa: E402
    DONE_OPT_TEXT,
    MENU_SCALE_INIT,
    MENU_SCALE_MAX,
    MENU_SCALE_MIN,
    OPT_MAX_TOK_L1,
    OPT_MAX_TOK_L2,
    QWEN35_MODEL_ID,
    HybridOMM35LM,
    check_clean_git,
    chunked_s2_bce_loss,
    configure_14a_stage2_optim,
    decode_level2_kv_14a,
    encode_tool_response_block_ids,
    format_missing_opt_14a,
    format_param_opt_14a,
    format_proceed_opt_14a,
    rms_norm_q,
    score_l2_completeness_14a,
)
from prep_data_14a import wrap_qwen35_user  # noqa: E402
from train_14a_stage2_omm import (  # noqa: E402
    CHAINS_2HOP_13D_PATH,
    CLARIFY_PAIRS_13D_PATH,
    CORPORA_14A_PATH,
    GL_13D_PATH,
    MENU_PROBS,
    MENU_SIZES,
    POST_THINK_14A_PATH,
    STEER_CUES_13D_PATH,
    STEERING_MODES,
    TYPED_NESTED_13D_PATH,
    _completeness_row_loss_14a,
    _eval_l2_plans_loss_14a,
    _sample_c2_ep_balanced,
    _sample_cl_pair_balanced,
    _sample_glaive_distractor_iids_14a,
    _sample_tn_ex_balanced,
    build_steering_target_ids_14a,
    compute_clarify_mt_loss_14a,
    compute_level2_losses_14a,
    compute_steer_menu_loss_14a,
    compute_steer_reinj_loss_14a,
    compute_tool_1hop_mt_loss_14a,
    eval_train_14a_probe,
    materialize_l2_plan_embeds_14a,
    plan_l2_call_14a,
    pretokenize_14a_pools,
    shuffle_option_text_14a,
)

print = functools.partial(print, flush=True)


# ==============================================================================
# 1. REGULARIZED 14b MODEL WRAPPER (TRAIN-ONLY OPTION-VECTOR GAUSSIAN NOISE)
# ==============================================================================

class HybridOMM35LM14b(HybridOMM35LM):
    """Exact `HybridOMM35LM` with train-only mild Gaussian option-vector noise (`std=0.015`).

    Noise is scaled by `e_opt`'s per-row RMS so `std=0.015` acts cleanly in unit-RMS option
    space (matching `q_hat = RMSNorm(q_t)`), avoiding raw-scale corruption since `e_opt` sits
    at `embed_tokens_rms ~ 0.017-0.020`. Disabled strictly during `eval()` (`order_diff == 0.0`).
    """

    def __init__(self, *args, opt_noise_std: float = 0.015, **kwargs):
        super().__init__(*args, **kwargs)
        self.opt_noise_std = float(opt_noise_std)

    def score_options(self, q_cut: torch.Tensor, opt_rep: torch.Tensor) -> torch.Tensor:
        q_hat = rms_norm_q(q_cut)
        scale = self.effective_menu_scale()
        e_use = opt_rep.float()
        if self.training and self.opt_noise_std > 0.0:
            e_rms = e_use.detach().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            e_use = e_use + (self.opt_noise_std * e_rms) * torch.randn_like(e_use)
        return scale * (q_hat.unsqueeze(1) * e_use).sum(dim=-1) + self.opt_head.b_opt.float()


# ==============================================================================
# 2. FIX #4: 1.5x CHAT/THINK DOMAIN-WEIGHTED 4-DOMAIN S2 L_tok
# ==============================================================================

def compute_weighted_4domain_tok_loss_14b(
    model: HybridOMM35LM14b,
    domains: list[torch.Tensor],
    gen: torch.Generator,
    device: torch.device,
    chat_think_weight: float = 1.5,
    chunk_size: int = 32,
) -> torch.Tensor:
    """4-domain S2 BCE `[WT103, TS, Chat, Think]` with exact `1.5x` relative weight on Chat & Think."""
    rows = [d[int(torch.randint(0, len(d), (1,), generator=gen).item())] for d in domains]
    c = torch.stack(rows, dim=0).to(device=device, dtype=torch.long)
    weights = [1.0, 1.0, float(chat_think_weight), float(chat_think_weight)]
    w_sum = sum(weights)
    with model.use_adapter_mode("ctx"):
        q = model.hidden(c[:, :-1])  # (4, T, d)
        b = model.context_bias(q)    # (4, T)
        y = c[:, 1:]                 # (4, T)
        loss = torch.zeros((), dtype=torch.float32, device=device)
        for i, wi in enumerate(weights):
            li = chunked_s2_bce_loss(q[i : i + 1], b[i : i + 1], y[i : i + 1], model.w_vocab, chunk_size=chunk_size)
            loss = loss + (wi / w_sum) * li
    return loss


# ==============================================================================
# 3. FIX #1 + FIX #3: WRAPPED PROSE MIX + 0.35 CE + BATCH HARD-NEG IN t1_del
# ==============================================================================

def compute_tool_menu_loss_14b(
    model: HybridOMM35LM14b,
    pools: dict,
    tok,
    pad_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
    menu_size: int = 16,
    rank_weight: float = 0.35,
    null_hinge_weight: float = 0.02,
    post_think_prob: float = 0.25,
    prose_wrap_prob: float = 0.75,
    augment: bool = True,
) -> tuple[torch.Tensor, int]:
    """Upgraded 14b Level-1 tool menu loss:
      - `t1_prose` (`kind==1`): `75%` chat-wrapped (`wrap_qwen35_user`) / `25%` raw prose.
      - Positive rows: `0.35 * CE` alongside S2 BCE to sharpen `M`-way ranking.
      - `t1_del` (`kind==2`): injects the #1 highest-cosine non-same-family semantic hard negative
        from the live batch alongside TF-IDF `hard_nbrs` to widen `t1_pos` vs. `t1_del` separation.
    """
    pos_ex = pools["pos_train"]
    notool = pools["notool_train"]
    prose = pools["train_prose"]
    n_tools = pools["n_tools"]
    tool_fam = pools["tool_fam"]
    hard_nbrs = pools["hard_nbrs"]

    pool_target = min(n_tools, max(menu_size + 16, 80))
    perm_tools = py_rng.permutation(n_tools).tolist()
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
    del_row_idx = -1
    del_fam_exclude = -1

    # ---- Rows 0..2: Glaive positive rows (25% post-</think>!) ----
    for _ in range(3):
        if py_rng.random() < post_think_prob:
            ex = pools["pt_pos_train"][int(py_rng.integers(0, len(pools["pt_pos_train"])))]
            p_str = ex["prompt_qwen35"]
        else:
            ex = pos_ex[int(py_rng.integers(0, len(pos_ex)))]
            p_str = wrap_qwen35_user(ex["prompt"])
        tid, pos_iid = int(ex["tool_id"]), int(ex["interface_id"])
        p_ids = tok.encode(p_str, add_special_tokens=False)[-224:]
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
        rand_iids = _sample_glaive_distractor_iids_14a(
            pools, py_rng, menu_size - 1 - len(hard_sel), shared_pool, batch_dist_iid, used_fams
        )
        cands = [("gl", pos_iid)] + [("gl", get_gl_iid(t)) for t in hard_sel] + [("gl", i) for i in rand_iids]
        lbl = [1.0] + [0.0] * (menu_size - 1)
        perm = py_rng.permutation(menu_size).tolist()
        prompt_ids_list.append(p_ids)
        menu_keys.append([cands[j] for j in perm])
        labels.append([lbl[j] for j in perm])
        true_slots.append(perm.index(0))

    # ---- Rows 3..5: 3 Deterministic NULL rows (chat, 75%-wrapped/25%-raw prose, hard-deleted) ----
    for kind in (0, 1, 2):
        if kind == 0:
            if py_rng.random() < post_think_prob:
                ex = pools["pt_chat_train"][int(py_rng.integers(0, len(pools["pt_chat_train"])))]
                p_str = ex["prompt_qwen35"]
            else:
                ex = notool[int(py_rng.integers(0, len(notool)))]
                p_str = wrap_qwen35_user(ex["prompt"])
            p_ids = tok.encode(p_str, add_special_tokens=False)[-224:]
            d_iids = _sample_glaive_distractor_iids_14a(pools, py_rng, menu_size, shared_pool, batch_dist_iid)
        elif kind == 1:
            ex = prose[int(py_rng.integers(0, len(prose)))]
            if py_rng.random() < prose_wrap_prob:
                p_ids = tok.encode(wrap_qwen35_user(ex["prompt"]), add_special_tokens=False)[-224:]
            else:
                p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
            d_iids = _sample_glaive_distractor_iids_14a(pools, py_rng, menu_size, shared_pool, batch_dist_iid)
        else:
            if py_rng.random() < post_think_prob:
                ex = pools["pt_del_train"][int(py_rng.integers(0, len(pools["pt_del_train"])))]
                p_str = ex["prompt_qwen35"]
            else:
                ex = pos_ex[int(py_rng.integers(0, len(pos_ex)))]
                p_str = wrap_qwen35_user(ex["prompt"])
            tid = int(ex["tool_id"])
            del_row_idx = len(prompt_ids_list)
            del_fam_exclude = tool_fam[tid]
            p_ids = tok.encode(p_str, add_special_tokens=False)[-224:]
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
            rand_iids = _sample_glaive_distractor_iids_14a(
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
    gl_tn_d = _sample_glaive_distractor_iids_14a(pools, py_rng, menu_size - 1 - n_sib_tn, shared_pool, batch_dist_iid)
    cands_tn = [("tn", tn_tid)] + [("tn", t) for t in other_tn[:n_sib_tn]] + [("gl", i) for i in gl_tn_d]
    lbl_tn = [1.0] + [0.0] * (menu_size - 1)
    perm_tn = py_rng.permutation(menu_size).tolist()
    prompt_ids_list.append(tok.encode(wrap_qwen35_user(tn_ex["prompt"]), add_special_tokens=False)[-224:])
    menu_keys.append([cands_tn[j] for j in perm_tn])
    labels.append([lbl_tn[j] for j in perm_tn])
    true_slots.append(perm_tn.index(0))

    # ---- Row 7: 50/50 balanced chains_2hop Turn-1 positive row (tool1=1.0, tool2=0.0) ----
    c2_ep = _sample_c2_ep_balanced(pools, py_rng)
    t1_id, t2_id = int(c2_ep["tool1_id"]), int(c2_ep["tool2_id"])
    other_c2 = [t["id"] for t in pools["c2_tools"] if t["id"] not in (t1_id, t2_id)]
    py_rng.shuffle(other_c2)
    n_sib_c2 = min(3, len(other_c2), menu_size - 2)
    gl_c2_d = _sample_glaive_distractor_iids_14a(pools, py_rng, menu_size - 2 - n_sib_c2, shared_pool, batch_dist_iid)
    cands_c2 = [("c2", t1_id), ("c2", t2_id)] + [("c2", t) for t in other_c2[:n_sib_c2]] + [("gl", i) for i in gl_c2_d]
    lbl_c2 = [1.0] + [0.0] * (menu_size - 1)
    perm_c2 = py_rng.permutation(menu_size).tolist()
    prompt_ids_list.append(tok.encode(wrap_qwen35_user(c2_ep["prompt"]), add_special_tokens=False)[-224:])
    menu_keys.append([cands_c2[j] for j in perm_c2])
    labels.append([lbl_c2[j] for j in perm_c2])
    true_slots.append(perm_c2.index(0))

    # ---- Rows 8..9: Clarify PURE INTENT routing (BOTH complete AND missing fire e_tool = 1.0!) ----
    use_cl_pairs = (py_rng.random() < 0.75) or (len(pools["nat_clar_paired"]) == 0)
    if use_cl_pairs:
        cp = _sample_cl_pair_balanced(pools, py_rng)
        cl_tid = int(cp["tool_id"])
        p_comp = tok.encode(wrap_qwen35_user(cp["complete_prompt"]), add_special_tokens=False)[-224:]
        p_miss = tok.encode(wrap_qwen35_user(cp["missing_prompt"]), add_special_tokens=False)[-224:]
        cl_fam = int(pools["cl_tools"][cl_tid]["family_id"])
        other_cl = [t["id"] for t in pools["cl_tools"] if t["id"] != cl_tid and int(t["family_id"]) != cl_fam]
        py_rng.shuffle(other_cl)
        n_sib_cl = min(3, len(other_cl), menu_size - 1)
        gl_cl_d = _sample_glaive_distractor_iids_14a(pools, py_rng, menu_size - 1 - n_sib_cl, shared_pool, batch_dist_iid)
        cands_cl = [("cl", cl_tid)] + [("cl", t) for t in other_cl[:n_sib_cl]] + [("gl", i) for i in gl_cl_d]
    else:
        nc = pools["nat_clar_paired"][int(py_rng.integers(0, len(pools["nat_clar_paired"])))]
        nc_iid, nc_tid = int(nc["interface_id"]), int(nc["tool_id"])
        comp_pool = pools["gl_pos_by_iid"][nc_iid]
        comp_ex = comp_pool[int(py_rng.integers(0, len(comp_pool)))]
        p_comp = tok.encode(wrap_qwen35_user(comp_ex["prompt"]), add_special_tokens=False)[-224:]
        p_miss = tok.encode(wrap_qwen35_user(nc["t1_prompt"]), add_special_tokens=False)[-224:]
        used_f = {tool_fam[nc_tid]}
        gl_nc_d = _sample_glaive_distractor_iids_14a(pools, py_rng, menu_size - 1, shared_pool, batch_dist_iid, used_f)
        cands_cl = [("gl", nc_iid)] + [("gl", i) for i in gl_nc_d]

    perm_cl = py_rng.permutation(menu_size).tolist()
    cands_cl_p = [cands_cl[j] for j in perm_cl]
    cl_slot = perm_cl.index(0)
    lbl_pos = [1.0 if j == cl_slot else 0.0 for j in range(menu_size)]
    for p_cur in (p_comp, p_miss):
        prompt_ids_list.append(p_cur)
        menu_keys.append(cands_cl_p)
        labels.append(lbl_pos)
        true_slots.append(cl_slot)

    B = len(prompt_ids_list)
    q_cut = model.encode_prompt_last_q(prompt_ids_list, pad_id, device)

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
        parsed = (
            pools["iface_opt_parsed"][idx] if src == "gl" else
            pools["tn_opt_parsed"][idx] if src == "tn" else
            pools["c2_opt_parsed"][idx] if src == "c2" else
            pools["cl_opt_parsed"][idx]
        )
        return tok.encode(shuffle_option_text_14a(parsed, py_rng), add_special_tokens=False)[:OPT_MAX_TOK_L1]

    uniq_opt_ids = [encode_opt_key(k) for k in uniq_keys]
    uniq_vecs = model.encode_option_texts_ids(uniq_opt_ids, pad_id, device)

    # Fix #3: Live batch semantic hard-negative mining for `t1_del`!
    # Guarantee `t1_del` faces the highest-cosine non-same-family option in the live batch.
    if del_row_idx >= 0 and len(uniq_keys) > 0:
        with torch.no_grad():
            q_del_hat = F.normalize(q_cut[del_row_idx : del_row_idx + 1].detach().float(), dim=-1)
            e_all_hat = F.normalize(uniq_vecs.detach().float(), dim=-1)
            sims = (q_del_hat @ e_all_hat.T)[0].cpu().numpy()
            cur_del_set = set(menu_keys[del_row_idx])
            best_k = None
            best_sim = -1e9
            for u_idx, uk in enumerate(uniq_keys):
                if uk in cur_del_set:
                    continue
                if uk[0] == "gl":
                    uk_tid = int(pools["train_ifaces"][uk[1]]["tool_id"])
                    if tool_fam[uk_tid] == del_fam_exclude:
                        continue
                if float(sims[u_idx]) > best_sim:
                    best_sim = float(sims[u_idx])
                    best_k = uk
            if best_k is not None:
                rep_slot = int(py_rng.integers(0, menu_size))
                menu_keys[del_row_idx][rep_slot] = best_k

    flat_keys = [k for row in menu_keys for k in row]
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
# 4. FIX #4: L_l2_missing_14b WITH EXPLICIT +1.0 MISSING-OVER-PROCEED MARGIN
# ==============================================================================

def compute_l2_missing_loss_14b(
    model: HybridOMM35LM14b,
    pools: dict,
    tok,
    pad_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
    paired_margin_weight: float = 0.25,
    missing_margin_weight: float = 0.35,
    missing_margin_target: float = 1.0,
    augment: bool = True,
) -> tuple[torch.Tensor, dict]:
    """Balanced 50/50 completeness submenu loss + explicit +1.0 margin pushing MISSING(k*) > PROCEED."""
    ifaces = pools["train_ifaces"]

    def build_spec(prompt_str: str, tool_meta: dict, parsed_opt: dict, missing_keys: list[str] | None):
        req_keys = list(tool_meta.get("required_keys") or [])
        pspecs = tool_meta.get("param_specs") or {}
        t_opt = shuffle_option_text_14a(parsed_opt, py_rng) if augment else tool_meta["option_text"]
        proc_txt = format_proceed_opt_14a(t_opt)
        miss_txts = [format_missing_opt_14a(tool_meta["name"], k, pspecs.get(k)) for k in req_keys]
        cands = [(proc_txt, OPT_MAX_TOK_L1)] + [(mt, OPT_MAX_TOK_L2) for mt in miss_txts]
        if not missing_keys:
            lbls = [1.0] + [0.0] * len(req_keys)
            mk_idx = -1
        else:
            mset = set(missing_keys)
            lbls = [0.0] + [1.0 if k in mset else 0.0 for k in req_keys]
            mk_idx = (1 + req_keys.index(missing_keys[0])) if (len(missing_keys) == 1 and missing_keys[0] in req_keys) else -1
        return {
            "p_ids": tok.encode(wrap_qwen35_user(prompt_str), add_special_tokens=False)[-224:],
            "cands": cands,
            "lbls": lbls,
            "mk_idx": mk_idx,
            "is_missing": bool(missing_keys),
        }

    rows: list[dict] = []

    # 4 Complete rows (Glaive, Typed/Nested, Clarify-Glaive, Clarify-Synth)
    gl_ex = pools["pos_train_with_req"][int(py_rng.integers(0, len(pools["pos_train_with_req"])))]
    gl_iid = int(gl_ex["interface_id"])
    rows.append(build_spec(gl_ex["prompt"], ifaces[gl_iid], pools["iface_opt_parsed"][gl_iid], None))

    tn_ex = _sample_tn_ex_balanced(pools, py_rng)
    tn_tid = int(tn_ex["tool_id"])
    rows.append(build_spec(tn_ex["prompt"], pools["tn_tools"][tn_tid], pools["tn_opt_parsed"][tn_tid], None))

    cp_gl = pools["cl_pairs_glaive"][int(py_rng.integers(0, len(pools["cl_pairs_glaive"])))]
    cp_sy = pools["cl_pairs_synth"][int(py_rng.integers(0, len(pools["cl_pairs_synth"])))]
    paired_cps = [cp_gl, cp_sy]
    for cp in paired_cps:
        tid = int(cp["tool_id"])
        tm = pools["cl_tools"][tid]
        rows.append(build_spec(cp["complete_prompt"], tm, pools["cl_opt_parsed"][tid], None))

    # 4 Missing rows (2 paired twins + 2 natural Glaive clarify dialogs) -> exact 50/50 balance!
    for cp in paired_cps:
        tid = int(cp["tool_id"])
        tm = pools["cl_tools"][tid]
        twin_cands = list(rows[len(rows) - 2]["cands"])
        req_keys = list(tm.get("required_keys") or [])
        mk = cp["missing_key"]
        lbls = [0.0] + [1.0 if k == mk else 0.0 for k in req_keys]
        mk_idx = (1 + req_keys.index(mk)) if mk in req_keys else -1
        rows.append({
            "p_ids": tok.encode(wrap_qwen35_user(cp["missing_prompt"]), add_special_tokens=False)[-224:],
            "cands": twin_cands,
            "lbls": lbls,
            "mk_idx": mk_idx,
            "is_missing": True,
        })

    nc1 = pools["nat_clar_single"][int(py_rng.integers(0, len(pools["nat_clar_single"])))]
    nc2 = pools["nat_clar_inferred"][int(py_rng.integers(0, len(pools["nat_clar_inferred"])))]
    for nc in (nc1, nc2):
        iid = int(nc["interface_id"])
        rows.append(build_spec(nc["t1_prompt"], ifaces[iid], pools["iface_opt_parsed"][iid], nc["missing_keys_inferred"]))

    q_all = model.encode_prompt_last_q([r["p_ids"] for r in rows], pad_id, device)

    uniq_map: dict[tuple[str, int], int] = {}
    uniq_list: list[tuple[str, int]] = []
    for r in rows:
        for c in r["cands"]:
            if c not in uniq_map:
                uniq_map[c] = len(uniq_list)
                uniq_list.append(c)

    uniq_ids = [tok.encode(txt, add_special_tokens=False)[:ml] for txt, ml in uniq_list]
    uniq_e = model.encode_option_texts_ids(uniq_ids, pad_id, device)

    row_losses, row_lgs = [], []
    for i, r in enumerate(rows):
        idxs = torch.tensor([uniq_map[c] for c in r["cands"]], dtype=torch.long, device=device)
        e_row = uniq_e[idxs].unsqueeze(0)
        lg = model.score_options(q_all[i : i + 1], e_row)[0]
        row_lgs.append(lg)
        y = torch.tensor(r["lbls"], dtype=torch.float32, device=device)
        rl = _completeness_row_loss_14a(lg, y, r["mk_idx"], ce_weight=1.0, within_miss_margin_weight=0.35)
        # Fix #4: explicit +1.0 logit margin pushing MISSING(k*) above PROCEED on ALL missing rows
        if r["is_missing"] and missing_margin_weight > 0.0 and lg.numel() > 1:
            pos_mask = y > 0.5
            if pos_mask.any():
                miss_score = lg[r["mk_idx"]] if r["mk_idx"] >= 1 else lg[pos_mask].max()
                rl = rl + missing_margin_weight * F.relu(float(missing_margin_target) - (miss_score - lg[0]))
        row_losses.append(rl)

    loss = sum(row_losses) / float(len(row_losses))
    if paired_margin_weight > 0.0:
        pair_margins = []
        for ci, mi in ((2, 4), (3, 5)):
            mk_idx = rows[mi]["mk_idx"]
            if mk_idx >= 1:
                m_comp = row_lgs[ci][0] - row_lgs[ci][mk_idx]
                m_miss = row_lgs[mi][mk_idx] - row_lgs[mi][0]
                pair_margins.append(0.5 * (F.relu(3.5 - m_comp) + F.relu(3.5 - m_miss)))
        if pair_margins:
            loss = loss + paired_margin_weight * (sum(pair_margins) / float(len(pair_margins)))

    return loss, {
        "n_uniq_opts": len(uniq_list),
        "comp_proc_lg": round(float(0.5 * (row_lgs[2][0].detach().item() + row_lgs[3][0].detach().item())), 2),
        "miss_proc_lg": round(float(0.5 * (row_lgs[4][0].detach().item() + row_lgs[5][0].detach().item())), 2),
    }


# ==============================================================================
# 5. FIX #3: L_tool_2hop_14b WITH EXPLICIT 0.50 * M=16 CE RANKING LOSS
# ==============================================================================

def compute_tool_2hop_mt_loss_14b(
    model: HybridOMM35LM14b,
    pools: dict,
    tok,
    pad_id: int,
    eos_id: int,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    py_rng: np.random.Generator,
    device: torch.device,
    batch_size: int = 4,
    ans_weight: float = 0.40,
    hop2_ce_weight: float = 0.50,
    chunk_size: int = 32,
) -> tuple[torch.Tensor, dict]:
    """Resident 2-hop loss with explicit `0.50 * F.cross_entropy` over `M=16` (`e_1 + e_2 + 14 dist`)."""
    emb_layer = model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    c2_tools = pools["c2_tools"]
    n_gl = pools["n_tools"]
    def_iids = pools["tool_default_iid"]
    tool_fam = pools["tool_fam"]

    n_dd = batch_size // 2
    sampled = (
        [pools["c2_eps_dd"][int(py_rng.integers(0, len(pools["c2_eps_dd"])))] for _ in range(n_dd)]
        + [pools["c2_eps_dual"][int(py_rng.integers(0, len(pools["c2_eps_dual"])))] for _ in range(batch_size - n_dd)]
    )

    plans_1, plans_2, t1_ids, t2_ids = [], [], [], []
    all_param_opts: set[str] = {DONE_OPT_TEXT}
    for ep in sampled:
        tid1, tid2 = int(ep["tool1_id"]), int(ep["tool2_id"])
        t1_ids.append(tid1)
        t2_ids.append(tid2)
        tm1, tm2 = c2_tools[tid1], c2_tools[tid2]
        p1 = plan_l2_call_14a(
            json.loads(ep["call1_json"]), tm1["name"], list(tm1["param_keys"]), tm1.get("param_specs") or {},
            tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, py_rng=py_rng, include_terminal_done=False,
        )
        p2 = plan_l2_call_14a(
            json.loads(ep["call2_json"]), tm2["name"], list(tm2["param_keys"]), tm2.get("param_specs") or {},
            tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, py_rng=py_rng, include_terminal_done=False,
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
    comb_e = model.encode_option_texts_ids(l1_opt_ids + l2_opt_ids, pad_id, device)
    e_t1, e_t2, uniq_param_e = comb_e[:batch_size], comb_e[batch_size : 2 * batch_size], comb_e[2 * batch_size :]
    r_t1, r_t2 = model.reinject_vec(e_t1), model.reinject_vec(e_t2)
    r_params = model.reinject_vec(uniq_param_e)
    r_param_by_text = {o: r_params[u] for o, u in o_to_u.items()}

    dist_keys_per_ex, uniq_d_keys = [], set()
    for i in range(batch_size):
        tid1, tid2 = t1_ids[i], t2_ids[i]
        other_c2 = [t["id"] for t in c2_tools if t["id"] not in (tid1, tid2)]
        py_rng.shuffle(other_c2)
        d_c2 = [("c2", t) for t in other_c2[:4]]
        used_f, d_gl = set(), []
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
        d_opt_ids = [pools["c2_opt_ids"][idx] if src == "c2" else pools["iface_opt_ids"][idx] for src, idx in uniq_d_list]
        e_dist_uniq = model.encode_option_texts_ids(d_opt_ids, pad_id, device, eval_batch_size=64).float()

    seq_embs, post_r1_pos, call2_base, post_r2_pos, ans_lists = [], [], [], [], []
    for i, ep in enumerate(sampled):
        t1_p_ids = tok.encode(wrap_qwen35_user(ep["prompt"]), add_special_tokens=False)[-192:]
        r1_blk = encode_tool_response_block_ids(tok, ep["resp1_str"])
        r2_blk = encode_tool_response_block_ids(tok, ep["resp2_str"])
        ans_ids = tok.encode(ep["final_answer"], add_special_tokens=False)[:128] + [eos_id]
        with torch.no_grad():
            e_t1p = emb_layer(torch.tensor(t1_p_ids, dtype=torch.long, device=device))
            e_r1b = emb_layer(torch.tensor(r1_blk, dtype=torch.long, device=device))
            e_r2b = emb_layer(torch.tensor(r2_blk, dtype=torch.long, device=device))
            e_ans_in = (
                emb_layer(torch.tensor(ans_ids[:-1], dtype=torch.long, device=device))
                if len(ans_ids) > 1 else torch.empty((0, model.d), dtype=w_dtype, device=device)
            )
        e_c1 = materialize_l2_plan_embeds_14a(plans_1[i]["segments"], r_param_by_text, emb_layer, device)
        e_c2 = materialize_l2_plan_embeds_14a(plans_2[i]["segments"], r_param_by_text, emb_layer, device)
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

    q_r1 = torch.stack([h_all[i, post_r1_pos[i]] for i in range(batch_size)], dim=0)
    r1_menu_rows, r1_true_slots, r1_self_slots = [], [], []
    for i in range(batch_size):
        d_idx = torch.tensor([dk_to_u[k] for k in dist_keys_per_ex[i]], dtype=torch.long, device=device)
        row = torch.cat([e_t2[i : i + 1].float(), e_t1[i : i + 1].float(), e_dist_uniq[d_idx]], dim=0)
        perm = py_rng.permutation(16).tolist()
        r1_menu_rows.append(row[torch.tensor(perm, dtype=torch.long, device=device)])
        r1_true_slots.append(perm.index(0))
        r1_self_slots.append(perm.index(1))
    lg_r1 = model.score_options(q_r1, torch.stack(r1_menu_rows, dim=0))
    y_r1 = torch.zeros_like(lg_r1)
    for i, ts in enumerate(r1_true_slots):
        y_r1[i, ts] = 1.0
    tgt_r1 = torch.tensor(r1_true_slots, dtype=torch.long, device=device)
    self_idx = torch.tensor(r1_self_slots, dtype=torch.long, device=device)
    lg_r1_self = lg_r1[torch.arange(batch_size, device=device), self_idx]
    # Fix #3: explicit 0.50 * M=16 CE ranking pushing e_2 to #1/16 alongside S2 BCE & self-loop hinge
    l_hop2_menu = (
        F.binary_cross_entropy_with_logits(lg_r1, y_r1)
        + float(hop2_ce_weight) * F.cross_entropy(lg_r1, tgt_r1)
        + 0.20 * F.relu(lg_r1_self + 4.0).mean()
    )

    l_hop2_l2_m, l_hop2_l2_v, _ = _eval_l2_plans_loss_14a(
        model, h_all, call2_base, plans_2, o_to_u, uniq_param_e, device, non_done_weight=1.5, chunk_size=chunk_size
    )

    q_r2 = torch.stack([h_all[i, post_r2_pos[i]] for i in range(batch_size)], dim=0)
    r2_menu_rows = []
    for i in range(batch_size):
        d_idx = torch.tensor([dk_to_u[k] for k in dist_keys_per_ex[i]], dtype=torch.long, device=device)
        r2_menu_rows.append(torch.cat([e_t1[i : i + 1].detach().float(), e_t2[i : i + 1].detach().float(), e_dist_uniq[d_idx]], dim=0))
    lg_r2 = model.score_options_detached_opt(q_r2, torch.stack(r2_menu_rows, dim=0))
    l_post_r2_null = F.binary_cross_entropy_with_logits(lg_r2, torch.zeros_like(lg_r2)) + 0.25 * F.relu(
        lg_r2.max(dim=-1).values + 5.0
    ).mean()

    ans_losses = []
    for i in range(batch_size):
        st = post_r2_pos[i]
        tl = len(ans_lists[i])
        q_i = h_all[i, st : st + tl]
        y_i = torch.tensor(ans_lists[i], dtype=torch.long, device=device)
        b_i = model.context_bias(q_i)
        ans_losses.append(chunked_s2_bce_loss(q_i, b_i, y_i, model.w_vocab, chunk_size=chunk_size))
    l_hop2_ans = sum(ans_losses) / float(batch_size)

    total = 1.0 * l_hop2_menu + 1.0 * l_hop2_l2_m + 1.0 * l_hop2_l2_v + 0.50 * l_post_r2_null + ans_weight * l_hop2_ans
    return total, {
        "max_seq_len": max_len,
        "r1_pos_lg": round(float(lg_r1.detach()[torch.arange(batch_size, device=device), tgt_r1].mean().item()), 2),
        "r1_self_lg": round(float(lg_r1_self.detach().mean().item()), 2),
        "r2_max_lg": round(float(lg_r2.detach().max(dim=-1).values.mean().item()), 2),
    }


# ==============================================================================
# 6. FIX #4: L_steer_mt_14b WITH STEP-0 ANTI-EMPTY-<EOS> HINGE (0.25 * RELU)
# ==============================================================================

def compute_steer_multiturn_loss_14b(
    model: HybridOMM35LM14b,
    pools: dict,
    tok,
    pad_id: int,
    eos_id: int,
    sep_ids: list[int],
    py_rng: np.random.Generator,
    device: torch.device,
    eos_hinge_weight: float = 0.25,
    chunk_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Resident DeltaNet Turn-2 steering loss + step-0 anti-empty-`<EOS>` hinge on token 0."""
    prose = pools["train_prose"]
    n_prose = len(prose)
    emb_layer = model.embed_tokens
    w_dtype = emb_layer.weight.dtype

    desc_ids_6 = [
        pools["desc_train_ids"][m][int(py_rng.integers(0, len(pools["desc_train_ids"][m])))]
        for m in STEERING_MODES
    ]
    e_modes = model.encode_option_texts_ids(desc_ids_6, pad_id, device)
    r_modes = model.reinject_vec(e_modes)

    seq_embs, t2_pred_starts, t2_tgt_lists = [], [], []
    for m_idx, mode in enumerate(STEERING_MODES):
        i1 = int(py_rng.integers(0, n_prose))
        i2 = (i1 + 1 + int(py_rng.integers(0, n_prose - 1))) % n_prose
        ex1, ex2 = prose[i1], prose[i2]
        t1_p_ids, t1_tgt_with_eos = build_steering_target_ids_14a(
            mode, ex1, pools, tok, eos_id, py_rng, wrap_with_cue=bool(py_rng.random() < 0.50)
        )
        t1_gen_ids = t1_tgt_with_eos[:-1]
        t2_p_ids = tok.encode(ex2["prompt"], add_special_tokens=False)[-112:]
        t2_tgt_ids = tok.encode(" " + ex2["continuation"], add_special_tokens=False)[:80] + [eos_id]

        with torch.no_grad():
            e_t1p = emb_layer(torch.tensor(t1_p_ids, dtype=torch.long, device=device))
            e_mid = emb_layer(torch.tensor(t1_gen_ids + sep_ids + t2_p_ids, dtype=torch.long, device=device))
            e_t2_in = (
                emb_layer(torch.tensor(t2_tgt_ids[:-1], dtype=torch.long, device=device))
                if len(t2_tgt_ids) > 1 else torch.empty((0, model.d), dtype=w_dtype, device=device)
            )
        seq = torch.cat([e_t1p, r_modes[m_idx].to(w_dtype).unsqueeze(0), e_mid, e_t2_in], dim=0)
        pred_start = len(t1_p_ids) + 1 + len(t1_gen_ids) + len(sep_ids) + len(t2_p_ids) - 1
        seq_embs.append(seq)
        t2_pred_starts.append(pred_start)
        t2_tgt_lists.append(t2_tgt_ids)

    for _ in range(2):
        i1 = int(py_rng.integers(0, n_prose))
        i2 = (i1 + 1 + int(py_rng.integers(0, n_prose - 1))) % n_prose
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
                if len(t2_tgt_ids) > 1 else torch.empty((0, model.d), dtype=w_dtype, device=device)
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

    ex_losses, q_t2_list, y0_list = [], [], []
    for i in range(B):
        st = t2_pred_starts[i]
        tl = len(t2_tgt_lists[i])
        q_i = h_all[i, st : st + tl]
        y_i = torch.tensor(t2_tgt_lists[i], dtype=torch.long, device=device)
        b_i = model.context_bias(q_i)
        ex_losses.append(chunked_s2_bce_loss(q_i, b_i, y_i, model.w_vocab, chunk_size=chunk_size))
        q_t2_list.append(h_all[i, st])
        y0_list.append(int(t2_tgt_lists[i][0]))
    l_tok = sum(ex_losses) / float(B)

    # Fix #4: step-0 anti-empty-<EOS> hinge (0.25 * relu(logit_eos - logit_gold_first_tok + 2.0))
    q_t2 = torch.stack(q_t2_list, dim=0)  # (B, d)
    if eos_hinge_weight > 0.0:
        w_eos = model.w_vocab[eos_id].detach().float()  # (d,)
        y0_t = torch.tensor(y0_list, dtype=torch.long, device=device)
        w_y0 = model.w_vocab[y0_t].detach().float()     # (B, d)
        qf = q_t2.float()
        lg_eos = (qf * w_eos.unsqueeze(0)).sum(dim=-1)
        lg_y0 = (qf * w_y0).sum(dim=-1)
        l_eos_hinge = F.relu(lg_eos - lg_y0 + 2.0).mean()
        l_tok = l_tok + float(eos_hinge_weight) * l_eos_hinge
    else:
        l_eos_hinge = torch.zeros((), device=device)

    lg_t2 = model.score_options_detached_opt(q_t2, e_modes.unsqueeze(0).expand(B, 6, model.d))
    l_null = F.binary_cross_entropy_with_logits(lg_t2, torch.zeros_like(lg_t2)) + 0.25 * F.relu(
        lg_t2.max(dim=-1).values + 5.0
    ).mean()
    return l_tok, l_null, {
        "max_seq_len": max_len,
        "t2_steer_max_lg_mean": float(lg_t2.detach().max(dim=-1).values.mean().item()),
        "eos_hinge": round(float(l_eos_hinge.detach().item()), 4),
    }


# ==============================================================================
# 7. STEP-0 ASSERTIONS (14b-SPECIFIC REGULARIZATION, WRAPPING & FREEZE CHECKS)
# ==============================================================================

def run_step0_assertions_14b(
    model: HybridOMM35LM14b,
    pools: dict,
    domains: list[torch.Tensor],
    wt_val_slice: torch.Tensor,
    tok,
    pad_id: int,
    eos_id: int,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    sep_ids: list[int],
    args,
    device: torch.device,
) -> dict:
    model.eval()
    # 1) Verify regularized opt-LoRA geometry (`r=8, alpha=16, dropout=0.15` on 62 L16..23 linears)
    opt_mods = [m for m in model.lora_modules if m.has_opt_lora]
    assert len(opt_mods) == 62, f"Expected 62 opt-LoRA linears, got {len(opt_mods)}"
    for m in opt_mods:
        assert m.opt_lora_A.shape[0] == 8 and abs(m.opt_scale - 2.0) < 1e-6, f"Bad opt-LoRA rank/scale: {m.opt_lora_A.shape}, {m.opt_scale}"
        assert abs(m.opt_drop.p - 0.15) < 1e-6, f"Bad opt-LoRA dropout: {m.opt_drop.p}"
    assert model.wrap_counts["total_wrapped"] == 186 and model.wrap_counts["visual_wrapped"] == 0

    # 2) Verify wrapped t1_prose formatting
    sample_prose_wrapped = wrap_qwen35_user(pools["train_prose"][0]["prompt"])
    assert "<|im_start|>user\n" in sample_prose_wrapped and "<|im_start|>assistant\n<think>\n\n</think>\n\n" in sample_prose_wrapped

    # 3) Verify P1 warm-start S2 quality & eval-mode order invariance (noise OFF in eval)
    with torch.no_grad():
        with model.use_adapter_mode("ctx"):
            s2_sum = sp_sum = 0.0
            n_pos = 0
            for s in range(0, len(wt_val_slice), 4):
                b_c = wt_val_slice[s : s + 4].to(device=device, dtype=torch.long)
                q = model.hidden(b_c[:, :-1])
                b_q = model.context_bias(q)
                qf = q.reshape(-1, model.d)
                bf = b_q.reshape(-1)
                yf = b_c[:, 1:].reshape(-1)
                for c0 in range(0, qf.shape[0], 32):
                    c1 = min(qf.shape[0], c0 + 32)
                    lg = F.linear(qf[c0:c1], model.w_vocab).float() + bf[c0:c1].unsqueeze(1)
                    p = torch.sigmoid(lg)
                    ps = p.double().sum(dim=-1)
                    sp_sum += float(ps.sum().item())
                    py = p.gather(1, yf[c0:c1].unsqueeze(1)).squeeze(1).double().clamp_min(1e-12)
                    s2_sum += float((-torch.log(py / ps.clamp_min(1e-12))).sum().item())
                    n_pos += int(c1 - c0)
            wt_nll0 = s2_sum / n_pos
            wt_sp0 = sp_sum / n_pos
            assert 0.85 <= wt_sp0 <= 1.15, f"Step-0 P1 warm-start E[sum p]={wt_sp0} out of [0.85, 1.15]"

        # Eval-mode order invariance (confirms train-only noise is strictly OFF in eval!)
        rng0 = np.random.default_rng(1414)
        p_t1 = tok.encode(wrap_qwen35_user(pools["pos_train"][0]["prompt"]), add_special_tokens=False)[-224:]
        q_t1 = model.encode_prompt_last_q([p_t1], pad_id, device)
        assert abs(float(rms_norm_q(q_t1).pow(2).mean().sqrt().item()) - 1.0) < 1e-4
        e16 = model.encode_option_texts_ids(pools["iface_opt_ids"][:16], pad_id, device)
        lg1 = model.score_options(q_t1, e16.unsqueeze(0))[0]
        perm = rng0.permutation(16).tolist()
        lg1_p = model.score_options(q_t1, e16[perm].unsqueeze(0))[0]
        l1_ord = float((lg1_p - lg1[perm]).abs().max().item())
        assert l1_ord == 0.0, f"Eval L1 order invariance violated: {l1_ord}"

        # Hybrid DynamicCache equivalence with R_in resident
        emb = model.embed_tokens
        w_dtype = emb.weight.dtype
        r_test = model.reinject_vec(e16[0:1])[0].to(w_dtype).unsqueeze(0)
        e_p = emb(torch.tensor(p_t1[:48], dtype=torch.long, device=device))
        e_tail = emb(torch.tensor(tok.encode(" {\"test\": 1}\n<tool_response>\n{\"ok\": true}\n</tool_response>\n", add_special_tokens=False), dtype=torch.long, device=device))
        with model.use_adapter_mode("ctx"):
            o1 = model.lm(inputs_embeds=torch.cat([e_p, r_test], dim=0).unsqueeze(0), use_cache=True)
            o2 = model.lm(inputs_embeds=e_tail.unsqueeze(0), past_key_values=o1.past_key_values, use_cache=True)
            o_full = model.lm(inputs_embeds=torch.cat([e_p, r_test, e_tail], dim=0).unsqueeze(0), use_cache=False)
            lg_inc = F.linear(o2.last_hidden_state[:, -1, :], model.w_vocab).float()
            lg_full = F.linear(o_full.last_hidden_state[:, -1, :], model.w_vocab).float()
            cache_cos = float(F.cosine_similarity(lg_inc, lg_full).item())
            cache_top1 = int(lg_inc.argmax().item() == lg_full.argmax().item())
        assert cache_cos >= 0.995, f"Hybrid DynamicCache cos too low: {cache_cos}"

    # 4) Strict gradient isolation across ALL Stage-2 14b losses
    py_rng = np.random.default_rng(1414)
    d_rng = torch.Generator().manual_seed(1414)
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
        assert max_grad(lambda n: "model.visual." in n) == 0.0, f"model.visual grad != 0 in {tag}"
        assert max_grad(lambda n: "embed_tokens" in n or "lm_head" in n) == 0.0, f"embed/lm_head grad != 0 in {tag}"
        assert max_grad(lambda n: "conv1d" in n or "A_log" in n or "dt_bias" in n or "layernorm" in n) == 0.0, f"DeltaNet/norm grad != 0 in {tag}"
        l015_opt = max_grad(lambda n: any(f"language_model.layers.{i}." in n for i in range(16)) and not (n.endswith(".lora_A") or n.endswith(".lora_B")))
        assert l015_opt == 0.0, f"Frozen L0..15 non-ctx param got grad in {tag}: {l015_opt}"

    # Verify noise is active in train mode
    with torch.no_grad():
        d_noise = float((model.score_options(q_t1, e16.unsqueeze(0)) - model.score_options(q_t1, e16.unsqueeze(0))).abs().max().item())
        assert d_noise > 0.0, "Train-only option-vector Gaussian noise did not activate in train mode!"

    model.zero_grad(set_to_none=True)
    lt0 = compute_weighted_4domain_tok_loss_14b(model, domains, d_rng, device, chat_think_weight=args.chat_think_weight, chunk_size=args.chunk_size)
    lt0.backward()
    assert_frozen_zero("L_tok_14b")

    model.zero_grad(set_to_none=True)
    l_tm, n_u = compute_tool_menu_loss_14b(model, pools, tok, pad_id, py_rng, device, menu_size=64, rank_weight=args.rank_weight)
    l_tm.backward()
    assert_frozen_zero("L_tool_menu_14b")
    assert norm_grad(lambda n: "opt_lora_" in n) > 0.0

    model.zero_grad(set_to_none=True)
    l_pm, l_vg, _ = compute_level2_losses_14a(model, pools, tok, pad_id, eos_id, py_rng, device, open_brace_ids, comma_sep_ids, close_brace_ids, batch_size=args.level2_batch, chunk_size=args.chunk_size)
    (l_pm + l_vg).backward()
    assert_frozen_zero("L_l2_14b")

    model.zero_grad(set_to_none=True)
    l_ms, _ = compute_l2_missing_loss_14b(model, pools, tok, pad_id, py_rng, device)
    l_ms.backward()
    assert_frozen_zero("L_l2_missing_14b")

    model.zero_grad(set_to_none=True)
    l_sr = compute_steer_reinj_loss_14a(model, pools, tok, pad_id, eos_id, py_rng, device, chunk_size=args.chunk_size)
    l_sr.backward()
    assert_frozen_zero("L_steer_reinj_14b")

    model.zero_grad(set_to_none=True)
    l_sm_t, l_sm_n, sm_st = compute_steer_multiturn_loss_14b(model, pools, tok, pad_id, eos_id, sep_ids, py_rng, device, eos_hinge_weight=args.steer_eos_hinge_weight, chunk_size=args.chunk_size)
    (args.steer_mt_tok_weight * l_sm_t + args.steer_mt_null_weight * l_sm_n).backward()
    assert_frozen_zero("L_steer_mt_14b")

    model.zero_grad(set_to_none=True)
    l_1h_t, l_1h_n, h1_st = compute_tool_1hop_mt_loss_14a(model, pools, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, py_rng, device, batch_size=args.tool_1hop_batch, chunk_size=args.chunk_size)
    (args.tool_1hop_tok_weight * l_1h_t + args.tool_1hop_null_weight * l_1h_n).backward()
    assert_frozen_zero("L_tool_1hop_14b")

    model.zero_grad(set_to_none=True)
    l_2h, h2_st = compute_tool_2hop_mt_loss_14b(model, pools, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, py_rng, device, batch_size=args.tool_2hop_batch, ans_weight=args.tool_2hop_ans_weight, hop2_ce_weight=args.hop2_ce_weight, chunk_size=args.chunk_size)
    l_2h.backward()
    assert_frozen_zero("L_tool_2hop_14b")

    model.zero_grad(set_to_none=True)
    l_cl, cl_st = compute_clarify_mt_loss_14a(model, pools, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, py_rng, device, batch_size=args.clarify_mt_batch, clar_q_weight=args.clarify_q_weight, chunk_size=args.chunk_size)
    l_cl.backward()
    assert_frozen_zero("L_clarify_mt_14b")
    model.zero_grad(set_to_none=True)

    info = {
        "step0_wt103_nll": round(wt_nll0, 4),
        "step0_wt103_sum_p": round(wt_sp0, 4),
        "opt_lora_r": 8,
        "opt_lora_alpha": 16.0,
        "opt_lora_dropout": 0.15,
        "opt_noise_std_unit_rms": args.opt_noise_std,
        "train_noise_active_diff": round(d_noise, 5),
        "eval_l1_order_diff": l1_ord,
        "hybrid_cache_rin_cos": round(cache_cos, 6),
        "hybrid_cache_rin_top1_eq": cache_top1,
        "wrapped_t1_prose_verified": True,
        "m64_uniq_opts": n_u,
        "mt_max_lens": {"st": sm_st["max_seq_len"], "1h": h1_st["max_seq_len"], "2h": h2_st["max_seq_len"], "cl": cl_st["max_seq_len"]},
        "all_frozen_grads_zero": True,
    }
    print(
        f"[STEP-0 14b PASS] WT103={wt_nll0:.4f}(sp={wt_sp0:.4f}) | optLoRA(r=8,a=16,drop=0.15,noise={args.opt_noise_std}) | "
        f"hybrid_cache_cos={cache_cos:.6f}(top1={cache_top1}) | eval_ord={l1_ord:.1e} | wrapped_prose=True | "
        f"visual/embed/lm_head/L0..15/DeltaNet=0"
    )
    return info


# ==============================================================================
# 8. MAIN STAGE-2 14b TRAINING LOOP (1,600 STEPS, 100 WARMUP, 10% COSINE FLOOR)
# ==============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="v2_14b_qwen35_08b_fix")
    ap.add_argument("--output-dir", default="")
    ap.add_argument("--model", default=QWEN35_MODEL_ID)
    ap.add_argument("--p1-ckpt", default=str(EXP14A_DIR / "runs" / "p1_qwen35_08b_s2" / "model.pt"))
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--eta-min-frac", type=float, default=0.10)
    ap.add_argument("--grad-accum-tok", type=int, default=2)
    ap.add_argument("--chat-think-weight", type=float, default=1.5)
    ap.add_argument("--level2-batch", type=int, default=6)
    ap.add_argument("--non-done-weight", type=float, default=1.5)
    ap.add_argument("--l2-menu-weight", type=float, default=1.0)
    ap.add_argument("--l2-val-weight", type=float, default=1.0)
    ap.add_argument("--l2-missing-weight", type=float, default=0.75)
    ap.add_argument("--missing-margin-weight", type=float, default=0.35)
    ap.add_argument("--missing-margin-target", type=float, default=1.0)
    ap.add_argument("--steer-mt-tok-weight", type=float, default=0.50)
    ap.add_argument("--steer-mt-null-weight", type=float, default=0.25)
    ap.add_argument("--steer-eos-hinge-weight", type=float, default=0.25)
    ap.add_argument("--tool-1hop-batch", type=int, default=6)
    ap.add_argument("--tool-1hop-tok-weight", type=float, default=0.75)
    ap.add_argument("--tool-1hop-null-weight", type=float, default=0.50)
    ap.add_argument("--tool-2hop-batch", type=int, default=4)
    ap.add_argument("--tool-2hop-ans-weight", type=float, default=0.40)
    ap.add_argument("--hop2-ce-weight", type=float, default=0.50)
    ap.add_argument("--tool-2hop-weight", type=float, default=1.0)
    ap.add_argument("--clarify-mt-batch", type=int, default=6)
    ap.add_argument("--clarify-q-weight", type=float, default=0.35)
    ap.add_argument("--clarify-mt-weight", type=float, default=1.0)
    ap.add_argument("--ctx-lr", type=float, default=3.5e-5)
    ap.add_argument("--opt-lora-lr", type=float, default=5.0e-5)
    ap.add_argument("--opt-head-lr", type=float, default=1.0e-4)
    ap.add_argument("--scalar-lr", type=float, default=5e-3)
    ap.add_argument("--ctx-wd", type=float, default=0.01)
    ap.add_argument("--opt-lora-wd", type=float, default=0.03)
    ap.add_argument("--opt-head-wd", type=float, default=0.03)
    ap.add_argument("--opt-dropout", type=float, default=0.15)
    ap.add_argument("--head-dropout", type=float, default=0.15)
    ap.add_argument("--opt-noise-std", type=float, default=0.015)
    ap.add_argument("--rank-weight", type=float, default=0.35)
    ap.add_argument("--null-hinge-weight", type=float, default=0.02)
    ap.add_argument("--prose-wrap-prob", type=float, default=0.75)
    ap.add_argument("--cued-reinj-prob", type=float, default=0.50)
    ap.add_argument("--post-think-prob", type=float, default=0.25)
    ap.add_argument("--chunk-size", type=int, default=32)
    ap.add_argument("--ctx-grad-ckpt", action="store_true")
    ap.add_argument("--ctx-ckpt-stride", type=int, default=1)
    ap.add_argument("--probe-every", type=int, default=400)
    ap.add_argument("--save-every", type=int, default=400)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--allow-dirty-smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    run_dir = Path(args.output_dir) if args.output_dir else (HERE / "runs" / args.name)
    git_info = check_clean_git(
        allow_dirty_smoke=args.allow_dirty_smoke, out_path=run_dir, steps=args.steps, mode="train"
    )
    device = torch.device(args.device)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    eos_id = int(tok.eos_token_id)
    pad_id = int(tok.pad_token_id)
    open_brace_ids = tok.encode(" {", add_special_tokens=False)
    comma_sep_ids = tok.encode(", ", add_special_tokens=False)
    close_brace_ids = tok.encode("}", add_special_tokens=False)
    sep_ids = tok.encode("\n\n", add_special_tokens=False)

    z = np.load(CORPORA_14A_PATH)
    domains = [
        torch.from_numpy(z["wt103_train_chunks"].astype(np.int32)),
        torch.from_numpy(z["ts_train_chunks"].astype(np.int32)),
        torch.from_numpy(z["chat_train_chunks"].astype(np.int32)),
        torch.from_numpy(z["think_train_chunks"].astype(np.int32)),
    ]
    wt_val_slice = torch.from_numpy(z["wt103_val_chunks"][::32][:32].astype(np.int32))

    gl13d = json.loads(GL_13D_PATH.read_text(encoding="utf-8"))
    pt14a = json.loads(POST_THINK_14A_PATH.read_text(encoding="utf-8"))
    st_data = json.loads((EXP12A_DIR / "data" / "steering_splits.json").read_text(encoding="utf-8"))
    cues13d = json.loads(STEER_CUES_13D_PATH.read_text(encoding="utf-8"))
    chains2 = json.loads(CHAINS_2HOP_13D_PATH.read_text(encoding="utf-8"))
    clarify2 = json.loads(CLARIFY_PAIRS_13D_PATH.read_text(encoding="utf-8"))
    typed2 = json.loads(TYPED_NESTED_13D_PATH.read_text(encoding="utf-8"))
    pools = pretokenize_14a_pools(tok, gl13d, pt14a, st_data, cues13d, chains2, clarify2, typed2, eos_id)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = HybridOMM35LM14b(
        model_id=args.model,
        opt_split_layer=16,
        ctx_lora_r=32,
        ctx_lora_alpha=64.0,
        opt_lora_r=8,
        opt_lora_alpha=16.0,
        ctx_dropout=0.05,
        opt_dropout=args.opt_dropout,
        head_dropout=args.head_dropout,
        opt_noise_std=args.opt_noise_std,
        menu_scale_init=MENU_SCALE_INIT,
        opt_grad_ckpt=True,
        ctx_grad_ckpt=args.ctx_grad_ckpt,
        ctx_ckpt_stride=args.ctx_ckpt_stride,
        device=device,
    )
    n_loaded = model.load_p1_warmstart(args.p1_ckpt)
    assert n_loaded == 374, f"Expected 374 Stage-1 warm-start tensors, got {n_loaded}"
    opt_groups, pcounts = configure_14a_stage2_optim(
        model,
        ctx_lr=args.ctx_lr,
        opt_lora_lr=args.opt_lora_lr,
        opt_head_lr=args.opt_head_lr,
        scalar_lr=args.scalar_lr,
        ctx_wd=args.ctx_wd,
        opt_lora_wd=args.opt_lora_wd,
        opt_head_wd=args.opt_head_wd,
    )
    all_trainable = [p for g in opt_groups for p in g["params"]]
    print(
        f"[14b Stage-2 OMM] name={args.name} steps={args.steps} git={git_info['git_sha_short']} "
        f"clean={not git_info['git_dirty']} p1_loaded={n_loaded} trainable={pcounts['total_trainable']/1e6:.3f}M "
        f"(ctx={pcounts['ctx_lora']/1e6:.2f}M@{args.ctx_lr:.1e}, opt_lora={pcounts['opt_lora']/1e6:.2f}M[r=8,d={args.opt_dropout}]@{args.opt_lora_lr:.1e}, "
        f"heads={(pcounts['opt_bi']+pcounts['opt_head']+pcounts['reinj_adapter'])/1e6:.2f}M@{args.opt_head_lr:.1e}) "
        f"ctx_grad_ckpt={args.ctx_grad_ckpt}(stride={args.ctx_ckpt_stride})"
    )

    step0_info = run_step0_assertions_14b(
        model, pools, domains, wt_val_slice, tok, pad_id, eos_id,
        open_brace_ids, comma_sep_ids, close_brace_ids, sep_ids, args, device,
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()

    warmup_steps = min(max(1, args.warmup_steps), max(1, args.steps // 2))
    eta_min = float(args.eta_min_frac)

    def lr_lambda(s: int) -> float:
        if s < warmup_steps:
            return float(s + 1) / float(warmup_steps)
        prog = min(1.0, float(s - warmup_steps) / float(max(1, args.steps - warmup_steps)))
        return eta_min + (1.0 - eta_min) * 0.5 * (1.0 + math.cos(math.pi * prog))

    opt = torch.optim.AdamW(opt_groups, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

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

    last_st = last_1h = last_2h = last_cl = 0.0
    for step in range(start_step, args.steps):
        model.train()
        opt.zero_grad(set_to_none=True)

        # 1) 1.0 * L_tok (4-domain S2 BCE with 1.5x relative Chat/Think weight, grad_accum=2)
        l_tok_val = 0.0
        for _ in range(args.grad_accum_tok):
            lt = compute_weighted_4domain_tok_loss_14b(
                model, domains, data_rng, device, chat_think_weight=args.chat_think_weight, chunk_size=args.chunk_size
            )
            assert torch.isfinite(lt), f"Non-finite L_tok at step {step}"
            l_tok_val += float(lt.item()) / args.grad_accum_tok
            (1.0 * lt / args.grad_accum_tok).backward()

        # 2) 1.0 * L_tool_menu_14b (75%-wrapped prose, 0.35 CE, batch hard-neg in t1_del, 25% post-</think>)
        menu_m = int(py_rng.choice(MENU_SIZES, p=MENU_PROBS))
        l_tm, n_uniq = compute_tool_menu_loss_14b(
            model, pools, tok, pad_id, py_rng, device,
            menu_size=menu_m, rank_weight=args.rank_weight,
            null_hinge_weight=args.null_hinge_weight, post_think_prob=args.post_think_prob,
            prose_wrap_prob=args.prose_wrap_prob, augment=True,
        )
        assert torch.isfinite(l_tm), f"Non-finite L_tool_menu_14b at step {step}"
        (1.0 * l_tm).backward()

        # 3) Level-2 Embedded Menu + Category-Balanced Typed/Nested + Post-</think>
        l_pm, l_vg, _ = compute_level2_losses_14a(
            model, pools, tok, pad_id, eos_id, py_rng, device,
            open_brace_ids=open_brace_ids, comma_sep_ids=comma_sep_ids, close_brace_ids=close_brace_ids,
            batch_size=args.level2_batch, non_done_weight=args.non_done_weight,
            post_think_prob=args.post_think_prob, chunk_size=args.chunk_size,
        )
        assert torch.isfinite(l_pm) and torch.isfinite(l_vg), f"Non-finite L2 loss at step {step}"
        (args.l2_menu_weight * l_pm + args.l2_val_weight * l_vg).backward()

        # 4) 0.75 * L_l2_missing_14b (CE + within-MISSING + explicit +1.0 missing-over-proceed margin)
        l_ms, _ = compute_l2_missing_loss_14b(
            model, pools, tok, pad_id, py_rng, device,
            missing_margin_weight=args.missing_margin_weight,
            missing_margin_target=args.missing_margin_target, augment=True,
        )
        assert torch.isfinite(l_ms), f"Non-finite L_l2_missing_14b at step {step}"
        (args.l2_missing_weight * l_ms).backward()

        # 5) 1.0 * L_steer_reinj + 0.5 * L_steer_menu
        l_sr = compute_steer_reinj_loss_14a(
            model, pools, tok, pad_id, eos_id, py_rng, device, cued_prob=args.cued_reinj_prob, chunk_size=args.chunk_size
        )
        assert torch.isfinite(l_sr), f"Non-finite L_steer_reinj at step {step}"
        (1.0 * l_sr).backward()

        l_sm = compute_steer_menu_loss_14a(model, pools, tok, pad_id, py_rng, device)
        assert torch.isfinite(l_sm), f"Non-finite L_steer_menu at step {step}"
        (0.5 * l_sm).backward()

        # 6) Balanced 4-Step Rotating Resident DeltaNet Multi-Turn Schedule (step % 4)
        rot = step % 4
        if rot == 0:
            l_smt_tok, l_smt_null, _ = compute_steer_multiturn_loss_14b(
                model, pools, tok, pad_id, eos_id, sep_ids, py_rng, device,
                eos_hinge_weight=args.steer_eos_hinge_weight, chunk_size=args.chunk_size,
            )
            l_rot = args.steer_mt_tok_weight * l_smt_tok + args.steer_mt_null_weight * l_smt_null
            assert torch.isfinite(l_rot), f"Non-finite L_steer_mt_14b at step {step}"
            last_st = float(l_rot.item())
            l_rot.backward()
        elif rot == 1:
            l_1h_tok, l_1h_null, _ = compute_tool_1hop_mt_loss_14a(
                model, pools, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids,
                py_rng, device, batch_size=args.tool_1hop_batch, chunk_size=args.chunk_size,
            )
            l_rot = args.tool_1hop_tok_weight * l_1h_tok + args.tool_1hop_null_weight * l_1h_null
            assert torch.isfinite(l_rot), f"Non-finite L_tool_1hop at step {step}"
            last_1h = float(l_rot.item())
            l_rot.backward()
        elif rot == 2:
            l_2h, _ = compute_tool_2hop_mt_loss_14b(
                model, pools, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids,
                py_rng, device, batch_size=args.tool_2hop_batch, ans_weight=args.tool_2hop_ans_weight,
                hop2_ce_weight=args.hop2_ce_weight, chunk_size=args.chunk_size,
            )
            assert torch.isfinite(l_2h), f"Non-finite L_tool_2hop_14b at step {step}"
            last_2h = float(l_2h.item())
            (args.tool_2hop_weight * l_2h).backward()
        else:
            l_cl, _ = compute_clarify_mt_loss_14a(
                model, pools, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids,
                py_rng, device, batch_size=args.clarify_mt_batch, clar_q_weight=args.clarify_q_weight, chunk_size=args.chunk_size,
            )
            assert torch.isfinite(l_cl), f"Non-finite L_clarify_mt at step {step}"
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
            pr = eval_train_14a_probe(
                model, pools, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, device
            )
            pr["step"] = step + 1
            probe_history.append(pr)
            print(
                f"  [PROBE @{step+1}] L1(m={pr['train_margin']:+.2f}, top1_16={pr['train_top1_16']*100:.1f}%) | "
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
    assert peak_vram <= 8192.0, f"Stage-2 Peak VRAM {peak_vram:.0f} MiB exceeded 8.0 GiB ceiling!"
    if resume_path.exists():
        resume_path.unlink()

    final_pr = eval_train_14a_probe(
        model, pools, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, device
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
        "wrap_counts": model.wrap_counts,
        "param_counts": pcounts,
        "step0_info": step0_info,
        "learned_scalars": learned_scalars,
        "probe_history": probe_history,
        "train_seconds": round(total_s, 1),
        "sec_per_step": round(total_s / max(1, args.steps), 3),
        "peak_vram_mb": round(peak_vram, 1),
        "architecture_14b": {
            "base_model": args.model,
            "hybrid_layout": "6 x (3 x Gated DeltaNet -> 1 x Gated Attention)",
            "ctx_lora_r": 32, "ctx_lora_alpha": 64.0,
            "opt_lora_r": 8, "opt_lora_alpha": 16.0, "opt_dropout": args.opt_dropout,
            "opt_split_layer": 16,
            "opt_noise_std_unit_rms": args.opt_noise_std,
            "rms_norm_menu_q": True,
            "done_opt_text": DONE_OPT_TEXT,
            "open_brace_ids": open_brace_ids,
            "comma_sep_ids": comma_sep_ids,
            "close_brace_ids": close_brace_ids,
            "eos_id": eos_id,
            "pad_id": pad_id,
        },
    }
    torch.save(ckpt, run_dir / "model.pt")
    (run_dir / "train_summary.json").write_text(
        json.dumps({k: v for k, v in ckpt.items() if k != "trainable_state"}, indent=2) + "\n"
    )
    print(
        f"Done {args.name} in {total_s:.1f}s ({total_s/max(1,args.steps):.2f}s/step, peak VRAM {peak_vram:.0f} MiB). "
        f"Final probe: {final_pr}. Saved -> {run_dir / 'model.pt'}"
    )


if __name__ == "__main__":
    main()
