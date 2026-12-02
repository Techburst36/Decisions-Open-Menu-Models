#!/usr/bin/env python3
"""Pre-registered Experiment 13a_v2_multiturn_l2 (OMM v2 Work Order 1):
Pure zero-text Level 2 Embedded Menus + Native Resident Multi-Turn Steering Hygiene
+ Native Resident Multi-Turn Tool-Return Synthesis on Qwen2.5-0.5B (3,000 steps, seed 0).

Architecture & Warm-Start:
  - Warm-starts from hardened P1_multi S2 checkpoint (experiments/12a_unified_loop/runs/p1_multi/model.pt).
  - Keeps W_vocab strictly frozen (max |grad W_vocab| == 0.0) and E_opt bottom layers 0..17 frozen.
  - Pure zero-text Level 2 Embedded Menus (0.0 hydrated prompt schema tokens).

Per-Step Objectives (matched to train_12f_v6_level2.py + 2 alternating multi-turn terms):
  Every step:
    1. 1.0 * L_tok (4-domain ChunkedS2BCELoss, grad_accum=2)
    2. 1.0 * L_tool_menu (variable-M aligned family-disjoint menus)
    3. 1.0 * L_l2_menu (1.5x non-DONE weighting) + 1.0 * L_l2_val (single-pass append-only JSON)
    4. 1.0 * L_steer_reinj (50% neutral / 50% cued, 6 modes + 1 unsteered prose)
    5. 0.5 * L_steer_menu (6 cued + 2 neutral)
  Even steps (step % 2 == 0) — Native Resident Multi-Turn Steering (L_steer_mt):
    - 8 train-only episodes: 6 Steered T1 -> Neutral T2 (75%, 1 per mode, 50% neutral/50% cued T1,
      R_in(e_k) left resident with ZERO replay/mask) + 2 Unsteered T1 -> Neutral T2 (25%).
    - 0.75 * L_steer_mt_tok (ChunkedS2BCELoss on T2 neutral continuation)
    - 0.25 * L_steer_mt_null (Turn-2 steering-menu NULL BCE + hinge at end of T2 prompt,
      detached E_opt/b_opt so ctx-LoRA alone maps neutral Turn-2 into the NULL subspace).
  Odd steps (step % 2 == 1) — Native Resident Multi-Turn Tool-Return (L_tool_mt):
    - 6 train-only episodes from glaive_multiturn_aligned.json["examples"]["train"]:
      [T1_prompt ; R_in(e_tool) ; T1_json_call (append-only L2 tokens) ;
       "}\\n<tool_response>\\n" ; tool_response_str ; "\\n</tool_response>\\n" ; T2_assistant_answer]
      with R_in(e_tool) left resident in Turn 1 (ZERO replay/mask).
    - 1.00 * L_tool_mt_tok (ChunkedS2BCELoss on T2 assistant prose answer)
    - 0.50 * L_tool_mt_null (post-response M=16 tool-menu NULL BCE + hinge at </tool_response>\\n
      containing e_tool + 15 family-disjoint distractors, detached E_opt/b_opt).
"""
import argparse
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

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EXP11B_DIR = REPO_ROOT / "experiments" / "11b_pretrained_s2"
EXP12A_DIR = REPO_ROOT / "experiments" / "12a_unified_loop"
EXP12F_DIR = REPO_ROOT / "experiments" / "12f_v1_1_fixes"

sys.path.insert(0, str(EXP12F_DIR))
from common import MODEL_ID, print  # noqa: E402
import train_12f as t12f  # noqa: E402
import train_12f_aligned as t12a  # noqa: E402
import train_12f_v6_level2 as tl2  # noqa: E402

UnifiedLoopS2LM = tl2.UnifiedLoopS2LM
chunked_s2_bce_loss = tl2.chunked_s2_bce_loss
STEERING_MODES = t12f.STEERING_MODES
MENU_SIZES = tl2.MENU_SIZES
MENU_PROBS = tl2.MENU_PROBS

DONE_OPT_TEXT = tl2.DONE_OPT_TEXT
param_opt_text = tl2.param_opt_text
key_prefix_ids = tl2.key_prefix_ids
value_target_ids = tl2.value_target_ids
compute_level2_losses = tl2.compute_level2_losses

MT_DATA_PATH = HERE / "data" / "glaive_multiturn_aligned.json"


def check_clean_git(allow_dirty_smoke: bool = False, output_dir: Path | None = None, steps: int = 3000) -> dict:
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


def build_append_only_l2_json_ids(
    obj: dict,
    tok,
    eos_id: int,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    py_rng: np.random.Generator | None = None,
) -> list[int]:
    """Build exact append-only Level-2 JSON token IDs up to (excluding) the closing brace '}'.

    Matches decode_level2_kv's KV cache bit-for-bit after cropping any trailing comma.
    """
    items = list(obj.items()) if isinstance(obj, dict) else []
    if py_rng is not None and len(items) > 1:
        order = py_rng.permutation(len(items)).tolist()
        items = [items[j] for j in order]

    ids = list(open_brace_ids)
    for idx_k, (k_cur, v_cur) in enumerate(items):
        if idx_k > 0:
            ids.extend(comma_sep_ids)
        ids.extend(key_prefix_ids(tok, k_cur))
        ids.extend(value_target_ids(tok, v_cur, eos_id, max_val_tokens=96)[:-1])
    return ids


def encode_tool_response_block_ids(tok, tool_response_str: str) -> list[int]:
    """Canonical BPE-consistent closing-brace + <tool_response> block (zero boundary merge with T2 answer)."""
    return tok.encode(
        "}\n<tool_response>\n" + tool_response_str + "\n</tool_response>\n",
        add_special_tokens=False,
    )


@torch.no_grad()
def decode_level2_kv_ext(
    model,
    p_ids: list[int],
    r_tool: torch.Tensor,
    e_param_opts: torch.Tensor,
    e_done: torch.Tensor,
    schema_keys: list[str],
    tok,
    eos_id: int,
    device: torch.device,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    delta_done: float = 0.0,
    max_new_tokens: int = 128,
    max_keys: int = 8,
    past_ctx=None,
    check_l2_order_perm: np.random.Generator | None = None,
    return_kv: bool = False,
) -> dict:
    """Strictly append-only incremental KV-cached Level 2 decoder with optional live resident KV return.

    When `return_kv=True`, returns the live `past_key_values` ending EXACTLY after the last value token
    (cropping any trailing `, ` if DONE won after appending a comma), plus `cur_pos` and exact
    `t1_json_tok_ids` (excluding closing `}`), ready to append `encode_tool_response_block_ids(...)`
    with R_in(e_tool) left resident at 0.00 ms state-update overhead.
    """
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    K = len(schema_keys)

    if K == 0 and not return_kv:
        return {
            "json_str": "{}",
            "emitted_keys": [],
            "n_l2_hops": 0,
            "n_val_tokens": 0,
            "hit_token_cap": False,
            "l2_order_diff": 0.0,
            "step_margins": [],
        }

    ctx_cm = model.use_adapter_mode("ctx") if hasattr(model, "use_adapter_mode") else None
    if ctx_cm is not None:
        ctx_cm.__enter__()

    try:
        L_p = len(p_ids)
        if past_ctx is None:
            ids_t = torch.tensor([p_ids], dtype=torch.long, device=device)
            out_p = model.base.model(input_ids=ids_t, use_cache=True)
            past = out_p.past_key_values
        else:
            past = past_ctx

        # Append [R_in(e_tool), E(" {")] once -> q_cut for Level 2 Hop 0
        e_open = emb_layer(torch.tensor(open_brace_ids, dtype=torch.long, device=device))
        init_slots = torch.cat([r_tool.to(w_dtype).unsqueeze(0), e_open], dim=0).unsqueeze(0)
        L_init = int(init_slots.shape[1])
        pos_init = torch.arange(L_p, L_p + L_init, dtype=torch.long, device=device).unsqueeze(0)
        out_init = model.base.model(
            inputs_embeds=init_slots, position_ids=pos_init, past_key_values=past, use_cache=True
        )
        past = out_init.past_key_values
        q_cut = out_init.last_hidden_state[:, -1, :]
        cur_pos = L_p + L_init
        t1_json_tok_ids = list(open_brace_ids)

        if K == 0:
            res = {
                "json_str": "{}",
                "emitted_keys": [],
                "n_l2_hops": 0,
                "n_val_tokens": 0,
                "hit_token_cap": False,
                "l2_order_diff": 0.0,
                "step_margins": [],
            }
            if return_kv:
                res["past"] = past
                res["cur_pos"] = cur_pos
                res["t1_json_tok_ids"] = t1_json_tok_ids
            return res

        e_bank = torch.cat([e_param_opts.float(), e_done.float().unsqueeze(0)], dim=0)
        done_idx = K

        rem_indices = list(range(K))
        filled_parts: list[str] = []
        emitted_keys: list[str] = []
        n_l2_hops = 0
        n_val_tokens = 0
        hit_token_cap = False
        l2_order_diff = 0.0
        step_margins: list[float] = []
        comma_emb = emb_layer(torch.tensor(comma_sep_ids, dtype=torch.long, device=device)).unsqueeze(0)
        L_comma = int(comma_emb.shape[1])
        trailing_comma = False

        for _ in range(min(max_keys, K)):
            if not rem_indices:
                break
            cand_idx = rem_indices + [done_idx]
            e_cand = e_bank[torch.tensor(cand_idx, dtype=torch.long, device=device)].unsqueeze(0)
            lg = model.score_options(q_cut, e_cand)[0].clone()

            if check_l2_order_perm is not None and len(cand_idx) > 1:
                perm = check_l2_order_perm.permutation(len(cand_idx)).tolist()
                lg_perm = model.score_options(q_cut, e_cand[:, perm, :])[0]
                diff = float((lg_perm - lg[perm]).abs().max().item())
                if diff > l2_order_diff:
                    l2_order_diff = diff

            n_l2_hops += 1
            best_param_pos = int(lg[:-1].argmax().item())
            step_margins.append(float((lg[best_param_pos] - lg[-1]).item()))

            lg[-1] = lg[-1] + float(delta_done)
            win_pos = int(lg.argmax().item())
            win_idx = cand_idx[win_pos]
            if win_idx == done_idx:
                break

            win_key = schema_keys[win_idx]
            rem_indices.remove(win_idx)
            emitted_keys.append(win_key)
            trailing_comma = False

            k_ids = key_prefix_ids(tok, win_key)
            k_emb = emb_layer(torch.tensor(k_ids, dtype=torch.long, device=device)).unsqueeze(0)
            L_k = int(k_emb.shape[1])
            pos_k = torch.arange(cur_pos, cur_pos + L_k, dtype=torch.long, device=device).unsqueeze(0)
            out_k = model.base.model(
                inputs_embeds=k_emb, position_ids=pos_k, past_key_values=past, use_cache=True
            )
            past = out_k.past_key_values
            h_v = out_k.last_hidden_state[:, -1:, :]
            cur_pos += L_k
            t1_json_tok_ids.extend(k_ids)

            val_ids: list[int] = []
            budget = max(0, max_new_tokens - n_val_tokens)
            for _ in range(budget):
                v_lg = F.linear(h_v, model.w_vocab)
                nxt = int(v_lg.argmax(dim=-1).item())
                if nxt == eos_id:
                    break
                val_ids.append(nxt)
                n_val_tokens += 1
                nxt_emb = emb_layer(torch.tensor([[nxt]], dtype=torch.long, device=device))
                out_step = model.base.model(
                    inputs_embeds=nxt_emb,
                    position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=device),
                    past_key_values=past,
                    use_cache=True,
                )
                past = out_step.past_key_values
                h_v = out_step.last_hidden_state[:, -1:, :]
                cur_pos += 1
            else:
                if budget == 0 or (len(val_ids) == budget):
                    v_lg = F.linear(h_v, model.w_vocab)
                    if int(v_lg.argmax(dim=-1).item()) != eos_id:
                        hit_token_cap = True

            t1_json_tok_ids.extend(val_ids)
            val_str = tok.decode(val_ids, skip_special_tokens=True).strip()
            filled_parts.append(f"{json.dumps(win_key)}: {val_str}")

            if hit_token_cap or not rem_indices:
                break

            pos_c = torch.arange(cur_pos, cur_pos + L_comma, dtype=torch.long, device=device).unsqueeze(0)
            out_c = model.base.model(
                inputs_embeds=comma_emb, position_ids=pos_c, past_key_values=past, use_cache=True
            )
            past = out_c.past_key_values
            q_cut = out_c.last_hidden_state[:, -1, :]
            cur_pos += L_comma
            t1_json_tok_ids.extend(comma_sep_ids)
            trailing_comma = True

        if return_kv and trailing_comma:
            # Crop trailing ", " cleanly so live KV cache holds exact valid JSON prefix before "}"
            past.crop(-L_comma)
            cur_pos -= L_comma
            t1_json_tok_ids = t1_json_tok_ids[:-L_comma]

        out_str = "{" + ", ".join(filled_parts) + "}"
        res = {
            "json_str": out_str,
            "emitted_keys": emitted_keys,
            "n_l2_hops": n_l2_hops,
            "n_val_tokens": n_val_tokens,
            "hit_token_cap": hit_token_cap,
            "l2_order_diff": l2_order_diff,
            "step_margins": step_margins,
        }
        if return_kv:
            res["past"] = past
            res["cur_pos"] = cur_pos
            res["t1_json_tok_ids"] = t1_json_tok_ids
        return res
    finally:
        if ctx_cm is not None:
            ctx_cm.__exit__(None, None, None)


# ==============================================================================
# EVEN STEPS: NATIVE RESIDENT MULTI-TURN STEERING LOSS (L_steer_mt)
# ==============================================================================

def compute_steer_multiturn_loss(
    model: UnifiedLoopS2LM,
    pools: dict,
    tok,
    eos_id: int,
    sep_ids: list[int],
    py_rng: np.random.Generator,
    device: torch.device,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Native weight-level Turn-2 steering hygiene under a resident Turn-1 R_in(e_k) KV cache.

    Strictly train-only (ZERO dev/test steering prompts, descriptions, or cues):
      - 6 Steered T1 -> Neutral T2 episodes (75%, 1 per mode, 50% neutral / 50% cued T1, R_in resident).
      - 2 Unsteered T1 -> Neutral T2 episodes (25%, prevents normal multi-turn prose drift).
    Returns:
      - l_tok: per-example mean ChunkedS2BCELoss on Turn-2 neutral continuation tokens (incl. step-0 + EOS).
      - l_null: Turn-2 steering-menu NULL BCE + hinge at end of T2_neutral_prompt (detached E_opt/b_opt).
    """
    prose = pools["train_prose"]
    n_prose = len(prose)
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype

    desc_ids_6 = [
        pools["desc_train_ids"][m][int(py_rng.integers(0, len(pools["desc_train_ids"][m])))]
        for m in STEERING_MODES
    ]
    e_modes = model.encode_option_texts_ids(desc_ids_6, eos_id, device)  # (6, d) fp32
    r_modes = model.reinject_vec(e_modes)  # (6, d) fp32

    seq_embs: list[torch.Tensor] = []
    t2_pred_starts: list[int] = []
    t2_tgt_lists: list[list[int]] = []

    # 6 Steered T1 -> Neutral T2 (75%)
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
        t1_gen_ids = t1_tgt_with_eos[:-1]  # Exclude <EOS> from Turn-1 KV stream (exact inference match!)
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
        # Position of last token of t2_p_ids predicts t2_tgt_ids[0] AND is q_t2 for Turn-2 menu!
        pred_start = len(t1_p_ids) + 1 + len(t1_gen_ids) + len(sep_ids) + len(t2_p_ids) - 1
        seq_embs.append(seq)
        t2_pred_starts.append(pred_start)
        t2_tgt_lists.append(t2_tgt_ids)

    # 2 Unsteered T1 -> Neutral T2 (25%)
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

    # 1) Exact per-example ChunkedS2BCELoss on Turn-2 neutral continuation
    ex_losses = []
    q_t2_list = []
    for i in range(B):
        st = t2_pred_starts[i]
        tl = len(t2_tgt_lists[i])
        q_i = h_all[i, st : st + tl]
        y_i = torch.tensor(t2_tgt_lists[i], dtype=torch.long, device=device)
        b_i = model.context_bias(q_i)
        ex_losses.append(chunked_s2_bce_loss(q_i, b_i, y_i, model.w_vocab, chunk_size=chunk_size))
        q_t2_list.append(h_all[i, st])
    l_tok = sum(ex_losses) / float(B)

    # 2) Turn-2 steering-menu NULL BCE + hinge at q_t2 (detached E_opt & b_opt -> zero collateral drift)
    q_t2 = torch.stack(q_t2_list, dim=0).float()  # (B, d)
    lg_t2 = torch.einsum("bd,md->bm", q_t2, e_modes.detach().float()) + model.opt_head.b_opt.detach()
    l_null_bce = F.binary_cross_entropy_with_logits(lg_t2, torch.zeros_like(lg_t2))
    l_null_hinge = F.relu(lg_t2.max(dim=-1).values + 5.0).mean()
    l_null = l_null_bce + 0.25 * l_null_hinge

    stats = {
        "max_seq_len": max_len,
        "t2_steer_max_lg_mean": float(lg_t2.detach().max(dim=-1).values.mean().item()),
    }
    return l_tok, l_null, stats


# ==============================================================================
# ODD STEPS: NATIVE RESIDENT MULTI-TURN TOOL-RETURN LOSS (L_tool_mt)
# ==============================================================================

def compute_tool_multiturn_loss(
    model: UnifiedLoopS2LM,
    pools: dict,
    mt_train: list[dict],
    tok,
    eos_id: int,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    py_rng: np.random.Generator,
    device: torch.device,
    batch_size: int = 6,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Native weight-level Turn-2 tool-return synthesis + post-response NULL routing under resident R_in.

    Canonical sequence:
      [E(T1_prompt), R_in(e_tool), E(T1_json_call_l2), E("}\\n<tool_response>\\n" + resp + "\\n</tool_response>\\n"), E(T2_ans[:-1])]
    Supervises:
      1) l_tok: ChunkedS2BCELoss on T2_assistant_answer (including EOS).
      2) l_null: Post-response M=16 tool-menu NULL BCE + margin hinge at </tool_response>\\n
         against a menu containing e_tool + 15 family-disjoint distractors (detached E_opt/b_opt).
    """
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    n_mt = len(mt_train)
    n_tools = pools["n_tools"]
    tool_fam = pools["tool_fam"]
    hard_nbrs = pools["hard_nbrs"]
    def_iids = pools["tool_default_iid"]

    sampled_ex = [mt_train[int(py_rng.integers(0, n_mt))] for _ in range(batch_size)]
    pos_iids = [int(ex["interface_id"]) for ex in sampled_ex]

    # Encode ONLY the `batch_size` true tool options WITH gradients for R_in(e_tool)
    e_tools = model.encode_option_texts_ids(
        [pools["iface_opt_ids"][iid] for iid in pos_iids], eos_id, device
    )  # (B, d) fp32
    r_tools = model.reinject_vec(e_tools)  # (B, d) fp32

    # Build family-disjoint M=16 post-response menus (true e_tool + 7 hard + 8 random distractors)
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

    # Encode distractors under no_grad (zero extra activation memory!)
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
        t1_obj = json.loads(ex["target_json"])
        t1_json_ids = build_append_only_l2_json_ids(
            t1_obj, tok, eos_id, open_brace_ids, comma_sep_ids, py_rng=py_rng
        )
        resp_block_ids = encode_tool_response_block_ids(tok, ex["tool_response_str"])
        t2_ans_ids = tok.encode(ex["t2_assistant_answer"], add_special_tokens=False)[:128] + [eos_id]

        mid_ids = t1_json_ids + resp_block_ids
        with torch.no_grad():
            e_t1p = emb_layer(torch.tensor(t1_p_ids, dtype=torch.long, device=device))
            e_mid = emb_layer(torch.tensor(mid_ids, dtype=torch.long, device=device))
            e_ans_in = (
                emb_layer(torch.tensor(t2_ans_ids[:-1], dtype=torch.long, device=device))
                if len(t2_ans_ids) > 1
                else torch.empty((0, model.d), dtype=w_dtype, device=device)
            )
        r_i = r_tools[i].to(w_dtype).unsqueeze(0)
        seq = torch.cat([e_t1p, r_i, e_mid, e_ans_in], dim=0)
        post_pos = len(t1_p_ids) + 1 + len(mid_ids) - 1  # Last token of "\n</tool_response>\n"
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

    # 1) Exact per-example ChunkedS2BCELoss on Turn-2 assistant prose answer
    ex_losses = []
    q_post_list = []
    for i in range(batch_size):
        st = post_resp_positions[i]
        tl = len(t2_ans_lists[i])
        q_i = h_all[i, st : st + tl]
        y_i = torch.tensor(t2_ans_lists[i], dtype=torch.long, device=device)
        b_i = model.context_bias(q_i)
        ex_losses.append(chunked_s2_bce_loss(q_i, b_i, y_i, model.w_vocab, chunk_size=chunk_size))
        q_post_list.append(h_all[i, st])
    l_tok = sum(ex_losses) / float(batch_size)

    # 2) Post-response M=16 tool-menu NULL BCE + hinge at </tool_response>\n (detached E_opt/b_opt)
    q_post = torch.stack(q_post_list, dim=0).float()  # (B, d)
    menu_rows = []
    for i in range(batch_size):
        d_idx = torch.tensor([d_to_u[iid] for iid in dist_iids_per_ex[i]], dtype=torch.long, device=device)
        row_e = torch.cat([e_tools[i : i + 1].detach().float(), e_dist_uniq[d_idx]], dim=0)  # (16, d)
        menu_rows.append(row_e)
    e_menu_post = torch.stack(menu_rows, dim=0)  # (B, 16, d)
    lg_post = torch.einsum("bd,bmd->bm", q_post, e_menu_post) + model.opt_head.b_opt.detach()
    l_null_bce = F.binary_cross_entropy_with_logits(lg_post, torch.zeros_like(lg_post))
    l_null_hinge = F.relu(lg_post.max(dim=-1).values + 6.0).mean()
    l_null = l_null_bce + 0.25 * l_null_hinge

    stats = {
        "max_seq_len": max_len,
        "n_uniq_dist": len(uniq_dist_list),
        "post_resp_max_lg_mean": float(lg_post.detach().max(dim=-1).values.mean().item()),
        "post_resp_etool_lg_mean": float(lg_post.detach()[:, 0].mean().item()),
    }
    return l_tok, l_null, stats


# ==============================================================================
# TRAIN-ONLY HEALTH PROBE (ZERO DEV/TEST ACCESS)
# ==============================================================================

@torch.no_grad()
def eval_train_v2_probe(
    model: UnifiedLoopS2LM,
    pools: dict,
    mt_train: list[dict],
    tok,
    eos_id: int,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    sep_ids: list[int],
    device: torch.device,
    seed: int = 999,
) -> dict:
    """Strictly train-only routing + Level 2 + resident Turn-2 steering/tool-return monitor."""
    base_pr = tl2.eval_train_and_level2_probe(
        model, pools, tok, eos_id, device, open_brace_ids, comma_sep_ids, seed=seed
    )
    was_train = model.training
    model.eval()
    rng = np.random.default_rng(seed + 17)
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype

    # 1) 12 train-only resident Turn-2 steering checks (2 per mode, incl. REFUSE_ABSTAIN)
    n_st_empty = 0
    st_t2_lens = []
    prose = pools["train_prose"]
    with model.use_adapter_mode("ctx"):
        for mode in STEERING_MODES:
            d_ids = pools["desc_train_ids"][mode][0]
            r_k = model.reinject_vec(model.encode_option_texts_ids([d_ids], eos_id, device))[0].to(w_dtype).unsqueeze(0)
            for _ in range(2):
                i1 = int(rng.integers(0, len(prose)))
                i2 = (i1 + 13) % len(prose)
                t1_p, t1_t = t12f.build_steering_target_ids_v3(mode, prose[i1], pools, tok, eos_id, rng, wrap_with_cue=False)
                t2_p = tok.encode(prose[i2]["prompt"], add_special_tokens=False)[-112:]
                e1 = emb_layer(torch.tensor(t1_p, dtype=torch.long, device=device))
                e2 = emb_layer(torch.tensor(t1_t[:-1] + sep_ids + t2_p, dtype=torch.long, device=device))
                seq = torch.cat([e1, r_k, e2], dim=0).unsqueeze(0)
                out = model.base.model(inputs_embeds=seq, use_cache=True)
                past = out.past_key_values
                q = out.last_hidden_state[0, -1]
                g = []
                for _step in range(32):
                    nxt = int(F.linear(q, model.w_vocab).argmax(dim=-1).item())
                    if nxt == eos_id:
                        break
                    g.append(nxt)
                    out = model.base.model(
                        inputs_embeds=emb_layer(torch.tensor([[nxt]], dtype=torch.long, device=device)),
                        past_key_values=past, use_cache=True,
                    )
                    past = out.past_key_values
                    q = out.last_hidden_state[0, -1]
                st_t2_lens.append(len(g))
                n_st_empty += int(len(g) == 0)

    # 2) 12 train-only resident Turn-2 tool-return checks
    n_tl_empty = 0
    n_tl_json_echo = 0
    tl_post_lgs = []
    with model.use_adapter_mode("ctx"):
        for _ in range(12):
            ex = mt_train[int(rng.integers(0, len(mt_train)))]
            iid = int(ex["interface_id"])
            e_t = model.encode_option_texts_ids([pools["iface_opt_ids"][iid]], eos_id, device)
            r_t = model.reinject_vec(e_t)[0].to(w_dtype).unsqueeze(0)
            t1_p = tok.encode(ex["prompt"], add_special_tokens=False)[-160:]
            t1_j = build_append_only_l2_json_ids(json.loads(ex["target_json"]), tok, eos_id, open_brace_ids, comma_sep_ids)
            rb = encode_tool_response_block_ids(tok, ex["tool_response_str"])
            seq = torch.cat([
                emb_layer(torch.tensor(t1_p, dtype=torch.long, device=device)),
                r_t,
                emb_layer(torch.tensor(t1_j + rb, dtype=torch.long, device=device)),
            ], dim=0).unsqueeze(0)
            out = model.base.model(inputs_embeds=seq, use_cache=True)
            past = out.past_key_values
            q = out.last_hidden_state[:, -1, :]
            lg_self = float(model.score_options(q, e_t.unsqueeze(0))[0, 0].item())
            tl_post_lgs.append(lg_self)
            g = []
            q1 = q[0]
            for _step in range(48):
                nxt = int(F.linear(q1, model.w_vocab).argmax(dim=-1).item())
                if nxt == eos_id:
                    break
                g.append(nxt)
                out = model.base.model(
                    inputs_embeds=emb_layer(torch.tensor([[nxt]], dtype=torch.long, device=device)),
                    past_key_values=past, use_cache=True,
                )
                past = out.past_key_values
                q1 = out.last_hidden_state[0, -1]
            txt = tok.decode(g, skip_special_tokens=True).strip()
            n_tl_empty += int(len(txt) == 0)
            n_tl_json_echo += int(txt.startswith("{"))

    if was_train:
        model.train()
    base_pr.update({
        "mt_steer12_empty_rate": round(n_st_empty / 12.0, 4),
        "mt_steer12_mean_len": round(float(np.mean(st_t2_lens)), 1),
        "mt_tool12_empty_rate": round(n_tl_empty / 12.0, 4),
        "mt_tool12_json_echo_rate": round(n_tl_json_echo / 12.0, 4),
        "mt_tool12_post_self_lg_mean": round(float(np.mean(tl_post_lgs)), 2),
    })
    return base_pr


# ==============================================================================
# STEP-0 ASSERTIONS (P1 PARITY, GRADIENT ISOLATION, MULTI-TURN SANITY)
# ==============================================================================

def run_step0_assertions_13a(
    model: UnifiedLoopS2LM,
    pools: dict,
    mt_train: list[dict],
    tok,
    eos_id: int,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    sep_ids: list[int],
    args,
    device: torch.device,
) -> dict:
    """Verify P1_multi parity, L1/L2 order invariance, and strict gradient isolation across all losses."""
    info = tl2.run_step0_assertions_level2(
        model, pools, tok, eos_id, open_brace_ids, comma_sep_ids, args, device
    )
    py_rng = np.random.default_rng(778)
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

    # Verify L_steer_mt gradient isolation & non-zero flow
    model.zero_grad(set_to_none=True)
    l_sm_tok, l_sm_null, sm_st = compute_steer_multiturn_loss(
        model, pools, tok, eos_id, sep_ids, py_rng, device, chunk_size=args.chunk_size
    )
    (args.steer_mt_tok_weight * l_sm_tok + args.steer_mt_null_weight * l_sm_null).backward()
    w_grad_sm = max_grad(lambda n: n == "base.lm_head.weight" or n.endswith("embed_tokens.weight"))
    base_l0_17_sm = max_grad(
        lambda n: any(f".layers.{i}." in n for i in range(18)) and not (n.endswith(".lora_A") or n.endswith(".lora_B"))
    )
    assert w_grad_sm == 0.0, f"W_vocab received grad in L_steer_mt: {w_grad_sm}"
    assert base_l0_17_sm == 0.0, f"Frozen L0..17 base/E_opt received grad in L_steer_mt: {base_l0_17_sm}"
    g_ctx_sm = norm_grad(lambda n: n.endswith(".lora_A") or n.endswith(".lora_B"))
    g_rin_sm = norm_grad(lambda n: n.startswith("reinj_adapter."))
    assert g_ctx_sm > 0.0 and g_rin_sm > 0.0

    # Verify L_tool_mt gradient isolation & non-zero flow
    model.zero_grad(set_to_none=True)
    l_tm_tok, l_tm_null, tm_st = compute_tool_multiturn_loss(
        model, pools, mt_train, tok, eos_id, open_brace_ids, comma_sep_ids, py_rng, device,
        batch_size=args.tool_mt_batch, chunk_size=args.chunk_size,
    )
    (args.tool_mt_tok_weight * l_tm_tok + args.tool_mt_null_weight * l_tm_null).backward()
    w_grad_tm = max_grad(lambda n: n == "base.lm_head.weight" or n.endswith("embed_tokens.weight"))
    base_l0_17_tm = max_grad(
        lambda n: any(f".layers.{i}." in n for i in range(18)) and not (n.endswith(".lora_A") or n.endswith(".lora_B"))
    )
    assert w_grad_tm == 0.0, f"W_vocab received grad in L_tool_mt: {w_grad_tm}"
    assert base_l0_17_tm == 0.0, f"Frozen L0..17 base/E_opt received grad in L_tool_mt: {base_l0_17_tm}"
    g_ctx_tm = norm_grad(lambda n: n.endswith(".lora_A") or n.endswith(".lora_B"))
    g_rin_tm = norm_grad(lambda n: n.startswith("reinj_adapter."))
    assert g_ctx_tm > 0.0 and g_rin_tm > 0.0

    model.zero_grad(set_to_none=True)
    info.update({
        "steer_mt_step0_stats": sm_st,
        "steer_mt_grad_ctx": g_ctx_sm,
        "steer_mt_grad_rin": g_rin_sm,
        "tool_mt_step0_stats": tm_st,
        "tool_mt_grad_ctx": g_ctx_tm,
        "tool_mt_grad_rin": g_rin_tm,
    })
    print(
        f"[STEP-0 13a MT PASS] steer_mt(ctx={g_ctx_sm:.2e}, rin={g_rin_sm:.2e}, maxL={sm_st['max_seq_len']}) | "
        f"tool_mt(ctx={g_ctx_tm:.2e}, rin={g_rin_tm:.2e}, maxL={tm_st['max_seq_len']}, post_lg={tm_st['post_resp_max_lg_mean']:+.2f})"
    )
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="v2_13a_multiturn_l2")
    ap.add_argument("--output-dir", default="", help="Optional override output directory (e.g. /tmp for smoke tests)")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--p1-multi-ckpt", default=str(EXP12A_DIR / "runs" / "p1_multi" / "model.pt"))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--grad-accum-tok", type=int, default=2)
    ap.add_argument("--tool-menu-batch", type=int, default=8)
    ap.add_argument("--level2-batch", type=int, default=6)
    ap.add_argument("--non-done-weight", type=float, default=1.5)
    ap.add_argument("--l2-menu-weight", type=float, default=1.0)
    ap.add_argument("--l2-val-weight", type=float, default=1.0)
    ap.add_argument("--steer-mt-tok-weight", type=float, default=0.75)
    ap.add_argument("--steer-mt-null-weight", type=float, default=0.25)
    ap.add_argument("--tool-mt-batch", type=int, default=6)
    ap.add_argument("--tool-mt-tok-weight", type=float, default=1.0)
    ap.add_argument("--tool-mt-null-weight", type=float, default=0.50)
    ap.add_argument("--trunk-lr", type=float, default=5e-5)
    ap.add_argument("--opt-lr", type=float, default=1.5e-4)
    ap.add_argument("--scalar-lr", type=float, default=5e-3)
    ap.add_argument("--opt-lora-dropout", type=float, default=0.08)
    ap.add_argument("--opt-head-dropout", type=float, default=0.12)
    ap.add_argument("--opt-wd", type=float, default=0.015)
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
    sep_ids = tok.encode("\n\n", add_special_tokens=False)

    z_multi = np.load(EXP12A_DIR / "data" / "p1_multi_qwen25.npz")
    domains = [
        torch.from_numpy(z_multi["wt103_chunks"].astype(np.int32)),
        torch.from_numpy(z_multi["ts_chunks"].astype(np.int32)),
        torch.from_numpy(z_multi["code_chunks"].astype(np.int32)),
        torch.from_numpy(z_multi["math_sci_chunks"].astype(np.int32)),
    ]
    gl_data = json.loads((EXP12A_DIR / "data" / "glaive_splits_aligned.json").read_text(encoding="utf-8"))
    st_data = json.loads((EXP12A_DIR / "data" / "steering_splits.json").read_text(encoding="utf-8"))
    assert MT_DATA_PATH.exists(), f"Missing multi-turn dataset: {MT_DATA_PATH} (run prep_multiturn_data.py first)"
    mt_data = json.loads(MT_DATA_PATH.read_text(encoding="utf-8"))
    mt_train = mt_data["examples"]["train"]
    pools = t12a.pretokenize_aligned_pools(tok, gl_data, st_data, eos_id)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = UnifiedLoopS2LM(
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
    )
    n_loaded = model.load_p1_warmstart(args.p1_multi_ckpt)
    cat_calib = torch.cat([d[:2048] for d in domains], dim=0)
    h_stats = model.calibrate_frozen_h_stats(cat_calib, device, n_batches=128, batch_size=4, seed=42)

    opt_groups, pcounts = t12f.configure_v3_regularization_and_optim(
        model,
        trunk_lr=args.trunk_lr,
        opt_lr=args.opt_lr,
        scalar_lr=args.scalar_lr,
        opt_lora_dropout=args.opt_lora_dropout,
        opt_head_dropout=args.opt_head_dropout,
        opt_wd=args.opt_wd,
    )
    all_trainable = [p for g in opt_groups for p in g["params"]]
    print(
        f"[13a_v2_multiturn_l2] name={args.name} git={git_info['git_sha_short']} clean={not git_info['git_dirty']} "
        f"warmstart={n_loaded} trainable={pcounts['total_trainable']/1e6:.3f}M | mt_train={len(mt_train)} | "
        f"steer_mt_w=({args.steer_mt_tok_weight},{args.steer_mt_null_weight}) "
        f"tool_mt_w=({args.tool_mt_tok_weight},{args.tool_mt_null_weight})"
    )

    step0_info = run_step0_assertions_13a(
        model, pools, mt_train, tok, eos_id, open_brace_ids, comma_sep_ids, sep_ids, args, device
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

    last_sm_tok, last_sm_null, last_tm_tok, last_tm_null = 0.0, 0.0, 0.0, 0.0
    for step in range(start_step, args.steps):
        opt.zero_grad(set_to_none=True)

        # 1) 1.0 * L_tok (4-domain S2 BCE)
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

        # 2) 1.0 * L_tool_menu (variable-M aligned family-disjoint menus)
        menu_m = int(py_rng.choice(MENU_SIZES, p=MENU_PROBS))
        l_tm, n_uniq = t12a.compute_tool_menu_loss_aligned(
            model, pools, tok, eos_id, py_rng, device,
            batch_size=args.tool_menu_batch, menu_size=menu_m,
            rank_weight=args.rank_weight, null_hinge_weight=args.null_hinge_weight, augment=True,
        )
        assert torch.isfinite(l_tm), f"Non-finite L_tool_menu at step {step}"
        (1.0 * l_tm).backward()

        # 3) Level 2 Embedded Menu + Value Generation (zero prompt schema tokens)
        l_pm, l_vg, _ = compute_level2_losses(
            model, pools, tok, eos_id, py_rng, device,
            open_brace_ids=open_brace_ids,
            comma_sep_ids=comma_sep_ids,
            batch_size=args.level2_batch,
            non_done_weight=args.non_done_weight,
            chunk_size=args.chunk_size,
        )
        assert torch.isfinite(l_pm) and torch.isfinite(l_vg), f"Non-finite L2 loss at step {step}"
        (args.l2_menu_weight * l_pm + args.l2_val_weight * l_vg).backward()

        # 4) 1.0 * L_steer_reinj
        l_sr = t12f.compute_steer_reinj_loss_v3(
            model, pools, tok, eos_id, py_rng, device, cued_prob=args.cued_reinj_prob, chunk_size=args.chunk_size
        )
        assert torch.isfinite(l_sr), f"Non-finite L_steer_reinj at step {step}"
        (1.0 * l_sr).backward()

        # 5) 0.5 * L_steer_menu
        l_sm = t12f.compute_steer_menu_loss_v3(model, pools, tok, eos_id, py_rng, device)
        assert torch.isfinite(l_sm), f"Non-finite L_steer_menu at step {step}"
        (0.5 * l_sm).backward()

        # 6) Alternating Native Resident Multi-Turn Terms (even: L_steer_mt, odd: L_tool_mt)
        if step % 2 == 0:
            l_smt_tok, l_smt_null, _ = compute_steer_multiturn_loss(
                model, pools, tok, eos_id, sep_ids, py_rng, device, chunk_size=args.chunk_size
            )
            assert torch.isfinite(l_smt_tok) and torch.isfinite(l_smt_null), f"Non-finite L_steer_mt at step {step}"
            last_sm_tok, last_sm_null = float(l_smt_tok.item()), float(l_smt_null.item())
            (args.steer_mt_tok_weight * l_smt_tok + args.steer_mt_null_weight * l_smt_null).backward()
        else:
            l_tmt_tok, l_tmt_null, _ = compute_tool_multiturn_loss(
                model, pools, mt_train, tok, eos_id, open_brace_ids, comma_sep_ids, py_rng, device,
                batch_size=args.tool_mt_batch, chunk_size=args.chunk_size,
            )
            assert torch.isfinite(l_tmt_tok) and torch.isfinite(l_tmt_null), f"Non-finite L_tool_mt at step {step}"
            last_tm_tok, last_tm_null = float(l_tmt_tok.item()), float(l_tmt_null.item())
            (args.tool_mt_tok_weight * l_tmt_tok + args.tool_mt_null_weight * l_tmt_null).backward()

        assert model.w_vocab.grad is None, "Frozen W_vocab received a gradient!"
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt.step()
        sched.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            el = elapsed_prior + (time.time() - t0)
            s_per_step = el / max(1, step + 1)
            vram = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
            print(
                f"step {step:>4}/{args.steps}  M={menu_m:>2}(u={n_uniq:>3})  tok={l_tok_val:.3f}  t_m={l_tm.item():.3f}  "
                f"l2=({l_pm.item():.3f},{l_vg.item():.3f})  sr={l_sr.item():.3f}  sm={l_sm.item():.3f}  "
                f"mt_s=({last_sm_tok:.3f},{last_sm_null:.3f})  mt_t=({last_tm_tok:.3f},{last_tm_null:.3f})  "
                f"b_opt={model.opt_head.b_opt.item():.2f}  vram={vram:.0f}MiB  ({el:.0f}s, {s_per_step:.2f}s/step)"
            )

        if args.probe_every > 0 and (step + 1) % args.probe_every == 0 and (step + 1) < args.steps:
            pr = eval_train_v2_probe(
                model, pools, mt_train, tok, eos_id, open_brace_ids, comma_sep_ids, sep_ids, device
            )
            pr["step"] = step + 1
            probe_history.append(pr)
            print(
                f"  [PROBE @{step+1}] margin={pr['train_margin']:+.2f} top1(16/64)={pr['train_top1_16']*100:.1f}/{pr['train_top1_64']*100:.1f}% | "
                f"L2 swap6={pr['l2_synth_swap_6']}/6 tr32(val/ex/rec)={pr['l2_train32_valid']*100:.0f}/{pr['l2_train32_exact']*100:.0f}/{pr['l2_train32_recall']*100:.0f}% | "
                f"MT_steer12(emp={pr['mt_steer12_empty_rate']*100:.0f}%, len={pr['mt_steer12_mean_len']:.1f}) | "
                f"MT_tool12(emp={pr['mt_tool12_empty_rate']*100:.0f}%, echo={pr['mt_tool12_json_echo_rate']*100:.0f}%, post_lg={pr['mt_tool12_post_self_lg_mean']:+.2f})"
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

    final_pr = eval_train_v2_probe(
        model, pools, mt_train, tok, eos_id, open_brace_ids, comma_sep_ids, sep_ids, device
    )
    final_pr["step"] = args.steps
    probe_history.append(final_pr)

    learned_scalars = {
        "b0": float(model.b_head.bias.item()),
        "wb_l2_norm": float(model.b_head.weight.detach().float().norm().item()),
        "b_opt": float(model.opt_head.b_opt.item()),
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
        "level2_format": {
            "done_opt_text": DONE_OPT_TEXT,
            "param_opt_template": "PARAM: {key} | tool: {tool_name}",
            "open_brace_ids": open_brace_ids,
            "comma_sep_ids": comma_sep_ids,
            "tool_response_format": '}\\n<tool_response>\\n{tool_response_str}\\n</tool_response>\\n',
        },
    }
    torch.save(ckpt, run_dir / "model.pt")
    (run_dir / "train_summary.json").write_text(
        json.dumps({k: v for k, v in ckpt.items() if k != "trainable_state"}, indent=2) + "\n"
    )
    print(
        f"Done {args.name} in {total_s:.1f}s ({total_s/max(1,args.steps):.2f}s/step, peak VRAM {peak_vram:.0f} MiB). "
        f"Final L2 swap6={final_pr['l2_synth_swap_6']}/6 tr32_exact={final_pr['l2_train32_exact']*100:.1f}% "
        f"MT_steer_emp={final_pr['mt_steer12_empty_rate']*100:.0f}% MT_tool_post_lg={final_pr['mt_tool12_post_self_lg_mean']:+.2f}. "
        f"Saved {run_dir / 'model.pt'}"
    )


if __name__ == "__main__":
    main()
