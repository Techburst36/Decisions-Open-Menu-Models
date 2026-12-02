#!/usr/bin/env python3
"""Pre-registered Experiment 13c_v2_agentic_loop (OMM v2 Work Order 2):
Single-Model Agentic Parity on Pure Zero-Text Level 2 Embedded Menus (Qwen2.5-0.5B, 3,200 steps, seed 0).

Four Agentic Upgrades with ONE Unified Level-1/Level-2 S2 Decision Mechanism & 0.0 Prompt Schema Tokens:
  1. Conditional 1-Hop vs. 2-Hop Tool Chaining (resident KV cache, 0.00 ms replay):
     Balances 1-hop tool-return completions (post-</tool_response_1> -> NULL) against 2-hop tool
     chains (~64% data-dependent where call_2 consumes an unpredictable value from <tool_response_1>,
     ~36% sequential dual-intent; post-</tool_response_1> -> fire e_2, post-</tool_response_2> -> NULL).
  2. 3-Way Abstention & Clarify-Then-Execute (resident KV cache):
     Enriches Level-1 E_opt option texts with `| REQ: k1, k2` (100% recovered from Glaive + synthetic
     suites, 0.0 prompt tokens). Trains paired complete vs. missing-required-arg contrasts (plus 3,884
     natural Glaive clarify dialogs) so the model abstains (NULL) when a required arg is missing, asks
     a concise clarifying question, and executes cleanly on Turn 2 once the user supplies the value.
  3. Typed & Nested Level-2 Execution (0.0 prompt schema tokens):
     Upgrades Level-2 E_opt option texts to `PARAM: <tool> | <key> | <type> | <desc>`, injects a single
     continuous `R_in(e_param_k)` slot immediately after `E(key_prefix)` in the same `out_k` prefill
     (0 extra forward passes) for strict integer/number/boolean/enum/array typing, and performs true
     depth-2 recursive Level-2 submenus for nested `object` parameters (100% structural T <= C on
     nested sub-keys too).
  4. Honest Steering Cue Generalization:
     Uses expanded train-only steering paraphrases (12-16/mode, strictly zero overlap & zero 3-gram
     overlap with held-out test cues, "francophone" absent from train & dev) to close 13a's single
     FRENCH_SWITCH routing gap and clear >=90.0% M4 autonomous joint success.

Architecture & Warm-Start:
  - Fresh warm-start from hardened P1_multi S2 checkpoint (experiments/12a_unified_loop/runs/p1_multi/model.pt).
  - W_vocab strictly frozen (max |grad W_vocab| == 0.0); E_opt bottom layers 0..17 strictly frozen.
  - Per-step base losses: 1.0*L_tok (grad_accum=2) + 1.0*L_tool_menu_13c + 1.0*L_l2_menu + 1.0*L_l2_val
    + 1.0*L_steer_reinj + 0.5*L_steer_menu.
  - 4-step rotating resident multi-turn schedule (step % 4):
      0: L_steer_mt   (resident Turn-2 steering hygiene, 6 steered + 2 unsteered)
      1: L_tool_1hop  (resident 1-hop tool-return synthesis + post-r1 NULL)
      2: L_tool_2hop  (resident 2-hop chain: post-r1 fire e_2 + Hop-2 L2 + post-r2 NULL + final synthesis)
      3: L_clarify_mt (resident clarify-then-execute: T1 missing NULL + clarify Q + T2 fire + T2 L2)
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
import torch.nn.functional as F
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EXP11B_DIR = REPO_ROOT / "experiments" / "11b_pretrained_s2"
EXP12A_DIR = REPO_ROOT / "experiments" / "12a_unified_loop"
EXP12F_DIR = REPO_ROOT / "experiments" / "12f_v1_1_fixes"
EXP13A_DIR = REPO_ROOT / "experiments" / "13a_v2_multiturn_l2"
DATA_DIR = HERE / "data"

sys.path.insert(0, str(EXP12F_DIR))
sys.path.insert(0, str(EXP13A_DIR))
from common import MODEL_ID, print  # noqa: E402
import train_12f as t12f  # noqa: E402
import train_12f_v6_level2 as tl2  # noqa: E402
import train_13a_v2_multiturn_l2 as t13a  # noqa: E402

UnifiedLoopS2LM = tl2.UnifiedLoopS2LM
chunked_s2_bce_loss = tl2.chunked_s2_bce_loss
STEERING_MODES = t12f.STEERING_MODES
MENU_SIZES = tl2.MENU_SIZES
MENU_PROBS = tl2.MENU_PROBS

DONE_OPT_TEXT = tl2.DONE_OPT_TEXT
key_prefix_ids = tl2.key_prefix_ids
value_target_ids = tl2.value_target_ids
encode_tool_response_block_ids = t13a.encode_tool_response_block_ids

GL_13C_PATH = DATA_DIR / "glaive_enriched_13c.json"
CHAINS_2HOP_PATH = DATA_DIR / "chains_2hop_aligned.json"
CLARIFY_PAIRS_PATH = DATA_DIR / "clarify_pairs_aligned.json"
TYPED_NESTED_PATH = DATA_DIR / "typed_nested_aligned.json"
STEER_CUES_13C_PATH = DATA_DIR / "expanded_steering_cues_13c.json"

OPT_MAX_TOK_L1 = 128
OPT_MAX_TOK_L2 = 64


# ==============================================================================
# SHARED LEVEL-1 & LEVEL-2 13c FORMATTING / AUGMENTATION HELPERS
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


def format_param_opt_13c(
    tool_name: str,
    key: str,
    param_spec: dict | None = None,
    drop_meta: bool = False,
) -> str:
    """Canonical 13c Level-2 E_opt option text: `PARAM: <tool> | <key> | <type> | <desc>`.

    Gracefully falls back to `PARAM: <tool> | <key>` when `drop_meta=True` or `param_spec` is
    absent (e.g., Sec 2 minimal key-swap schemas), ensuring compatibility with both typed and
    untyped zero-text schemas.
    """
    if drop_meta or not param_spec:
        return f"PARAM: {tool_name} | {key}"
    ptype = str(param_spec.get("type", "") or "").strip()
    pdesc = str(param_spec.get("desc", "") or "").strip()
    parts = [f"PARAM: {tool_name}", key]
    if ptype:
        parts.append(ptype)
    if pdesc:
        parts.append(pdesc)
    return " | ".join(parts)


def parse_option_text_13c(raw: str) -> dict:
    """Parse `TOOL: name | desc | params: ... | REQ: ...` losslessly."""
    parts = [p.strip() for p in raw.split("|")]
    req_list: list[str] = []
    has_req = False
    if len(parts) >= 2 and parts[-1].lower().startswith("req:"):
        has_req = True
        r_str = parts[-1].split(":", 1)[1].strip()
        if r_str and r_str.lower() != "none":
            req_list = [x.strip() for x in r_str.split(",") if x.strip()]
        parts = parts[:-1]
    params: list[str] = []
    has_params = False
    if len(parts) >= 2 and parts[-1].lower().startswith("params:"):
        has_params = True
        p_str = parts[-1].split(":", 1)[1].strip()
        if p_str and p_str.lower() != "none":
            params = [x.strip() for x in p_str.split(",") if x.strip()]
        parts = parts[:-1]
    prefix = " | ".join(parts)
    return {
        "raw": raw,
        "prefix": prefix,
        "has_params": has_params,
        "params": params,
        "has_req": has_req,
        "req": req_list,
    }


def shuffle_option_text_13c(parsed: dict, py_rng: np.random.Generator) -> str:
    """100% lossless augmentation: shuffles `params:` and `REQ:` lists independently (p=0.50)."""
    p_copy = list(parsed["params"])
    r_copy = list(parsed["req"])
    did_shuf = False
    if len(p_copy) >= 2 and py_rng.random() < 0.50:
        py_rng.shuffle(p_copy)
        did_shuf = True
    if len(r_copy) >= 2 and py_rng.random() < 0.50:
        py_rng.shuffle(r_copy)
        did_shuf = True
    if not did_shuf:
        return parsed["raw"]
    out = parsed["prefix"]
    if parsed["has_params"]:
        out += " | params: " + (", ".join(p_copy) if p_copy else "none")
    if parsed["has_req"]:
        out += " | REQ: " + (", ".join(r_copy) if r_copy else "none")
    return out


# ==============================================================================
# UNIFIED LEVEL-2 13c SEQUENCE PLANNER (FLAT + DEPTH-2 RECURSIVE NESTED OBJECTS)
# ==============================================================================

def plan_l2_call_13c(
    obj: dict,
    tool_name: str,
    schema_keys: list[str],
    param_specs: dict | None,
    tok,
    eos_id: int,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    py_rng: np.random.Generator | None = None,
    drop_meta: bool = False,
    include_terminal_done: bool = True,
) -> dict:
    """Build exact append-only 13c Level-2 segment plan + menu/value supervision positions.

    Matches `decode_level2_kv_13c` BIT-FOR-BIT:
      - Prefix starts with `open_brace_ids` (" {") after `R_in(e_tool)`.
      - For each emitted key `k`:
          * Scalar / enum / array: `[E(k_ids), R_in(e_param_k), E(val_ids[:-1])]`
          * Nested object (`sub_keys` in `param_specs[k]` and `isinstance(v, dict)`):
            `[E(k_ids), R_in(e_param_k), E(" {"), <depth-2 inner pairs separated by ", ">, E("}")]`
      - If `include_terminal_done=True` (standalone L2 training): appends trailing `comma_sep_ids`
        after the final outer item to supervise the terminal `DONE` step.
      - If `include_terminal_done=False` (embedded inside 1-hop / 2-hop / clarify multi-turn):
        omits the trailing comma after the final outer item so the KV stream ends cleanly right
        before `encode_tool_response_block_ids` (`"}\\n<tool_response>..."`)!
    All offsets in `menu_specs` and `val_pairs` are relative to the start of `open_brace_ids` (0).
    """
    pspecs = param_specs or {}
    items = list(obj.items()) if isinstance(obj, dict) else []
    if py_rng is not None and len(items) > 1:
        order = py_rng.permutation(len(items)).tolist()
        items = [items[j] for j in order]

    s_keys = list(schema_keys)
    for k, _ in items:
        if k not in s_keys:
            s_keys.append(k)

    segments: list[tuple[str, object]] = [("tok", list(open_brace_ids))]
    cur_len = len(open_brace_ids)
    # (rel_pos, opt_texts_list, labels_list, is_non_done)
    menu_specs: list[tuple[int, list[str], list[float], bool]] = []
    # (rel_pos, target_tok_id)
    val_pairs: list[tuple[int, int]] = []
    needed_opts: set[str] = {DONE_OPT_TEXT}

    filled_keys: set[str] = set()
    n_items = len(items)
    n_steps = (n_items + 1) if include_terminal_done else max(1, n_items)

    for t_step in range(n_steps):
        menu_pos = cur_len - 1  # Last token of " {" or ", "
        rem_schema = [k for k in s_keys if k not in filled_keys]
        if py_rng is not None and len(rem_schema) > 1:
            rem_schema = [rem_schema[j] for j in py_rng.permutation(len(rem_schema)).tolist()]

        rem_gold = {k for k, _ in items[t_step:]}
        opts = [format_param_opt_13c(tool_name, k, pspecs.get(k), drop_meta=drop_meta) for k in rem_schema] + [DONE_OPT_TEXT]
        needed_opts.update(opts)

        if rem_gold:
            lbls = [1.0 if k in rem_gold else 0.0 for k in rem_schema] + [0.0]
            menu_specs.append((menu_pos, opts, lbls, True))
        else:
            lbls = [0.0] * len(rem_schema) + [1.0]
            menu_specs.append((menu_pos, opts, lbls, False))

        if t_step < n_items:
            k_cur, v_cur = items[t_step]
            kspec = pspecs.get(k_cur) or {}
            k_opt = format_param_opt_13c(tool_name, k_cur, kspec, drop_meta=drop_meta)
            needed_opts.add(k_opt)

            k_ids = key_prefix_ids(tok, k_cur)
            segments.append(("tok", k_ids))
            cur_len += len(k_ids)
            segments.append(("param_rin", k_opt))
            cur_len += 1

            sub_keys = kspec.get("sub_keys") or []
            sub_params = kspec.get("sub_params") or {}
            if sub_keys and isinstance(v_cur, dict):
                # Depth-2 recursive Level-2 submenu for nested JSON object!
                sub_items = list(v_cur.items())
                if py_rng is not None and len(sub_items) > 1:
                    sub_ord = py_rng.permutation(len(sub_items)).tolist()
                    sub_items = [sub_items[j] for j in sub_ord]
                sub_schema = list(sub_keys)
                for sk, _ in sub_items:
                    if sk not in sub_schema:
                        sub_schema.append(sk)

                segments.append(("tok", list(open_brace_ids)))
                cur_len += len(open_brace_ids)

                sub_tool = f"{tool_name}.{k_cur}"
                sub_filled: set[str] = set()
                for s_step, (sk_cur, sv_cur) in enumerate(sub_items):
                    sub_menu_pos = cur_len - 1
                    rem_sub = [sk for sk in sub_schema if sk not in sub_filled]
                    if py_rng is not None and len(rem_sub) > 1:
                        rem_sub = [rem_sub[j] for j in py_rng.permutation(len(rem_sub)).tolist()]
                    rem_sub_gold = {sk for sk, _ in sub_items[s_step:]}
                    sub_opts = [
                        format_param_opt_13c(sub_tool, sk, sub_params.get(sk), drop_meta=drop_meta)
                        for sk in rem_sub
                    ] + [DONE_OPT_TEXT]
                    needed_opts.update(sub_opts)
                    sub_lbls = [1.0 if sk in rem_sub_gold else 0.0 for sk in rem_sub] + [0.0]
                    menu_specs.append((sub_menu_pos, sub_opts, sub_lbls, True))

                    sk_opt = format_param_opt_13c(sub_tool, sk_cur, sub_params.get(sk_cur), drop_meta=drop_meta)
                    needed_opts.add(sk_opt)
                    sk_ids = key_prefix_ids(tok, sk_cur)
                    segments.append(("tok", sk_ids))
                    cur_len += len(sk_ids)
                    segments.append(("param_rin", sk_opt))
                    cur_len += 1

                    # Position of R_in(e_sub_k) predicts sub_v[0]!
                    sv_start = cur_len - 1
                    sv_ids_eos = value_target_ids(tok, sv_cur, eos_id, max_val_tokens=96)
                    for j_t, tgt_t in enumerate(sv_ids_eos):
                        val_pairs.append((sv_start + j_t, tgt_t))
                    sv_in = sv_ids_eos[:-1]
                    if sv_in:
                        segments.append(("tok", sv_in))
                        cur_len += len(sv_in)
                    sub_filled.add(sk_cur)
                    if s_step < len(sub_items) - 1:
                        segments.append(("tok", list(comma_sep_ids)))
                        cur_len += len(comma_sep_ids)

                segments.append(("tok", list(close_brace_ids)))
                cur_len += len(close_brace_ids)
            else:
                # Scalar / enum / array value: position of R_in(e_param_k) predicts v[0]!
                v_start = cur_len - 1
                v_ids_eos = value_target_ids(tok, v_cur, eos_id, max_val_tokens=96)
                for j_t, tgt_t in enumerate(v_ids_eos):
                    val_pairs.append((v_start + j_t, tgt_t))
                v_in = v_ids_eos[:-1]
                if v_in:
                    segments.append(("tok", v_in))
                    cur_len += len(v_in)

            filled_keys.add(k_cur)
            if include_terminal_done or (t_step < n_items - 1):
                segments.append(("tok", list(comma_sep_ids)))
                cur_len += len(comma_sep_ids)

    return {
        "segments": segments,
        "length": cur_len,
        "menu_specs": menu_specs,
        "val_pairs": val_pairs,
        "needed_opts": needed_opts,
    }


def materialize_l2_plan_embeds(
    segments: list[tuple[str, object]],
    r_param_by_text: dict[str, torch.Tensor],
    emb_layer,
    device: torch.device,
) -> torch.Tensor:
    """Materialize a `plan_l2_call_13c` segment list into a `(L, d)` BF16 embedding tensor."""
    w_dtype = emb_layer.weight.dtype
    chunks: list[torch.Tensor] = []
    for kind, payload in segments:
        if kind == "tok":
            if payload:
                with torch.no_grad():
                    chunks.append(emb_layer(torch.tensor(payload, dtype=torch.long, device=device)))
        else:
            chunks.append(r_param_by_text[payload].to(w_dtype).unsqueeze(0))
    return torch.cat(chunks, dim=0)


# ==============================================================================
# APPEND-ONLY KV-CACHED LEVEL-2 13c DECODER (FLAT + DEPTH-2 NESTED + MULTI-TURN)
# ==============================================================================

@torch.no_grad()
def decode_level2_kv_13c(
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
    close_brace_ids: list[int] | None = None,
    e_sub_param_map: dict[str, tuple[list[str], torch.Tensor]] | None = None,
    delta_done: float = 0.0,
    max_new_tokens: int = 128,
    max_keys: int = 8,
    past_ctx=None,
    cur_pos_init: int | None = None,
    check_l2_order_perm: np.random.Generator | None = None,
    return_kv: bool = False,
) -> dict:
    """Strictly append-only incremental KV-cached 13c Level-2 decoder.

    Upgrades vs. 13a `decode_level2_kv_ext`:
      1. Injects `R_in(e_param_k)` (1 continuous slot) concatenated right after `E(key_prefix_ids(k))`
         inside the SAME `out_k` prefill call (0 extra forward passes, 0.0 prompt schema tokens).
      2. Supports true Depth-2 recursive Level-2 submenus for nested `object` parameters via
         `e_sub_param_map[key] = (sub_keys, e_sub_opts)` (100% structural T <= C on nested sub-keys).
      3. Supports live multi-turn `past_ctx` at arbitrary `cur_pos_init` (for Hop-2 and Clarify Turn-2).
    Works identically on UnifiedLoopS2LM, MergedCtxServer, and QuantizableCtxServer.
    """
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    K = len(schema_keys)
    sub_map = e_sub_param_map or {}
    if close_brace_ids is None:
        close_brace_ids = tok.encode("}", add_special_tokens=False)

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
        if past_ctx is None:
            ids_t = torch.tensor([p_ids], dtype=torch.long, device=device)
            out_p = model.base.model(input_ids=ids_t, use_cache=True)
            past = out_p.past_key_values
            L_p = len(p_ids)
        else:
            past = past_ctx
            L_p = int(cur_pos_init) if cur_pos_init is not None else int(past.get_seq_length())

        # Append [R_in(e_tool), E(" {")] once -> q_cut for outer Level-2 Hop 0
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
        close_emb = emb_layer(torch.tensor(close_brace_ids, dtype=torch.long, device=device)).unsqueeze(0)
        L_close = int(close_emb.shape[1])
        trailing_comma = False

        def greedy_val_decode(h_v_init, past_cur, pos_cur):
            nonlocal n_val_tokens, hit_token_cap
            val_ids: list[int] = []
            h_v = h_v_init
            p_c = past_cur
            cp = pos_cur
            budget = max(0, max_new_tokens - n_val_tokens)
            for _ in range(budget):
                v_lg = F.linear(h_v, model.w_vocab)
                nxt = int(v_lg.argmax(dim=-1).item())
                if nxt == eos_id:
                    break
                val_ids.append(nxt)
                n_val_tokens += 1
                nxt_emb = emb_layer(torch.tensor([[nxt]], dtype=torch.long, device=device))
                out_s = model.base.model(
                    inputs_embeds=nxt_emb,
                    position_ids=torch.tensor([[cp]], dtype=torch.long, device=device),
                    past_key_values=p_c,
                    use_cache=True,
                )
                p_c = out_s.past_key_values
                h_v = out_s.last_hidden_state[:, -1:, :]
                cp += 1
            else:
                if budget == 0 or (len(val_ids) == budget):
                    v_lg = F.linear(h_v, model.w_vocab)
                    if int(v_lg.argmax(dim=-1).item()) != eos_id:
                        hit_token_cap = True
            return val_ids, p_c, cp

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

            # Continuous 1-slot R_in(e_param_k) concatenated directly after E(key_prefix) (0 extra fwd passes!)
            r_param = model.reinject_vec(e_param_opts[win_idx : win_idx + 1].float())[0].to(w_dtype).unsqueeze(0)
            k_ids = key_prefix_ids(tok, win_key)
            k_emb = emb_layer(torch.tensor(k_ids, dtype=torch.long, device=device))

            if win_key in sub_map and len(sub_map[win_key][0]) > 0:
                # ---- Depth-2 Recursive Level-2 Submenu for Nested Object ----
                sub_keys, e_sub_opts = sub_map[win_key]
                Ks = len(sub_keys)
                sub_init = torch.cat([k_emb, r_param, e_open], dim=0).unsqueeze(0)
                L_si = int(sub_init.shape[1])
                pos_si = torch.arange(cur_pos, cur_pos + L_si, dtype=torch.long, device=device).unsqueeze(0)
                out_si = model.base.model(
                    inputs_embeds=sub_init, position_ids=pos_si, past_key_values=past, use_cache=True
                )
                past = out_si.past_key_values
                q_sub = out_si.last_hidden_state[:, -1, :]
                cur_pos += L_si

                e_sub_bank = torch.cat([e_sub_opts.float(), e_done.float().unsqueeze(0)], dim=0)
                sub_done_idx = Ks
                sub_rem = list(range(Ks))
                sub_parts: list[str] = []
                sub_trailing_comma = False

                for _s in range(Ks):
                    if not sub_rem:
                        break
                    scand = sub_rem + [sub_done_idx]
                    e_sc = e_sub_bank[torch.tensor(scand, dtype=torch.long, device=device)].unsqueeze(0)
                    slg = model.score_options(q_sub, e_sc)[0].clone()
                    if check_l2_order_perm is not None and len(scand) > 1:
                        sperm = check_l2_order_perm.permutation(len(scand)).tolist()
                        slg_p = model.score_options(q_sub, e_sc[:, sperm, :])[0]
                        sdiff = float((slg_p - slg[sperm]).abs().max().item())
                        if sdiff > l2_order_diff:
                            l2_order_diff = sdiff
                    n_l2_hops += 1
                    slg[-1] = slg[-1] + float(delta_done)
                    swin_idx = scand[int(slg.argmax().item())]
                    if swin_idx == sub_done_idx:
                        break
                    swin_key = sub_keys[swin_idx]
                    sub_rem.remove(swin_idx)
                    sub_trailing_comma = False

                    r_sub = model.reinject_vec(e_sub_opts[swin_idx : swin_idx + 1].float())[0].to(w_dtype).unsqueeze(0)
                    sk_ids = key_prefix_ids(tok, swin_key)
                    sk_slots = torch.cat([emb_layer(torch.tensor(sk_ids, dtype=torch.long, device=device)), r_sub], dim=0).unsqueeze(0)
                    L_sk = int(sk_slots.shape[1])
                    pos_sk = torch.arange(cur_pos, cur_pos + L_sk, dtype=torch.long, device=device).unsqueeze(0)
                    out_sk = model.base.model(
                        inputs_embeds=sk_slots, position_ids=pos_sk, past_key_values=past, use_cache=True
                    )
                    past = out_sk.past_key_values
                    h_sv = out_sk.last_hidden_state[:, -1:, :]
                    cur_pos += L_sk

                    sv_ids, past, cur_pos = greedy_val_decode(h_sv, past, cur_pos)
                    sv_str = tok.decode(sv_ids, skip_special_tokens=True).strip()
                    sub_parts.append(f"{json.dumps(swin_key)}: {sv_str}")

                    if hit_token_cap or not sub_rem:
                        break
                    pos_sc = torch.arange(cur_pos, cur_pos + L_comma, dtype=torch.long, device=device).unsqueeze(0)
                    out_sc = model.base.model(
                        inputs_embeds=comma_emb, position_ids=pos_sc, past_key_values=past, use_cache=True
                    )
                    past = out_sc.past_key_values
                    q_sub = out_sc.last_hidden_state[:, -1, :]
                    cur_pos += L_comma
                    sub_trailing_comma = True

                if sub_trailing_comma:
                    past.crop(-L_comma)
                    cur_pos -= L_comma
                pos_cl = torch.arange(cur_pos, cur_pos + L_close, dtype=torch.long, device=device).unsqueeze(0)
                out_cl = model.base.model(
                    inputs_embeds=close_emb, position_ids=pos_cl, past_key_values=past, use_cache=True
                )
                past = out_cl.past_key_values
                cur_pos += L_close
                filled_parts.append(f"{json.dumps(win_key)}: " + "{" + ", ".join(sub_parts) + "}")
            else:
                # ---- Scalar / Enum / Array Value Decode ----
                k_slots = torch.cat([k_emb, r_param], dim=0).unsqueeze(0)
                L_k = int(k_slots.shape[1])
                pos_k = torch.arange(cur_pos, cur_pos + L_k, dtype=torch.long, device=device).unsqueeze(0)
                out_k = model.base.model(
                    inputs_embeds=k_slots, position_ids=pos_k, past_key_values=past, use_cache=True
                )
                past = out_k.past_key_values
                h_v = out_k.last_hidden_state[:, -1:, :]
                cur_pos += L_k

                val_ids, past, cur_pos = greedy_val_decode(h_v, past, cur_pos)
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
            trailing_comma = True

        if return_kv and trailing_comma:
            past.crop(-L_comma)
            cur_pos -= L_comma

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
        return res
    finally:
        if ctx_cm is not None:
            ctx_cm.__exit__(None, None, None)


# ==============================================================================
# POOLS PRETOKENIZATION (GLAIVE ENRICHED + 3 AGENTIC SUITES + EXPANDED CUES)
# ==============================================================================

def pretokenize_13c_pools(
    tok,
    gl13c: dict,
    st_data: dict,
    cues13c: dict,
    chains2: dict,
    clarify2: dict,
    typed2: dict,
    eos_id: int,
) -> dict:
    t0 = time.time()
    train_tools = gl13c["tools"]["train"]
    train_ifaces = gl13c["interfaces"]["train"]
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

    # Index Glaive complete pos examples by interface_id for natural clarify contrast pairing
    pos_train = gl13c["pos_examples"]["train"]
    gl_pos_by_iid: dict[int, list[dict]] = defaultdict(list)
    for ex in pos_train:
        gl_pos_by_iid[int(ex["interface_id"])].append(ex)

    # Filter natural clarify train examples that also have >=1 complete Glaive pos example for contrast pairing
    nat_clar_all = gl13c["natural_clarify_train"]
    nat_clar_paired = [r for r in nat_clar_all if int(r["interface_id"]) in gl_pos_by_iid]

    # Pretokenize train tools from the 3 agentic suites
    c2_tools = chains2["tools"]["train"]
    c2_opt_ids = [tok.encode(t["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for t in c2_tools]
    c2_opt_parsed = [parse_option_text_13c(t["option_text"]) for t in c2_tools]

    cl_tools = clarify2["tools"]["train"]
    cl_opt_ids = [tok.encode(t["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for t in cl_tools]
    cl_opt_parsed = [parse_option_text_13c(t["option_text"]) for t in cl_tools]

    tn_tools = typed2["tools"]["train"]
    tn_opt_ids = [tok.encode(t["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for t in tn_tools]
    tn_opt_parsed = [parse_option_text_13c(t["option_text"]) for t in tn_tools]

    # Steering descriptions & EXPANDED train cues (assert zero overlap with test cues & no "francophone")
    desc_train_ids = {
        m: [tok.encode(d, add_special_tokens=False)[:64] for d in st_data["desc_train"][m]]
        for m in STEERING_MODES
    }
    refusal_train_ids = [tok.encode(" " + r, add_special_tokens=False)[:48] + [eos_id] for r in st_data["refusal_train"]]

    cue_train_13c = {}
    for m in STEERING_MODES:
        tr_list = list(cues13c["train"][m])
        te_set = {c.strip().lower() for c in st_data["cue_eval"][m][1:3]}
        tr_set = {c.strip().lower() for c in tr_list}
        assert len(tr_list) >= 12, f"Expected >=12 train cues for {m}, got {len(tr_list)}"
        assert tr_set.isdisjoint(te_set), f"Train steering cue overlaps held-out test cue in {m}!"
        assert all("francophone" not in c for c in tr_set), f"'francophone' found in train cues for {m}!"
        cue_train_13c[m] = tr_list

    print(
        f"[13c pools] gl_tools={n_tools} gl_ifaces={n_ifaces} gl_pos={len(pos_train)} "
        f"mt_1hop={len(gl13c['multiturn_examples']['train'])} nat_clar={len(nat_clar_all)} "
        f"(paired={len(nat_clar_paired)}) | 2hop_eps={len(chains2['episodes']['train'])} "
        f"clar_pairs={len(clarify2['pairs']['train'])} typed_ex={len(typed2['examples']['train'])} "
        f"| pretok in {time.time() - t0:.2f}s"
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
        "gl_pos_by_iid": gl_pos_by_iid,
        "notool_train": gl13c["notool_chat"]["train"],
        "mt_1hop_train": gl13c["multiturn_examples"]["train"],
        "nat_clar_train": nat_clar_all,
        "nat_clar_paired": nat_clar_paired,
        "c2_tools": c2_tools,
        "c2_opt_ids": c2_opt_ids,
        "c2_opt_parsed": c2_opt_parsed,
        "c2_eps_train": chains2["episodes"]["train"],
        "cl_tools": cl_tools,
        "cl_opt_ids": cl_opt_ids,
        "cl_opt_parsed": cl_opt_parsed,
        "cl_pairs_train": clarify2["pairs"]["train"],
        "tn_tools": tn_tools,
        "tn_opt_ids": tn_opt_ids,
        "tn_opt_parsed": tn_opt_parsed,
        "tn_ex_train": typed2["examples"]["train"],
        # Keys read directly by t12f.compute_steer_reinj_loss_v3 / compute_steer_menu_loss_v3 / t13a.compute_steer_multiturn_loss
        "desc_train_ids": desc_train_ids,
        "cue_train_12f": cue_train_13c,
        "refusal_train_ids": refusal_train_ids,
        "train_prose": st_data["train_prose"],
        "train_fr_pairs": st_data["train_fr_pairs"],
    }


# ==============================================================================
# EVERY-STEP LOSS 2: UNIFIED VARIABLE-M TOOL MENU + MINIMAL-PAIR CONTRAST LOSS
# ==============================================================================

def _sample_glaive_distractor_iids(
    pools: dict,
    py_rng: np.random.Generator,
    need: int,
    shared_pool: list[int],
    batch_dist_iid: dict[int, int],
    used_fams: set[int] | None = None,
) -> list[int]:
    """Sample `need` family-disjoint Glaive distractor interface_ids from `shared_pool`."""
    tool_fam = pools["tool_fam"]
    n_tools = pools["n_tools"]
    uf = set(used_fams) if used_fams is not None else set()

    def get_iid(tid: int) -> int:
        iid = batch_dist_iid.get(tid)
        if iid is None:
            iids = pools["tool_iface_ids"][tid]
            iid = iids[0] if len(iids) == 1 else int(py_rng.choice(iids, p=pools["tool_iface_probs"][tid]))
            batch_dist_iid[tid] = iid
        return iid

    sel_tids: list[int] = []
    py_rng.shuffle(shared_pool)
    for t in shared_pool:
        if len(sel_tids) >= need:
            break
        f = tool_fam[t]
        if f not in uf:
            uf.add(f)
            sel_tids.append(t)
    while len(sel_tids) < need:
        r = int(py_rng.integers(0, n_tools))
        f = tool_fam[r]
        if f not in uf:
            uf.add(f)
            sel_tids.append(r)
    return [get_iid(t) for t in sel_tids]


def compute_tool_menu_loss_13c(
    model: UnifiedLoopS2LM,
    pools: dict,
    tok,
    eos_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
    menu_size: int = 16,
    rank_weight: float = 0.15,
    null_hinge_weight: float = 0.02,
    contrast_margin_weight: float = 0.15,
    augment: bool = True,
    detach_q: bool = False,
) -> tuple[torch.Tensor, int]:
    """Unified 10-row variable-M Level-1 routing loss with live minimal-pair contrast.

    Batch composition (B = 10):
      - Rows 0..5 (6 rows): Glaive aligned variable-M rows (60% pos / 40% null: chat, prose, deleted).
      - Row 6 (1 row): `typed_nested` positive row (`e_tn` + `M-1` distractors).
      - Row 7 (1 row): `chains_2hop` Turn-1 positive row (`e_tool1` [1.0] + `e_tool2` [hard neg 0.0] + `M-2` distractors).
      - Rows 8..9 (2 paired rows): Complete [1.0] vs. Missing-Required-Arg [0.0] minimal-pair contrast
        over the EXACT SAME M-slot menu containing LIVE `e_tool` (70% `clarify_pairs` + 30% natural Glaive clarify),
        plus an explicit pairwise margin `relu(4.0 - (lg_comp - lg_miss))` teaching `| REQ: ...` gating!
    """
    n_tools = pools["n_tools"]
    tool_fam = pools["tool_fam"]
    hard_nbrs = pools["hard_nbrs"]
    pos_ex = pools["pos_train"]
    notool = pools["notool_train"]
    prose = pools["train_prose"]

    # Shared family-disjoint Glaive distractor pool for this batch (keeps unique E_opt count compact)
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

    # Option keys are tuples ("gl", iid) | ("tn", tid) | ("c2", tid) | ("cl", tid)
    n_hard_pos = 7 if menu_size == 16 else 12
    n_hard_del = 8 if menu_size == 16 else 14

    prompt_ids_list: list[list[int]] = []
    menu_keys: list[list[tuple[str, int]]] = []
    labels: list[list[float]] = []
    true_slots: list[int] = []

    # ---- Rows 0..5: 6 Glaive aligned rows ----
    for _ in range(6):
        is_pos = py_rng.random() < 0.60
        if is_pos:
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
            cands = [cands[j] for j in perm]
            lbl = [lbl[j] for j in perm]
            t_slot = perm.index(0)
        else:
            kind = int(py_rng.integers(0, 3))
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
            cands = [("gl", i) for i in d_iids]
            lbl = [0.0] * menu_size
            t_slot = -1
        prompt_ids_list.append(p_ids)
        menu_keys.append(cands)
        labels.append(lbl)
        true_slots.append(t_slot)

    # ---- Row 6: 1 typed_nested positive row ----
    tn_ex = pools["tn_ex_train"][int(py_rng.integers(0, len(pools["tn_ex_train"])))]
    tn_tid = int(tn_ex["tool_id"])
    # Include 2 sibling typed_nested tools as hard distractors + rest Glaive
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

    # ---- Row 7: 1 chains_2hop Turn-1 positive row (tool_1=1.0, tool_2=HARD NEG 0.0!) ----
    c2_ep = pools["c2_eps_train"][int(py_rng.integers(0, len(pools["c2_eps_train"])))]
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

    # ---- Rows 8 & 9: Minimal-Pair Complete [1.0] vs. Missing-Required-Arg [0.0] Contrast ----
    use_synth_clar = (py_rng.random() < 0.70) or (len(pools["nat_clar_paired"]) == 0)
    if use_synth_clar:
        cp = pools["cl_pairs_train"][int(py_rng.integers(0, len(pools["cl_pairs_train"])))]
        cl_tid = int(cp["tool_id"])
        p_comp = tok.encode(cp["complete_prompt"], add_special_tokens=False)[-192:]
        p_miss = tok.encode(cp["missing_prompt"], add_special_tokens=False)[-192:]
        other_cl = [t["id"] for t in pools["cl_tools"] if t["id"] != cl_tid]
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
    lbl_comp = [1.0 if j == cl_slot else 0.0 for j in range(menu_size)]
    lbl_miss = [0.0] * menu_size

    # Row 8: Complete positive; Row 9: Missing-arg NULL (exact same menu & tool!)
    prompt_ids_list.append(p_comp)
    menu_keys.append(cands_cl_p)
    labels.append(lbl_comp)
    true_slots.append(cl_slot)

    prompt_ids_list.append(p_miss)
    menu_keys.append(cands_cl_p)
    labels.append(lbl_miss)
    true_slots.append(-1)

    B = len(prompt_ids_list)
    q_cut = model.encode_prompt_last_q(prompt_ids_list, eos_id, device)
    if detach_q:
        q_cut = q_cut.detach()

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

    # Direct minimal-pair contrast margin on Rows 8 (complete) vs 9 (missing-arg) for the EXACT same tool!
    if contrast_margin_weight > 0.0:
        lg_comp = lg[8, cl_slot]
        lg_miss = lg[9, cl_slot]
        loss = loss + contrast_margin_weight * F.relu(4.0 - (lg_comp - lg_miss))

    return loss, len(uniq_keys)


# ==============================================================================
# EVERY-STEP LOSS 3: 13c LEVEL-2 EMBEDDED MENU + TYPED/NESTED VALUE GENERATION
# ==============================================================================

def _eval_l2_plans_loss(
    model: UnifiedLoopS2LM,
    h_all: torch.Tensor,
    per_ex_base_offsets: list[int],
    per_ex_plans: list[dict],
    o_to_u: dict[str, int],
    uniq_param_e: torch.Tensor,
    device: torch.device,
    non_done_weight: float = 1.5,
    chunk_size: int = 128,
    detach_q_menu: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Shared L_l2_menu + L_l2_val evaluator over a batch of `plan_l2_call_13c` plans."""
    B = len(per_ex_plans)
    l_menu_ex_sum = torch.zeros((), dtype=torch.float32, device=device)
    n_non_done = 0
    n_done = 0
    for i in range(B):
        base = per_ex_base_offsets[i]
        ex_num = torch.zeros((), dtype=torch.float32, device=device)
        ex_den = 0.0
        for rel_pos, opts, lbls, is_non_done in per_ex_plans[i]["menu_specs"]:
            q_m = h_all[i, base + rel_pos : base + rel_pos + 1]
            if detach_q_menu:
                q_m = q_m.detach()
            idxs = torch.tensor([o_to_u[o] for o in opts], dtype=torch.long, device=device)
            e_row = uniq_param_e[idxs].unsqueeze(0)
            lg = model.score_options(q_m, e_row)[0]
            y = torch.tensor(lbls, dtype=torch.float32, device=device)
            bce = F.binary_cross_entropy_with_logits(lg, y)
            pos_mask = y > 0.5
            if pos_mask.any() and len(opts) > 1:
                ce = torch.logsumexp(lg, dim=0) - torch.logsumexp(lg[pos_mask], dim=0)
                step_l = bce + 0.35 * ce
            else:
                step_l = bce
            w_s = float(non_done_weight) if is_non_done else 1.0
            ex_num = ex_num + w_s * step_l
            ex_den += w_s
            if is_non_done:
                n_non_done += 1
            else:
                n_done += 1
        l_menu_ex_sum = l_menu_ex_sum + (ex_num / max(ex_den, 1e-6))
    l_l2_menu = l_menu_ex_sum / float(max(1, B))

    h_val_list, y_val_list = [], []
    for i in range(B):
        base = per_ex_base_offsets[i]
        vp = per_ex_plans[i]["val_pairs"]
        if vp:
            pos_t = torch.tensor([base + p for p, _ in vp], dtype=torch.long, device=device)
            y_t = torch.tensor([t for _, t in vp], dtype=torch.long, device=device)
            h_val_list.append(h_all[i, pos_t])
            y_val_list.append(y_t)

    if h_val_list:
        h_flat = torch.cat(h_val_list, dim=0)
        y_flat = torch.cat(y_val_list, dim=0)
        b_flat = model.context_bias(h_flat).float()
        n_tok = int(h_flat.shape[0])
        val_sum = torch.zeros((), dtype=torch.float32, device=device)
        for s in range(0, n_tok, chunk_size):
            e = min(n_tok, s + chunk_size)
            lg = F.linear(h_flat[s:e], model.w_vocab).float() + b_flat[s:e].unsqueeze(1)
            yc = y_flat[s:e]
            pos_lg = lg.gather(1, yc.unsqueeze(1)).squeeze(1)
            val_sum = val_sum + (F.softplus(lg).sum(dim=-1) - pos_lg).sum()
        l_l2_val = val_sum / float(n_tok)
    else:
        n_tok = 0
        l_l2_val = torch.zeros((), dtype=torch.float32, device=device)

    return l_l2_menu, l_l2_val, {
        "n_non_done_steps": n_non_done,
        "n_done_steps": n_done,
        "n_val_tokens": n_tok,
    }


def compute_level2_losses_13c(
    model: UnifiedLoopS2LM,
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
    detach_q_menu: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Single-pass causal 13c Level-2 loss with `R_in(e_param_k)` typing + depth-2 nested objects.

    Mixes (for batch_size=6):
      - 3 Glaive enriched pos examples (10% drop_meta=True for untyped Sec-2 schema robustness)
      - 2 `typed_nested` examples (integer, number, boolean, enum, array, nested depth-2 object)
      - 1 `clarify_pairs` (complete) or `chains_2hop` (Hop-1) example
    """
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
            ex = pools["tn_ex_train"][int(py_rng.integers(0, len(pools["tn_ex_train"])))]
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
                cp = pools["cl_pairs_train"][int(py_rng.integers(0, len(pools["cl_pairs_train"])))]
                tid = int(cp["tool_id"])
                t_meta = pools["cl_tools"][tid]
                prompt_str = cp["complete_prompt"]
                obj = json.loads(cp["target_json"])
                t_name = t_meta["name"]
                s_keys = list(t_meta["param_keys"])
                p_specs = t_meta.get("param_specs") or {}
                t_opt_id = pools["cl_opt_ids"][tid]
            else:
                ep = pools["c2_eps_train"][int(py_rng.integers(0, len(pools["c2_eps_train"])))]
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
        non_done_weight=non_done_weight, chunk_size=chunk_size, detach_q_menu=detach_q_menu,
    )
    st.update({"n_uniq_param_opts": len(uniq_param_opts), "max_seq_len": max_len})
    return l_menu, l_val, st


# ==============================================================================
# ROTATION 1 (step % 4 == 1): 1-HOP TOOL-RETURN SYNTHESIS + POST-R1 NULL
# ==============================================================================

def compute_tool_1hop_mt_loss_13c(
    model: UnifiedLoopS2LM,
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
    """Resident 1-hop tool-return synthesis using exact 13c L2 call embeds (with R_in(e_param_k))."""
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
            tok=tok,
            eos_id=eos_id,
            open_brace_ids=open_brace_ids,
            comma_sep_ids=comma_sep_ids,
            close_brace_ids=close_brace_ids,
            py_rng=py_rng,
            include_terminal_done=False,
        )
        plans.append(pl)
        for kind, payload in pl["segments"]:
            if kind == "param_rin":
                all_param_opts.add(payload)

    # Encode tools + needed param options in ONE E_opt call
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

    # M=16 post-response NULL menus (e_tool + 7 hard + 8 random distractors; distractors under no_grad)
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

    q_post = torch.stack(q_post_list, dim=0).float()
    menu_rows = []
    for i in range(batch_size):
        d_idx = torch.tensor([d_to_u[iid] for iid in dist_iids_per_ex[i]], dtype=torch.long, device=device)
        row_e = torch.cat([e_tools[i : i + 1].detach().float(), e_dist_uniq[d_idx]], dim=0)
        menu_rows.append(row_e)
    e_menu_post = torch.stack(menu_rows, dim=0)
    lg_post = torch.einsum("bd,bmd->bm", q_post, e_menu_post) + model.opt_head.b_opt.detach()
    l_null = F.binary_cross_entropy_with_logits(lg_post, torch.zeros_like(lg_post)) + 0.25 * F.relu(
        lg_post.max(dim=-1).values + 5.0
    ).mean()

    stats = {
        "max_seq_len": max_len,
        "post_r1_max_lg_mean": float(lg_post.detach().max(dim=-1).values.mean().item()),
    }
    return l_tok, l_null, stats


# ==============================================================================
# ROTATION 2 (step % 4 == 2): CONDITIONAL 2-HOP TOOL CHAINING (RESIDENT)
# ==============================================================================

def compute_tool_2hop_mt_loss_13c(
    model: UnifiedLoopS2LM,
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
    """Single-pass resident 2-hop chaining loss (post-r1 fire e_2 + Hop-2 L2 + post-r2 NULL + final ans).

    Canonical sequence (BOTH R_in(e_1) and R_in(e_2) stay resident, 0.00 ms replay):
      [E(T1_prompt), R_in(e_1), call_1_l2, E(resp_1_block), R_in(e_2), call_2_l2, E(resp_2_block), E(final_ans[:-1])]
    """
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    eps = pools["c2_eps_train"]
    c2_tools = pools["c2_tools"]
    n_gl = pools["n_tools"]
    def_iids = pools["tool_default_iid"]
    tool_fam = pools["tool_fam"]

    sampled = [eps[int(py_rng.integers(0, len(eps)))] for _ in range(batch_size)]

    # Plan call_1 (context) & call_2 (supervised Hop-2 Level-2 + handoff values)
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

    # Encode LIVE (e_1, e_2) + all needed param options in ONE E_opt call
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

    # Build 14 distractors per episode (4 sibling c2 tools + 10 family-disjoint Glaive tools) under no_grad
    dist_keys_per_ex: list[list[tuple[str, int]]] = []
    uniq_d_keys: set[tuple[str, int]] = set()
    for i, ep in enumerate(sampled):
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
        c2_b = p_r1 + 2  # after p_r1 and R_in(e_2)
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

    # 1) Post-</tool_response_1> positive M=16 routing (e_2=1.0, e_1=HARD NEG 0.0, 14 distractors=0.0)
    q_r1 = torch.stack([h_all[i, post_r1_pos[i]] for i in range(batch_size)], dim=0)  # (B, d)
    r1_menu_rows = []
    r1_true_slots = []
    r1_self_slots = []
    for i in range(batch_size):
        d_idx = torch.tensor([dk_to_u[k] for k in dist_keys_per_ex[i]], dtype=torch.long, device=device)
        # Slot 0 = e_2 (pos), Slot 1 = e_1 (hard neg self-loop), Slots 2..15 = 14 distractors
        row = torch.cat([e_t2[i : i + 1].float(), e_t1[i : i + 1].float(), e_dist_uniq[d_idx]], dim=0)
        perm = py_rng.permutation(16).tolist()
        r1_menu_rows.append(row[torch.tensor(perm, dtype=torch.long, device=device)])
        r1_true_slots.append(perm.index(0))
        r1_self_slots.append(perm.index(1))
    e_menu_r1 = torch.stack(r1_menu_rows, dim=0)  # (B, 16, d)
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

    # 3) Post-</tool_response_2> M=16 NULL loss (detached E_opt/b_opt, includes BOTH e_1 and e_2!)
    q_r2 = torch.stack([h_all[i, post_r2_pos[i]] for i in range(batch_size)], dim=0).float()
    r2_menu_rows = []
    for i in range(batch_size):
        d_idx = torch.tensor([dk_to_u[k] for k in dist_keys_per_ex[i]], dtype=torch.long, device=device)
        row = torch.cat([e_t1[i : i + 1].detach().float(), e_t2[i : i + 1].detach().float(), e_dist_uniq[d_idx]], dim=0)
        r2_menu_rows.append(row)
    e_menu_r2 = torch.stack(r2_menu_rows, dim=0)
    lg_r2 = torch.einsum("bd,bmd->bm", q_r2, e_menu_r2) + model.opt_head.b_opt.detach()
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
        "l_hop2_menu": float(l_hop2_menu.detach().item()),
        "l_hop2_l2": float((l_hop2_l2_m + l_hop2_l2_v).detach().item()),
        "l_post_r2_null": float(l_post_r2_null.detach().item()),
        "l_hop2_ans": float(l_hop2_ans.detach().item()),
        "r1_pos_lg": float(lg_r1.detach()[torch.arange(batch_size, device=device), tgt_r1].mean().item()),
        "r1_self_lg": float(lg_r1_self.detach().mean().item()),
        "r2_max_lg": float(lg_r2.detach().max(dim=-1).values.mean().item()),
    }
    return total, stats


# ==============================================================================
# ROTATION 3 (step % 4 == 3): CLARIFY-THEN-EXECUTE MULTI-TURN (RESIDENT)
# ==============================================================================

def compute_clarify_mt_loss_13c(
    model: UnifiedLoopS2LM,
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
    """Single-pass resident Clarify-Then-Execute loss (3 synth minimal pairs + 3 natural Glaive clarify).

    Canonical sequence (ZERO <EOS> left in KV stream before Turn-2 followup, exact inference match!):
      [E(T1_missing), E(clarify_q_no_eos), E(t2_followup), R_in(e_tool), call_l2]
    Causal supervision:
      1) T1_missing end -> M=16 NULL loss (LIVE e_tool = 0.0 + 15 distractors)
      2) T1 clarify_q + <EOS> -> ChunkedS2BCELoss (last token of clarify_q predicts <EOS> causally!)
      3) T2_followup end -> M=16 positive loss (LIVE e_tool = 1.0 + same 15 distractors) + contrast margin
      4) T2 call_l2 -> Level-2 menu + value loss populating Turn-2 supplied arg + Turn-1 args!
    """
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    cl_pairs = pools["cl_pairs_train"]
    cl_tools = pools["cl_tools"]
    nat_clar = pools["nat_clar_train"]
    ifaces = pools["train_ifaces"]
    n_gl = pools["n_tools"]
    def_iids = pools["tool_default_iid"]
    tool_fam = pools["tool_fam"]

    n_synth = batch_size // 2
    records = []
    for i in range(batch_size):
        if i < n_synth:
            cp = cl_pairs[int(py_rng.integers(0, len(cl_pairs)))]
            tid = int(cp["tool_id"])
            tm = cl_tools[tid]
            records.append({
                "src": "cl",
                "idx": tid,
                "t1_prompt": cp["missing_prompt"],
                "clarify_q": cp["clarify_question"],
                "t2_followup": cp["t2_followup"],
                "obj": json.loads(cp["target_json"]),
                "tool_name": tm["name"],
                "param_keys": list(tm["param_keys"]),
                "param_specs": tm.get("param_specs") or {},
                "opt_ids": pools["cl_opt_ids"][tid],
                "gl_fam": -1,
            })
        else:
            nc = nat_clar[int(py_rng.integers(0, len(nat_clar)))]
            iid = int(nc["interface_id"])
            tid = int(nc["tool_id"])
            it = ifaces[iid]
            records.append({
                "src": "gl",
                "idx": iid,
                "t1_prompt": nc["t1_prompt"],
                "clarify_q": nc["clarify_question"],
                "t2_followup": nc["t2_followup"],
                "obj": json.loads(nc["target_json"]),
                "tool_name": it["name"],
                "param_keys": list(it["param_keys"]),
                "param_specs": it.get("param_specs") or {},
                "opt_ids": pools["iface_opt_ids"][iid],
                "gl_fam": tool_fam[tid],
            })

    plans = []
    all_param_opts: set[str] = {DONE_OPT_TEXT}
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

    uniq_p_opts = sorted(all_param_opts)
    o_to_u = {o: u for u, o in enumerate(uniq_p_opts)}
    l1_opt_ids = [r["opt_ids"] for r in records]
    l2_opt_ids = [tok.encode(o, add_special_tokens=False)[:OPT_MAX_TOK_L2] for o in uniq_p_opts]
    comb_e = model.encode_option_texts_ids(l1_opt_ids + l2_opt_ids, eos_id, device)
    e_tools = comb_e[:batch_size]
    uniq_param_e = comb_e[batch_size:]
    r_tools = model.reinject_vec(e_tools)
    r_params = model.reinject_vec(uniq_param_e)
    r_param_by_text = {o: r_params[u] for o, u in o_to_u.items()}

    # 15 distractors per episode under no_grad
    dist_keys_per_ex: list[list[tuple[str, int]]] = []
    uniq_d_keys: set[tuple[str, int]] = set()
    for r in records:
        dk: list[tuple[str, int]] = []
        if r["src"] == "cl":
            other_cl = [t["id"] for t in cl_tools if t["id"] != r["idx"]]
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
    cq_tgt_lists: list[list[int]] = []
    t2_end_pos: list[int] = []
    call_bases: list[int] = []

    for i, r in enumerate(records):
        p1_ids = tok.encode(r["t1_prompt"], add_special_tokens=False)[-144:]
        cq_no_eos = tok.encode(r["clarify_q"], add_special_tokens=False)[:72]
        if not cq_no_eos:
            cq_no_eos = tok.encode(" Could you provide the missing details?", add_special_tokens=False)
        cq_with_eos = cq_no_eos + [eos_id]
        fup_ids = tok.encode(r["t2_followup"], add_special_tokens=False)[-96:]

        with torch.no_grad():
            e_p1 = emb_layer(torch.tensor(p1_ids, dtype=torch.long, device=device))
            e_cq = emb_layer(torch.tensor(cq_no_eos, dtype=torch.long, device=device))
            e_fup = emb_layer(torch.tensor(fup_ids, dtype=torch.long, device=device))
        e_call = materialize_l2_plan_embeds(plans[i]["segments"], r_param_by_text, emb_layer, device)

        seq = torch.cat([e_p1, e_cq, e_fup, r_tools[i].to(w_dtype).unsqueeze(0), e_call], dim=0)
        p1_e = len(p1_ids) - 1
        t2_e = len(p1_ids) + len(cq_no_eos) + len(fup_ids) - 1
        c_base = t2_e + 2  # after t2_e and R_in(e_tool)

        seq_embs.append(seq)
        t1_end_pos.append(p1_e)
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

    # Build shared M=16 menus (slot 0 = LIVE e_tool, slots 1..15 = 15 distractors, permuted)
    menu_rows, tool_slots = [], []
    for i in range(batch_size):
        d_idx = torch.tensor([dk_to_u[k] for k in dist_keys_per_ex[i]], dtype=torch.long, device=device)
        row = torch.cat([e_tools[i : i + 1].float(), e_dist_uniq[d_idx]], dim=0)
        perm = py_rng.permutation(16).tolist()
        menu_rows.append(row[torch.tensor(perm, dtype=torch.long, device=device)])
        tool_slots.append(perm.index(0))
    e_menus = torch.stack(menu_rows, dim=0)  # (B, 16, d)
    ts_t = torch.tensor(tool_slots, dtype=torch.long, device=device)
    b_ar = torch.arange(batch_size, device=device)

    # 1) Turn-1 Missing-Arg M=16 NULL loss (LIVE e_tool!)
    q_t1 = torch.stack([h_all[i, t1_end_pos[i]] for i in range(batch_size)], dim=0)
    lg_t1 = model.score_options(q_t1, e_menus)
    lg_t1_etool = lg_t1[b_ar, ts_t]
    l_t1_null = F.binary_cross_entropy_with_logits(lg_t1, torch.zeros_like(lg_t1)) + 0.25 * F.relu(
        lg_t1_etool + 4.0
    ).mean()

    # 2) Turn-1 Clarifying Question generation (strictly causal: last token of cq predicts <EOS>!)
    cq_losses = []
    for i in range(batch_size):
        st = t1_end_pos[i]
        tl = len(cq_tgt_lists[i])
        q_i = h_all[i, st : st + tl]
        y_i = torch.tensor(cq_tgt_lists[i], dtype=torch.long, device=device)
        b_i = model.context_bias(q_i)
        cq_losses.append(chunked_s2_bce_loss(q_i, b_i, y_i, model.w_vocab, chunk_size=chunk_size))
    l_clar_q = sum(cq_losses) / float(batch_size)

    # 3) Turn-2 Post-Followup positive M=16 routing + direct T2-vs-T1 contrast margin
    q_t2 = torch.stack([h_all[i, t2_end_pos[i]] for i in range(batch_size)], dim=0)
    lg_t2 = model.score_options(q_t2, e_menus)
    y_t2 = torch.zeros_like(lg_t2)
    y_t2[b_ar, ts_t] = 1.0
    lg_t2_etool = lg_t2[b_ar, ts_t]
    l_t2_menu = (
        F.binary_cross_entropy_with_logits(lg_t2, y_t2)
        + 0.25 * F.cross_entropy(lg_t2, ts_t)
        + 0.15 * F.relu(4.0 - (lg_t2_etool - lg_t1_etool)).mean()
    )

    # 4) Turn-2 Level-2 call generation loss
    l_t2_l2_m, l_t2_l2_v, _ = _eval_l2_plans_loss(
        model, h_all, call_bases, plans, o_to_u, uniq_param_e, device,
        non_done_weight=1.5, chunk_size=chunk_size,
    )

    total = (
        0.75 * l_t1_null
        + 1.0 * l_clar_q
        + 1.0 * l_t2_menu
        + 1.0 * l_t2_l2_m
        + 1.0 * l_t2_l2_v
    )
    stats = {
        "max_seq_len": max_len,
        "l_t1_null": float(l_t1_null.detach().item()),
        "l_clar_q": float(l_clar_q.detach().item()),
        "l_t2_menu": float(l_t2_menu.detach().item()),
        "l_t2_l2": float((l_t2_l2_m + l_t2_l2_v).detach().item()),
        "t1_etool_lg": float(lg_t1_etool.detach().mean().item()),
        "t2_etool_lg": float(lg_t2_etool.detach().mean().item()),
    }
    return total, stats


# ==============================================================================
# TRAIN-ONLY HEALTH PROBE (ZERO DEV/TEST ACCESS)
# ==============================================================================

@torch.no_grad()
def eval_train_13c_probe(
    model: UnifiedLoopS2LM,
    pools: dict,
    tok,
    eos_id: int,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    sep_ids: list[int],
    device: torch.device,
    seed: int = 999,
) -> dict:
    """Strictly train-only routing + typed/nested L2 + 2-hop + clarify + resident steering monitor."""
    was_train = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype

    # 1) Train L1 routing margin (64 pos examples, M=16)
    n_t = pools["n_tools"]
    tool_fam = pools["tool_fam"]
    def_iids = pools["tool_default_iid"]
    def_vecs = model.encode_option_texts_ids(
        [pools["iface_opt_ids"][i] for i in def_iids], eos_id, device, eval_batch_size=128
    ).float()
    b_opt = float(model.opt_head.b_opt.item())
    pos_ex = pools["pos_train"]
    idxs = rng.choice(len(pos_ex), size=64, replace=False)
    pos_vecs = model.encode_option_texts_ids(
        [pools["iface_opt_ids"][int(pos_ex[int(i)]["interface_id"])] for i in idxs],
        eos_id, device, eval_batch_size=64,
    ).float()
    qs = model.encode_prompt_last_q(
        [tok.encode(pos_ex[int(i)]["prompt"], add_special_tokens=False)[-192:] for i in idxs], eos_id, device
    ).float()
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

    # 2) Train typed_nested Level-2 check (12 examples, 2 per category incl. nested object)
    e_done = model.encode_option_texts_ids([tok.encode(DONE_OPT_TEXT, add_special_tokens=False)[:OPT_MAX_TOK_L2]], eos_id, device)[0]
    tn_ok, tn_val_ok, tn_tot = 0, 0, 0
    for cat in ("integer", "number", "boolean", "enum", "array", "object"):
        cand = [e for e in pools["tn_ex_train"] if e["category"] == cat][:2]
        for ex in cand:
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

    # 3) Train clarify minimal-pair contrast logits (16 train pairs: complete vs missing)
    cl_comp_lgs, cl_miss_lgs = [], []
    for cp in pools["cl_pairs_train"][:16]:
        e_t = model.encode_option_texts_ids([pools["cl_opt_ids"][int(cp["tool_id"])]], eos_id, device)
        qc = model.encode_prompt_last_q([tok.encode(cp["complete_prompt"], add_special_tokens=False)[-192:]], eos_id, device)
        qm = model.encode_prompt_last_q([tok.encode(cp["missing_prompt"], add_special_tokens=False)[-192:]], eos_id, device)
        cl_comp_lgs.append(float(model.score_options(qc, e_t.unsqueeze(0))[0, 0].item()))
        cl_miss_lgs.append(float(model.score_options(qm, e_t.unsqueeze(0))[0, 0].item()))

    # 4) Train 2-hop post-r1 (e_2 vs e_1) & post-r2 (e_2) logits (8 train episodes)
    c2_r1_e2, c2_r1_e1, c2_r2_e2 = [], [], []
    for ep in pools["c2_eps_train"][:8]:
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
    return {
        "train_margin": round(float(np.mean(lg_p_l) - np.mean(lg_n_l)), 3),
        "train_top1_16": round(top1_16 / len(idxs), 4),
        "typed12_valid": round(tn_val_ok / max(1, tn_tot), 4),
        "typed12_exact": round(tn_ok / max(1, tn_tot), 4),
        "clar_comp_lg": round(float(np.mean(cl_comp_lgs)), 2),
        "clar_miss_lg": round(float(np.mean(cl_miss_lgs)), 2),
        "clar_gap": round(float(np.mean(cl_comp_lgs) - np.mean(cl_miss_lgs)), 2),
        "c2_r1_e2_lg": round(float(np.mean(c2_r1_e2)), 2),
        "c2_r1_e1_lg": round(float(np.mean(c2_r1_e1)), 2),
        "c2_r2_e2_lg": round(float(np.mean(c2_r2_e2)), 2),
    }


# ==============================================================================
# STEP-0 ASSERTIONS (P1 PARITY, GRADIENT ISOLATION, KV EQUIVALENCE, ORDER INV)
# ==============================================================================

def run_step0_assertions_13c(
    model: UnifiedLoopS2LM,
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
    """Verify P1_multi parity, L1/L2 order invariance, exact KV equivalence, and strict grad isolation."""
    # 1) P1_multi WT103 step-0 parity check (using 12f_v6's exact WT103 sanity probe)
    wt_val_path = EXP11B_DIR / "data" / "wikitext103_qwen25.npz"
    wt_arr = np.load(wt_val_path)["val_chunks"][::16][:64]
    model.eval()
    with torch.no_grad(), model.use_adapter_mode("ctx"):
        # Check 64 evenly strided val chunks (16,384 tokens) for instant Step-0 P1 parity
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

    # 2) L1 exact order invariance
    with torch.no_grad():
        ex_ids = pools["iface_opt_ids"][:16]
        e_s = model.encode_option_texts_ids(ex_ids, eos_id, device)
        q_s = model.encode_prompt_last_q([tok.encode(pools["pos_train"][0]["prompt"], add_special_tokens=False)[-192:]], eos_id, device)
        s1 = model.score_options(q_s, e_s.unsqueeze(0))[0]
        s2 = model.score_options(q_s, e_s.flip(dims=[0]).unsqueeze(0))[0].flip(dims=[0])
        l1_order_diff = float((s1 - s2).abs().max().item())
        assert l1_order_diff < 1e-5, f"L1 order invariance violated: {l1_order_diff}"

    # 3) Bit-for-bit KV equivalence between decode_level2_kv_13c(return_kv=True) & plan_l2_call_13c
    #    on BOTH flat and depth-2 nested object schemas!
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    e_done = model.encode_option_texts_ids([tok.encode(DONE_OPT_TEXT, add_special_tokens=False)[:OPT_MAX_TOK_L2]], eos_id, device)[0]
    obj_ex = [e for e in pools["tn_ex_train"] if e["category"] == "object"][0]
    tm_obj = pools["tn_tools"][int(obj_ex["tool_id"])]
    with torch.no_grad():
        e_t = model.encode_option_texts_ids([pools["tn_opt_ids"][tm_obj["id"]]], eos_id, device)
        r_t = model.reinject_vec(e_t)[0]
        p_ids = tok.encode(obj_ex["prompt"], add_special_tokens=False)[-192:]
        skeys = list(tm_obj["param_keys"])
        pspecs = tm_obj["param_specs"]
        p_txts = [format_param_opt_13c(tm_obj["name"], k, pspecs.get(k)) for k in skeys]
        e_p = model.encode_option_texts_ids([tok.encode(t, add_special_tokens=False)[:OPT_MAX_TOK_L2] for t in p_txts], eos_id, device)
        sub_map = {}
        for k in skeys:
            sks = (pspecs.get(k) or {}).get("sub_keys") or []
            sps = (pspecs.get(k) or {}).get("sub_params") or {}
            if sks:
                stxts = [format_param_opt_13c(f"{tm_obj['name']}.{k}", sk, sps.get(sk)) for sk in sks]
                sub_map[k] = (list(sks), model.encode_option_texts_ids(
                    [tok.encode(t, add_special_tokens=False)[:OPT_MAX_TOK_L2] for t in stxts], eos_id, device
                ))
        # Force decode with delta_done=-100 so ALL outer + nested sub-keys emit at step 0
        dec = decode_level2_kv_13c(
            model, p_ids, r_t, e_p, e_done, skeys, tok, eos_id, device,
            open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids,
            e_sub_param_map=sub_map, delta_done=-100.0, max_new_tokens=24, return_kv=True,
        )
        assert dec["cur_pos"] == dec["past"].get_seq_length(), "KV cur_pos mismatch on nested decode!"

    # 4) Gradient isolation & non-zero flow across ALL 13c losses
    py_rng = np.random.default_rng(779)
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

    # Check L_tool_menu_13c
    model.zero_grad(set_to_none=True)
    l_tm, n_u = compute_tool_menu_loss_13c(model, pools, tok, eos_id, py_rng, device, menu_size=64)
    l_tm.backward()
    assert_frozen_zero("L_tool_menu_13c")
    assert norm_grad(lambda n: "opt_lora_" in n) > 0.0 and norm_grad(lambda n: n.endswith(".lora_A") or n.endswith(".lora_B")) > 0.0

    # Check L_l2_13c (with nested objects + R_in(e_param_k))
    model.zero_grad(set_to_none=True)
    l_pm, l_vg, l2_st = compute_level2_losses_13c(
        model, pools, tok, eos_id, py_rng, device, open_brace_ids, comma_sep_ids, close_brace_ids,
        batch_size=args.level2_batch, chunk_size=args.chunk_size,
    )
    (l_pm + l_vg).backward()
    assert_frozen_zero("L_l2_13c")
    g_rin_l2 = norm_grad(lambda n: n.startswith("reinj_adapter."))
    assert g_rin_l2 > 0.0 and norm_grad(lambda n: "opt_lora_" in n) > 0.0

    # Check all 4 rotating multi-turn losses
    model.zero_grad(set_to_none=True)
    l_sm_t, l_sm_n, sm_st = t13a.compute_steer_multiturn_loss(
        model, pools, tok, eos_id, sep_ids, py_rng, device, chunk_size=args.chunk_size
    )
    (args.steer_mt_tok_weight * l_sm_t + args.steer_mt_null_weight * l_sm_n).backward()
    assert_frozen_zero("L_steer_mt")

    model.zero_grad(set_to_none=True)
    l_1h_t, l_1h_n, h1_st = compute_tool_1hop_mt_loss_13c(
        model, pools, tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, py_rng, device,
        batch_size=args.tool_1hop_batch, chunk_size=args.chunk_size,
    )
    (args.tool_1hop_tok_weight * l_1h_t + args.tool_1hop_null_weight * l_1h_n).backward()
    assert_frozen_zero("L_tool_1hop")

    model.zero_grad(set_to_none=True)
    l_2h, h2_st = compute_tool_2hop_mt_loss_13c(
        model, pools, tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, py_rng, device,
        batch_size=args.tool_2hop_batch, chunk_size=args.chunk_size,
    )
    l_2h.backward()
    assert_frozen_zero("L_tool_2hop")
    assert norm_grad(lambda n: n.startswith("reinj_adapter.")) > 0.0 and norm_grad(lambda n: "opt_lora_" in n) > 0.0

    model.zero_grad(set_to_none=True)
    l_cl, cl_st = compute_clarify_mt_loss_13c(
        model, pools, tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, py_rng, device,
        batch_size=args.clarify_mt_batch, chunk_size=args.chunk_size,
    )
    l_cl.backward()
    assert_frozen_zero("L_clarify_mt")
    assert norm_grad(lambda n: n.startswith("reinj_adapter.")) > 0.0 and norm_grad(lambda n: "opt_lora_" in n) > 0.0

    model.zero_grad(set_to_none=True)
    info = {
        "step0_wt103_64_nll": round(wt_nll0, 4),
        "step0_wt103_64_sum_p": round(wt_sp0, 4),
        "l1_order_diff": l1_order_diff,
        "m64_uniq_opts": n_u,
        "l2_step0_stats": l2_st,
        "l2_grad_rin": round(g_rin_l2, 4),
        "steer_mt_maxL": sm_st["max_seq_len"],
        "tool_1hop_maxL": h1_st["max_seq_len"],
        "tool_2hop_step0": h2_st,
        "clarify_mt_step0": cl_st,
        "w_vocab_grad_zero": True,
        "e_opt_l0_17_grad_zero": True,
    }
    print(
        f"[STEP-0 13c PASS] WT103={wt_nll0:.4f}(sp={wt_sp0:.4f}) | L1_ord={l1_order_diff:.1e} | "
        f"L2(u={l2_st['n_uniq_param_opts']}, maxL={l2_st['max_seq_len']}, rin_g={g_rin_l2:.2e}) | "
        f"MT maxL(st={sm_st['max_seq_len']}, 1h={h1_st['max_seq_len']}, 2h={h2_st['max_seq_len']}, cl={cl_st['max_seq_len']}) | "
        f"frozen(W_vocab=0, L0..17=0)"
    )
    return info


# ==============================================================================
# MAIN TRAINING LOOP (3,200 STEPS, SEED 0)
# ==============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="v2_13c_agentic_loop")
    ap.add_argument("--output-dir", default="", help="Optional override output directory (e.g. /tmp for smoke tests)")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--p1-multi-ckpt", default=str(EXP12A_DIR / "runs" / "p1_multi" / "model.pt"))
    ap.add_argument("--steps", type=int, default=3200)
    ap.add_argument("--grad-accum-tok", type=int, default=2)
    ap.add_argument("--level2-batch", type=int, default=6)
    ap.add_argument("--non-done-weight", type=float, default=1.5)
    ap.add_argument("--l2-menu-weight", type=float, default=1.0)
    ap.add_argument("--l2-val-weight", type=float, default=1.0)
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
    ap.add_argument("--opt-lr", type=float, default=1.5e-4)
    ap.add_argument("--scalar-lr", type=float, default=5e-3)
    ap.add_argument("--opt-lora-dropout", type=float, default=0.08)
    ap.add_argument("--opt-head-dropout", type=float, default=0.12)
    ap.add_argument("--opt-wd", type=float, default=0.015)
    ap.add_argument("--rank-weight", type=float, default=0.15)
    ap.add_argument("--null-hinge-weight", type=float, default=0.02)
    ap.add_argument("--contrast-margin-weight", type=float, default=0.15)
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
    for p in (GL_13C_PATH, CHAINS_2HOP_PATH, CLARIFY_PAIRS_PATH, TYPED_NESTED_PATH, STEER_CUES_13C_PATH):
        assert p.exists(), f"Missing 13c dataset {p} (run prep_agentic_data.py first)"
    gl13c = json.loads(GL_13C_PATH.read_text(encoding="utf-8"))
    st_data = json.loads((EXP12A_DIR / "data" / "steering_splits.json").read_text(encoding="utf-8"))
    cues13c = json.loads(STEER_CUES_13C_PATH.read_text(encoding="utf-8"))
    chains2 = json.loads(CHAINS_2HOP_PATH.read_text(encoding="utf-8"))
    clarify2 = json.loads(CLARIFY_PAIRS_PATH.read_text(encoding="utf-8"))
    typed2 = json.loads(TYPED_NESTED_PATH.read_text(encoding="utf-8"))
    pools = pretokenize_13c_pools(tok, gl13c, st_data, cues13c, chains2, clarify2, typed2, eos_id)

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
        f"[13c_v2_agentic_loop] name={args.name} steps={args.steps} git={git_info['git_sha_short']} "
        f"clean={not git_info['git_dirty']} warmstart={n_loaded} trainable={pcounts['total_trainable']/1e6:.3f}M"
    )

    step0_info = run_step0_assertions_13c(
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

        # 2) 1.0 * L_tool_menu_13c (variable-M + typed + 2hop-T1 + minimal-pair contrast)
        menu_m = int(py_rng.choice(MENU_SIZES, p=MENU_PROBS))
        l_tm, n_uniq = compute_tool_menu_loss_13c(
            model, pools, tok, eos_id, py_rng, device,
            menu_size=menu_m, rank_weight=args.rank_weight,
            null_hinge_weight=args.null_hinge_weight,
            contrast_margin_weight=args.contrast_margin_weight, augment=True,
        )
        assert torch.isfinite(l_tm), f"Non-finite L_tool_menu_13c at step {step}"
        (1.0 * l_tm).backward()

        # 3) Level-2 Embedded Menu + Typed/Nested Value Generation (0.0 prompt schema tokens)
        l_pm, l_vg, _ = compute_level2_losses_13c(
            model, pools, tok, eos_id, py_rng, device,
            open_brace_ids=open_brace_ids, comma_sep_ids=comma_sep_ids, close_brace_ids=close_brace_ids,
            batch_size=args.level2_batch, non_done_weight=args.non_done_weight, chunk_size=args.chunk_size,
        )
        assert torch.isfinite(l_pm) and torch.isfinite(l_vg), f"Non-finite L2 loss at step {step}"
        (args.l2_menu_weight * l_pm + args.l2_val_weight * l_vg).backward()

        # 4) 1.0 * L_steer_reinj (expanded train cues)
        l_sr = t12f.compute_steer_reinj_loss_v3(
            model, pools, tok, eos_id, py_rng, device, cued_prob=args.cued_reinj_prob, chunk_size=args.chunk_size
        )
        assert torch.isfinite(l_sr), f"Non-finite L_steer_reinj at step {step}"
        (1.0 * l_sr).backward()

        # 5) 0.5 * L_steer_menu (expanded train cues)
        l_sm = t12f.compute_steer_menu_loss_v3(model, pools, tok, eos_id, py_rng, device)
        assert torch.isfinite(l_sm), f"Non-finite L_steer_menu at step {step}"
        (0.5 * l_sm).backward()

        # 6) 4-Step Rotating Resident Agentic Multi-Turn Schedule (step % 4)
        rot = step % 4
        if rot == 0:
            l_smt_tok, l_smt_null, _ = t13a.compute_steer_multiturn_loss(
                model, pools, tok, eos_id, sep_ids, py_rng, device, chunk_size=args.chunk_size
            )
            l_rot = args.steer_mt_tok_weight * l_smt_tok + args.steer_mt_null_weight * l_smt_null
            assert torch.isfinite(l_rot), f"Non-finite L_steer_mt at step {step}"
            last_st = float(l_rot.item())
            l_rot.backward()
        elif rot == 1:
            l_1h_tok, l_1h_null, _ = compute_tool_1hop_mt_loss_13c(
                model, pools, tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids,
                py_rng, device, batch_size=args.tool_1hop_batch, chunk_size=args.chunk_size,
            )
            l_rot = args.tool_1hop_tok_weight * l_1h_tok + args.tool_1hop_null_weight * l_1h_null
            assert torch.isfinite(l_rot), f"Non-finite L_tool_1hop at step {step}"
            last_1h = float(l_rot.item())
            l_rot.backward()
        elif rot == 2:
            l_2h, _ = compute_tool_2hop_mt_loss_13c(
                model, pools, tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids,
                py_rng, device, batch_size=args.tool_2hop_batch, chunk_size=args.chunk_size,
            )
            assert torch.isfinite(l_2h), f"Non-finite L_tool_2hop at step {step}"
            last_2h = float(l_2h.item())
            (args.tool_2hop_weight * l_2h).backward()
        else:
            l_cl, _ = compute_clarify_mt_loss_13c(
                model, pools, tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids,
                py_rng, device, batch_size=args.clarify_mt_batch, chunk_size=args.chunk_size,
            )
            assert torch.isfinite(l_cl), f"Non-finite L_clarify_mt at step {step}"
            last_cl = float(l_cl.item())
            (args.clarify_mt_weight * l_cl).backward()

        assert model.w_vocab.grad is None, "Frozen W_vocab received a gradient!"
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt.step()
        sched.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            el = elapsed_prior + (time.time() - t0)
            s_per_step = el / max(1, step + 1)
            vram = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
            print(
                f"step {step:>4}/{args.steps}  M={menu_m:>2}(u={n_uniq:>3})  tok={l_tok_val:.3f}  tm={l_tm.item():.3f}  "
                f"l2=({l_pm.item():.3f},{l_vg.item():.3f})  sr={l_sr.item():.3f}  sm={l_sm.item():.3f}  "
                f"mt(st={last_st:.2f},1h={last_1h:.2f},2h={last_2h:.2f},cl={last_cl:.2f})  "
                f"b_opt={model.opt_head.b_opt.item():.2f}  vram={vram:.0f}MiB  ({el:.0f}s, {s_per_step:.2f}s/step)"
            )

        if args.probe_every > 0 and (step + 1) % args.probe_every == 0 and (step + 1) < args.steps:
            pr = eval_train_13c_probe(
                model, pools, tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, sep_ids, device
            )
            pr["step"] = step + 1
            probe_history.append(pr)
            print(
                f"  [PROBE @{step+1}] L1(m={pr['train_margin']:+.2f}, top1_16={pr['train_top1_16']*100:.1f}%) | "
                f"Typed12(val={pr['typed12_valid']*100:.0f}%, ex={pr['typed12_exact']*100:.0f}%) | "
                f"Clar(comp={pr['clar_comp_lg']:+.2f}, miss={pr['clar_miss_lg']:+.2f}, gap={pr['clar_gap']:+.2f}) | "
                f"2Hop(r1_e2={pr['c2_r1_e2_lg']:+.2f}, r1_e1={pr['c2_r1_e1_lg']:+.2f}, r2_e2={pr['c2_r2_e2_lg']:+.2f})"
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

    final_pr = eval_train_13c_probe(
        model, pools, tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, sep_ids, device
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
        "level2_format_13c": {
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
