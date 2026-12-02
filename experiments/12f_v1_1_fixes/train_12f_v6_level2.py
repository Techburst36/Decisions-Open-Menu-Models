#!/usr/bin/env python3
"""Pre-registered Experiment 12f_v6_level2_embedded_menu (Work Order 3B):
Full 3,000-step apples-to-apples training of Level 2 Embedded Menus (zero-text recursive
parameter menus over E_opt + DONE) from P1_multi on glaive_splits_aligned.json.

Strictly matched to unified_12f_v5_fork2 (train_12f_fork2.py):
  - Same P1_multi warm-start (zero Fork 2 [PARAMS: ...] conditioning leakage).
  - Same frozen W_vocab (max |grad W_vocab| == 0.0) and frozen E_opt bottom layers 0..17.
  - Same L_tok (4-domain ChunkedS2BCELoss, 2 microbatches), L_tool_menu (variable-M aligned
    family-disjoint menus), L_steer_reinj (cued_prob=0.50), and L_steer_menu.
  - ONLY architectural change: replaces Fork 2's [PARAMS: ...] text hydration loss with
    Level 2 Embedded Menu losses (L_l2_menu + L_l2_val) using:
      * Zero prompt schema text ([Embed(prompt); R_in(e_tool); append-only JSON tokens]).
      * Exact BPE-consistent append-only tokenization shared identically with KV-cached decode:
        OPEN_BRACE=" {", key_prefix='"<k>":', val_tokens=" <json_val>", COMMA_SEP=", ".
      * Single-pass causal teacher forcing supervising ALL (m+1) parameter menu hops and ALL m
        parameter value spans per example (with random parameter order augmentation every step).
      * 1.5x non-DONE menu loss weighting (vs 1.0x at terminal DONE step).
      * Single batched E_opt option-encoding call per step covering tool + unique param options.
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

sys.path.insert(0, str(HERE))
from common import MODEL_ID, load_mod, print  # noqa: E402
import train_12f as t12f  # noqa: E402
import train_12f_aligned as t12a  # noqa: E402
from diag_alignment import KEY_SWAP_PAIRS, parse_json_dict  # noqa: E402

UnifiedLoopS2LM = t12f.UnifiedLoopS2LM
chunked_s2_bce_loss = t12f.chunked_s2_bce_loss
MENU_SIZES = t12f.MENU_SIZES
MENU_PROBS = t12f.MENU_PROBS

DONE_OPT_TEXT = "PARAM: DONE | finish tool call"


def param_opt_text(tool_name: str, key: str) -> str:
    return f"PARAM: {key} | tool: {tool_name}"


def key_prefix_ids(tok, key: str) -> list[int]:
    """Deterministic key emission tokens (no trailing space so values start with natural Qwen2.5 leading space)."""
    return tok.encode(f"{json.dumps(key)}:", add_special_tokens=False)


def value_target_ids(tok, val_obj, eos_id: int, max_val_tokens: int = 96) -> list[int]:
    """Value tokens starting with leading space + EOS (matches natural Qwen2.5 JSON tokenization)."""
    return tok.encode(" " + json.dumps(val_obj, ensure_ascii=False), add_special_tokens=False)[:max_val_tokens] + [eos_id]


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


def compute_level2_losses(
    model: UnifiedLoopS2LM,
    pools: dict,
    tok,
    eos_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    batch_size: int = 6,
    non_done_weight: float = 1.5,
    chunk_size: int = 128,
    detach_q_menu: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Single-pass causal Level 2 embedded menu + value generation loss.

    For each sampled training example, randomly shuffles gold (key, val) pairs and builds ONE
    strictly append-only sequence:
      [E(prompt), R_in(e_tool), E(" {"), E(k_0:), E(v_0), E(", "), ..., E(k_{m-1}:), E(v_{m-1}), E(", ")]
    Supervises:
      - L_l2_menu at every menu boundary t=0..m (last token of " {" and each ", ") with
        1.5x weight on non-DONE steps and 1.0x weight on the terminal DONE step, random
        candidate ordering every step.
      - L_l2_val on every value token v_j (and <EOS> at the end of each value) via exact
        chunked S2 BCE loss.
    Encodes ALL tool options + ALL unique parameter options + DONE in ONE batched E_opt call.
    """
    pos_ex = pools["pos_train"]
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype

    p_ids_list: list[list[int]] = []
    tool_opt_ids: list[list[int]] = []
    per_ex_suffix_ids: list[list[int]] = []
    # Per example: list of (abs_pos_in_seq, opt_texts_list, labels_list, is_non_done)
    per_ex_menu_specs: list[list[tuple[int, list[str], list[float], bool]]] = []
    # Per example: list of (abs_pos_in_seq, target_tok_id)
    per_ex_val_pairs: list[list[tuple[int, int]]] = []
    all_param_opt_set: set[str] = {DONE_OPT_TEXT}

    for _ in range(batch_size):
        ex = pos_ex[int(py_rng.integers(0, len(pos_ex)))]
        p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
        obj = json.loads(ex["target_json"])
        if not isinstance(obj, dict):
            obj = {}
        items = list(obj.items())
        # Exact random parameter order augmentation every step!
        if len(items) > 1:
            order = py_rng.permutation(len(items)).tolist()
            items = [items[j] for j in order]

        schema_keys = list(ex["param_keys"])
        for k, _ in items:
            if k not in schema_keys:
                schema_keys.append(k)

        tool_name = ex["tool_name"]
        p_ids_list.append(p_ids)
        tool_opt_ids.append(pools["iface_opt_ids"][int(ex["interface_id"])])

        # Offset where JSON suffix begins: after [E(prompt), R_in(e_tool)]
        base_offset = len(p_ids) + 1
        suf_ids: list[int] = list(open_brace_ids)
        menu_specs: list[tuple[int, list[str], list[float], bool]] = []
        val_pairs: list[tuple[int, int]] = []

        filled_keys: set[str] = set()
        n_items = len(items)

        for t_step in range(n_items + 1):
            # Current menu boundary is the LAST token currently in suf_ids (" {" or ", ")
            menu_pos = base_offset + len(suf_ids) - 1
            rem_schema = [k for k in schema_keys if k not in filled_keys]
            if len(rem_schema) > 1:
                rem_schema = [rem_schema[j] for j in py_rng.permutation(len(rem_schema)).tolist()]

            rem_gold = {k for k, _ in items[t_step:]}
            opts = [param_opt_text(tool_name, k) for k in rem_schema] + [DONE_OPT_TEXT]
            for o in opts:
                all_param_opt_set.add(o)

            if rem_gold:
                lbls = [1.0 if k in rem_gold else 0.0 for k in rem_schema] + [0.0]
                menu_specs.append((menu_pos, opts, lbls, True))
            else:
                lbls = [0.0] * len(rem_schema) + [1.0]
                menu_specs.append((menu_pos, opts, lbls, False))

            if t_step < n_items:
                k_cur, v_cur = items[t_step]
                k_ids = key_prefix_ids(tok, k_cur)
                v_ids_with_eos = value_target_ids(tok, v_cur, eos_id, max_val_tokens=96)
                v_in_ids = v_ids_with_eos[:-1]  # Exclude <EOS> from teacher-forced KV stream!

                suf_ids.extend(k_ids)
                # Position at last token of k_ids predicts v_ids_with_eos[0]
                val_start_pos = base_offset + len(suf_ids) - 1
                for j_tok, tgt_tok in enumerate(v_ids_with_eos):
                    val_pairs.append((val_start_pos + j_tok, tgt_tok))
                suf_ids.extend(v_in_ids)
                suf_ids.extend(comma_sep_ids)
                filled_keys.add(k_cur)

        per_ex_suffix_ids.append(suf_ids)
        per_ex_menu_specs.append(menu_specs)
        per_ex_val_pairs.append(val_pairs)

    # Single batched E_opt forward pass for BOTH tool_opt_ids AND all unique param options + DONE
    uniq_param_opts = sorted(all_param_opt_set)
    o_to_u = {o: u for u, o in enumerate(uniq_param_opts)}
    uniq_param_ids = [tok.encode(o, add_special_tokens=False)[:48] for o in uniq_param_opts]

    combined_opt_ids = tool_opt_ids + uniq_param_ids
    combined_e = model.encode_option_texts_ids(combined_opt_ids, eos_id, device)
    e_tools = combined_e[:batch_size]
    uniq_param_e = combined_e[batch_size:]
    r_tools = model.reinject_vec(e_tools)

    # Build ONE padded batch of [E(prompt), R_in(e_tool), E(suf_ids)] and run ONE ctx forward pass
    seqs = []
    for i in range(batch_size):
        e_p = emb_layer(torch.tensor(p_ids_list[i], dtype=torch.long, device=device))
        r_1 = r_tools[i].unsqueeze(0).to(w_dtype)
        e_suf = emb_layer(torch.tensor(per_ex_suffix_ids[i], dtype=torch.long, device=device))
        seqs.append(torch.cat([e_p, r_1, e_suf], dim=0))

    max_len = max(s.shape[0] for s in seqs)
    pad_emb = torch.zeros((batch_size, max_len, model.d), dtype=w_dtype, device=device)
    attn_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        pad_emb[i, : s.shape[0]] = s
        attn_mask[i, : s.shape[0]] = 1

    with model.use_adapter_mode("ctx"):
        h_all = model.hidden_from_embeds(pad_emb, attention_mask=attn_mask)

    # 1) L_l2_menu: per-example weighted mean over all (m+1) menu boundaries (1.5x non-DONE, 1.0x DONE)
    l_menu_ex_sum = torch.zeros((), dtype=torch.float32, device=device)
    n_non_done_steps = 0
    n_done_steps = 0
    for i in range(batch_size):
        ex_loss_num = torch.zeros((), dtype=torch.float32, device=device)
        ex_w_den = 0.0
        for menu_pos, opts, lbls, is_non_done in per_ex_menu_specs[i]:
            q_m = h_all[i, menu_pos : menu_pos + 1]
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
            ex_loss_num = ex_loss_num + w_s * step_l
            ex_w_den += w_s
            if is_non_done:
                n_non_done_steps += 1
            else:
                n_done_steps += 1
        l_menu_ex_sum = l_menu_ex_sum + (ex_loss_num / max(ex_w_den, 1e-6))
    l_l2_menu = l_menu_ex_sum / float(batch_size)

    # 2) L_l2_val: chunked S2 BCE over all value tokens (and per-value <EOS>) across the batch
    h_val_list, y_val_list = [], []
    for i in range(batch_size):
        vp = per_ex_val_pairs[i]
        if vp:
            pos_t = torch.tensor([p for p, _ in vp], dtype=torch.long, device=device)
            y_t = torch.tensor([t for _, t in vp], dtype=torch.long, device=device)
            h_val_list.append(h_all[i, pos_t])
            y_val_list.append(y_t)

    if h_val_list:
        h_flat = torch.cat(h_val_list, dim=0)
        y_flat = torch.cat(y_val_list, dim=0)
        b_flat = model.context_bias(h_flat).float()
        n_tok = h_flat.shape[0]
        val_sum = torch.zeros((), dtype=torch.float32, device=device)
        for s in range(0, n_tok, chunk_size):
            e = min(n_tok, s + chunk_size)
            lg = F.linear(h_flat[s:e], model.w_vocab).float() + b_flat[s:e].unsqueeze(1)
            yc = y_flat[s:e]
            pos_lg = lg.gather(1, yc.unsqueeze(1)).squeeze(1)
            tok_loss = F.softplus(lg).sum(dim=-1) - pos_lg
            val_sum = val_sum + tok_loss.sum()
        l_l2_val = val_sum / float(n_tok)
    else:
        n_tok = 0
        l_l2_val = torch.zeros((), dtype=torch.float32, device=device)

    stats = {
        "n_uniq_param_opts": len(uniq_param_opts),
        "n_non_done_steps": n_non_done_steps,
        "n_done_steps": n_done_steps,
        "n_val_tokens": n_tok,
        "max_seq_len": max_len,
    }
    return l_l2_menu, l_l2_val, stats


@torch.no_grad()
def decode_level2_kv(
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
) -> dict:
    """Strictly append-only incremental KV-cached Level 2 embedded menu decoder.

    Works on BOTH UnifiedLoopS2LM (unmerged) and MergedCtxServer (pure plain nn.Linear).
    Zero [PARAMS: ...] text is ever injected into the prompt.
    """
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    K = len(schema_keys)

    if K == 0:
        return {
            "json_str": "{}",
            "emitted_keys": [],
            "n_l2_hops": 0,
            "n_val_tokens": 0,
            "hit_token_cap": False,
            "l2_order_diff": 0.0,
            "step_margins": [],
        }

    # Pre-stack option bank: [0..K-1] = schema params, [K] = DONE
    e_bank = torch.cat([e_param_opts.float(), e_done.float().unsqueeze(0)], dim=0)  # (K+1, d)
    done_idx = K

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

        for _ in range(min(max_keys, K)):
            if not rem_indices:
                break
            cand_idx = rem_indices + [done_idx]
            e_cand = e_bank[torch.tensor(cand_idx, dtype=torch.long, device=device)].unsqueeze(0)
            lg = model.score_options(q_cut, e_cand)[0].clone()  # (len(rem)+1,)

            if check_l2_order_perm is not None and len(cand_idx) > 1:
                perm = check_l2_order_perm.permutation(len(cand_idx)).tolist()
                lg_perm = model.score_options(q_cut, e_cand[:, perm, :])[0]
                diff = float((lg_perm - lg[perm]).abs().max().item())
                if diff > l2_order_diff:
                    l2_order_diff = diff

            n_l2_hops += 1
            best_param_pos = int(lg[:-1].argmax().item())
            margin_param_minus_done = float((lg[best_param_pos] - lg[-1]).item())
            step_margins.append(margin_param_minus_done)

            lg[-1] = lg[-1] + float(delta_done)
            win_pos = int(lg.argmax().item())
            win_idx = cand_idx[win_pos]
            if win_idx == done_idx:
                break

            win_key = schema_keys[win_idx]
            rem_indices.remove(win_idx)
            emitted_keys.append(win_key)

            # Deterministically append key_prefix_ids -> predicts first value token!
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

            # Greedy decode value tokens via W_vocab until EOS (shared max_new_tokens cap across call)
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
                    # Check whether the token right after budget would have been EOS
                    v_lg = F.linear(h_v, model.w_vocab)
                    if int(v_lg.argmax(dim=-1).item()) != eos_id:
                        hit_token_cap = True

            val_str = tok.decode(val_ids, skip_special_tokens=True).strip()
            filled_parts.append(f"{json.dumps(win_key)}: {val_str}")

            if hit_token_cap or not rem_indices:
                break

            # Append COMMA_SEP_IDS (", ") -> q_cut for next Level 2 menu hop
            pos_c = torch.arange(cur_pos, cur_pos + L_comma, dtype=torch.long, device=device).unsqueeze(0)
            out_c = model.base.model(
                inputs_embeds=comma_emb, position_ids=pos_c, past_key_values=past, use_cache=True
            )
            past = out_c.past_key_values
            q_cut = out_c.last_hidden_state[:, -1, :]
            cur_pos += L_comma

        out_str = "{" + ", ".join(filled_parts) + "}"
        return {
            "json_str": out_str,
            "emitted_keys": emitted_keys,
            "n_l2_hops": n_l2_hops,
            "n_val_tokens": n_val_tokens,
            "hit_token_cap": hit_token_cap,
            "l2_order_diff": l2_order_diff,
            "step_margins": step_margins,
        }
    finally:
        if ctx_cm is not None:
            ctx_cm.__exit__(None, None, None)


@torch.no_grad()
def eval_train_and_level2_probe(
    model: UnifiedLoopS2LM,
    pools: dict,
    tok,
    eos_id: int,
    device: torch.device,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    seed: int = 999,
) -> dict:
    """Strictly train-only routing + Level 2 synthetic key-swap + 32-ex train Level 2 probe (ZERO dev/test)."""
    was_train = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    n_t = pools["n_tools"]
    tool_fam = pools["tool_fam"]
    def_iids = pools["tool_default_iid"]
    def_vecs = model.encode_option_texts_ids(
        [pools["iface_opt_ids"][i] for i in def_iids], eos_id, device, eval_batch_size=128
    ).float()
    b_opt = float(model.opt_head.b_opt.item())

    pos_ex = pools["pos_train"]
    idxs = rng.choice(len(pos_ex), size=128, replace=False)
    pos_vecs = model.encode_option_texts_ids(
        [pools["iface_opt_ids"][int(pos_ex[int(i)]["interface_id"])] for i in idxs],
        eos_id, device, eval_batch_size=128,
    ).float()

    qs = []
    for s in range(0, len(idxs), 32):
        ids = [tok.encode(pos_ex[int(i)]["prompt"], add_special_tokens=False)[-192:] for i in idxs[s : s + 32]]
        qs.append(model.encode_prompt_last_q(ids, eos_id, device).float())
    qs = torch.cat(qs, dim=0)

    lg_pos, lg_max_neg, top1_16, top1_64, del64_pnull = [], [], 0, 0, []
    for k, i in enumerate(idxs):
        tid = int(pos_ex[int(i)]["tool_id"])
        nbrs = list(pools["hard_nbrs"][tid])
        rng.shuffle(nbrs)

        def pick_dist(n_hard, total_dist):
            used_f = {tool_fam[tid]}
            sel = []
            for nb in nbrs:
                if len(sel) >= n_hard:
                    break
                if tool_fam[nb] not in used_f:
                    used_f.add(tool_fam[nb])
                    sel.append(nb)
            for cand in rng.choice(n_t, size=min(n_t, total_dist * 3), replace=False).tolist():
                if len(sel) >= total_dist:
                    break
                if tool_fam[cand] not in used_f:
                    used_f.add(tool_fam[cand])
                    sel.append(cand)
            return sel

        d15 = pick_dist(7, 15)
        l_p = float((pos_vecs[k] @ qs[k]).item()) + b_opt
        l_n15 = (def_vecs[torch.tensor(d15, device=device)] @ qs[k]).cpu().numpy() + b_opt
        lg_pos.append(l_p)
        lg_max_neg.append(float(l_n15.max()))
        top1_16 += int(l_p > float(l_n15.max()))

        d63 = pick_dist(12, 63)
        l_n63 = (def_vecs[torch.tensor(d63, device=device)] @ qs[k]).cpu().numpy() + b_opt
        top1_64 += int(l_p > float(l_n63.max()))
        p_del63 = 1.0 / (1.0 + np.exp(-np.clip(l_n63, -40.0, 40.0)))
        del64_pnull.append(float(np.prod(1.0 - p_del63)))

    # 6-pair synthetic key-swap + 32 train examples Level 2 execution monitor
    e_done = model.encode_option_texts_ids([tok.encode(DONE_OPT_TEXT, add_special_tokens=False)[:48]], eos_id, device)[0]
    n_sw = 0
    for name, desc, q, kA, kB, _ in t12a.SYNTH_SWAP_PROBES:
        oA = f"TOOL: {name} | {desc} | params: {kA}"
        oB = f"TOOL: {name} | {desc} | params: {kB}"
        ep = model.encode_option_texts_ids(
            [
                tok.encode(oA, add_special_tokens=False)[:96],
                tok.encode(oB, add_special_tokens=False)[:96],
                tok.encode(param_opt_text(name, kA), add_special_tokens=False)[:48],
                tok.encode(param_opt_text(name, kB), add_special_tokens=False)[:48],
            ],
            eos_id, device,
        )
        rA, rB = model.reinject_vec(ep[0]), model.reinject_vec(ep[1])
        p_ids = tok.encode(f"USER: {q}\n\nASSISTANT:", add_special_tokens=False)[-192:]
        dA = decode_level2_kv(model, p_ids, rA, ep[2:3], e_done, [kA], tok, eos_id, device, open_brace_ids, comma_sep_ids, max_new_tokens=48)
        dB = decode_level2_kv(model, p_ids, rB, ep[3:4], e_done, [kB], tok, eos_id, device, open_brace_ids, comma_sep_ids, max_new_tokens=48)
        oA_d, oB_d = parse_json_dict(dA["json_str"]), parse_json_dict(dB["json_str"])
        n_sw += int(bool(oA_d and kA in oA_d and oB_d and kB in oB_d and dA["json_str"] != dB["json_str"]))

    # 32 train-split Level 2 execution check
    n_tr_valid = n_tr_exact = 0
    tr_tp = tr_fp = tr_fn = 0
    for k in range(32):
        ex = pos_ex[int(idxs[k])]
        iface = pools["train_ifaces"][int(ex["interface_id"])]
        s_keys = list(iface["param_keys"])
        r_tool = model.reinject_vec(pos_vecs[k])
        e_p = (
            model.encode_option_texts_ids(
                [tok.encode(param_opt_text(ex["tool_name"], kk), add_special_tokens=False)[:48] for kk in s_keys],
                eos_id, device,
            )
            if s_keys
            else torch.empty((0, model.d), dtype=torch.float32, device=device)
        )
        p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
        out = decode_level2_kv(model, p_ids, r_tool, e_p, e_done, s_keys, tok, eos_id, device, open_brace_ids, comma_sep_ids, max_new_tokens=128)
        gold_k = set(json.loads(ex["target_json"]).keys())
        pred_obj = parse_json_dict(out["json_str"])
        if pred_obj is not None:
            n_tr_valid += 1
            pk = set(pred_obj.keys())
            n_tr_exact += int(pk == gold_k)
            tr_tp += len(pk & gold_k)
            tr_fp += len(pk - gold_k)
            tr_fn += len(gold_k - pk)
        else:
            tr_fn += len(gold_k)
    tr_rec = tr_tp / max(1, tr_tp + tr_fn)

    if was_train:
        model.train()
    return {
        "b_opt": b_opt,
        "train_lg_pos": float(np.mean(lg_pos)),
        "train_lg_max_neg": float(np.mean(lg_max_neg)),
        "train_margin": float(np.mean(lg_pos) - np.mean(lg_max_neg)),
        "train_top1_16": top1_16 / len(idxs),
        "train_top1_64": top1_64 / len(idxs),
        "train_del64_pnull_or": float(np.mean(del64_pnull)),
        "l2_synth_swap_6": n_sw,
        "l2_train32_valid": n_tr_valid / 32.0,
        "l2_train32_exact": n_tr_exact / 32.0,
        "l2_train32_recall": tr_rec,
    }


def run_step0_assertions_level2(
    model: UnifiedLoopS2LM,
    pools: dict,
    tok,
    eos_id: int,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    args,
    device: torch.device,
) -> dict:
    """Verify P1_multi warm-start parity, menu permutation invariance (L1 & L2), and strict grad isolation."""
    py_rng = np.random.default_rng(777)

    # 0) P1_multi step-0 exact parity check on WT103 val (128 evenly-strided chunks across full val = 32,768 pos)
    model.eval()
    z_wt = np.load(EXP11B_DIR / "data" / "wikitext103_qwen25.npz")
    wt_val_full = z_wt["val_chunks"].astype(np.int32)
    stride_idx = np.linspace(0, len(wt_val_full) - 1, 128, dtype=int)
    wt_val = torch.from_numpy(wt_val_full[stride_idx])
    nll_sum = 0.0
    ps_sum = 0.0
    n_pos = 0
    with torch.no_grad(), model.use_adapter_mode("ctx"):
        for s in range(0, 128, 4):
            c = wt_val[s : s + 4].to(device=device, dtype=torch.long)
            x, y = c[:, :-1], c[:, 1:]
            q = model.hidden(x)
            b = model.context_bias(q).float()
            B, T, _ = q.shape
            qf = q.reshape(B * T, -1)
            bf = b.reshape(B * T)
            yf = y.reshape(B * T)
            for i in range(0, B * T, 128):
                j = min(B * T, i + 128)
                lg = F.linear(qf[i:j], model.w_vocab).float() + bf[i:j].unsqueeze(1)
                log_py = F.logsigmoid(lg.gather(1, yf[i:j].unsqueeze(1)).squeeze(1)).double()
                p_sum = torch.sigmoid(lg).double().sum(dim=-1)
                nll_sum += float((torch.log(p_sum + 1e-12) - log_py).sum().item())
                ps_sum += float(p_sum.sum().item())
                n_pos += (j - i)
    wt_step0_nll = nll_sum / n_pos
    wt_step0_sp = ps_sum / n_pos
    assert 2.60 <= wt_step0_nll <= 2.95, f"P1_multi warm-start WT103 NLL out of expected band: {wt_step0_nll:.4f}"
    assert 0.95 <= wt_step0_sp <= 1.05, f"P1_multi warm-start E[sum p] out of expected band: {wt_step0_sp:.4f}"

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

    # 1) Verify family-disjointness & 100% T <= C on M=96 batch
    _, menu_iids, _, true_slots, pos_meta = t12a.make_variable_m_tool_batch_aligned(
        pools, tok, py_rng, batch_size=args.tool_menu_batch, menu_size=96
    )
    ifaces = pools["train_ifaces"]
    for row_iids, ts, meta in zip(menu_iids, true_slots, pos_meta):
        fams = [ifaces[i]["family_id"] for i in row_iids]
        assert len(fams) == len(set(fams)), "Same-family collision inside a single menu!"
        if ts >= 0:
            t_keys = set(json.loads(meta["target_json"]).keys())
            c_keys = set(ifaces[row_iids[ts]]["param_keys"])
            assert t_keys <= c_keys, f"Positive slot alignment violation: {t_keys} not <= {c_keys}"

    # 2) Verify Level 1 AND Level 2 menu order invariance
    model.eval()
    with torch.no_grad():
        ex_ids = pools["iface_opt_ids"][:16]
        e_s = model.encode_option_texts_ids(ex_ids, eos_id, device)
        q_s = model.encode_prompt_last_q([tok.encode(pools["pos_train"][0]["prompt"], add_special_tokens=False)[-192:]], eos_id, device)
        s1 = model.score_options(q_s, e_s.unsqueeze(0))[0]
        s2 = model.score_options(q_s, e_s.flip(dims=[0]).unsqueeze(0))[0].flip(dims=[0])
        l1_order_diff = float((s1 - s2).abs().max().item())
        assert l1_order_diff < 1e-5, f"L1 order invariance violated: {l1_order_diff}"

        l2_texts = [param_opt_text("demo_tool", k) for k in ("city", "units", "date", "lang")] + [DONE_OPT_TEXT]
        e_l2 = model.encode_option_texts_ids([tok.encode(x, add_special_tokens=False)[:48] for x in l2_texts], eos_id, device)
        ls1 = model.score_options(q_s, e_l2.unsqueeze(0))[0]
        ls2 = model.score_options(q_s, e_l2.flip(dims=[0]).unsqueeze(0))[0].flip(dims=[0])
        l2_order_diff = float((ls1 - ls2).abs().max().item())
        assert l2_order_diff < 1e-5, f"L2 order invariance violated: {l2_order_diff}"
    model.train()

    # 3) Gradient isolation on L_tool_menu (detach_q=True -> only E_opt layers 18..23 + heads get grads)
    model.zero_grad(set_to_none=True)
    l_tm, n_uniq = t12a.compute_tool_menu_loss_aligned(
        model, pools, tok, eos_id, py_rng, device, batch_size=args.tool_menu_batch, menu_size=96, detach_q=True
    )
    l_tm.backward()
    assert max_grad(lambda n: n == "base.lm_head.weight" or n.endswith("embed_tokens.weight")) == 0.0
    assert max_grad(lambda n: any(f".layers.{i}." in n for i in range(18))) == 0.0
    assert max_grad(lambda n: n.endswith(".lora_A") or n.endswith(".lora_B")) == 0.0

    # 4) Gradient isolation on L_l2_menu with detach_q_menu=True -> E_opt bottom layers 0..17 stay 0.0!
    model.zero_grad(set_to_none=True)
    l_pm_iso, _, _ = compute_level2_losses(
        model, pools, tok, eos_id, py_rng, device, open_brace_ids, comma_sep_ids,
        batch_size=4, non_done_weight=args.non_done_weight, chunk_size=args.chunk_size, detach_q_menu=True,
    )
    l_pm_iso.backward()
    eopt_l0_17_max_grad = max_grad(lambda n: any(f".layers.{i}." in n for i in range(18)))
    assert eopt_l0_17_max_grad == 0.0, f"E_opt bottom layers 0..17 received grad in L2 menu: {eopt_l0_17_max_grad}"
    assert max_grad(lambda n: n == "base.lm_head.weight" or n.endswith("embed_tokens.weight")) == 0.0

    # 5) Full Level 2 gradient flow check (R_in + opt_lora + ctx_lora > 0, W_vocab == 0.0)
    model.zero_grad(set_to_none=True)
    l_pm, l_vg, l2_st = compute_level2_losses(
        model, pools, tok, eos_id, py_rng, device, open_brace_ids, comma_sep_ids,
        batch_size=args.level2_batch, non_done_weight=args.non_done_weight, chunk_size=args.chunk_size,
    )
    (l_pm + l_vg).backward()
    g_rin = norm_grad(lambda n: n.startswith("reinj_adapter."))
    g_opt = norm_grad(lambda n: "opt_lora_" in n)
    g_ctx = norm_grad(lambda n: n.endswith(".lora_A") or n.endswith(".lora_B"))
    w_vocab_max_grad = max_grad(lambda n: n == "base.lm_head.weight" or n.endswith("embed_tokens.weight"))
    assert w_vocab_max_grad == 0.0, f"Frozen W_vocab received grad: {w_vocab_max_grad}"
    assert g_rin > 0.0 and g_opt > 0.0 and g_ctx > 0.0

    model.zero_grad(set_to_none=True)
    info = {
        "p1_step0_wt103_128chunk_nll": round(wt_step0_nll, 4),
        "p1_step0_wt103_128chunk_sum_p": round(wt_step0_sp, 4),
        "l1_menu_order_diff": l1_order_diff,
        "l2_menu_order_diff": l2_order_diff,
        "m96_step0_uniq_ifaces": n_uniq,
        "eopt_l0_17_max_grad": eopt_l0_17_max_grad,
        "w_vocab_max_grad": w_vocab_max_grad,
        "l2_grad_rin": g_rin,
        "l2_grad_opt_lora": g_opt,
        "l2_grad_ctx_lora": g_ctx,
        "l2_step0_batch_stats": l2_st,
        "family_disjoint_verified": True,
        "t_subset_c_verified": True,
    }
    print(
        f"[STEP-0 PASS] P1 WT103(128c) NLL={wt_step0_nll:.4f} E[sum p]={wt_step0_sp:.4f} | "
        f"order_diff(L1={l1_order_diff:.1e}, L2={l2_order_diff:.1e}) | "
        f"grad_iso(W_vocab={w_vocab_max_grad:.1f}, Eopt_L0_17={eopt_l0_17_max_grad:.1f}) | "
        f"L2_grads(R_in={g_rin:.2e}, opt={g_opt:.2e}, ctx={g_ctx:.2e}) | stats={l2_st}"
    )
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="unified_12f_v6_level2")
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

    z_multi = np.load(EXP12A_DIR / "data" / "p1_multi_qwen25.npz")
    domains = [
        torch.from_numpy(z_multi["wt103_chunks"].astype(np.int32)),
        torch.from_numpy(z_multi["ts_chunks"].astype(np.int32)),
        torch.from_numpy(z_multi["code_chunks"].astype(np.int32)),
        torch.from_numpy(z_multi["math_sci_chunks"].astype(np.int32)),
    ]
    gl_data = json.loads((EXP12A_DIR / "data" / "glaive_splits_aligned.json").read_text(encoding="utf-8"))
    st_data = json.loads((EXP12A_DIR / "data" / "steering_splits.json").read_text(encoding="utf-8"))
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
        f"[12f_v6_level2] name={args.name} git={git_info['git_sha_short']} clean={not git_info['git_dirty']} "
        f"warmstart={n_loaded} trainable={pcounts['total_trainable']/1e6:.3f}M | "
        f"l2_batch={args.level2_batch} non_done_w={args.non_done_weight} l2_w=({args.l2_menu_weight},{args.l2_val_weight})"
    )

    step0_info = run_step0_assertions_level2(model, pools, tok, eos_id, open_brace_ids, comma_sep_ids, args, device)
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

    for step in range(start_step, args.steps):
        opt.zero_grad(set_to_none=True)

        # 1) 1.0 * L_tok (4-domain S2 BCE, identical to v5_fork2)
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

        # 2) 1.0 * L_tool_menu (aligned exact interface_id + family-disjoint menus, identical to v5_fork2)
        menu_m = int(py_rng.choice(MENU_SIZES, p=MENU_PROBS))
        l_tm, n_uniq = t12a.compute_tool_menu_loss_aligned(
            model, pools, tok, eos_id, py_rng, device,
            batch_size=args.tool_menu_batch, menu_size=menu_m,
            rank_weight=args.rank_weight, null_hinge_weight=args.null_hinge_weight, augment=True,
        )
        assert torch.isfinite(l_tm), f"Non-finite L_tool_menu at step {step}"
        (1.0 * l_tm).backward()

        # 3) Level 2 Embedded Menu + Value Generation (replaces Fork 2 [PARAMS: ...] hydration!)
        l_pm, l_vg, l2_st = compute_level2_losses(
            model, pools, tok, eos_id, py_rng, device,
            open_brace_ids=open_brace_ids,
            comma_sep_ids=comma_sep_ids,
            batch_size=args.level2_batch,
            non_done_weight=args.non_done_weight,
            chunk_size=args.chunk_size,
        )
        assert torch.isfinite(l_pm) and torch.isfinite(l_vg), f"Non-finite L2 loss at step {step}: {l_pm}, {l_vg}"
        (args.l2_menu_weight * l_pm + args.l2_val_weight * l_vg).backward()

        # 4) 1.0 * L_steer_reinj (identical to v5_fork2)
        l_sr = t12f.compute_steer_reinj_loss_v3(
            model, pools, tok, eos_id, py_rng, device, cued_prob=args.cued_reinj_prob, chunk_size=args.chunk_size
        )
        assert torch.isfinite(l_sr), f"Non-finite L_steer_reinj at step {step}"
        (1.0 * l_sr).backward()

        # 5) 0.5 * L_steer_menu (identical to v5_fork2)
        l_sm = t12f.compute_steer_menu_loss_v3(model, pools, tok, eos_id, py_rng, device)
        assert torch.isfinite(l_sm), f"Non-finite L_steer_menu at step {step}"
        (0.5 * l_sm).backward()

        assert model.w_vocab.grad is None, "Frozen W_vocab received a gradient!"
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt.step()
        sched.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            el = elapsed_prior + (time.time() - t0)
            s_per_step = el / max(1, step + 1)
            vram = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
            print(
                f"step {step:>4}/{args.steps}  M={menu_m:>2}(u={n_uniq:>3})  tok={l_tok_val:.3f}  t_menu={l_tm.item():.3f}  "
                f"l2_m={l_pm.item():.3f}  l2_v={l_vg.item():.3f}  s_reinj={l_sr.item():.3f}  s_menu={l_sm.item():.3f}  "
                f"b_opt={model.opt_head.b_opt.item():.2f}  vram={vram:.0f}MiB  ({el:.0f}s, {s_per_step:.2f}s/step)"
            )

        if args.probe_every > 0 and (step + 1) % args.probe_every == 0 and (step + 1) < args.steps:
            pr = eval_train_and_level2_probe(model, pools, tok, eos_id, device, open_brace_ids, comma_sep_ids)
            pr["step"] = step + 1
            probe_history.append(pr)
            print(
                f"  [PROBE @{step+1}] margin={pr['train_margin']:+.2f} top1(16/64)={pr['train_top1_16']*100:.1f}/{pr['train_top1_64']*100:.1f}% "
                f"del64_pnull={pr['train_del64_pnull_or']:.3f} | L2 swap6={pr['l2_synth_swap_6']}/6 "
                f"tr32(valid/exact/rec)={pr['l2_train32_valid']*100:.0f}/{pr['l2_train32_exact']*100:.0f}/{pr['l2_train32_recall']*100:.0f}%"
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

    final_pr = eval_train_and_level2_probe(model, pools, tok, eos_id, device, open_brace_ids, comma_sep_ids)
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
        },
    }
    torch.save(ckpt, run_dir / "model.pt")
    (run_dir / "train_summary.json").write_text(
        json.dumps({k: v for k, v in ckpt.items() if k != "trainable_state"}, indent=2) + "\n"
    )
    print(
        f"Done {args.name} in {total_s:.1f}s ({total_s/max(1,args.steps):.2f}s/step, peak VRAM {peak_vram:.0f} MiB). "
        f"Final L2 swap6={final_pr['l2_synth_swap_6']}/6 tr32_exact={final_pr['l2_train32_exact']*100:.1f}%. "
        f"Saved {run_dir / 'model.pt'}"
    )


if __name__ == "__main__":
    main()
