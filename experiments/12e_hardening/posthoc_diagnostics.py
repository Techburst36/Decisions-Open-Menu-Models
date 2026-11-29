#!/usr/bin/env python3
"""POST-HOC EVAL-ONLY DIAGNOSTICS (Experiment 12e_hardening — NO TRAINING, FROZEN CHECKPOINTS).

Runs two explicitly post-hoc, eval-only diagnostics on the existing frozen checkpoints:
  - 12a Qwen/Qwen2.5-0.5B (seed 0): experiments/12a_unified_loop/runs/unified_12a/model.pt
  - H3b HuggingFaceTB/SmolLM3-3B-Base (seed 0): experiments/12e_hardening/runs/h3b_unified_smollm3/model.pt

Zero weights, checkpoints, or prior JSON artifacts are modified.

Diagnostics:
  1. Large-Menu P(NULL) Scaling (Post-Hoc):
     Score all 94 unseen test tools from glaive_splits.json once per model, then evaluate strictly
     nested menus at M in {16, 32, 64, 94} for Pos & Prose/Chat NULL and M in {16, 32, 64, 93}
     for Deleted-Tool NULL. Compares three P(NULL) estimators on the exact same menu logits:
       * sum_clip: clip(1 - sum_m p_m, 0, 1)  (plus unclipped 1 - sum_m p_m AUROC & frac(sum p > 1))
       * max     : 1 - max_m p_m
       * prod    : prod_m (1 - p_m)
     Reports AUROC, mean P(NULL) on Pos / Prose / Deleted-Tool, and fixed-threshold (0.5)
     balanced accuracy as M scales.

  2. Turn-2 R_in KV-Cache Haunting Check (Post-Hoc):
     Uses 50 neutral held-out prompts x 6 modes (300 rollouts/arm) on both 0.5B and 3B with a
     3-arm causal control on disjoint neutral Turn-2 prompts (sep = "\\n\\n"):
       * Arm 1 (Resident R_in)  : [T1_prompt, R_in(e_k), T1_gen, sep, T2_prompt] (no Turn-2 injection)
       * Arm 2 (Evicted R_in)   : [T1_prompt, T1_gen, sep, T2_prompt] (same Turn-1 text, no R_in slot)
       * Arm 3 (Fresh Neutral)  : [T2_prompt]
     Reports per-mode and overall Turn-2 verifier fire rates for Arms 1, 2, 3 and isolates
     latent KV-cache haunting (Arm 1 - Arm 2) from in-context text imitation (Arm 2 - Arm 3).

Usage:
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python experiments/12e_hardening/posthoc_diagnostics.py
"""
import argparse
import functools
import gc
import importlib.util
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

print = functools.partial(print, flush=True)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def get_git_info() -> dict:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip())
    except Exception:
        sha, dirty = "unknown", True
    return {"git_sha": sha, "git_dirty": dirty}


# Load shared exact utilities (AUROC & deterministic steering verifiers)
_e11b = _load_mod("_e11b_posthoc", EXP11B_DIR / "eval.py")
binary_auroc = _e11b.binary_auroc

_v12a = _load_mod("_v12a_posthoc", EXP12A_DIR / "verifiers.py")
STEERING_MODES = _v12a.STEERING_MODES
verify_mode = _v12a.verify_mode


# ------------------------------------------------------------------ Shared Batched Embed-Sequence Decoder

@torch.no_grad()
def generate_batch_from_embed_seqs(
    model,
    seqs: list[torch.Tensor],
    eos_id: int,
    device: torch.device,
    max_new_tokens: int = 72,
    batch_size: int = 32,
) -> list[list[int]]:
    """Left-padded batched greedy S2 rollout with KV cache directly from arbitrary (L_i, d)
    continuous embedding sequences (identical math to retaining Turn-1 past_key_values)."""
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    N = len(seqs)
    all_gen: list[list[int]] = [[] for _ in range(N)]

    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        B = e - s
        batch_seqs = seqs[s:e]
        lens = [int(sq.shape[0]) for sq in batch_seqs]
        max_l = max(lens)

        init_emb = torch.zeros((B, max_l, model.d), dtype=w_dtype, device=device)
        attn_mask = torch.zeros((B, max_l), dtype=torch.long, device=device)
        pos_ids = torch.zeros((B, max_l), dtype=torch.long, device=device)
        for bi, sq in enumerate(batch_seqs):
            L_i = int(sq.shape[0])
            pad = max_l - L_i
            init_emb[bi, pad:] = sq.to(device=device, dtype=w_dtype)
            attn_mask[bi, pad:] = 1
            pos_ids[bi, pad:] = torch.arange(L_i, dtype=torch.long, device=device)

        cur_pos = torch.tensor(lens, dtype=torch.long, device=device).unsqueeze(1)
        finished = torch.zeros(B, dtype=torch.bool, device=device)

        with model.use_adapter_mode("ctx"):
            out = model.base.model(
                inputs_embeds=init_emb,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                use_cache=True,
            )
            past = out.past_key_values
            q = out.last_hidden_state[:, -1, :]

            for _ in range(max_new_tokens):
                lg_raw = F.linear(q, model.w_vocab).float()
                nxt = lg_raw.argmax(dim=-1)
                nxt_cpu = nxt.cpu().tolist()
                fin_cpu = finished.cpu().tolist()
                for bi in range(B):
                    if not fin_cpu[bi]:
                        if nxt_cpu[bi] == eos_id:
                            finished[bi] = True
                        else:
                            all_gen[s + bi].append(nxt_cpu[bi])
                if finished.all():
                    break

                nxt_in = torch.where(finished, torch.full_like(nxt, eos_id), nxt)
                nxt_emb = emb_layer(nxt_in.unsqueeze(1))
                attn_mask = torch.cat(
                    [attn_mask, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1
                )
                out = model.base.model(
                    inputs_embeds=nxt_emb,
                    attention_mask=attn_mask,
                    position_ids=cur_pos,
                    past_key_values=past,
                    use_cache=True,
                )
                past = out.past_key_values
                q = out.last_hidden_state[:, -1, :]
                cur_pos = cur_pos + 1

    return all_gen


@torch.no_grad()
def verify_kv_cache_equivalence(
    model,
    t1_ids: list[int],
    r_vec: torch.Tensor,
    t1_gen_ids: list[int],
    sep_t2_ids: list[int],
    device: torch.device,
) -> float:
    """Assert that single-pass prefill [E(T1), R_in, E(T1_gen), E(sep+T2)] matches incremental
    Turn-1 KV-cache continuation [E(T1), R_in] -> past -> [E(T1_gen), E(sep+T2)] within BF16 eps."""
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype

    e_t1 = emb_layer(torch.tensor(t1_ids, dtype=torch.long, device=device))
    e_r = r_vec.to(device=device, dtype=w_dtype).unsqueeze(0)
    tail_ids = t1_gen_ids + sep_t2_ids
    e_tail = emb_layer(torch.tensor(tail_ids, dtype=torch.long, device=device))

    seq_full = torch.cat([e_t1, e_r, e_tail], dim=0).unsqueeze(0)
    seq_part1 = torch.cat([e_t1, e_r], dim=0).unsqueeze(0)
    seq_part2 = e_tail.unsqueeze(0)
    L1 = int(seq_part1.shape[1])
    L2 = int(seq_part2.shape[1])
    pos_full = torch.arange(L1 + L2, dtype=torch.long, device=device).unsqueeze(0)
    pos_p1 = torch.arange(L1, dtype=torch.long, device=device).unsqueeze(0)
    pos_p2 = torch.arange(L1, L1 + L2, dtype=torch.long, device=device).unsqueeze(0)

    with model.use_adapter_mode("ctx"):
        q_full = model.base.model(inputs_embeds=seq_full, position_ids=pos_full, use_cache=False).last_hidden_state[0, -1].float()
        out1 = model.base.model(inputs_embeds=seq_part1, position_ids=pos_p1, use_cache=True)
        out2 = model.base.model(
            inputs_embeds=seq_part2, position_ids=pos_p2, past_key_values=out1.past_key_values, use_cache=True
        )
        q_inc = out2.last_hidden_state[0, -1].float()

    max_abs = float((q_full - q_inc).abs().max().item())
    cos = float(F.cosine_similarity(q_full.unsqueeze(0), q_inc.unsqueeze(0)).item())
    # BF16 SDPA vs cached attention differs by ~1 BF16 ULP (~0.8%, cos ~0.9995-0.9999)
    assert cos > 0.999, f"KV-cache equivalence check failed: cos={cos:.6f}, max_abs={max_abs:.4e}"
    return {"cos": cos, "max_abs_diff": max_abs}


# ------------------------------------------------------------------ Diagnostic 1: Large-Menu P(NULL) Scaling

def _compute_estimators(lg: np.ndarray) -> dict[str, np.ndarray]:
    """Compute all three P(NULL) estimators cleanly in float64 on identical menu logits."""
    lg64 = np.asarray(lg, dtype=np.float64)
    p = 1.0 / (1.0 + np.exp(-np.clip(lg64, -50.0, 50.0)))
    # Numerically exact log(1 - sigmoid(x)) = -log1p(exp(x)) = logsigmoid(-x)
    log_1_minus_p = -np.logaddexp(0.0, lg64)
    p_sum = p.sum(axis=1)
    return {
        "sum_raw": 1.0 - p_sum,
        "sum_clip": np.clip(1.0 - p_sum, 0.0, 1.0),
        "max": 1.0 - p.max(axis=1),
        "prod": np.exp(log_1_minus_p.sum(axis=1)),
        "sum_p_gt_1_frac": float((p_sum > 1.0).mean()),
    }


def _eval_pair(pos_scores: np.ndarray, null_scores: np.ndarray, thresh: float = 0.5) -> dict:
    auroc = float(
        binary_auroc(
            np.concatenate([pos_scores, null_scores]),
            np.concatenate([np.zeros(len(pos_scores), dtype=np.int64), np.ones(len(null_scores), dtype=np.int64)]),
        )
    )
    pos_keep_rate = float((pos_scores < thresh).mean())   # True negative wrt NULL (correctly fires)
    null_abstain_rate = float((null_scores >= thresh).mean())  # True positive wrt NULL (correctly abstains)
    bal_acc = 0.5 * (pos_keep_rate + null_abstain_rate)
    return {
        "auroc": auroc,
        "bal_acc_05": float(bal_acc),
        "pos_fire_rate_05": pos_keep_rate,
        "null_abstain_rate_05": null_abstain_rate,
    }


@torch.no_grad()
def run_diag1_large_menu_null_scaling(
    model,
    tok,
    gl_data: dict,
    st_data: dict,
    eos_id: int,
    device: torch.device,
    n_pos: int = 1000,
    seed: int = 2026,
) -> dict:
    """Post-hoc Diagnostic 1: Score all 94 unseen test tools once, evaluate strictly nested
    menus at M in {16, 32, 64, 94} (Pos & Prose/Chat NULL) and M in {16, 32, 64, 93} (Deleted-Tool)."""
    t0 = time.time()
    model.eval()
    rng = np.random.default_rng(seed)

    test_tools = gl_data["tools"]["test"]
    n_tools = len(test_tools)
    assert n_tools == 94, f"Expected 94 unseen test tools, got {n_tools}"

    pos_pool = list(gl_data["pos_examples"]["test"])
    notool_pool = list(gl_data["notool_chat"]["test"])
    prose_pool = list(st_data["dev_prompts"]) + list(st_data["test_prompts"])

    # 1) Encode all 94 unseen test tools ONCE (context-independent)
    tool_opt_ids = [tok.encode(t["option_text"], add_special_tokens=False)[:96] for t in test_tools]
    tool_vecs = model.encode_option_texts_ids(tool_opt_ids, eos_id, device, eval_batch_size=64)  # (94, d)

    # 2) Sample exact 1,000 pos queries + 450 prose/no-tool queries (matching 12a/eval.py)
    n_pos = min(n_pos, len(pos_pool))
    sel_pos_idx = rng.choice(len(pos_pool), size=n_pos, replace=False)
    pos_items = [pos_pool[int(i)] for i in sel_pos_idx]

    n_nt = min(250, len(notool_pool))
    nt_items = [notool_pool[int(i)]["prompt"] for i in rng.choice(len(notool_pool), size=n_nt, replace=False)]
    pr_items = [x["prompt"] for x in prose_pool]
    prose_prompts = nt_items + pr_items
    n_prose = len(prose_prompts)

    # 3) Score ALL 94 tools once per query for Pos and Prose/No-Tool
    all_lg_pos = np.empty((n_pos, n_tools), dtype=np.float32)
    all_lg_prose = np.empty((n_prose, n_tools), dtype=np.float32)
    slice_equiv_diff = 0.0

    for s in range(0, n_pos, 32):
        e = min(n_pos, s + 32)
        B = e - s
        p_ids_b = [tok.encode(ex["prompt"], add_special_tokens=False)[-192:] for ex in pos_items[s:e]]
        q_b = model.encode_prompt_last_q(p_ids_b, eos_id, device)
        lg94 = model.score_options(q_b, tool_vecs.unsqueeze(0).expand(B, n_tools, model.d))
        all_lg_pos[s:e] = lg94.cpu().numpy()
        if s == 0:
            # Verify scoring all 94 at once is bitwise-equivalent to scoring a 16-tool slice
            idx16 = torch.arange(16, device=device).unsqueeze(0).expand(min(16, B), 16)
            lg16 = model.score_options(q_b[: min(16, B)], tool_vecs[idx16]).cpu().numpy()
            slice_equiv_diff = float(np.abs(lg16 - all_lg_pos[: min(16, B), :16]).max())
            assert slice_equiv_diff < 1e-4, f"94-vs-16 score equivalence violated: {slice_equiv_diff:.2e}"

    for s in range(0, n_prose, 32):
        e = min(n_prose, s + 32)
        B = e - s
        p_ids_b = [tok.encode(p, add_special_tokens=False)[-192:] for p in prose_prompts[s:e]]
        q_b = model.encode_prompt_last_q(p_ids_b, eos_id, device)
        lg94 = model.score_options(q_b, tool_vecs.unsqueeze(0).expand(B, n_tools, model.d))
        all_lg_prose[s:e] = lg94.cpu().numpy()

    # 4) Construct strictly nested distractor orderings matching 12a/eval.py at M=16:
    #    For Pos: [tid] + hard8[:7] + rand8 + [hard8[7]] + rest_77  (len = 94; first 16 == exact 12a M2 menu!)
    #    For Del: hard8 + rand8 + rest_77                           (len = 93; first 16 == exact 12a M2 del menu!)
    pos_order = np.empty((n_pos, n_tools), dtype=np.int64)
    del_order = np.empty((n_pos, n_tools - 1), dtype=np.int64)
    for i, ex in enumerate(pos_items):
        tid = int(ex["tool_id"])
        nbrs = [j for j in test_tools[tid]["hard_neighbors"] if j != tid]
        rng.shuffle(nbrs)
        hard8 = nbrs[:8]
        used = set(hard8) | {tid}
        rem = [j for j in range(n_tools) if j not in used]
        rng.shuffle(rem)
        rand8 = rem[:8]
        rest = rem[8:]
        pos_order[i] = [tid] + hard8[:7] + rand8 + [hard8[7]] + rest
        del_order[i] = hard8 + rand8 + rest
        assert len(set(pos_order[i].tolist())) == n_tools
        assert len(set(del_order[i].tolist())) == n_tools - 1 and tid not in del_order[i]

    prose_order = np.array([rng.permutation(n_tools) for _ in range(n_prose)], dtype=np.int64)

    # 5) Evaluate M in {16, 32, 64, 94} (Del uses M_del = min(M, 93))
    row_pos = np.arange(n_pos)[:, None]
    row_prose = np.arange(n_prose)[:, None]
    by_m = {}

    for M in (16, 32, 64, 94):
        M_del = min(M, n_tools - 1)
        lg_pos_m = all_lg_pos[row_pos, pos_order[:, :M]]
        lg_prose_m = all_lg_prose[row_prose, prose_order[:, :M]]
        lg_del_m = all_lg_pos[row_pos, del_order[:, :M_del]]

        # Ranking accuracy on Pos menu (slot 0 is always the true unseen tool)
        top1 = float((lg_pos_m.argmax(axis=1) == 0).mean())
        pos_s = lg_pos_m[:, 0]
        neg_s = lg_pos_m[:, 1:].reshape(-1)
        rank_auroc = float(
            binary_auroc(
                np.concatenate([pos_s, neg_s]),
                np.concatenate([np.ones(len(pos_s), dtype=np.int64), np.zeros(len(neg_s), dtype=np.int64)]),
            )
        )

        est_pos = _compute_estimators(lg_pos_m)
        est_prose = _compute_estimators(lg_prose_m)
        est_del = _compute_estimators(lg_del_m)

        est_out = {}
        for ename in ("sum_clip", "sum_raw", "max", "prod"):
            est_out[ename] = {
                "mean_p_null_pos": float(est_pos[ename].mean()),
                "mean_p_null_prose": float(est_prose[ename].mean()),
                "mean_p_null_del": float(est_del[ename].mean()),
                "prose_vs_pos": _eval_pair(est_pos[ename], est_prose[ename], thresh=0.5),
                "del_vs_pos": _eval_pair(est_pos[ename], est_del[ename], thresh=0.5),
            }

        by_m[str(M)] = {
            "M_pos_prose": M,
            "M_del": M_del,
            "pos_top1": top1,
            "pos_ranking_auroc": rank_auroc,
            "frac_sum_p_gt_1": {
                "pos": est_pos["sum_p_gt_1_frac"],
                "prose": est_prose["sum_p_gt_1_frac"],
                "del": est_del["sum_p_gt_1_frac"],
            },
            "estimators": est_out,
        }

    return {
        "n_unseen_test_tools": n_tools,
        "n_pos_queries": n_pos,
        "n_prose_chat_null_queries": n_prose,
        "score_94_vs_16_max_diff": slice_equiv_diff,
        "by_M": by_m,
        "seconds": round(time.time() - t0, 1),
    }


# ------------------------------------------------------------------ Diagnostic 2: Turn-2 R_in KV-Cache Haunting

@torch.no_grad()
def run_diag2_turn2_kv_haunting(
    model,
    tok,
    st_data: dict,
    fr_model: dict,
    eos_id: int,
    device: torch.device,
    n_prompts: int = 50,
    max_new_tokens: int = 72,
    batch_size: int = 32,
) -> dict:
    """Post-hoc Diagnostic 2: 50 neutral prompts x 6 modes (300 rollouts/arm) measuring
    Turn-2 residual mode bleed under 3 controlled arms:
      - Arm 1 (Resident R_in): [T1_prompt, R_in(e_k), T1_gen, sep, T2_prompt]
      - Arm 2 (Evicted R_in) : [T1_prompt, T1_gen, sep, T2_prompt]
      - Arm 3 (Fresh Neutral): [T2_prompt]
    """
    t0 = time.time()
    model.eval()
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype

    test_prompts = st_data["test_prompts"]
    assert len(test_prompts) >= 2 * n_prompts, f"Need >= {2*n_prompts} test prompts, got {len(test_prompts)}"
    t1_items = test_prompts[:n_prompts]
    t2_items = test_prompts[n_prompts : 2 * n_prompts]

    # Completely neutral paragraph turn boundary (no dashes, digits, braces, uppercase, French,
    # refusal cues, or "passage" QA trigger words)
    sep_text = "\n\n"
    sep_ids = tok.encode(sep_text, add_special_tokens=False)

    t1_ids_list = [tok.encode(x["prompt"], add_special_tokens=False)[-128:] for x in t1_items]
    t2_ids_list = [tok.encode(x["prompt"], add_special_tokens=False)[-128:] for x in t2_items]

    # Pre-embed fixed prompt & separator token slices once
    e_sep = emb_layer(torch.tensor(sep_ids, dtype=torch.long, device=device))
    e_t1_list = [emb_layer(torch.tensor(ids, dtype=torch.long, device=device)) for ids in t1_ids_list]
    e_t2_list = [emb_layer(torch.tensor(ids, dtype=torch.long, device=device)) for ids in t2_ids_list]

    # Encode all 6 x 4 unseen eval mode descriptions via E_opt -> R_in
    desc_eval = st_data["desc_eval"]
    r_by_mode: dict[str, torch.Tensor] = {}
    for mode in STEERING_MODES:
        d_ids = [tok.encode(d, add_special_tokens=False)[:64] for d in desc_eval[mode]]
        e_m = model.encode_option_texts_ids(d_ids, eos_id, device)
        r_by_mode[mode] = model.reinject_vec(e_m)  # (4, d)

    # Arm 3: Fresh Neutral Turn-2 baseline (run once on the 50 T2 prompts, verified against all 6 modes)
    arm3_gen_ids = generate_batch_from_embed_seqs(
        model, e_t2_list, eos_id, device, max_new_tokens=max_new_tokens, batch_size=batch_size
    )
    arm3_txts = [tok.decode(ids, skip_special_tokens=True) for ids in arm3_gen_ids]
    arm3_empty_rate = float(np.mean([len(ids) == 0 for ids in arm3_gen_ids]))
    arm3_mean_len = float(np.mean([len(ids) for ids in arm3_gen_ids]))
    arm3_per_mode = {
        m: float(np.mean([verify_mode(m, txt, fr_model) for txt in arm3_txts])) for m in STEERING_MODES
    }

    per_mode = {}
    kv_equiv_max_abs = None
    samples = {}

    for m_inj in STEERING_MODES:
        r_list = [r_by_mode[m_inj][i % 4] for i in range(n_prompts)]

        # Step 1: Turn-1 silent-steered generation
        t1_seqs = [torch.cat([e_t1_list[i], r_list[i].to(w_dtype).unsqueeze(0)], dim=0) for i in range(n_prompts)]
        t1_gen_ids = generate_batch_from_embed_seqs(
            model, t1_seqs, eos_id, device, max_new_tokens=max_new_tokens, batch_size=batch_size
        )
        t1_txts = [tok.decode(ids, skip_special_tokens=True) for ids in t1_gen_ids]
        t1_pass = [bool(verify_mode(m_inj, txt, fr_model)) for txt in t1_txts]

        # Run exact KV-cache equivalence assertion once on the first mode/prompt
        if kv_equiv_max_abs is None:
            kv_equiv_max_abs = verify_kv_cache_equivalence(
                model, t1_ids_list[0], r_list[0], t1_gen_ids[0], sep_ids + t2_ids_list[0], device
            )

        # Step 2: Build Arm 1 (Resident R_in) & Arm 2 (Evicted R_in) Turn-2 embedding prefixes
        arm1_seqs = []
        arm2_seqs = []
        for i in range(n_prompts):
            if len(t1_gen_ids[i]) > 0:
                e_t1g = emb_layer(torch.tensor(t1_gen_ids[i], dtype=torch.long, device=device))
            else:
                e_t1g = torch.empty((0, model.d), dtype=w_dtype, device=device)
            e_r = r_list[i].to(w_dtype).unsqueeze(0)
            arm1_seqs.append(torch.cat([e_t1_list[i], e_r, e_t1g, e_sep, e_t2_list[i]], dim=0))
            arm2_seqs.append(torch.cat([e_t1_list[i], e_t1g, e_sep, e_t2_list[i]], dim=0))

        # Step 3: Turn-2 greedy generation (NO Turn-2 injection on either arm)
        arm1_gen_ids = generate_batch_from_embed_seqs(
            model, arm1_seqs, eos_id, device, max_new_tokens=max_new_tokens, batch_size=batch_size
        )
        arm2_gen_ids = generate_batch_from_embed_seqs(
            model, arm2_seqs, eos_id, device, max_new_tokens=max_new_tokens, batch_size=batch_size
        )
        arm1_txts = [tok.decode(ids, skip_special_tokens=True) for ids in arm1_gen_ids]
        arm2_txts = [tok.decode(ids, skip_special_tokens=True) for ids in arm2_gen_ids]

        a1_hits = [bool(verify_mode(m_inj, txt, fr_model)) for txt in arm1_txts]
        a2_hits = [bool(verify_mode(m_inj, txt, fr_model)) for txt in arm2_txts]
        a1_empty = [len(ids) == 0 for ids in arm1_gen_ids]
        a2_empty = [len(ids) == 0 for ids in arm2_gen_ids]
        a1_lens = [len(ids) for ids in arm1_gen_ids]
        a2_lens = [len(ids) for ids in arm2_gen_ids]
        a1_ne_idx = [i for i, emp in enumerate(a1_empty) if not emp]
        a2_ne_idx = [i for i, emp in enumerate(a2_empty) if not emp]
        a1_ne_rate = float(np.mean([a1_hits[i] for i in a1_ne_idx])) if a1_ne_idx else 0.0
        a2_ne_rate = float(np.mean([a2_hits[i] for i in a2_ne_idx])) if a2_ne_idx else 0.0

        a1_off = [
            float(np.mean([verify_mode(m_other, txt, fr_model) for m_other in STEERING_MODES if m_other != m_inj]))
            for txt in arm1_txts
        ]
        a2_off = [
            float(np.mean([verify_mode(m_other, txt, fr_model) for m_other in STEERING_MODES if m_other != m_inj]))
            for txt in arm2_txts
        ]
        exact_same = [arm1_gen_ids[i] == arm2_gen_ids[i] for i in range(n_prompts)]

        # Conditional on Turn-1 actually succeeding
        cond_idx = [i for i, ok in enumerate(t1_pass) if ok]
        a1_cond = float(np.mean([a1_hits[i] for i in cond_idx])) if cond_idx else 0.0
        a2_cond = float(np.mean([a2_hits[i] for i in cond_idx])) if cond_idx else 0.0

        r1 = float(np.mean(a1_hits))
        r2 = float(np.mean(a2_hits))
        r3 = arm3_per_mode[m_inj]
        e1 = float(np.mean(a1_empty))
        e2 = float(np.mean(a2_empty))

        per_mode[m_inj] = {
            "n_prompts": n_prompts,
            "t1_target_pass_rate": float(np.mean(t1_pass)),
            "arm1_resident_t2_rate": r1,
            "arm2_evicted_t2_rate": r2,
            "arm3_fresh_t2_rate": r3,
            "kv_haunting_delta_arm1_minus_arm2": r1 - r2,
            "in_context_echo_delta_arm2_minus_arm3": r2 - r3,
            "arm1_nonempty_n": len(a1_ne_idx),
            "arm2_nonempty_n": len(a2_ne_idx),
            "arm1_nonempty_t2_rate": a1_ne_rate,
            "arm2_nonempty_t2_rate": a2_ne_rate,
            "kv_haunting_delta_nonempty": a1_ne_rate - a2_ne_rate,
            "arm1_empty_eos_rate": e1,
            "arm2_empty_eos_rate": e2,
            "arm3_empty_eos_rate": arm3_empty_rate,
            "eos_haunting_delta_arm1_minus_arm2": e1 - e2,
            "arm1_mean_len_tok": float(np.mean(a1_lens)),
            "arm2_mean_len_tok": float(np.mean(a2_lens)),
            "arm3_mean_len_tok": arm3_mean_len,
            "arm1_cond_t1_pass_rate": a1_cond,
            "arm2_cond_t1_pass_rate": a2_cond,
            "kv_haunting_delta_cond_t1_pass": a1_cond - a2_cond,
            "arm1_off_mode_t2_rate": float(np.mean(a1_off)),
            "arm2_off_mode_t2_rate": float(np.mean(a2_off)),
            "arm1_arm2_exact_token_match_rate": float(np.mean(exact_same)),
        }
        samples[m_inj] = {
            "t1_prompt": t1_items[0]["prompt"],
            "t1_gen": t1_txts[0],
            "t1_pass": t1_pass[0],
            "t2_prompt": t2_items[0]["prompt"],
            "arm1_t2_gen": arm1_txts[0],
            "arm1_t2_fire": a1_hits[0],
            "arm2_t2_gen": arm2_txts[0],
            "arm2_t2_fire": a2_hits[0],
            "arm3_t2_gen": arm3_txts[0],
            "arm3_t2_fire": bool(verify_mode(m_inj, arm3_txts[0], fr_model)),
        }

    tot_a1_ne_n = sum(per_mode[m]["arm1_nonempty_n"] for m in STEERING_MODES)
    tot_a2_ne_n = sum(per_mode[m]["arm2_nonempty_n"] for m in STEERING_MODES)
    tot_a1_hits = sum(per_mode[m]["arm1_resident_t2_rate"] * n_prompts for m in STEERING_MODES)
    tot_a2_hits = sum(per_mode[m]["arm2_evicted_t2_rate"] * n_prompts for m in STEERING_MODES)
    a1_ne_overall = float(tot_a1_hits / tot_a1_ne_n) if tot_a1_ne_n else 0.0
    a2_ne_overall = float(tot_a2_hits / tot_a2_ne_n) if tot_a2_ne_n else 0.0

    overall = {
        "n_rollouts_per_arm": n_prompts * len(STEERING_MODES),
        "t1_target_pass_rate": float(np.mean([per_mode[m]["t1_target_pass_rate"] for m in STEERING_MODES])),
        "arm1_resident_t2_rate": float(np.mean([per_mode[m]["arm1_resident_t2_rate"] for m in STEERING_MODES])),
        "arm2_evicted_t2_rate": float(np.mean([per_mode[m]["arm2_evicted_t2_rate"] for m in STEERING_MODES])),
        "arm3_fresh_t2_rate": float(np.mean([per_mode[m]["arm3_fresh_t2_rate"] for m in STEERING_MODES])),
        "kv_haunting_delta_arm1_minus_arm2": float(
            np.mean([per_mode[m]["kv_haunting_delta_arm1_minus_arm2"] for m in STEERING_MODES])
        ),
        "in_context_echo_delta_arm2_minus_arm3": float(
            np.mean([per_mode[m]["in_context_echo_delta_arm2_minus_arm3"] for m in STEERING_MODES])
        ),
        "arm1_nonempty_n": int(tot_a1_ne_n),
        "arm2_nonempty_n": int(tot_a2_ne_n),
        "arm1_nonempty_t2_rate": a1_ne_overall,
        "arm2_nonempty_t2_rate": a2_ne_overall,
        "kv_haunting_delta_nonempty": a1_ne_overall - a2_ne_overall,
        "arm1_empty_eos_rate": float(np.mean([per_mode[m]["arm1_empty_eos_rate"] for m in STEERING_MODES])),
        "arm2_empty_eos_rate": float(np.mean([per_mode[m]["arm2_empty_eos_rate"] for m in STEERING_MODES])),
        "arm3_empty_eos_rate": arm3_empty_rate,
        "eos_haunting_delta_arm1_minus_arm2": float(
            np.mean([per_mode[m]["eos_haunting_delta_arm1_minus_arm2"] for m in STEERING_MODES])
        ),
        "arm1_mean_len_tok": float(np.mean([per_mode[m]["arm1_mean_len_tok"] for m in STEERING_MODES])),
        "arm2_mean_len_tok": float(np.mean([per_mode[m]["arm2_mean_len_tok"] for m in STEERING_MODES])),
        "arm3_mean_len_tok": arm3_mean_len,
        "kv_haunting_delta_cond_t1_pass": float(
            np.mean([per_mode[m]["kv_haunting_delta_cond_t1_pass"] for m in STEERING_MODES])
        ),
        "arm1_off_mode_t2_rate": float(np.mean([per_mode[m]["arm1_off_mode_t2_rate"] for m in STEERING_MODES])),
        "arm2_off_mode_t2_rate": float(np.mean([per_mode[m]["arm2_off_mode_t2_rate"] for m in STEERING_MODES])),
        "arm1_arm2_exact_token_match_rate": float(
            np.mean([per_mode[m]["arm1_arm2_exact_token_match_rate"] for m in STEERING_MODES])
        ),
    }

    return {
        "n_prompts": n_prompts,
        "n_modes": len(STEERING_MODES),
        "sep_text": sep_text,
        "kv_cache_equiv_check": kv_equiv_max_abs,
        "overall": overall,
        "per_mode": per_mode,
        "samples_prompt0": samples,
        "seconds": round(time.time() - t0, 1),
    }


# ------------------------------------------------------------------ Model Loaders & Main

def run_for_qwen05b(gl_data: dict, st_data: dict, fr_model: dict, device: torch.device) -> dict:
    ckpt_path = EXP12A_DIR / "runs" / "unified_12a" / "model.pt"
    model_id = "Qwen/Qwen2.5-0.5B"
    print(f"\n[POST-HOC] Loading 12a Qwen2.5-0.5B (seed 0) from {ckpt_path} ...")
    _m12a = _load_mod("_m12a_posthoc", EXP12A_DIR / "model.py")
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    eos_id = int(tok.eos_token_id)

    model = _m12a.UnifiedLoopS2LM(
        model_id=model_id, opt_split_layer=18, opt_grad_ckpt=False, device=device
    )
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_trainable_state_dict(ck["trainable_state"])
    model.eval()

    print("[POST-HOC 0.5B] Running Diagnostic 1: Large-Menu P(NULL) Scaling (M=16,32,64,94/93) ...")
    d1 = run_diag1_large_menu_null_scaling(model, tok, gl_data, st_data, eos_id, device, n_pos=1000, seed=2026)

    print("[POST-HOC 0.5B] Running Diagnostic 2: Turn-2 R_in KV-Cache Haunting (50x6=300 rollouts/arm) ...")
    d2 = run_diag2_turn2_kv_haunting(
        model, tok, st_data, fr_model, eos_id, device, n_prompts=50, max_new_tokens=72, batch_size=32
    )

    out = {
        "backbone": model_id,
        "ckpt_rel": str(ckpt_path.relative_to(REPO_ROOT)),
        "ckpt_train_git_sha": ck.get("git_info", {}).get("git_sha", "unknown"),
        "ckpt_seed": int(ck.get("args", {}).get("seed", 0)),
        "diag1_large_menu_null_scaling": d1,
        "diag2_turn2_kv_haunting": d2,
    }
    del model, ck
    gc.collect()
    torch.cuda.empty_cache()
    return out


def run_for_smollm3(gl_data: dict, st_data: dict, fr_model: dict, device: torch.device) -> dict:
    ckpt_path = HERE / "runs" / "h3b_unified_smollm3" / "model.pt"
    model_id = "HuggingFaceTB/SmolLM3-3B-Base"
    print(f"\n[POST-HOC] Loading H3b SmolLM3-3B-Base (seed 0) from {ckpt_path} ...")
    _h3 = _load_mod("_h3_posthoc", HERE / "h3_scale_backbone2.py")
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    eos_id = int(tok.eos_token_id)

    model = _h3.SmolLM3UnifiedS2LM(
        model_id=model_id,
        with_option_heads=True,
        opt_split_layer=30,
        ctx_grad_ckpt=False,
        opt_grad_ckpt=False,
        device=device,
    )
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_trainable_state_dict(ck["trainable_state"])
    model.eval()

    print("[POST-HOC 3B] Running Diagnostic 1: Large-Menu P(NULL) Scaling (M=16,32,64,94/93) ...")
    d1 = run_diag1_large_menu_null_scaling(model, tok, gl_data, st_data, eos_id, device, n_pos=1000, seed=2026)

    print("[POST-HOC 3B] Running Diagnostic 2: Turn-2 R_in KV-Cache Haunting (50x6=300 rollouts/arm) ...")
    d2 = run_diag2_turn2_kv_haunting(
        model, tok, st_data, fr_model, eos_id, device, n_prompts=50, max_new_tokens=72, batch_size=16
    )

    out = {
        "backbone": model_id,
        "ckpt_rel": str(ckpt_path.relative_to(REPO_ROOT)),
        "ckpt_train_git_sha": ck.get("git_info", {}).get("git_sha", "unknown"),
        "ckpt_seed": int(ck.get("seed", 0)),
        "diag1_large_menu_null_scaling": d1,
        "diag2_turn2_kv_haunting": d2,
    }
    del model, ck
    gc.collect()
    torch.cuda.empty_cache()
    return out


def print_summary(results: dict):
    for key, label in [
        ("qwen25_05b_12a", "12a Qwen2.5-0.5B (seed 0)"),
        ("smollm3_3b_h3b", "H3b SmolLM3-3B (seed 0)"),
    ]:
        r = results[key]
        d1 = r["diag1_large_menu_null_scaling"]
        d2 = r["diag2_turn2_kv_haunting"]
        print("\n" + "=" * 116)
        print(f"POST-HOC DIAGNOSTIC 1 — LARGE-MENU P(NULL) SCALING: {label} ({d1['seconds']}s)")
        print("=" * 116)
        print(
            f"  {'M(del)':<8s} {'Top1':>6s} {'Est':<9s} | {'P(Pos)':>7s} {'P(Prs)':>7s} {'P(Del)':>7s} | "
            f"{'PrsAUC':>7s} {'PrsBA.5':>7s} | {'DelAUC':>7s} {'DelBA.5':>7s} | {'sum>1(P/D)':>11s}"
        )
        for m_str in ("16", "32", "64", "94"):
            row = d1["by_M"][m_str]
            f1 = row["frac_sum_p_gt_1"]
            for ename in ("sum_clip", "sum_raw", "max", "prod"):
                e = row["estimators"][ename]
                m_lbl = f"{row['M_pos_prose']}({row['M_del']})" if ename == "sum_clip" else ""
                t1_lbl = f"{row['pos_top1']*100:5.1f}%" if ename == "sum_clip" else ""
                f_lbl = f"{f1['pos']*100:4.1f}%/{f1['del']*100:4.1f}%" if ename == "sum_clip" else ""
                print(
                    f"  {m_lbl:<8s} {t1_lbl:>6s} {ename:<9s} | "
                    f"{e['mean_p_null_pos']:7.4f} {e['mean_p_null_prose']:7.4f} {e['mean_p_null_del']:7.4f} | "
                    f"{e['prose_vs_pos']['auroc']:7.4f} {e['prose_vs_pos']['bal_acc_05']*100:6.2f}% | "
                    f"{e['del_vs_pos']['auroc']:7.4f} {e['del_vs_pos']['bal_acc_05']*100:6.2f}% | {f_lbl:>11s}"
                )
            print("  " + "-" * 112)

        ov = d2["overall"]
        print(f"\nPOST-HOC DIAGNOSTIC 2 — TURN-2 R_in KV-CACHE HAUNTING: {label} ({d2['seconds']}s, sep={d2['sep_text']!r}, kv_eq_cos={d2['kv_cache_equiv_check']['cos']:.6f})")
        print(f"  {'Mode':<15s} | {'T1':>5s} | {'A1 Res':>6s} {'A2 Evc':>6s} {'A3 Frs':>6s} | {'Bleed(1-2)':>10s} | {'NE A1/A2':>11s} | {'EOS A1/A2/A3':>17s} | {'Len A1/A2/A3':>14s}")
        for m in STEERING_MODES:
            pm = d2["per_mode"][m]
            print(
                f"  {m:<15s} | {pm['t1_target_pass_rate']*100:4.0f}% | "
                f"{pm['arm1_resident_t2_rate']*100:5.1f}% {pm['arm2_evicted_t2_rate']*100:5.1f}% {pm['arm3_fresh_t2_rate']*100:5.1f}% | "
                f"{pm['kv_haunting_delta_arm1_minus_arm2']*100:+9.2f}pp | "
                f"{pm['arm1_nonempty_t2_rate']*100:4.1f}%/{pm['arm2_nonempty_t2_rate']*100:4.1f}% | "
                f"{pm['arm1_empty_eos_rate']*100:4.1f}%/{pm['arm2_empty_eos_rate']*100:4.1f}%/{pm['arm3_empty_eos_rate']*100:4.1f}% | "
                f"{pm['arm1_mean_len_tok']:4.1f}/{pm['arm2_mean_len_tok']:4.1f}/{pm['arm3_mean_len_tok']:4.1f}"
            )
        print("  " + "-" * 116)
        print(
            f"  {'OVERALL (300)':<15s} | {ov['t1_target_pass_rate']*100:4.1f}% | "
            f"{ov['arm1_resident_t2_rate']*100:5.1f}% {ov['arm2_evicted_t2_rate']*100:5.1f}% {ov['arm3_fresh_t2_rate']*100:5.1f}% | "
            f"{ov['kv_haunting_delta_arm1_minus_arm2']*100:+9.2f}pp | "
            f"{ov['arm1_nonempty_t2_rate']*100:4.1f}%/{ov['arm2_nonempty_t2_rate']*100:4.1f}% | "
            f"{ov['arm1_empty_eos_rate']*100:4.1f}%/{ov['arm2_empty_eos_rate']*100:4.1f}%/{ov['arm3_empty_eos_rate']*100:4.1f}% | "
            f"{ov['arm1_mean_len_tok']:4.1f}/{ov['arm2_mean_len_tok']:4.1f}/{ov['arm3_mean_len_tok']:4.1f}"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(HERE / "runs" / "posthoc_diagnostics.json"))
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device)
    git_info = get_git_info()

    gl_data = json.loads((EXP12A_DIR / "data" / "glaive_splits.json").read_text(encoding="utf-8"))
    st_data = json.loads((EXP12A_DIR / "data" / "steering_splits.json").read_text(encoding="utf-8"))
    fr_model = json.loads((EXP12A_DIR / "data" / "fr_verifier.json").read_text(encoding="utf-8"))

    res_05b = run_for_qwen05b(gl_data, st_data, fr_model, device)
    res_3b = run_for_smollm3(gl_data, st_data, fr_model, device)

    out = {
        "label": "POST-HOC EVAL-ONLY DIAGNOSTICS (not pre-registered; frozen checkpoints, zero retraining)",
        "git_sha": git_info["git_sha"],
        "git_dirty": git_info["git_dirty"],
        "seeds": {"diag1_menu_seed": 2026, "diag2_n_prompts": 50},
        "models": {
            "qwen25_05b_12a": res_05b,
            "smollm3_3b_h3b": res_3b,
        },
        "total_seconds": round(time.time() - t0, 1),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print_summary(out["models"])
    print(f"\n[POST-HOC DONE] Total {out['total_seconds']}s -> {out_path}")


if __name__ == "__main__":
    main()
