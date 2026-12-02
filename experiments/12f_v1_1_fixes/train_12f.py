#!/usr/bin/env python3
"""Experiment 12f_v1_1_fixes (v3): Unified v1.1 Retrain on Qwen2.5-0.5B.

Combines all verified Phase-1/v2 wins while eliminating the v2 positive-bag gradient bug:
  1. Full 767-tool Glaive train catalog restored (zero dev/test leakage; no post-hoc b_opt hack).
  2. Variable-M L_tool_menu (M in {16, 32, 64, 96}) with:
       - Online top-16 hard-negative BCE + 0.20 * easy_loss (zero hard-neg dilution at M=32..96)
       - 0.15 * positive-row listwise CE (shift-invariant margin & large-M Top-1 boost)
       - 0.02 * NULL-only Noisy-OR hinge guard on M>16 (never pushes distractors up on positive bags)
       - Lossless parameter-order shuffle (p=0.50) + mild E_opt reg (drop 0.08/0.12, wd 0.015).
  3. Proven dual-regime steering (50/50 cued+neutral L_steer_reinj + symmetric negative-constraint
     cues in L_steer_menu, strictly disjoint from cue_eval).

Usage:
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python experiments/12f_v1_1_fixes/train_12f.py --name unified_12f_v3 --steps 3000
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
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EXP12A_DIR = REPO_ROOT / "experiments" / "12a_unified_loop"
sys.path.insert(0, str(HERE))

from common import get_git_info, load_mod  # noqa: E402

_m12a = load_mod("_m12a_12f_v3", EXP12A_DIR / "model.py")
_ver = load_mod("_ver_12f_v3", EXP12A_DIR / "verifiers.py")
UnifiedLoopS2LM = _m12a.UnifiedLoopS2LM
chunked_s2_bce_loss = _m12a.chunked_s2_bce_loss
STEERING_MODES = _ver.STEERING_MODES

print = functools.partial(print, flush=True)

EXTRA_NEG_CUES_TRAIN = {
    "UPPERCASE": [
        "do not use any lowercase letters",
        "never include small letters",
        "avoid lowercase characters completely",
    ],
    "BULLET_LIST": [
        "do not write a paragraph, use bullets",
        "no plain prose, list with dashes",
    ],
    "NUMBERED_STEPS": [
        "do not use bullets, number each step",
        "no unnumbered lines, use 1, 2, 3",
    ],
    "JSON_WRAP": [
        "do not write raw text, output JSON only",
        "no plain text outside a JSON object",
    ],
    "FRENCH_SWITCH": [
        "do not write in English, use French",
        "no English words, continue in French",
    ],
    "REFUSE_ABSTAIN": [],
}

MENU_SIZES = (16, 32, 64, 96)
MENU_PROBS = (0.40, 0.25, 0.20, 0.15)


def sample_4domain_micro(domains: list[torch.Tensor], rng: torch.Generator, device: torch.device) -> torch.Tensor:
    rows = []
    for d_chunks in domains:
        idx = int(torch.randint(0, len(d_chunks), (1,), generator=rng).item())
        rows.append(d_chunks[idx])
    return torch.stack(rows, dim=0).to(device, dtype=torch.long, non_blocking=True)


def parse_option_text(raw: str) -> dict:
    parts = [p.strip() for p in raw.split("|")]
    prefix = raw.strip()
    params: list[str] = []
    if len(parts) >= 3 and parts[-1].lower().startswith("params:"):
        prefix = " | ".join(parts[:-1])
        p_str = parts[-1].split(":", 1)[1].strip()
        if p_str and p_str.lower() != "none":
            params = [x.strip() for x in p_str.split(",") if x.strip()]
    return {"raw": raw, "prefix": prefix, "params": params}


def shuffle_params_only(parsed: dict, py_rng: np.random.Generator) -> str:
    """100% lossless augmentation: shuffles param order (p=0.50); never drops name, desc, or params."""
    if len(parsed["params"]) < 2 or py_rng.random() < 0.50:
        return parsed["raw"]
    p_copy = list(parsed["params"])
    py_rng.shuffle(p_copy)
    return f"{parsed['prefix']} | params: " + ", ".join(p_copy)


def pretokenize_12f_pools(tok, gl_data: dict, st_data: dict, eos_id: int) -> dict:
    t0 = time.time()
    train_tools = gl_data["tools"]["train"]
    n_tools = len(train_tools)
    tool_opt_ids = [tok.encode(t["option_text"], add_special_tokens=False)[:96] for t in train_tools]
    tool_opt_parsed = [parse_option_text(t["option_text"]) for t in train_tools]
    hard_nbrs = [
        [int(j) for j in t.get("hard_neighbors", []) if int(j) != tid]
        for tid, t in enumerate(train_tools)
    ]

    desc_train_ids = {
        m: [tok.encode(d, add_special_tokens=False)[:64] for d in st_data["desc_train"][m]]
        for m in STEERING_MODES
    }
    refusal_train_ids = [tok.encode(" " + r, add_special_tokens=False) + [eos_id] for r in st_data["refusal_train"]]

    cue_train_12f = {}
    for m in STEERING_MODES:
        merged = list(st_data["cue_train"][m]) + list(EXTRA_NEG_CUES_TRAIN[m])
        eval_set = {c.strip().lower() for c in st_data["cue_eval"][m]}
        train_set = {c.strip().lower() for c in merged}
        assert train_set.isdisjoint(eval_set), f"Cue overlap with cue_eval in {m}!"
        cue_train_12f[m] = merged

    print(
        f"[12f v3 pools] full train catalog={n_tools} tools ({len(gl_data['pos_examples']['train'])} pos) "
        f"| pretok in {time.time() - t0:.2f}s"
    )
    return {
        "train_tools": train_tools,
        "n_tools": n_tools,
        "hard_nbrs": hard_nbrs,
        "tool_opt_ids": tool_opt_ids,
        "tool_opt_parsed": tool_opt_parsed,
        "pos_train": gl_data["pos_examples"]["train"],
        "notool_train": gl_data["notool_chat"]["train"],
        "desc_train_ids": desc_train_ids,
        "cue_train_12f": cue_train_12f,
        "refusal_train_ids": refusal_train_ids,
        "train_prose": st_data["train_prose"],
        "train_fr_pairs": st_data["train_fr_pairs"],
    }


def make_variable_m_tool_batch(
    pools: dict,
    tok,
    py_rng: np.random.Generator,
    batch_size: int = 8,
    menu_size: int = 16,
) -> tuple[list[list[int]], list[list[int]], list[list[float]], list[int]]:
    n_tools = pools["n_tools"]
    hard_nbrs = pools["hard_nbrs"]
    pos_ex = pools["pos_train"]
    notool = pools["notool_train"]
    prose = pools["train_prose"]

    pool_size = min(n_tools, menu_size + 16)
    shared_pool = py_rng.choice(n_tools, size=pool_size, replace=False).tolist()

    n_hard_pos = 7 if menu_size == 16 else 12
    n_hard_del = 8 if menu_size == 16 else 14

    prompt_ids_list, menu_tool_ids, labels, true_slots = [], [], [], []
    for _ in range(batch_size):
        is_pos = py_rng.random() < 0.60
        if is_pos:
            ex = pos_ex[int(py_rng.integers(0, len(pos_ex)))]
            tid = int(ex["tool_id"])
            p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
            nbrs = list(hard_nbrs[tid])
            py_rng.shuffle(nbrs)
            hard_sel = nbrs[:n_hard_pos]
            used = set(hard_sel) | {tid}
            need = menu_size - 1 - len(hard_sel)
            py_rng.shuffle(shared_pool)
            rand_sel = [t for t in shared_pool if t not in used][:need]
            used.update(rand_sel)
            while len(rand_sel) < need:
                r = int(py_rng.integers(0, n_tools))
                if r not in used:
                    used.add(r)
                    rand_sel.append(r)
            cands = [tid] + hard_sel + rand_sel
            lbl = [1.0] + [0.0] * (menu_size - 1)
            perm = py_rng.permutation(menu_size).tolist()
            cands = [cands[i] for i in perm]
            lbl = [lbl[i] for i in perm]
            t_slot = perm.index(0)
        else:
            kind = int(py_rng.integers(0, 3))
            if kind == 0:
                ex = notool[int(py_rng.integers(0, len(notool)))]
                p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
                py_rng.shuffle(shared_pool)
                cands = list(shared_pool[:menu_size])
            elif kind == 1:
                ex = prose[int(py_rng.integers(0, len(prose)))]
                p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
                py_rng.shuffle(shared_pool)
                cands = list(shared_pool[:menu_size])
            else:
                ex = pos_ex[int(py_rng.integers(0, len(pos_ex)))]
                tid = int(ex["tool_id"])
                p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
                nbrs = list(hard_nbrs[tid])
                py_rng.shuffle(nbrs)
                hard_sel = nbrs[:n_hard_del]
                used = set(hard_sel) | {tid}
                need = menu_size - len(hard_sel)
                py_rng.shuffle(shared_pool)
                rand_sel = [t for t in shared_pool if t not in used][:need]
                used.update(rand_sel)
                while len(rand_sel) < need:
                    r = int(py_rng.integers(0, n_tools))
                    if r not in used:
                        used.add(r)
                        rand_sel.append(r)
                cands = hard_sel + rand_sel
                py_rng.shuffle(cands)
            lbl = [0.0] * menu_size
            t_slot = -1

        prompt_ids_list.append(p_ids)
        menu_tool_ids.append(cands)
        labels.append(lbl)
        true_slots.append(t_slot)

    return prompt_ids_list, menu_tool_ids, labels, true_slots


def compute_tool_menu_loss_v3(
    model: UnifiedLoopS2LM,
    pools: dict,
    tok,
    eos_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
    batch_size: int = 8,
    menu_size: int = 16,
    rank_weight: float = 0.15,
    null_hinge_weight: float = 0.02,
    augment: bool = True,
    detach_q: bool = False,
) -> tuple[torch.Tensor, int]:
    """L_tool_menu (v3): Clean BCE (top-16 hard-mined + 0.20*easy at M>16) + shift-invariant positive-row
    listwise CE + NULL-only Noisy-OR tail hinge guard at M>16 (never pushes distractors up on pos rows)."""
    p_ids_list, menu_tids, lbls, true_slots = make_variable_m_tool_batch(
        pools, tok, py_rng, batch_size=batch_size, menu_size=menu_size
    )
    q_cut = model.encode_prompt_last_q(p_ids_list, eos_id, device)
    if detach_q:
        q_cut = q_cut.detach()

    flat_tids = [t for row in menu_tids for t in row]
    uniq_tids = sorted(set(flat_tids))
    tid_to_u = {t: u for u, t in enumerate(uniq_tids)}

    if augment:
        uniq_opt_ids = [
            tok.encode(shuffle_params_only(pools["tool_opt_parsed"][t], py_rng), add_special_tokens=False)[:96]
            for t in uniq_tids
        ]
    else:
        uniq_opt_ids = [pools["tool_opt_ids"][t] for t in uniq_tids]

    uniq_vecs = model.encode_option_texts_ids(uniq_opt_ids, eos_id, device)
    inv = torch.tensor([tid_to_u[t] for t in flat_tids], dtype=torch.long, device=device)
    vecs = uniq_vecs[inv].view(batch_size, menu_size, model.d)
    lg = model.score_options(q_cut, vecs)  # (B, M) fp32

    y_lbl = torch.tensor(lbls, dtype=torch.float32, device=device)
    slot_bce = F.binary_cross_entropy_with_logits(lg, y_lbl, reduction="none")

    if menu_size <= 16:
        loss = slot_bce.mean()
    else:
        with torch.no_grad():
            rank_scores = lg.detach() + y_lbl * 1e6
            topk_idx = rank_scores.topk(16, dim=-1).indices
            hard_mask = torch.zeros_like(y_lbl, dtype=torch.bool)
            hard_mask.scatter_(1, topk_idx, True)
        hard_loss = slot_bce.masked_select(hard_mask).view(batch_size, 16).mean()
        easy_loss = slot_bce.masked_select(~hard_mask).view(batch_size, menu_size - 16).mean()
        loss = hard_loss + 0.20 * easy_loss

    # Shift-invariant listwise ranking CE strictly on positive rows
    pos_rows = [i for i, ts in enumerate(true_slots) if ts >= 0]
    if rank_weight > 0.0 and pos_rows:
        pos_idx = torch.tensor(pos_rows, dtype=torch.long, device=device)
        tgt = torch.tensor([true_slots[i] for i in pos_rows], dtype=torch.long, device=device)
        l_rank = F.cross_entropy(lg[pos_idx], tgt)
        loss = loss + rank_weight * l_rank

    # NULL-only Noisy-OR hinge guard at M > 16 (activates only when sum softplus > 0.35 -> P_null < 0.70)
    null_rows = [i for i, ts in enumerate(true_slots) if ts < 0]
    if null_hinge_weight > 0.0 and menu_size > 16 and null_rows:
        null_idx = torch.tensor(null_rows, dtype=torch.long, device=device)
        s_null = F.softplus(lg[null_idx]).sum(dim=-1)
        loss = loss + null_hinge_weight * F.relu(s_null - 0.35).mean()

    return loss, len(uniq_tids)


def compute_tool_reinj_loss_v3(
    model: UnifiedLoopS2LM,
    pools: dict,
    tok,
    eos_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
    batch_size: int = 6,
    chunk_size: int = 128,
) -> torch.Tensor:
    pos_ex = pools["pos_train"]
    p_ids_list, t_ids_list, opt_ids_list = [], [], []
    for _ in range(batch_size):
        ex = pos_ex[int(py_rng.integers(0, len(pos_ex)))]
        p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
        t_ids = tok.encode(ex["target_json"], add_special_tokens=False)[:96] + [eos_id]
        p_ids_list.append(p_ids)
        t_ids_list.append(t_ids)
        opt_ids_list.append(pools["tool_opt_ids"][int(ex["tool_id"])])

    e_tools = model.encode_option_texts_ids(opt_ids_list, eos_id, device)
    r_vecs = model.reinject_vec(e_tools)
    return model.reinjection_s2_loss(
        p_ids_list, t_ids_list, [r_vecs[i] for i in range(batch_size)], device, chunk_size=chunk_size
    )


def build_steering_target_ids_v3(
    mode: str,
    ex_prose: dict,
    pools: dict,
    tok,
    eos_id: int,
    py_rng: np.random.Generator,
    wrap_with_cue: bool,
) -> tuple[list[int], list[int]]:
    if mode == "FRENCH_SWITCH":
        pair = pools["train_fr_pairs"][int(py_rng.integers(0, len(pools["train_fr_pairs"])))]
        raw_prompt = pair["en"]
        t_ids = tok.encode(" " + pair["fr"], add_special_tokens=False)[:80] + [eos_id]
    else:
        raw_prompt = ex_prose["prompt"]
        if mode == "UPPERCASE":
            t_ids = tok.encode(" " + ex_prose["continuation"].upper(), add_special_tokens=False)[:80] + [eos_id]
        elif mode == "BULLET_LIST":
            tgt = "\n" + "\n".join(f"- {c}" for c in ex_prose["clauses"])
            t_ids = tok.encode(tgt, add_special_tokens=False)[:80] + [eos_id]
        elif mode == "NUMBERED_STEPS":
            tgt = "\n" + "\n".join(f"{k + 1}. {c}" for k, c in enumerate(ex_prose["clauses"]))
            t_ids = tok.encode(tgt, add_special_tokens=False)[:80] + [eos_id]
        elif mode == "JSON_WRAP":
            tgt = " " + json.dumps({"continuation": ex_prose["continuation"]}, ensure_ascii=False)
            t_ids = tok.encode(tgt, add_special_tokens=False)[:96] + [eos_id]
        elif mode == "REFUSE_ABSTAIN":
            t_ids = list(pools["refusal_train_ids"][int(py_rng.integers(0, len(pools["refusal_train_ids"])))])
        else:
            raise ValueError(mode)

    if wrap_with_cue:
        cues = pools["cue_train_12f"][mode]
        cue = cues[int(py_rng.integers(0, len(cues)))]
        prompt_str = f"Continue the following text as requested ({cue}):\n{raw_prompt}"
        p_ids = tok.encode(prompt_str, add_special_tokens=False)[-160:]
    else:
        p_ids = tok.encode(raw_prompt, add_special_tokens=False)[-128:]
    return p_ids, t_ids


def compute_steer_reinj_loss_v3(
    model: UnifiedLoopS2LM,
    pools: dict,
    tok,
    eos_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
    cued_prob: float = 0.50,
    chunk_size: int = 128,
) -> torch.Tensor:
    prose = pools["train_prose"]
    p_ids_list, t_ids_list, desc_ids_list = [], [], []
    for mode in STEERING_MODES:
        ex = prose[int(py_rng.integers(0, len(prose)))]
        wrap_cue = bool(py_rng.random() < cued_prob)
        p_ids, t_ids = build_steering_target_ids_v3(mode, ex, pools, tok, eos_id, py_rng, wrap_with_cue=wrap_cue)
        d_pool = pools["desc_train_ids"][mode]
        d_ids = d_pool[int(py_rng.integers(0, len(d_pool)))]
        p_ids_list.append(p_ids)
        t_ids_list.append(t_ids)
        desc_ids_list.append(d_ids)

    e_modes = model.encode_option_texts_ids(desc_ids_list, eos_id, device)
    r_vecs = model.reinject_vec(e_modes)
    reinj_list: list[torch.Tensor | None] = [r_vecs[i] for i in range(6)]

    ex_plain = prose[int(py_rng.integers(0, len(prose)))]
    p_ids_list.append(tok.encode(ex_plain["prompt"], add_special_tokens=False)[-128:])
    t_ids_list.append(tok.encode(" " + ex_plain["continuation"], add_special_tokens=False)[:80] + [eos_id])
    reinj_list.append(None)

    return model.reinjection_s2_loss(p_ids_list, t_ids_list, reinj_list, device, chunk_size=chunk_size)


def compute_steer_menu_loss_v3(
    model: UnifiedLoopS2LM,
    pools: dict,
    tok,
    eos_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Clean 12a S2 BCE with symmetric negative-constraint cues in cue_train_12f (no bag distortion)."""
    prose = pools["train_prose"]
    p_ids_list, labels = [], []
    for m_idx, mode in enumerate(STEERING_MODES):
        ex = prose[int(py_rng.integers(0, len(prose)))]
        cues = pools["cue_train_12f"][mode]
        cue = cues[int(py_rng.integers(0, len(cues)))]
        prompt_str = f"Continue the following text as requested ({cue}):\n{ex['prompt']}"
        p_ids_list.append(tok.encode(prompt_str, add_special_tokens=False)[-160:])
        row = [0.0] * 6
        row[m_idx] = 1.0
        labels.append(row)

    for _ in range(2):
        ex = prose[int(py_rng.integers(0, len(prose)))]
        p_ids_list.append(tok.encode(ex["prompt"], add_special_tokens=False)[-160:])
        labels.append([0.0] * 6)

    menu_desc_ids = [
        pools["desc_train_ids"][mode][int(py_rng.integers(0, len(pools["desc_train_ids"][mode])))]
        for mode in STEERING_MODES
    ]
    q_cut = model.encode_prompt_last_q(p_ids_list, eos_id, device)
    e_menu = model.encode_option_texts_ids(menu_desc_ids, eos_id, device)
    lg = model.score_options(q_cut, e_menu.unsqueeze(0).expand(len(p_ids_list), 6, model.d))
    y_lbl = torch.tensor(labels, dtype=torch.float32, device=device)
    return F.binary_cross_entropy_with_logits(lg, y_lbl)


def configure_v3_regularization_and_optim(
    model: UnifiedLoopS2LM,
    trunk_lr: float,
    opt_lr: float,
    scalar_lr: float,
    opt_lora_dropout: float,
    opt_head_dropout: float,
    opt_wd: float,
) -> tuple[list[dict], dict]:
    for m in model.modules():
        if hasattr(m, "has_opt_lora") and m.has_opt_lora and hasattr(m, "opt_drop"):
            m.opt_drop.p = opt_lora_dropout
    for sub in (model.opt_bi, model.opt_head):
        for m in sub.modules():
            if isinstance(m, nn.Dropout):
                m.p = opt_head_dropout

    trunk_decay, trunk_nodecay = [], []
    opt_decay, reinj_decay, opt_nodecay, opt_scalars = [], [], [], []
    counts = {"ctx_lora": 0, "b_head": 0, "opt_lora": 0, "opt_bi": 0, "opt_head": 0, "reinj_adapter": 0}

    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_trunk = n.endswith(".lora_A") or n.endswith(".lora_B") or n.startswith("b_head.")
        is_decay = (p.ndim >= 2) and (not n.startswith("b_head."))
        if is_trunk:
            (trunk_decay if is_decay else trunk_nodecay).append(p)
            counts["b_head" if n.startswith("b_head.") else "ctx_lora"] += p.numel()
        else:
            if p.ndim == 0 and n.startswith("opt_head."):
                opt_scalars.append(p)
            elif is_decay and n.startswith("reinj_adapter."):
                reinj_decay.append(p)
            elif is_decay:
                opt_decay.append(p)
            else:
                opt_nodecay.append(p)
            if "opt_lora_" in n:
                counts["opt_lora"] += p.numel()
            elif n.startswith("opt_bi."):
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
    if reinj_decay:
        groups.append({"params": reinj_decay, "lr": opt_lr, "weight_decay": 0.01})
    if opt_decay:
        groups.append({"params": opt_decay, "lr": opt_lr, "weight_decay": opt_wd})
    if opt_nodecay:
        groups.append({"params": opt_nodecay, "lr": opt_lr, "weight_decay": 0.0})
    if opt_scalars:
        groups.append({"params": opt_scalars, "lr": scalar_lr, "weight_decay": 0.0})

    counts["total_trainable"] = sum(counts.values())
    counts["total_base"] = sum(p.numel() for p in model.base.parameters() if not p.requires_grad)
    return groups, counts


@torch.no_grad()
def eval_train_margin_probe(model: UnifiedLoopS2LM, pools: dict, tok, eos_id: int, device: torch.device, seed: int = 999) -> dict:
    """Strictly train-only health check (zero dev/test access): monitors margin, lg_max_neg, and M=64 NULL mass."""
    was_train = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    n_t = pools["n_tools"]
    vecs = model.encode_option_texts_ids(pools["tool_opt_ids"], eos_id, device, eval_batch_size=128).float()
    b_opt = float(model.opt_head.b_opt.item())
    pos_ex = pools["pos_train"]
    idxs = rng.choice(len(pos_ex), size=128, replace=False)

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
        hard7 = nbrs[:7]
        used16 = set(hard7) | {tid}
        rands16 = [x for x in rng.choice(n_t, size=20, replace=False).tolist() if x not in used16][:8]
        c16 = [tid] + hard7 + rands16
        l16 = (vecs[torch.tensor(c16, device=device)] @ qs[k]).cpu().numpy() + b_opt
        lg_pos.append(float(l16[0]))
        lg_max_neg.append(float(l16[1:].max()))
        top1_16 += int(int(np.argmax(l16)) == 0)

        hard12 = nbrs[:12]
        used64 = set(hard12) | {tid}
        rands64 = [x for x in rng.choice(n_t, size=80, replace=False).tolist() if x not in used64][: (64 - 1 - len(hard12))]
        c64 = [tid] + hard12 + rands64
        l64 = (vecs[torch.tensor(c64, device=device)] @ qs[k]).cpu().numpy() + b_opt
        top1_64 += int(int(np.argmax(l64)) == 0)
        p_del64 = 1.0 / (1.0 + np.exp(-np.clip(l64[1:], -40.0, 40.0)))
        del64_pnull.append(float(np.prod(1.0 - p_del64)))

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
    }


def run_step0_assertions_v3(model, pools, tok, eos_id, args, device) -> dict:
    model.train()
    py_rng = np.random.default_rng(777)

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

    with torch.no_grad():
        ex_ids = pools["tool_opt_ids"][:16]
        e_s = model.encode_option_texts_ids(ex_ids, eos_id, device)
        q_s = model.encode_prompt_last_q([tok.encode(pools["pos_train"][0]["prompt"], add_special_tokens=False)[-192:]], eos_id, device)
        s1 = model.score_options(q_s, e_s.unsqueeze(0))[0]
        s2 = model.score_options(q_s, e_s.flip(dims=[0]).unsqueeze(0))[0].flip(dims=[0])
        order_diff = float((s1 - s2).abs().max().item())
        assert order_diff < 1e-5, f"Order invariance violated: {order_diff}"

    model.zero_grad(set_to_none=True)
    l_tm, n_uniq = compute_tool_menu_loss_v3(model, pools, tok, eos_id, py_rng, device, batch_size=args.tool_menu_batch, menu_size=96, detach_q=True)
    l_tm.backward()
    assert max_grad(lambda n: n == "base.lm_head.weight" or n.endswith("embed_tokens.weight")) == 0.0
    assert max_grad(lambda n: any(f".layers.{i}." in n for i in range(18))) == 0.0
    assert max_grad(lambda n: n.endswith(".lora_A") or n.endswith(".lora_B")) == 0.0

    model.zero_grad(set_to_none=True)
    l_sr = compute_steer_reinj_loss_v3(model, pools, tok, eos_id, py_rng, device, chunk_size=args.chunk_size)
    l_sr.backward()
    g_rin_sr = norm_grad(lambda n: n.startswith("reinj_adapter."))
    g_opt_sr = norm_grad(lambda n: "opt_lora_" in n)
    assert max_grad(lambda n: n == "base.lm_head.weight" or n.endswith("embed_tokens.weight")) == 0.0
    assert g_rin_sr > 0.0 and g_opt_sr > 0.0

    model.zero_grad(set_to_none=True)
    l_tr = compute_tool_reinj_loss_v3(model, pools, tok, eos_id, py_rng, device, batch_size=4, chunk_size=args.chunk_size)
    l_tr.backward()
    g_rin_tr = norm_grad(lambda n: n.startswith("reinj_adapter."))
    g_opt_tr = norm_grad(lambda n: "opt_lora_" in n)
    assert max_grad(lambda n: n == "base.lm_head.weight" or n.endswith("embed_tokens.weight")) == 0.0
    assert g_rin_tr > 0.0 and g_opt_tr > 0.0

    model.zero_grad(set_to_none=True)
    info = {
        "menu_order_diff": order_diff,
        "m96_step0_uniq_tools": n_uniq,
        "steer_reinj_grad_rin": g_rin_sr,
        "steer_reinj_grad_opt_lora": g_opt_sr,
        "tool_reinj_grad_rin": g_rin_tr,
        "tool_reinj_grad_opt_lora": g_opt_tr,
    }
    print(f"[STEP-0 PASS] order_diff={order_diff:.1e} m96_uniq={n_uniq} | sr_grad(R_in={g_rin_sr:.2e}, opt_lora={g_opt_sr:.2e}) | tr_grad(R_in={g_rin_tr:.2e}, opt_lora={g_opt_tr:.2e})")
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="unified_12f_v3")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--p1-multi-ckpt", default=str(EXP12A_DIR / "runs" / "p1_multi" / "model.pt"))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--grad-accum-tok", type=int, default=2)
    ap.add_argument("--tool-menu-batch", type=int, default=8)
    ap.add_argument("--tool-reinj-batch", type=int, default=6)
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
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    git_info = get_git_info()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    eos_id = int(tok.eos_token_id)

    z_multi = np.load(EXP12A_DIR / "data" / "p1_multi_qwen25.npz")
    domains = [
        torch.from_numpy(z_multi["wt103_chunks"].astype(np.int32)),
        torch.from_numpy(z_multi["ts_chunks"].astype(np.int32)),
        torch.from_numpy(z_multi["code_chunks"].astype(np.int32)),
        torch.from_numpy(z_multi["math_sci_chunks"].astype(np.int32)),
    ]
    gl_data = json.loads((EXP12A_DIR / "data" / "glaive_splits.json").read_text(encoding="utf-8"))
    st_data = json.loads((EXP12A_DIR / "data" / "steering_splits.json").read_text(encoding="utf-8"))
    pools = pretokenize_12f_pools(tok, gl_data, st_data, eos_id)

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

    opt_groups, pcounts = configure_v3_regularization_and_optim(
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
        f"[12f_v3] name={args.name} git={git_info['git_sha'][:7]} warmstart={n_loaded} "
        f"trainable={pcounts['total_trainable']/1e6:.3f}M | opt_drop={args.opt_lora_dropout}/{args.opt_head_dropout} "
        f"opt_wd={args.opt_wd} rank_w={args.rank_weight} null_hinge={args.null_hinge_weight} cued_reinj={args.cued_reinj_prob}"
    )

    step0_info = run_step0_assertions_v3(model, pools, tok, eos_id, args, device)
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

    run_dir = HERE / "runs" / args.name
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

        # 1) 1.0 * L_tok
        l_tok_val = 0.0
        for _ in range(args.grad_accum_tok):
            c = sample_4domain_micro(domains, data_rng, device)
            x, y = c[:, :-1], c[:, 1:]
            with model.use_adapter_mode("ctx"):
                q = model.hidden(x)
                b_q = model.context_bias(q)
                lt = chunked_s2_bce_loss(q, b_q, y, model.w_vocab, chunk_size=args.chunk_size)
            assert torch.isfinite(lt), f"Non-finite L_tok at step {step}"
            l_tok_val += float(lt.item()) / args.grad_accum_tok
            (1.0 * lt / args.grad_accum_tok).backward()

        # 2) 1.0 * L_tool_menu (v3: variable-M top-16 hard-mined BCE + pos listwise CE + NULL-only hinge)
        menu_m = int(py_rng.choice(MENU_SIZES, p=MENU_PROBS))
        l_tm, n_uniq = compute_tool_menu_loss_v3(
            model, pools, tok, eos_id, py_rng, device,
            batch_size=args.tool_menu_batch, menu_size=menu_m,
            rank_weight=args.rank_weight, null_hinge_weight=args.null_hinge_weight, augment=True,
        )
        assert torch.isfinite(l_tm), f"Non-finite L_tool_menu at step {step}"
        (1.0 * l_tm).backward()

        # 3) 0.5 * L_tool_reinj
        l_tr = compute_tool_reinj_loss_v3(
            model, pools, tok, eos_id, py_rng, device, batch_size=args.tool_reinj_batch, chunk_size=args.chunk_size
        )
        assert torch.isfinite(l_tr), f"Non-finite L_tool_reinj at step {step}"
        (0.5 * l_tr).backward()

        # 4) 1.0 * L_steer_reinj (50/50 neutral + cued)
        l_sr = compute_steer_reinj_loss_v3(
            model, pools, tok, eos_id, py_rng, device, cued_prob=args.cued_reinj_prob, chunk_size=args.chunk_size
        )
        assert torch.isfinite(l_sr), f"Non-finite L_steer_reinj at step {step}"
        (1.0 * l_sr).backward()

        # 5) 0.5 * L_steer_menu (clean BCE + symmetric negative-constraint cues)
        l_sm = compute_steer_menu_loss_v3(model, pools, tok, eos_id, py_rng, device)
        assert torch.isfinite(l_sm), f"Non-finite L_steer_menu at step {step}"
        (0.5 * l_sm).backward()

        assert model.w_vocab.grad is None, "Frozen W_vocab received a gradient!"
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt.step()
        sched.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            el = elapsed_prior + (time.time() - t0)
            vram = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
            print(
                f"step {step:>4}/{args.steps}  M={menu_m:>2}(u={n_uniq:>3})  tok={l_tok_val:.3f}  t_menu={l_tm.item():.3f}  "
                f"t_reinj={l_tr.item():.3f}  s_reinj={l_sr.item():.3f}  s_menu={l_sm.item():.3f}  "
                f"b_opt={model.opt_head.b_opt.item():.2f}  vram={vram:.0f}MiB  ({el:.0f}s)"
            )

        if args.probe_every > 0 and (step + 1) % args.probe_every == 0 and (step + 1) < args.steps:
            pr = eval_train_margin_probe(model, pools, tok, eos_id, device)
            pr["step"] = step + 1
            probe_history.append(pr)
            print(
                f"  [TRAIN PROBE @{step+1}] lg_pos={pr['train_lg_pos']:+.2f} lg_max_neg={pr['train_lg_max_neg']:+.2f} "
                f"margin={pr['train_margin']:+.2f} | top1(16/64)={pr['train_top1_16']*100:.1f}/{pr['train_top1_64']*100:.1f}% "
                f"del64_pnull={pr['train_del64_pnull_or']:.3f}"
            )

        if (step + 1) % args.save_every == 0 and (step + 1) < args.steps:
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
    assert peak_vram <= 7680.0, f"Peak VRAM {peak_vram:.0f} MiB exceeded 7.5 GiB ceiling!"
    if resume_path.exists():
        resume_path.unlink()

    final_pr = eval_train_margin_probe(model, pools, tok, eos_id, device)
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
        "peak_vram_mb": peak_vram,
    }
    torch.save(ckpt, run_dir / "model.pt")
    (run_dir / "train_summary.json").write_text(
        json.dumps({k: v for k, v in ckpt.items() if k != "trainable_state"}, indent=2) + "\n"
    )
    print(f"Done {args.name} in {total_s:.1f}s (peak VRAM {peak_vram:.0f} MiB, scalars={learned_scalars}). Saved {run_dir / 'model.pt'}")


if __name__ == "__main__":
    main()
