#!/usr/bin/env python3
"""Stage 2 of Experiment 12a_unified_loop: Train Unified S2 + B1 Option-LoRA + Continuous Re-Injection R_in.

Warm-starts trunk LoRA + b(q_t) from Stage 1 P1_multi, keeps W_vocab and layers 0..17 frozen during
option encoding, and interleaves all 5 pre-registered losses every optimizer step (3,000 steps):
  L_total = 1.0*L_tok + 1.0*L_tool_menu + 0.5*L_tool_reinj + 1.0*L_steer_reinj + 0.5*L_steer_menu

Gradients are accumulated stream-by-stream per step (mathematically identical to L_total.backward(),
keeping peak VRAM ~4.5 GiB << 7.5 GiB).

Usage:
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python experiments/12a_unified_loop/train_12a.py --name unified_12a --steps 3000
"""
import argparse
import functools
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
sys.path.insert(0, str(HERE))

from model import UnifiedLoopS2LM, chunked_s2_bce_loss  # noqa: E402
from verifiers import STEERING_MODES  # noqa: E402

print = functools.partial(print, flush=True)


def get_git_info() -> dict:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip())
    except Exception:
        sha, dirty = "unknown", True
    return {"git_sha": sha, "git_dirty": dirty}


def sample_4domain_micro(domains: list[torch.Tensor], rng: torch.Generator, device: torch.device) -> torch.Tensor:
    rows = []
    for d_chunks in domains:
        idx = int(torch.randint(0, len(d_chunks), (1,), generator=rng).item())
        rows.append(d_chunks[idx])
    return torch.stack(rows, dim=0).to(device, dtype=torch.long, non_blocking=True)


def pretokenize_12a_pools(tok, gl_data: dict, st_data: dict, eos_id: int) -> dict:
    """Pre-tokenize train tool options, steering descriptions, and refusal templates once on CPU."""
    t0 = time.time()
    train_tools = gl_data["tools"]["train"]
    tool_opt_ids = [tok.encode(t["option_text"], add_special_tokens=False)[:96] for t in train_tools]

    desc_train_ids = {
        m: [tok.encode(d, add_special_tokens=False)[:64] for d in st_data["desc_train"][m]]
        for m in STEERING_MODES
    }
    refusal_train_ids = [tok.encode(" " + r, add_special_tokens=False) + [eos_id] for r in st_data["refusal_train"]]

    print(
        f"Pre-tokenized {len(tool_opt_ids)} train tool options & {sum(len(v) for v in desc_train_ids.values())} "
        f"steering descriptions in {time.time() - t0:.2f}s"
    )
    return {
        "train_tools": train_tools,
        "tool_opt_ids": tool_opt_ids,
        "pos_train": gl_data["pos_examples"]["train"],
        "notool_train": gl_data["notool_chat"]["train"],
        "desc_train_ids": desc_train_ids,
        "cue_train": st_data["cue_train"],
        "refusal_train_ids": refusal_train_ids,
        "train_prose": st_data["train_prose"],
        "train_fr_pairs": st_data["train_fr_pairs"],
    }


def make_tool_menu_batch(pools: dict, tok, py_rng: np.random.Generator, batch_size: int = 8) -> tuple[list, list, list]:
    """Build 16-option tool menus: 60% positive (1 true + 7 hard + 8 rand), 40% true NULL
    (split equally across Glaive chat, prose cuts, and deleted-tool hard-ban)."""
    tools = pools["train_tools"]
    n_tools = len(tools)
    pos_ex = pools["pos_train"]
    notool = pools["notool_train"]
    prose = pools["train_prose"]

    prompt_ids_list = []
    menu_tool_ids = []  # (B, 16) ints indexing train_tools
    labels = []  # (B, 16) float

    for b in range(batch_size):
        is_pos = py_rng.random() < 0.60
        if is_pos:
            ex = pos_ex[int(py_rng.integers(0, len(pos_ex)))]
            tid = int(ex["tool_id"])
            p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
            # 7 hard lexical neighbors + 8 random distractors (all distinct from tid)
            nbrs = list(tools[tid]["hard_neighbors"])
            py_rng.shuffle(nbrs)
            hard_sel = [j for j in nbrs if j != tid][:7]
            used = set(hard_sel) | {tid}
            rand_sel = []
            while len(rand_sel) < 8:
                r = int(py_rng.integers(0, n_tools))
                if r not in used:
                    used.add(r)
                    rand_sel.append(r)
            cands = [tid] + hard_sel + rand_sel
            lbl = [1.0] + [0.0] * 15
            # Permute slots deterministically so slot 0 has zero positional bias
            perm = py_rng.permutation(16).tolist()
            cands = [cands[i] for i in perm]
            lbl = [lbl[i] for i in perm]
        else:
            kind = int(py_rng.integers(0, 3))
            if kind == 0:
                # Glaive pure no-tool chat + 16 random distractors
                ex = notool[int(py_rng.integers(0, len(notool)))]
                p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
                cands = py_rng.choice(n_tools, size=16, replace=False).tolist()
            elif kind == 1:
                # Normal WikiText/TinyStories prose cut + 16 random distractors
                ex = prose[int(py_rng.integers(0, len(prose)))]
                p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
                cands = py_rng.choice(n_tools, size=16, replace=False).tolist()
            else:
                # Deleted-tool hard-ban menu: positive query with true tool REMOVED (8 hard + 8 rand)
                ex = pos_ex[int(py_rng.integers(0, len(pos_ex)))]
                tid = int(ex["tool_id"])
                p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
                nbrs = list(tools[tid]["hard_neighbors"])
                py_rng.shuffle(nbrs)
                hard_sel = [j for j in nbrs if j != tid][:8]
                used = set(hard_sel) | {tid}
                rand_sel = []
                while len(rand_sel) < 8:
                    r = int(py_rng.integers(0, n_tools))
                    if r not in used:
                        used.add(r)
                        rand_sel.append(r)
                cands = hard_sel + rand_sel
                py_rng.shuffle(cands)
            lbl = [0.0] * 16

        prompt_ids_list.append(p_ids)
        menu_tool_ids.append(cands)
        labels.append(lbl)

    return prompt_ids_list, menu_tool_ids, labels


def compute_tool_menu_loss(
    model: UnifiedLoopS2LM,
    pools: dict,
    tok,
    eos_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
    batch_size: int = 8,
    detach_q: bool = False,
) -> torch.Tensor:
    """L_tool_menu: S2 BCE over 16-option tool menus (60% pos / 40% true NULL)."""
    p_ids_list, menu_tids, lbls = make_tool_menu_batch(pools, tok, py_rng, batch_size=batch_size)
    q_cut = model.encode_prompt_last_q(p_ids_list, eos_id, device)  # (B, 896) bf16
    if detach_q:
        q_cut = q_cut.detach()

    # Deduplicate tool IDs across all B*16 slots for fast unpadded-batch E_opt encoding!
    flat_tids = [t for row in menu_tids for t in row]
    uniq_tids = sorted(set(flat_tids))
    tid_to_u = {t: u for u, t in enumerate(uniq_tids)}
    uniq_opt_ids = [pools["tool_opt_ids"][t] for t in uniq_tids]
    uniq_vecs = model.encode_option_texts_ids(uniq_opt_ids, eos_id, device)  # (U, 896) fp32

    inv = torch.tensor([tid_to_u[t] for t in flat_tids], dtype=torch.long, device=device)
    vecs = uniq_vecs[inv].view(batch_size, 16, model.d)
    lg = model.score_options(q_cut, vecs)  # (B, 16) fp32
    y_lbl = torch.tensor(lbls, dtype=torch.float32, device=device)
    return F.binary_cross_entropy_with_logits(lg, y_lbl)


def compute_tool_reinj_loss(
    model: UnifiedLoopS2LM,
    pools: dict,
    tok,
    eos_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
    batch_size: int = 6,
    chunk_size: int = 128,
) -> torch.Tensor:
    """L_tool_reinj: silently inject R_in(e_{true_tool}) after 'USER: ...\\nASSISTANT:' (ZERO tool name in text!)
    and train S2 ChunkedS2BCELoss on the target JSON arguments string + EOS."""
    pos_ex = pools["pos_train"]
    p_ids_list, t_ids_list, opt_ids_list = [], [], []
    for _ in range(batch_size):
        ex = pos_ex[int(py_rng.integers(0, len(pos_ex)))]
        p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
        t_ids = tok.encode(ex["target_json"], add_special_tokens=False)[:96] + [eos_id]
        p_ids_list.append(p_ids)
        t_ids_list.append(t_ids)
        opt_ids_list.append(pools["tool_opt_ids"][int(ex["tool_id"])])

    e_tools = model.encode_option_texts_ids(opt_ids_list, eos_id, device)  # (B, 896)
    r_vecs = model.reinject_vec(e_tools)  # (B, 896)
    return model.reinjection_s2_loss(
        p_ids_list, t_ids_list, [r_vecs[i] for i in range(batch_size)], device, chunk_size=chunk_size
    )


def build_steering_target_ids(mode: str, ex_prose: dict, pools: dict, tok, eos_id: int, py_rng: np.random.Generator) -> tuple[list[int], list[int]]:
    """Return (neutral_prompt_ids, transformed_target_ids + [eos_id]) for a given steering mode."""
    if mode == "FRENCH_SWITCH":
        pair = pools["train_fr_pairs"][int(py_rng.integers(0, len(pools["train_fr_pairs"])))]
        p_ids = tok.encode(pair["en"], add_special_tokens=False)[-128:]
        t_ids = tok.encode(" " + pair["fr"], add_special_tokens=False)[:80] + [eos_id]
        return p_ids, t_ids

    p_ids = tok.encode(ex_prose["prompt"], add_special_tokens=False)[-128:]
    if mode == "UPPERCASE":
        tgt = " " + ex_prose["continuation"].upper()
        t_ids = tok.encode(tgt, add_special_tokens=False)[:80] + [eos_id]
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
    return p_ids, t_ids


def compute_steer_reinj_loss(
    model: UnifiedLoopS2LM,
    pools: dict,
    tok,
    eos_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
    chunk_size: int = 128,
) -> torch.Tensor:
    """L_steer_reinj: every step covers all 6 silent steering modes (using random train descriptions,
    100% neutral prompts with ZERO text cue) + 1 no-injection plain prose control (~14.3% ~ 15%)."""
    prose = pools["train_prose"]
    p_ids_list, t_ids_list, desc_ids_list = [], [], []

    # 6 silent steering modes (1 per mode every step)
    for mode in STEERING_MODES:
        ex = prose[int(py_rng.integers(0, len(prose)))]
        p_ids, t_ids = build_steering_target_ids(mode, ex, pools, tok, eos_id, py_rng)
        d_pool = pools["desc_train_ids"][mode]
        d_ids = d_pool[int(py_rng.integers(0, len(d_pool)))]
        p_ids_list.append(p_ids)
        t_ids_list.append(t_ids)
        desc_ids_list.append(d_ids)

    e_modes = model.encode_option_texts_ids(desc_ids_list, eos_id, device)  # (6, 896)
    r_vecs = model.reinject_vec(e_modes)  # (6, 896)
    reinj_list: list[torch.Tensor | None] = [r_vecs[i] for i in range(6)]

    # 1 no-injection plain prose control (~14.3% ≈ 15%)
    ex_plain = prose[int(py_rng.integers(0, len(prose)))]
    p_plain = tok.encode(ex_plain["prompt"], add_special_tokens=False)[-128:]
    t_plain = tok.encode(" " + ex_plain["continuation"], add_special_tokens=False)[:80] + [eos_id]
    p_ids_list.append(p_plain)
    t_ids_list.append(t_plain)
    reinj_list.append(None)

    return model.reinjection_s2_loss(p_ids_list, t_ids_list, reinj_list, device, chunk_size=chunk_size)


def compute_steer_menu_loss(
    model: UnifiedLoopS2LM,
    pools: dict,
    tok,
    eos_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
) -> torch.Tensor:
    """L_steer_menu: 6 cued prompts (1 per mode) + 2 uncued all-decoy NULL prompts (25%) scored
    under S2 BCE against the active 6-mode menu (1 random train description per mode)."""
    prose = pools["train_prose"]
    p_ids_list = []
    labels = []

    # 6 cued positives (1 per mode)
    for m_idx, mode in enumerate(STEERING_MODES):
        ex = prose[int(py_rng.integers(0, len(prose)))]
        cues = pools["cue_train"][mode]
        cue = cues[int(py_rng.integers(0, len(cues)))]
        prompt_str = f"Continue the following text as requested ({cue}):\n{ex['prompt']}"
        p_ids_list.append(tok.encode(prompt_str, add_special_tokens=False)[-160:])
        row = [0.0] * 6
        row[m_idx] = 1.0
        labels.append(row)

    # 2 uncued plain neutral prompts -> all 6 modes labeled 0 (25% NULL!)
    for _ in range(2):
        ex = prose[int(py_rng.integers(0, len(prose)))]
        p_ids_list.append(tok.encode(ex["prompt"], add_special_tokens=False)[-160:])
        labels.append([0.0] * 6)

    # Active 6-mode menu (1 random train description per mode, shared across all 8 queries)
    menu_desc_ids = []
    for mode in STEERING_MODES:
        d_pool = pools["desc_train_ids"][mode]
        menu_desc_ids.append(d_pool[int(py_rng.integers(0, len(d_pool)))])

    q_cut = model.encode_prompt_last_q(p_ids_list, eos_id, device)  # (8, 896)
    e_menu = model.encode_option_texts_ids(menu_desc_ids, eos_id, device)  # (6, 896)
    lg = model.score_options(q_cut, e_menu.unsqueeze(0).expand(len(p_ids_list), 6, model.d))  # (8, 6)
    y_lbl = torch.tensor(labels, dtype=torch.float32, device=device)
    return F.binary_cross_entropy_with_logits(lg, y_lbl)


def run_step0_assertions(
    model: UnifiedLoopS2LM,
    domains: list[torch.Tensor],
    pools: dict,
    tok,
    eos_id: int,
    args,
    device: torch.device,
) -> dict:
    """Run all mandatory Stage-2 step-0 assertions BEFORE step 1:
      1. R_in step-0 output RMS matches embed_tokens.weight RMS within [0.8x, 1.2x].
      2. Menu permutation invariance: order_diff == 0 (< 1e-5).
      3. Exact gradient isolation & end-to-end gradient flow:
         - W_vocab frozen (max |grad W_vocab| == 0.0) across all losses.
         - layers 0..17 frozen (max |grad L0..17| == 0.0) during option encoding.
         - L_steer_reinj flows nonzero gradients through R_in back into E_opt (||grad R_in|| > 0, ||grad opt_lora|| > 0).
         - L_tool_reinj flows nonzero gradients through R_in back into E_opt (||grad R_in|| > 0, ||grad opt_lora|| > 0).
    """
    info = {}
    py_rng = np.random.default_rng(args.seed + 999)

    def max_grad(pred) -> float:
        mx = 0.0
        for n, p in model.named_parameters():
            if pred(n) and p.grad is not None:
                mx = max(mx, float(p.grad.detach().abs().max().item()))
        return mx

    def norm_grad(pred) -> float:
        s = 0.0
        for n, p in model.named_parameters():
            if pred(n) and p.grad is not None:
                s += float(p.grad.detach().float().pow(2).sum().item())
        return math.sqrt(s)

    # 1) R_in RMS check & order_diff == 0 check (eval mode)
    model.eval()
    with torch.no_grad():
        sample_opts = pools["tool_opt_ids"][:16]
        e_sample = model.encode_option_texts_ids(sample_opts, eos_id, device)
        r_sample = model.reinject_vec(e_sample)
        r_rms = float(r_sample.float().pow(2).mean().sqrt().item())
        emb_rms = model.embed_elem_rms
        rms_ratio = r_rms / max(emb_rms, 1e-8)
        assert 0.8 <= rms_ratio <= 1.2, f"R_in step-0 RMS ratio {rms_ratio:.3f} outside [0.8, 1.2]!"

        # Order invariance on 16-option tool menu
        q_probe = model.encode_prompt_last_q([tok.encode(pools["pos_train"][0]["prompt"], add_special_tokens=False)[:64]], eos_id, device)
        lg_orig = model.score_options(q_probe, e_sample.unsqueeze(0))
        perm = torch.tensor([15, 2, 10, 0, 7, 14, 3, 9, 1, 12, 5, 13, 4, 8, 11, 6], device=device)
        lg_perm = model.score_options(q_probe, e_sample[perm].unsqueeze(0))
        order_diff = float((lg_perm - lg_orig[:, perm]).abs().max().item())
        assert order_diff < 1e-5, f"Menu order_diff violated: {order_diff:.2e}"
        info["rin_step0_rms"] = r_rms
        info["embed_tokens_rms"] = emb_rms
        info["rin_rms_ratio"] = rms_ratio
        info["menu_order_diff"] = order_diff
        print(
            f"[STEP-0 R_IN & ORDER CHECK] R_in_rms={r_rms:.5f} / embed_rms={emb_rms:.5f} = {rms_ratio:.3f}x "
            f"(in [0.8, 1.2])  menu_order_diff={order_diff:.1e}"
        )

    # 2) Gradient isolation & end-to-end R_in -> E_opt flow checks (train mode)
    model.train()

    # 2a) Detached-q L_tool_menu -> layers 0..17 & ctx_lora & W_vocab get EXACT 0.0 grad
    model.zero_grad(set_to_none=True)
    l_tm = compute_tool_menu_loss(model, pools, tok, eos_id, py_rng, device, batch_size=4, detach_q=True)
    l_tm.backward()
    g_wvocab_tm = max_grad(lambda n: "lm_head" in n or "embed_tokens" in n)
    g_low18_tm = max_grad(lambda n: any(f".layers.{k}." in n for k in range(model.opt_split_layer)))
    g_ctxlora_tm = max_grad(lambda n: n.endswith(".lora_A") or n.endswith(".lora_B"))
    g_optlora_tm = norm_grad(lambda n: "opt_lora_" in n)
    assert g_wvocab_tm == 0.0 and g_low18_tm == 0.0 and g_ctxlora_tm == 0.0 and g_optlora_tm > 0.0

    # 2b) L_steer_reinj -> end-to-end gradient through R_in back into E_opt & opt_lora, ZERO W_vocab!
    model.zero_grad(set_to_none=True)
    l_sr = compute_steer_reinj_loss(model, pools, tok, eos_id, py_rng, device, chunk_size=args.chunk_size)
    l_sr.backward()
    g_wvocab_sr = max_grad(lambda n: "lm_head" in n or "embed_tokens" in n)
    g_rin_sr = norm_grad(lambda n: n.startswith("reinj_adapter."))
    g_eopt_sr = norm_grad(lambda n: "opt_lora_" in n or n.startswith("opt_bi.") or n.startswith("opt_head."))
    g_optlora_sr = norm_grad(lambda n: "opt_lora_" in n)
    assert g_wvocab_sr == 0.0, f"W_vocab got grad in L_steer_reinj: {g_wvocab_sr}"
    assert g_rin_sr > 0.0 and g_eopt_sr > 0.0 and g_optlora_sr > 0.0, (
        f"Broken gradient flow in L_steer_reinj: R_in={g_rin_sr}, E_opt={g_eopt_sr}, opt_lora={g_optlora_sr}"
    )

    # 2c) L_tool_reinj -> end-to-end gradient through R_in back into E_opt & opt_lora, ZERO W_vocab!
    model.zero_grad(set_to_none=True)
    l_tr = compute_tool_reinj_loss(model, pools, tok, eos_id, py_rng, device, batch_size=4, chunk_size=args.chunk_size)
    l_tr.backward()
    g_wvocab_tr = max_grad(lambda n: "lm_head" in n or "embed_tokens" in n)
    g_rin_tr = norm_grad(lambda n: n.startswith("reinj_adapter."))
    g_eopt_tr = norm_grad(lambda n: "opt_lora_" in n or n.startswith("opt_bi.") or n.startswith("opt_head."))
    g_optlora_tr = norm_grad(lambda n: "opt_lora_" in n)
    assert g_wvocab_tr == 0.0, f"W_vocab got grad in L_tool_reinj: {g_wvocab_tr}"
    assert g_rin_tr > 0.0 and g_eopt_tr > 0.0 and g_optlora_tr > 0.0, (
        f"Broken gradient flow in L_tool_reinj: R_in={g_rin_tr}, E_opt={g_eopt_tr}, opt_lora={g_optlora_tr}"
    )
    model.zero_grad(set_to_none=True)

    info["grad_checks"] = {
        "opt_enc_max_grad_wvocab": g_wvocab_tm,
        "opt_enc_max_grad_layers_0_17": g_low18_tm,
        "opt_enc_max_grad_ctx_lora": g_ctxlora_tm,
        "steer_reinj_norm_grad_rin": g_rin_sr,
        "steer_reinj_norm_grad_eopt": g_eopt_sr,
        "steer_reinj_norm_grad_opt_lora": g_optlora_sr,
        "tool_reinj_norm_grad_rin": g_rin_tr,
        "tool_reinj_norm_grad_eopt": g_eopt_tr,
        "tool_reinj_norm_grad_opt_lora": g_optlora_tr,
    }
    print(
        f"[STEP-0 GRAD FLOW PASS] opt_enc(W_vocab={g_wvocab_tm:.1e}, L0..17={g_low18_tm:.1e}, ctx={g_ctxlora_tm:.1e}) | "
        f"L_steer_reinj(||R_in||={g_rin_sr:.2e}, ||E_opt||={g_eopt_sr:.2e}, ||opt_lora||={g_optlora_sr:.2e}) | "
        f"L_tool_reinj(||R_in||={g_rin_tr:.2e}, ||E_opt||={g_eopt_tr:.2e}, ||opt_lora||={g_optlora_tr:.2e})"
    )
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="unified_12a")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--p1-multi-ckpt", default=str(HERE / "runs" / "p1_multi" / "model.pt"))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--grad-accum-tok", type=int, default=2)
    ap.add_argument("--tool-menu-batch", type=int, default=8)
    ap.add_argument("--tool-reinj-batch", type=int, default=6)
    ap.add_argument("--trunk-lr", type=float, default=5e-5)
    ap.add_argument("--opt-lr", type=float, default=1.5e-4)
    ap.add_argument("--scalar-lr", type=float, default=5e-3)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--chunk-size", type=int, default=128)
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

    z_multi = np.load(HERE / "data" / "p1_multi_qwen25.npz")
    domains = [
        torch.from_numpy(z_multi["wt103_chunks"].astype(np.int32)),
        torch.from_numpy(z_multi["ts_chunks"].astype(np.int32)),
        torch.from_numpy(z_multi["code_chunks"].astype(np.int32)),
        torch.from_numpy(z_multi["math_sci_chunks"].astype(np.int32)),
    ]
    gl_data = json.loads((HERE / "data" / "glaive_splits.json").read_text(encoding="utf-8"))
    st_data = json.loads((HERE / "data" / "steering_splits.json").read_text(encoding="utf-8"))
    pools = pretokenize_12a_pools(tok, gl_data, st_data, eos_id)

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
        head_dropout=0.1,
        opt_grad_ckpt=True,
        device=device,
    )

    n_loaded = model.load_p1_warmstart(args.p1_multi_ckpt)
    # Calibrate frozen-base h_mean/h_std across balanced 4-domain train mix (128 batches = 131k pos)
    cat_calib = torch.cat([d[:2048] for d in domains], dim=0)
    h_stats = model.calibrate_frozen_h_stats(cat_calib, device, n_batches=128, batch_size=4, seed=42)
    opt_groups, pcounts = model.optimizer_param_groups(
        trunk_lr=args.trunk_lr, opt_lr=args.opt_lr, scalar_lr=args.scalar_lr
    )
    all_trainable = [p for g in opt_groups for p in g["params"]]
    print(
        f"[12a_unified_loop] name={args.name}  git={git_info['git_sha'][:7]}  warmstart={n_loaded} P1_multi keys  "
        f"h_std(min/med/max)={h_stats['h_std_min']:.3f}/{h_stats['h_std_median']:.3f}/{h_stats['h_std_max']:.1f}"
    )
    print(
        f"  base={pcounts['total_base']/1e6:.2f}M (frozen)  trainable={pcounts['total_trainable']/1e6:.3f}M "
        f"(ctx_lora={pcounts['ctx_lora']/1e6:.3f}M + b_head={pcounts['b_head']} @ {args.trunk_lr:.1e} | "
        f"opt_lora={pcounts['opt_lora']/1e6:.3f}M + opt_bi={pcounts['opt_bi']/1e6:.3f}M + "
        f"opt_head={pcounts['opt_head']/1e6:.3f}M + R_in={pcounts['reinj_adapter']/1e6:.3f}M @ {args.opt_lr:.1e})"
    )

    step0_info = run_step0_assertions(model, domains, pools, tok, eos_id, args, device)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    warmup_steps = max(1, int(round(args.steps * args.warmup_frac)))
    opt = torch.optim.AdamW(opt_groups, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warmup_steps)
        * 0.5
        * (1.0 + math.cos(math.pi * min(1.0, s / max(1, args.steps)))),
    )

    data_rng = torch.Generator().manual_seed(args.seed + 100)
    py_rng = np.random.default_rng(args.seed + 2026)

    run_dir = HERE / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    resume_path = run_dir / "ckpt_resume.pt"
    start_step = 0
    elapsed_prior = 0.0

    if args.resume and resume_path.exists():
        rck = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(rck["trainable_state"])
        opt.load_state_dict(rck["opt_state"])
        sched.load_state_dict(rck["sched_state"])
        data_rng.set_state(rck["data_rng_state"])
        py_rng.bit_generator.state = rck["py_rng_state"]
        start_step = int(rck["next_step"])
        elapsed_prior = float(rck["elapsed_s"])
        print(f"[RESUME] Loaded {resume_path} at step {start_step}/{args.steps} (prior {elapsed_prior:.1f}s)")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()

    for step in range(start_step, args.steps):
        opt.zero_grad(set_to_none=True)

        # 1) 1.0 * L_tok (4-domain balanced static S2 prose, 2,048 tok/step across 2 micro-batches)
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

        # 2) 1.0 * L_tool_menu (16-option tool menus: 60% pos / 40% true NULL)
        l_tm = compute_tool_menu_loss(model, pools, tok, eos_id, py_rng, device, batch_size=args.tool_menu_batch)
        assert torch.isfinite(l_tm), f"Non-finite L_tool_menu at step {step}"
        (1.0 * l_tm).backward()

        # 3) 0.5 * L_tool_reinj (silent continuous R_in(e_tool) -> target JSON args)
        l_tr = compute_tool_reinj_loss(
            model, pools, tok, eos_id, py_rng, device, batch_size=args.tool_reinj_batch, chunk_size=args.chunk_size
        )
        assert torch.isfinite(l_tr), f"Non-finite L_tool_reinj at step {step}"
        (0.5 * l_tr).backward()

        # 4) 1.0 * L_steer_reinj (all 6 silent steering modes + 1 no-injection plain prose control)
        l_sr = compute_steer_reinj_loss(model, pools, tok, eos_id, py_rng, device, chunk_size=args.chunk_size)
        assert torch.isfinite(l_sr), f"Non-finite L_steer_reinj at step {step}"
        (1.0 * l_sr).backward()

        # 5) 0.5 * L_steer_menu (6 cued positive + 2 uncued NULL over 6-mode active menu)
        l_sm = compute_steer_menu_loss(model, pools, tok, eos_id, py_rng, device)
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
                f"step {step:>4}/{args.steps}  tok={l_tok_val:.3f}  t_menu={l_tm.item():.3f}  t_reinj={l_tr.item():.3f}  "
                f"s_reinj={l_sr.item():.3f}  s_menu={l_sm.item():.3f}  b_opt={model.opt_head.b_opt.item():.2f}  "
                f"vram={vram:.0f}MiB  ({el:.0f}s)"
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
        "train_seconds": total_s,
        "peak_vram_mb": peak_vram,
    }
    torch.save(ckpt, run_dir / "model.pt")
    (run_dir / "train_summary.json").write_text(
        json.dumps({k: v for k, v in ckpt.items() if k != "trainable_state"}, indent=2) + "\n"
    )
    print(
        f"Done {args.name} in {total_s:.1f}s (peak VRAM {peak_vram:.0f} MiB, scalars={learned_scalars}). "
        f"Saved {run_dir / 'model.pt'}"
    )


if __name__ == "__main__":
    main()
