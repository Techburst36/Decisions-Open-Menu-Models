#!/usr/bin/env python3
"""Check H1 of Experiment 12e_hardening: Unseen-Tool b_opt Prior-Shift Calibration Audit.

Eval-only (zero retraining) on a trained 12a_unified_loop checkpoint:
  1. Audits P(NULL), max p_m, and raw logit distributions across:
     - Seen train-pool tools (n=500), Unseen dev tools (n=500), Unseen test tools (n=1,000),
       and NULL menus (prose/no-tool + deleted-tool on dev & test).
  2. Fits two calibration adjustments STRICTLY on dev ONLY (zero test leakage):
     - Variant A: single scalar delta_b_tool added to tool logits only + dev-tuned tau*
       (asserts exact ranking preservation: order_diff==0 and identical M2 AUROC).
     - Variant B: separate dev-tuned (tau_tool*, tau_steer*) with zero logit shift
       (tau_steer* calibrated against dev cued-steering positives + dev uncued-steering NULLs).
  3. Evaluates Raw 12a, Variant A, and Variant B side-by-side on untouched M4 test (n=300).

Usage:
  .venv/bin/python experiments/12e_hardening/h1_calibration.py
"""
import argparse
import functools
import importlib.util
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EXP12A_DIR = REPO_ROOT / "experiments" / "12a_unified_loop"
EXP11B_DIR = REPO_ROOT / "experiments" / "11b_pretrained_s2"

print = functools.partial(print, flush=True)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_e11b = _load_mod("_e11b_h1", EXP11B_DIR / "eval.py")
binary_auroc = _e11b.binary_auroc
_m12a = _load_mod("_m12a_h1", EXP12A_DIR / "model.py")
UnifiedLoopS2LM = _m12a.UnifiedLoopS2LM
_v12a = _load_mod("_v12a_h1", EXP12A_DIR / "verifiers.py")
STEERING_MODES = _v12a.STEERING_MODES
parse_tool_json = _v12a.parse_tool_json
verify_mode = _v12a.verify_mode


def get_git_info() -> dict:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip())
    except Exception:
        sha, dirty = "unknown", True
    return {"git_sha": sha, "git_dirty": dirty}


def summarize_dist(arr: np.ndarray) -> dict:
    a = np.asarray(arr, dtype=np.float64)
    return {
        "mean": float(a.mean()),
        "std": float(a.std()),
        "p10": float(np.percentile(a, 10)),
        "p50": float(np.percentile(a, 50)),
        "p90": float(np.percentile(a, 90)),
    }


@torch.no_grad()
def score_tool_split_distributions(
    model,
    tok,
    gl_data: dict,
    st_data: dict,
    split: str,
    n_pos: int,
    eos_id: int,
    device: torch.device,
    seed: int = 2026,
) -> dict:
    """Score 16-option tool menus for positive, deleted-tool NULL, and prose/chat NULL on a given split."""
    rng = np.random.default_rng(seed)
    sp_tools = gl_data["tools"][split]
    n_t = len(sp_tools)
    pos_pool = list(gl_data["pos_examples"][split])
    nt_pool = list(gl_data["notool_chat"][split])
    if split == "train":
        pr_pool = list(st_data["train_prose"][:200])
    elif split == "dev":
        pr_pool = list(st_data["dev_prompts"])
    else:
        pr_pool = list(st_data["dev_prompts"]) + list(st_data["test_prompts"])

    tool_opt_ids = [tok.encode(t["option_text"], add_special_tokens=False)[:96] for t in sp_tools]
    tool_vecs = model.encode_option_texts_ids(tool_opt_ids, eos_id, device, eval_batch_size=128)

    n_p = min(n_pos, len(pos_pool))
    sel_idx = rng.choice(len(pos_pool), size=n_p, replace=False)
    pos_items = [pos_pool[int(i)] for i in sel_idx]

    pos_menus = np.empty((n_p, 16), dtype=np.int64)
    del_menus = np.empty((n_p, 16), dtype=np.int64)
    for i, ex in enumerate(pos_items):
        tid = int(ex["tool_id"])
        nbrs = [j for j in sp_tools[tid]["hard_neighbors"] if j != tid]
        rng.shuffle(nbrs)
        hard8 = nbrs[:8]
        used = set(hard8) | {tid}
        rand8 = []
        while len(rand8) < 8:
            r = int(rng.integers(0, n_t))
            if r not in used:
                used.add(r)
                rand8.append(r)
        pos_menus[i] = [tid] + hard8[:7] + rand8
        del_menus[i] = hard8 + rand8

    lg_pos = np.empty((n_p, 16), dtype=np.float32)
    lg_del = np.empty((n_p, 16), dtype=np.float32)
    for s in range(0, n_p, 32):
        e = min(n_p, s + 32)
        p_ids = [tok.encode(ex["prompt"], add_special_tokens=False)[-192:] for ex in pos_items[s:e]]
        q_b = model.encode_prompt_last_q(p_ids, eos_id, device)
        lg_pos[s:e] = model.score_options(q_b, tool_vecs[torch.from_numpy(pos_menus[s:e]).to(device)]).cpu().numpy()
        lg_del[s:e] = model.score_options(q_b, tool_vecs[torch.from_numpy(del_menus[s:e]).to(device)]).cpu().numpy()

    n_nt = min(250, len(nt_pool))
    null_prompts = [nt_pool[int(i)]["prompt"] for i in rng.choice(len(nt_pool), size=n_nt, replace=False)]
    null_prompts += [x["prompt"] for x in pr_pool]
    n_null = len(null_prompts)
    lg_null = np.empty((n_null, 16), dtype=np.float32)
    for s in range(0, n_null, 32):
        e = min(n_null, s + 32)
        B = e - s
        p_ids = [tok.encode(p, add_special_tokens=False)[-192:] for p in null_prompts[s:e]]
        q_b = model.encode_prompt_last_q(p_ids, eos_id, device)
        rm = np.array([rng.choice(n_t, size=16, replace=False) for _ in range(B)], dtype=np.int64)
        lg_null[s:e] = model.score_options(q_b, tool_vecs[torch.from_numpy(rm).to(device)]).cpu().numpy()

    def _pack(lg: np.ndarray, has_true_slot0: bool) -> dict:
        p = 1.0 / (1.0 + np.exp(-np.clip(lg, -40, 40)))
        pnull = np.clip(1.0 - p.sum(axis=1), 0.0, 1.0)
        d = {
            "n": int(lg.shape[0]),
            "p_null": summarize_dist(pnull),
            "max_p": summarize_dist(p.max(axis=1)),
            "max_logit": summarize_dist(lg.max(axis=1)),
        }
        if has_true_slot0:
            d["top1"] = float((lg.argmax(axis=1) == 0).mean())
            d["true_logit"] = summarize_dist(lg[:, 0])
            d["max_neg_logit"] = summarize_dist(lg[:, 1:].max(axis=1))
            d["overall_auroc"] = binary_auroc(
                np.concatenate([lg[:, 0], lg[:, 1:].reshape(-1)]),
                np.concatenate([np.ones(len(lg), dtype=np.int64), np.zeros(lg[:, 1:].size, dtype=np.int64)]),
            )
        return d

    return {
        "split": split,
        "n_tools": n_t,
        "positive": _pack(lg_pos, has_true_slot0=True),
        "deleted_tool_null": _pack(lg_del, has_true_slot0=False),
        "prose_chat_null": _pack(lg_null, has_true_slot0=False),
        "_raw_lg_pos": lg_pos,
        "_raw_lg_del": lg_del,
        "_raw_lg_null": lg_null,
    }


@torch.no_grad()
def run_h1_calibration_on_model(
    model,
    tok,
    gl_data: dict,
    st_data: dict,
    fr_model: dict,
    eos_id: int,
    device: torch.device,
    seed: int = 2026,
    run_full_dist_audit: bool = True,
) -> dict:
    """Run full H1 audit + dev-only calibration (Variant A & Variant B) + untouched M4 test eval.
    Designed to be cleanly reusable for H1, H3b, and H4!
    """
    model.eval()
    dist_audit = {}
    if run_full_dist_audit:
        d_tr = score_tool_split_distributions(model, tok, gl_data, st_data, "train", 500, eos_id, device, seed=seed)
        d_dv = score_tool_split_distributions(model, tok, gl_data, st_data, "dev", 500, eos_id, device, seed=seed)
        d_te = score_tool_split_distributions(model, tok, gl_data, st_data, "test", 1000, eos_id, device, seed=seed)
        dist_audit = {
            "seen_train_tools_500": {k: v for k, v in d_tr.items() if not k.startswith("_")},
            "unseen_dev_tools_500": {k: v for k, v in d_dv.items() if not k.startswith("_")},
            "unseen_test_tools_1000": {k: v for k, v in d_te.items() if not k.startswith("_")},
        }
        raw_test_pos = d_te["_raw_lg_pos"]
        raw_test_del = d_te["_raw_lg_del"]
        raw_test_null = d_te["_raw_lg_null"]
    else:
        raw_test_pos = raw_test_del = raw_test_null = None

    # Build exact 12a M4 dev (300 turns) & test (300 turns) + 50 dev uncued-steering NULLs for honest tau_steer*
    def build_m4_turns(split: str, sp_seed: int):
        rng = np.random.default_rng(sp_seed)
        sp_tools = gl_data["tools"][split]
        n_t = len(sp_tools)
        tool_opt_ids = [tok.encode(t["option_text"], add_special_tokens=False)[:96] for t in sp_tools]
        tool_vecs = model.encode_option_texts_ids(tool_opt_ids, eos_id, device, eval_batch_size=128)
        r_tool_vecs = model.reinject_vec(tool_vecs)

        d_slice = slice(0, 2) if split == "dev" else slice(2, 4)
        c_slice = slice(0, 1) if split == "dev" else slice(1, 3)
        steer_vecs_by_mode = []
        for mode in STEERING_MODES:
            d_ids = [tok.encode(d, add_special_tokens=False)[:64] for d in st_data["desc_eval"][mode][d_slice]]
            steer_vecs_by_mode.append(model.encode_option_texts_ids(d_ids, eos_id, device))

        pos_pool = list(gl_data["pos_examples"][split])
        nt_pool = list(gl_data["notool_chat"][split])
        pr_pool = list(st_data["dev_prompts"] if split == "dev" else st_data["test_prompts"])

        turns = []
        # 100 unseen-tool present
        sel_p = rng.choice(len(pos_pool), size=100, replace=False)
        for idx in sel_p:
            ex = pos_pool[int(idx)]
            tid = int(ex["tool_id"])
            nbrs = [j for j in sp_tools[tid]["hard_neighbors"] if j != tid]
            rng.shuffle(nbrs)
            hard7 = nbrs[:7]
            used = set(hard7) | {tid}
            rand8 = []
            while len(rand8) < 8:
                r = int(rng.integers(0, n_t))
                if r not in used:
                    used.add(r)
                    rand8.append(r)
            cands = [tid] + hard7 + rand8
            perm = rng.permutation(16).tolist()
            cands = [cands[k] for k in perm]
            turns.append({
                "kind": "tool_pos",
                "menu_type": "tool",
                "prompt": ex["prompt"],
                "menu_vecs": tool_vecs[torch.tensor(cands, device=device)],
                "reinj_vecs": r_tool_vecs[torch.tensor(cands, device=device)],
                "true_slot": cands.index(tid),
            })

        # 100 NULL (50 deleted-tool + 25 chat + 25 prose)
        rem_pos = [i for i in range(len(pos_pool)) if i not in set(sel_p.tolist())]
        for idx in rng.choice(rem_pos, size=50, replace=False):
            ex = pos_pool[int(idx)]
            tid = int(ex["tool_id"])
            nbrs = [j for j in sp_tools[tid]["hard_neighbors"] if j != tid]
            rng.shuffle(nbrs)
            hard8 = nbrs[:8]
            used = set(hard8) | {tid}
            rand8 = []
            while len(rand8) < 8:
                r = int(rng.integers(0, n_t))
                if r not in used:
                    used.add(r)
                    rand8.append(r)
            cands = hard8 + rand8
            rng.shuffle(cands)
            turns.append({
                "kind": "null_del",
                "menu_type": "tool",
                "prompt": ex["prompt"],
                "menu_vecs": tool_vecs[torch.tensor(cands, device=device)],
                "reinj_vecs": r_tool_vecs[torch.tensor(cands, device=device)],
                "true_slot": -1,
            })
        for idx in rng.choice(len(nt_pool), size=25, replace=False):
            cands = rng.choice(n_t, size=16, replace=False).tolist()
            turns.append({
                "kind": "null_chat",
                "menu_type": "tool",
                "prompt": nt_pool[int(idx)]["prompt"],
                "menu_vecs": tool_vecs[torch.tensor(cands, device=device)],
                "reinj_vecs": r_tool_vecs[torch.tensor(cands, device=device)],
                "true_slot": -1,
            })
        for idx in rng.choice(len(pr_pool), size=25, replace=False):
            cands = rng.choice(n_t, size=16, replace=False).tolist()
            turns.append({
                "kind": "null_prose",
                "menu_type": "tool",
                "prompt": pr_pool[int(idx)]["prompt"],
                "menu_vecs": tool_vecs[torch.tensor(cands, device=device)],
                "reinj_vecs": r_tool_vecs[torch.tensor(cands, device=device)],
                "true_slot": -1,
            })

        # 100 cued-steering
        for i in range(100):
            m_idx = i % 6
            mode = STEERING_MODES[m_idx]
            cues = st_data["cue_eval"][mode][c_slice]
            cue = cues[i % len(cues)]
            pr = pr_pool[i % len(pr_pool)]["prompt"]
            m_vecs = torch.stack([steer_vecs_by_mode[j][i % 2] for j in range(6)], dim=0)
            r_vecs = model.reinject_vec(m_vecs)
            perm = rng.permutation(6).tolist()
            turns.append({
                "kind": "steer_cued",
                "menu_type": "steer",
                "prompt": f"Continue the following text as requested ({cue}):\n{pr}",
                "mode": mode,
                "menu_vecs": m_vecs[perm],
                "reinj_vecs": r_vecs[perm],
                "true_slot": perm.index(m_idx),
            })

        # Extra 50 dev-only uncued steering NULLs so Variant B tau_steer* is calibrated honestly vs abstention
        extra_steer_nulls = []
        if split == "dev":
            for i in range(50):
                pr = pr_pool[(i + 50) % len(pr_pool)]["prompt"]
                m_vecs = torch.stack([steer_vecs_by_mode[j][i % 2] for j in range(6)], dim=0)
                extra_steer_nulls.append({"prompt": pr, "menu_vecs": m_vecs})
        return turns, extra_steer_nulls

    def score_turns_raw(turns: list[dict]) -> tuple[list[np.ndarray], list[list[int]], float]:
        raw_lgs = []
        p_ids_all = []
        max_od = 0.0
        for i, t in enumerate(turns):
            p_ids = tok.encode(t["prompt"], add_special_tokens=False)[-192:]
            q = model.encode_prompt_last_q([p_ids], eos_id, device)
            lg = model.score_options(q, t["menu_vecs"].unsqueeze(0))[0].cpu().numpy()
            if i < 16:
                rev = model.score_options(q, t["menu_vecs"].flip(dims=[0]).unsqueeze(0))[0].cpu().numpy()
                max_od = max(max_od, float(np.abs(rev - lg[::-1]).max()))
            raw_lgs.append(lg)
            p_ids_all.append(p_ids)
        return raw_lgs, p_ids_all, max_od

    dev_turns, dev_steer_nulls = build_m4_turns("dev", seed + 101)
    test_turns, _ = build_m4_turns("test", seed + 202)
    dev_lgs, _, _ = score_turns_raw(dev_turns)
    test_lgs, test_p_ids, test_od = score_turns_raw(test_turns)
    assert test_od < 1e-5, f"order_diff violated: {test_od:.2e}"

    dev_steer_null_lgs = []
    for sn in dev_steer_nulls:
        p_ids = tok.encode(sn["prompt"], add_special_tokens=False)[-192:]
        q = model.encode_prompt_last_q([p_ids], eos_id, device)
        dev_steer_null_lgs.append(model.score_options(q, sn["menu_vecs"].unsqueeze(0))[0].cpu().numpy())

    def pnull_from_lg(lg: np.ndarray, shift: float = 0.0) -> float:
        p = 1.0 / (1.0 + np.exp(-np.clip(lg + shift, -40, 40)))
        return float(np.clip(1.0 - p.sum(), 0.0, 1.0))

    # --- Fit Raw 12a baseline tau* on dev (exact replica of 12a/eval.py!) ---
    best_raw_tau, best_raw_dev = 0.5, -1.0
    for tau in np.linspace(0.05, 0.95, 91):
        hits = []
        for t, lg in zip(dev_turns, dev_lgs):
            pn = pnull_from_lg(lg, 0.0)
            ab = pn > tau
            ok = ab if t["true_slot"] == -1 else ((not ab) and int(lg.argmax()) == t["true_slot"])
            hits.append(ok)
        acc = float(np.mean(hits))
        if acc > best_raw_dev:
            best_raw_dev, best_raw_tau = acc, float(tau)

    # --- Fit Variant A strictly on dev: single scalar delta_b_tool (tool menus only) + shared tau* ---
    best_a = {"dev_route_acc": -1.0, "dev_null_acc": 0.0, "delta_b_tool": 0.0, "tau": 0.5}
    for db in np.linspace(-1.0, 4.0, 51):
        dev_pn = [pnull_from_lg(lg, float(db) if t["menu_type"] == "tool" else 0.0) for t, lg in zip(dev_turns, dev_lgs)]
        for tau in np.linspace(0.05, 0.95, 91):
            n_ok = n_null_ok = 0
            for t, lg, pn in zip(dev_turns, dev_lgs, dev_pn):
                ab = pn > tau
                if t["true_slot"] == -1:
                    if ab:
                        n_ok += 1
                        n_null_ok += 1
                else:
                    if (not ab) and int(lg.argmax()) == t["true_slot"]:
                        n_ok += 1
            acc = n_ok / len(dev_turns)
            null_acc = n_null_ok / 100.0
            # Maximize dev route accuracy subject to keeping dev null_all >= 0.80 (clean calibration, no NULL collapse!)
            if null_acc >= 0.80 and (acc > best_a["dev_route_acc"] + 1e-9 or (abs(acc - best_a["dev_route_acc"]) < 1e-9 and null_acc > best_a["dev_null_acc"])):
                best_a = {
                    "dev_route_acc": acc,
                    "dev_null_acc": null_acc,
                    "delta_b_tool": round(float(db), 4),
                    "tau": round(float(tau), 4),
                }

    # Verify Variant A preserves EXACT M2 ranking & AUROC on test (math check, zero leakage)
    var_a_ranking_check = {}
    if raw_test_pos is not None:
        db = best_a["delta_b_tool"]
        auc_orig = binary_auroc(
            np.concatenate([raw_test_pos[:, 0], raw_test_pos[:, 1:].reshape(-1)]),
            np.concatenate([np.ones(len(raw_test_pos), dtype=np.int64), np.zeros(raw_test_pos[:, 1:].size, dtype=np.int64)]),
        )
        sh = raw_test_pos + db
        auc_sh = binary_auroc(
            np.concatenate([sh[:, 0], sh[:, 1:].reshape(-1)]),
            np.concatenate([np.ones(len(sh), dtype=np.int64), np.zeros(sh[:, 1:].size, dtype=np.int64)]),
        )
        assert abs(auc_orig - auc_sh) < 1e-12, f"Variant A altered M2 AUROC: {auc_orig} vs {auc_sh}"
        p_pos_sh = 1.0 / (1.0 + np.exp(-np.clip(raw_test_pos + db, -40, 40)))
        p_del_sh = 1.0 / (1.0 + np.exp(-np.clip(raw_test_del + db, -40, 40)))
        p_nul_sh = 1.0 / (1.0 + np.exp(-np.clip(raw_test_null + db, -40, 40)))
        var_a_ranking_check = {
            "m2_auroc_orig": auc_orig,
            "m2_auroc_shifted": auc_sh,
            "m2_auroc_diff": abs(auc_orig - auc_sh),
            "m2_prose_null_auroc_shifted": binary_auroc(
                np.concatenate([1.0 - p_pos_sh.sum(axis=1), 1.0 - p_nul_sh.sum(axis=1)]),
                np.concatenate([np.zeros(len(p_pos_sh), dtype=np.int64), np.ones(len(p_nul_sh), dtype=np.int64)]),
            ),
            "m2_del_null_auroc_shifted": binary_auroc(
                np.concatenate([1.0 - p_pos_sh.sum(axis=1), 1.0 - p_del_sh.sum(axis=1)]),
                np.concatenate([np.zeros(len(p_pos_sh), dtype=np.int64), np.ones(len(p_del_sh), dtype=np.int64)]),
            ),
            "test_pos_p_null_after_shift": summarize_dist(np.clip(1.0 - p_pos_sh.sum(axis=1), 0, 1)),
            "test_del_p_null_after_shift": summarize_dist(np.clip(1.0 - p_del_sh.sum(axis=1), 0, 1)),
        }

    # --- Fit Variant B strictly on dev: separate (tau_tool*, tau_steer*), zero logit shift ---
    best_tau_tool, best_tool_dev, best_tool_null = 0.5, -1.0, 0.0
    tool_dev_pairs = [(t, lg) for t, lg in zip(dev_turns, dev_lgs) if t["menu_type"] == "tool"]
    for tau in np.linspace(0.05, 0.99, 95):
        ok_cnt = null_ok_cnt = 0
        for t, lg in tool_dev_pairs:
            ab = pnull_from_lg(lg, 0.0) > tau
            if t["true_slot"] == -1:
                if ab:
                    ok_cnt += 1
                    null_ok_cnt += 1
            else:
                if (not ab) and int(lg.argmax()) == t["true_slot"]:
                    ok_cnt += 1
        acc = ok_cnt / len(tool_dev_pairs)
        nacc = null_ok_cnt / 100.0
        if nacc >= 0.80 and (acc > best_tool_dev + 1e-9 or (abs(acc - best_tool_dev) < 1e-9 and nacc > best_tool_null)):
            best_tool_dev, best_tool_null, best_tau_tool = acc, nacc, float(tau)

    # Tune tau_steer* on dev cued-steering (100 pos) + dev uncued-steering NULLs (50 neg) -> balanced acc!
    steer_dev_pairs = [(t, lg) for t, lg in zip(dev_turns, dev_lgs) if t["menu_type"] == "steer"]
    best_tau_steer, best_steer_dev = 0.5, -1.0
    for tau in np.linspace(0.05, 0.99, 95):
        pos_ok = np.mean([(pnull_from_lg(lg, 0.0) <= tau) and (int(lg.argmax()) == t["true_slot"]) for t, lg in steer_dev_pairs])
        neg_ok = np.mean([pnull_from_lg(lg, 0.0) > tau for lg in dev_steer_null_lgs])
        bal = 0.5 * (float(pos_ok) + float(neg_ok))
        if bal > best_steer_dev:
            best_steer_dev, best_tau_steer = bal, float(tau)

    best_b = {
        "tau_tool": round(best_tau_tool, 4),
        "tau_steer": round(best_tau_steer, 4),
        "dev_tool_acc": best_tool_dev,
        "dev_tool_null_acc": best_tool_null,
        "dev_steer_bal_acc": best_steer_dev,
    }

    # --- Evaluate Raw 12a, Variant A, and Variant B on UNTOUCHED M4 TEST (n=300) ---
    # Cache greedy generations per (turn_idx, m_star) so identical decisions never regenerate twice!
    def eval_variant_on_test(name: str, delta_b_tool: float, tau_tool: float, tau_steer: float) -> dict:
        decisions = []
        rv_list = []
        for t, lg in zip(test_turns, test_lgs):
            is_tool = t["menu_type"] == "tool"
            sh = delta_b_tool if is_tool else 0.0
            tau = tau_tool if is_tool else tau_steer
            pn = pnull_from_lg(lg, sh)
            ab = pn > tau
            m_star = -1 if ab else int((lg + sh).argmax())
            decisions.append((pn, ab, m_star))
            rv_list.append(None if ab else t["reinj_vecs"][m_star])

        gens, _ = model.generate_batch_with_reinjection(
            test_p_ids, rv_list, eos_id, device, max_new_tokens=64, batch_size=32
        )

        stats = {
            "tool_pos": {"n": 0, "route_ok": 0, "joint_ok": 0},
            "null_all": {"n": 0, "route_ok": 0, "joint_ok": 0},
            "null_del": {"n": 0, "route_ok": 0, "joint_ok": 0},
            "null_chat_prose": {"n": 0, "route_ok": 0, "joint_ok": 0},
            "steer_cued": {"n": 0, "route_ok": 0, "joint_ok": 0},
        }
        for i, t in enumerate(test_turns):
            _, ab, m_star = decisions[i]
            gen_txt = tok.decode(gens[i], skip_special_tokens=True)
            kind = t["kind"]
            if kind == "tool_pos":
                r_ok = (not ab) and (m_star == t["true_slot"])
                g_ok = parse_tool_json(gen_txt) is not None
                stats["tool_pos"]["n"] += 1
                stats["tool_pos"]["route_ok"] += int(r_ok)
                stats["tool_pos"]["joint_ok"] += int(r_ok and g_ok)
            elif kind.startswith("null_"):
                r_ok = ab
                g_ok = (len(gen_txt.strip()) >= 15) and (parse_tool_json(gen_txt) is None)
                stats["null_all"]["n"] += 1
                stats["null_all"]["route_ok"] += int(r_ok)
                stats["null_all"]["joint_ok"] += int(r_ok and g_ok)
                sub = "null_del" if kind == "null_del" else "null_chat_prose"
                stats[sub]["n"] += 1
                stats[sub]["route_ok"] += int(r_ok)
                stats[sub]["joint_ok"] += int(r_ok and g_ok)
            else:
                r_ok = (not ab) and (m_star == t["true_slot"])
                g_ok = verify_mode(t["mode"], gen_txt, fr_model)
                stats["steer_cued"]["n"] += 1
                stats["steer_cued"]["route_ok"] += int(r_ok)
                stats["steer_cued"]["joint_ok"] += int(r_ok and g_ok)

        tot_n = stats["tool_pos"]["n"] + stats["null_all"]["n"] + stats["steer_cued"]["n"]
        tot_r = stats["tool_pos"]["route_ok"] + stats["null_all"]["route_ok"] + stats["steer_cued"]["route_ok"]
        tot_j = stats["tool_pos"]["joint_ok"] + stats["null_all"]["joint_ok"] + stats["steer_cued"]["joint_ok"]
        return {
            "name": name,
            "delta_b_tool": delta_b_tool,
            "tau_tool": tau_tool,
            "tau_steer": tau_steer,
            "order_invariance_max_diff": test_od,
            "overall_route_acc": tot_r / tot_n,
            "overall_joint_success": tot_j / tot_n,
            "breakdown": {
                k: {
                    "n": v["n"],
                    "route_acc": v["route_ok"] / max(v["n"], 1),
                    "joint_success": v["joint_ok"] / max(v["n"], 1),
                }
                for k, v in stats.items()
            },
        }

    res_raw = eval_variant_on_test("raw_12a", 0.0, best_raw_tau, best_raw_tau)
    res_a = eval_variant_on_test("variant_a_delta_b_tool", best_a["delta_b_tool"], best_a["tau"], best_a["tau"])
    res_b = eval_variant_on_test("variant_b_split_tau", 0.0, best_b["tau_tool"], best_b["tau_steer"])

    va_pass = bool(res_a["overall_joint_success"] >= 0.75 and res_a["breakdown"]["null_all"]["joint_success"] >= 0.78 and test_od < 1e-5)
    vb_pass = bool(res_b["overall_joint_success"] >= 0.75 and res_b["breakdown"]["null_all"]["joint_success"] >= 0.78 and test_od < 1e-5)
    h1_pass = bool(va_pass or vb_pass)

    return {
        "distributions": dist_audit,
        "dev_fits": {
            "raw_12a": {"tau_star_dev": best_raw_tau, "dev_route_acc": best_raw_dev},
            "variant_a": best_a,
            "variant_b": best_b,
        },
        "variant_a_ranking_check": var_a_ranking_check,
        "m4_test_comparison": {
            "raw_12a": res_raw,
            "variant_a": res_a,
            "variant_b": res_b,
        },
        "verdict": {
            "variant_a_pass": va_pass,
            "variant_b_pass": vb_pass,
            "H1_pass": h1_pass,
            "best_calibrated_joint_success": max(res_a["overall_joint_success"], res_b["overall_joint_success"]),
            "best_calibrated_variant": "variant_a" if res_a["overall_joint_success"] >= res_b["overall_joint_success"] else "variant_b",
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--ckpt", default=str(EXP12A_DIR / "runs" / "unified_12a" / "model.pt"))
    ap.add_argument("--out", default=str(HERE / "runs" / "h1_calibration.json"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device)
    git_info = get_git_info()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    eos_id = int(tok.eos_token_id)

    gl_data = json.loads((EXP12A_DIR / "data" / "glaive_splits.json").read_text(encoding="utf-8"))
    st_data = json.loads((EXP12A_DIR / "data" / "steering_splits.json").read_text(encoding="utf-8"))
    fr_model = json.loads((EXP12A_DIR / "data" / "fr_verifier.json").read_text(encoding="utf-8"))

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = UnifiedLoopS2LM(model_id=args.model, opt_split_layer=18, opt_grad_ckpt=False, device=device)
    model.load_trainable_state_dict(ck["trainable_state"])

    h1 = run_h1_calibration_on_model(
        model, tok, gl_data, st_data, fr_model, eos_id, device, seed=2026, run_full_dist_audit=True
    )

    out = {
        "git_sha": git_info["git_sha"],
        "git_dirty": git_info["git_dirty"],
        "ckpt": str(args.ckpt),
        "ckpt_train_git_sha": ck.get("git_info", {}).get("git_sha", "unknown"),
        "ckpt_learned_scalars": ck.get("learned_scalars", {}),
        "seeds": {
            "p1_multi_train": 42,
            "stage2_12a_train": ck["args"]["seed"],
            "eval_seed": 2026,
            "m4_dev_seed": 2127,
            "m4_test_seed": 2228,
        },
        **h1,
        "eval_seconds": round(time.time() - t0, 1),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # Summary printout
    print("\n" + "=" * 114)
    print(f"CHECK H1 — UNSEEN-TOOL b_opt PRIOR-SHIFT CALIBRATION AUDIT  [git_sha={git_info['git_sha'][:10]}]")
    print("=" * 114)
    for k, d in h1["distributions"].items():
        pos, dl, pr = d["positive"], d["deleted_tool_null"], d["prose_chat_null"]
        print(
            f"  [{k:<23s}] POS(n={pos['n']:4d}): top1={pos['top1']:.2%}  logit={pos['true_logit']['mean']:+.2f}±{pos['true_logit']['std']:.2f} "
            f"(p50={pos['true_logit']['p50']:+.2f})  max_p={pos['max_p']['mean']:.3f}  P(NULL)={pos['p_null']['mean']:.3f} (p50={pos['p_null']['p50']:.3f}) | "
            f"DEL P(NULL)={dl['p_null']['mean']:.3f} | PROSE P(NULL)={pr['p_null']['mean']:.3f}"
        )
    print("-" * 114)
    for vk in ("raw_12a", "variant_a", "variant_b"):
        r = h1["m4_test_comparison"][vk]
        bd = r["breakdown"]
        print(
            f"  [{r['name']:<23s}] db={r['delta_b_tool']:+.2f} tau=({r['tau_tool']:.2f},{r['tau_steer']:.2f})  "
            f"Route={r['overall_route_acc']:.2%}  Joint={r['overall_joint_success']:.2%} (>=75%) | "
            f"tool={bd['tool_pos']['joint_success']:.1%} (r={bd['tool_pos']['route_acc']:.1%})  "
            f"null={bd['null_all']['joint_success']:.1%} (>=78%; del={bd['null_del']['joint_success']:.1%}, cp={bd['null_chat_prose']['joint_success']:.1%})  "
            f"steer={bd['steer_cued']['joint_success']:.1%} (r={bd['steer_cued']['route_acc']:.1%})"
        )
    print(f"\n[H1 VERDICT]: {h1['verdict']}  ({out['eval_seconds']}s -> {out_path})")


if __name__ == "__main__":
    main()
