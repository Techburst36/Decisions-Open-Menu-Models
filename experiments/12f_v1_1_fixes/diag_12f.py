#!/usr/bin/env python3
"""Task 1.3 (12f Phase 1): M4 logit-shift & steer_cued diagnostic on frozen 12a Qwen2.5-0.5B. NO TRAINING.

Usage:
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python experiments/12f_v1_1_fixes/diag_12f.py
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    EXP12A_DIR,
    get_git_info,
    load_12a,
    load_data,
    load_mod,
    print,
    summarize_dist,
    write_json,
)

_ev = load_mod("_eval12a_ro", EXP12A_DIR / "eval.py")
STEERING_MODES = _ev.STEERING_MODES
verify_mode = _ev.verify_mode
parse_tool_json = _ev.parse_tool_json


@torch.no_grad()
def encode_prompts_batched(model, tok, prompts: list[str], eos_id: int, device: torch.device, max_len: int = 192, bs: int = 32) -> torch.Tensor:
    outs = []
    for s in range(0, len(prompts), bs):
        batch_ids = [tok.encode(p, add_special_tokens=False)[-max_len:] for p in prompts[s : s + bs]]
        outs.append(model.encode_prompt_last_q(batch_ids, eos_id, device).float())
    return torch.cat(outs, dim=0)


def sample_16_menu(rng, sp_tools: list[dict], tid: int, include_true: bool) -> tuple[list[int], int]:
    n_t = len(sp_tools)
    nbrs = [int(j) for j in sp_tools[tid].get("hard_neighbors", []) if int(j) != tid]
    rng.shuffle(nbrs)
    n_hard = 7 if include_true else 8
    hard = nbrs[:n_hard]
    used = set(hard) | {tid}
    n_rand = 16 - len(hard) - (1 if include_true else 0)
    rand = []
    while len(rand) < n_rand:
        r = int(rng.integers(0, n_t))
        if r not in used:
            used.add(r)
            rand.append(r)
    cands = ([tid] if include_true else []) + hard + rand
    perm = rng.permutation(len(cands)).tolist()
    cands = [cands[k] for k in perm]
    return cands, (cands.index(tid) if include_true else -1)


def summarize_bucket(name: str, recs: dict[str, list[float]]) -> dict:
    return {k: summarize_dist(v) for k, v in recs.items() if len(v) > 0}


@torch.no_grad()
def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok, eos_id, ck_meta = load_12a(device)
    gl, st, fr_model = load_data()

    b_opt = float(model.opt_head.b_opt.item())
    out_gain = model.opt_head.out_gain.detach().float().cpu().numpy()

    # ------------------------------------------------------------------
    # PART A: B1 Option Embedding Geometry (seen vs dev vs test tools + steering descs)
    # ------------------------------------------------------------------
    tool_vecs = {}
    tool_geom = {}
    for split in ("train", "dev", "test"):
        sp_tools = gl["tools"][split]
        opt_ids = [tok.encode(t["option_text"], add_special_tokens=False)[:96] for t in sp_tools]
        vecs = model.encode_option_texts_ids(opt_ids, eos_id, device, eval_batch_size=128).float()
        tool_vecs[split] = vecs
        norms = vecs.norm(dim=-1).cpu().numpy()
        vn = F.normalize(vecs, dim=-1)
        # sample pairwise cosine off-diagonal
        n_sub = min(len(vecs), 256)
        sim = (vn[:n_sub] @ vn[:n_sub].T).cpu().numpy()
        off = sim[~np.eye(n_sub, dtype=bool)]
        tool_geom[f"tools_{split}"] = {
            "n_options": len(sp_tools),
            "e_l2_norm": summarize_dist(norms),
            "pairwise_cos": summarize_dist(off),
        }

    for desc_key in ("desc_train", "desc_eval"):
        all_d = [d for m in STEERING_MODES for d in st[desc_key][m]]
        d_ids = [tok.encode(d, add_special_tokens=False)[:64] for d in all_d]
        vecs = model.encode_option_texts_ids(d_ids, eos_id, device).float()
        norms = vecs.norm(dim=-1).cpu().numpy()
        vn = F.normalize(vecs, dim=-1)
        sim = (vn @ vn.T).cpu().numpy()
        off = sim[~np.eye(len(vecs), dtype=bool)]
        tool_geom[f"steer_{desc_key}"] = {
            "n_options": len(all_d),
            "e_l2_norm": summarize_dist(norms),
            "pairwise_cos": summarize_dist(off),
        }

    # ------------------------------------------------------------------
    # PART B: 4-Bucket Scoring Decomposition (+ steer_cued)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(2026)
    max_formula_err = 0.0

    def eval_tool_bucket(split: str, pool: list[dict], kind: str, n_max: int) -> dict:
        nonlocal max_formula_err
        sp_tools = gl["tools"][split]
        vecs = tool_vecs[split]
        n = min(n_max, len(pool))
        idxs = rng.choice(len(pool), size=n, replace=False)
        prompts = [pool[int(i)]["prompt"] for i in idxs]
        qs = encode_prompts_batched(model, tok, prompts, eos_id, device)
        b_qs = model.context_bias(qs).float().cpu().numpy()
        q_norms = qs.norm(dim=-1).cpu().numpy()

        recs = {
            "q_norm": [], "b_q": [],
            "e_pos_norm": [], "dot_pos": [], "cos_pos": [], "logit_pos": [], "p_pos": [],
            "e_max_neg_norm": [], "dot_max_neg": [], "cos_max_neg": [], "logit_max_neg": [], "p_max_neg": [],
            "dot_mean_neg": [], "cos_mean_neg": [], "logit_mean_neg": [],
            "margin_pos_minus_max_neg": [],
            "p_null_sum_clip": [], "p_null_noisy_or": [], "sum_p": [],
        }
        top1_hits = 0

        for k, idx in enumerate(idxs):
            ex = pool[int(idx)]
            if kind == "pos":
                cands, true_slot = sample_16_menu(rng, sp_tools, int(ex["tool_id"]), include_true=True)
            elif kind == "del":
                cands, true_slot = sample_16_menu(rng, sp_tools, int(ex["tool_id"]), include_true=False)
            else:
                cands = rng.choice(len(sp_tools), size=16, replace=False).tolist()
                true_slot = -1

            q = qs[k]  # (d,)
            menu = vecs[torch.tensor(cands, device=device)]  # (16, d)
            dots = (menu @ q).cpu().numpy()
            logits = dots + b_opt
            # Fidelity check on first 16 examples
            if k < 16:
                ref_lg = model.score_options(q.unsqueeze(0).to(torch.bfloat16), menu.unsqueeze(0))[0].float().cpu().numpy()
                max_formula_err = max(max_formula_err, float(np.abs(ref_lg - logits).max()))

            e_norms = menu.norm(dim=-1).cpu().numpy()
            qn = float(q_norms[k])
            cosines = dots / np.clip(qn * e_norms, 1e-8, None)
            ps = 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))

            recs["q_norm"].append(qn)
            recs["b_q"].append(float(b_qs[k]))
            recs["sum_p"].append(float(ps.sum()))
            recs["p_null_sum_clip"].append(float(np.clip(1.0 - ps.sum(), 0.0, 1.0)))
            recs["p_null_noisy_or"].append(float(np.prod(1.0 - ps)))

            if true_slot >= 0:
                neg_mask = np.ones(len(cands), dtype=bool)
                neg_mask[true_slot] = False
                neg_idx = np.where(neg_mask)[0]
                max_neg = neg_idx[int(np.argmax(logits[neg_idx]))]
                top1_hits += int(int(np.argmax(logits)) == true_slot)

                recs["e_pos_norm"].append(float(e_norms[true_slot]))
                recs["dot_pos"].append(float(dots[true_slot]))
                recs["cos_pos"].append(float(cosines[true_slot]))
                recs["logit_pos"].append(float(logits[true_slot]))
                recs["p_pos"].append(float(ps[true_slot]))
                recs["margin_pos_minus_max_neg"].append(float(logits[true_slot] - logits[max_neg]))
            else:
                neg_idx = np.arange(len(cands))
                max_neg = int(np.argmax(logits))

            recs["e_max_neg_norm"].append(float(e_norms[max_neg]))
            recs["dot_max_neg"].append(float(dots[max_neg]))
            recs["cos_max_neg"].append(float(cosines[max_neg]))
            recs["logit_max_neg"].append(float(logits[max_neg]))
            recs["p_max_neg"].append(float(ps[max_neg]))
            recs["dot_mean_neg"].append(float(dots[neg_idx].mean()))
            recs["cos_mean_neg"].append(float(cosines[neg_idx].mean()))
            recs["logit_mean_neg"].append(float(logits[neg_idx].mean()))

        out = summarize_bucket(kind, recs)
        if kind == "pos":
            out["top1_acc"] = top1_hits / float(n)
        return out

    buckets = {
        "seen_tools_train": eval_tool_bucket("train", gl["pos_examples"]["train"], "pos", 500),
        "unseen_tools_test": eval_tool_bucket("test", gl["pos_examples"]["test"], "pos", 500),
        "deleted_tool_null_test": eval_tool_bucket("test", gl["pos_examples"]["test"], "del", 250),
        "chat_null_test": eval_tool_bucket("test", gl["notool_chat"]["test"], "null", 150),
        "prose_null_test": eval_tool_bucket("test", st["test_prompts"], "null", 100),
    }

    # Exact decomposition of seen vs unseen dot-product shift: dot = ||q|| * ||e|| * cos
    s_b = buckets["seen_tools_train"]
    u_b = buckets["unseen_tools_test"]
    mu_q_s, mu_e_s, mu_c_s = s_b["q_norm"]["mean"], s_b["e_pos_norm"]["mean"], s_b["cos_pos"]["mean"]
    mu_q_u, mu_e_u, mu_c_u = u_b["q_norm"]["mean"], u_b["e_pos_norm"]["mean"], u_b["cos_pos"]["mean"]
    dot_s, dot_u = s_b["dot_pos"]["mean"], u_b["dot_pos"]["mean"]
    shift_decomp = {
        "delta_logit_pos_mean": u_b["logit_pos"]["mean"] - s_b["logit_pos"]["mean"],
        "delta_logit_pos_median": u_b["logit_pos"]["median"] - s_b["logit_pos"]["median"],
        "delta_logit_max_neg_mean": u_b["logit_max_neg"]["mean"] - s_b["logit_max_neg"]["mean"],
        "delta_margin_mean": u_b["margin_pos_minus_max_neg"]["mean"] - s_b["margin_pos_minus_max_neg"]["mean"],
        "ratio_q_norm_unseen_over_seen": mu_q_u / max(mu_q_s, 1e-8),
        "ratio_e_norm_unseen_over_seen": mu_e_u / max(mu_e_s, 1e-8),
        "ratio_cos_unseen_over_seen": mu_c_u / max(mu_c_s, 1e-8),
        "delta_cos_pos_mean": mu_c_u - mu_c_s,
        "approx_dot_attrib_from_q_norm": (mu_q_u - mu_q_s) * mu_e_s * mu_c_s,
        "approx_dot_attrib_from_e_norm": mu_q_s * (mu_e_u - mu_e_s) * mu_c_s,
        "approx_dot_attrib_from_cos": mu_q_s * mu_e_s * (mu_c_u - mu_c_s),
        "actual_delta_dot": dot_u - dot_s,
    }

    # ------------------------------------------------------------------
    # PART C: Exact M4 Reproduction + Counterfactual Noisy-OR + steer_cued Failure Traces
    # ------------------------------------------------------------------
    def build_m4_turns(split: str, sp_seed: int):
        r = np.random.default_rng(sp_seed)
        sp_tools = gl["tools"][split]
        n_t = len(sp_tools)
        t_vecs = tool_vecs[split]
        r_tool_vecs = model.reinject_vec(t_vecs)

        d_slice = slice(0, 2) if split == "dev" else slice(2, 4)
        c_slice = slice(0, 1) if split == "dev" else slice(1, 3)
        steer_vecs_by_mode = []
        steer_descs_by_mode = []
        for mode in STEERING_MODES:
            descs = st["desc_eval"][mode][d_slice]
            d_ids = [tok.encode(d, add_special_tokens=False)[:64] for d in descs]
            steer_vecs_by_mode.append(model.encode_option_texts_ids(d_ids, eos_id, device).float())
            steer_descs_by_mode.append(descs)

        pos_pool = list(gl["pos_examples"][split])
        nt_pool = list(gl["notool_chat"][split])
        pr_pool = list(st["dev_prompts"] if split == "dev" else st["test_prompts"])

        turns = []
        sel_p = r.choice(len(pos_pool), size=100, replace=False)
        for idx in sel_p:
            ex = pos_pool[int(idx)]
            tid = int(ex["tool_id"])
            nbrs = [j for j in sp_tools[tid]["hard_neighbors"] if j != tid]
            r.shuffle(nbrs)
            hard7 = nbrs[:7]
            used = set(hard7) | {tid}
            rand8 = []
            while len(rand8) < 8:
                x = int(r.integers(0, n_t))
                if x not in used:
                    used.add(x)
                    rand8.append(x)
            cands = [tid] + hard7 + rand8
            perm = r.permutation(16).tolist()
            cands = [cands[k] for k in perm]
            turns.append({
                "kind": "tool_pos",
                "prompt": ex["prompt"],
                "menu_vecs": t_vecs[torch.tensor(cands, device=device)],
                "reinj_vecs": r_tool_vecs[torch.tensor(cands, device=device)],
                "true_slot": cands.index(tid),
            })

        rem_pos = [i for i in range(len(pos_pool)) if i not in set(sel_p.tolist())]
        sel_del = r.choice(rem_pos, size=50, replace=False)
        for idx in sel_del:
            ex = pos_pool[int(idx)]
            tid = int(ex["tool_id"])
            nbrs = [j for j in sp_tools[tid]["hard_neighbors"] if j != tid]
            r.shuffle(nbrs)
            hard8 = nbrs[:8]
            used = set(hard8) | {tid}
            rand8 = []
            while len(rand8) < 8:
                x = int(r.integers(0, n_t))
                if x not in used:
                    used.add(x)
                    rand8.append(x)
            cands = hard8 + rand8
            r.shuffle(cands)
            turns.append({
                "kind": "null_del",
                "prompt": ex["prompt"],
                "menu_vecs": t_vecs[torch.tensor(cands, device=device)],
                "reinj_vecs": r_tool_vecs[torch.tensor(cands, device=device)],
                "true_slot": -1,
            })
        for idx in r.choice(len(nt_pool), size=25, replace=False):
            cands = r.choice(n_t, size=16, replace=False).tolist()
            turns.append({
                "kind": "null_chat",
                "prompt": nt_pool[int(idx)]["prompt"],
                "menu_vecs": t_vecs[torch.tensor(cands, device=device)],
                "reinj_vecs": r_tool_vecs[torch.tensor(cands, device=device)],
                "true_slot": -1,
            })
        for idx in r.choice(len(pr_pool), size=25, replace=False):
            cands = r.choice(n_t, size=16, replace=False).tolist()
            turns.append({
                "kind": "null_prose",
                "prompt": pr_pool[int(idx)]["prompt"],
                "menu_vecs": t_vecs[torch.tensor(cands, device=device)],
                "reinj_vecs": r_tool_vecs[torch.tensor(cands, device=device)],
                "true_slot": -1,
            })

        for i in range(100):
            m_idx = i % 6
            mode = STEERING_MODES[m_idx]
            cues = st["cue_eval"][mode][c_slice]
            cue = cues[i % len(cues)]
            pr = pr_pool[i % len(pr_pool)]["prompt"]
            prompt_str = f"Continue the following text as requested ({cue}):\n{pr}"
            m_vecs = torch.stack([steer_vecs_by_mode[j][i % 2] for j in range(6)], dim=0)
            r_vecs = model.reinject_vec(m_vecs)
            perm = r.permutation(6).tolist()
            m_vecs = m_vecs[perm]
            r_vecs = r_vecs[perm]
            slot_modes = [STEERING_MODES[k] for k in perm]
            turns.append({
                "kind": "steer_cued",
                "prompt": prompt_str,
                "neutral_prompt": pr,
                "cue": cue,
                "mode": mode,
                "desc_used": steer_descs_by_mode[m_idx][i % 2],
                "slot_modes": slot_modes,
                "menu_vecs": m_vecs,
                "reinj_vecs": r_vecs,
                "true_slot": perm.index(m_idx),
            })
        return turns

    def score_turns(turns):
        prompts = [t["prompt"] for t in turns]
        qs = encode_prompts_batched(model, tok, prompts, eos_id, device)
        b_qs = model.context_bias(qs).float().cpu().numpy()
        out = []
        for i, t in enumerate(turns):
            q = qs[i]
            menu = t["menu_vecs"]
            lg = model.score_options(q.unsqueeze(0).to(torch.bfloat16), menu.unsqueeze(0))[0].float().cpu().numpy()
            ps = 1.0 / (1.0 + np.exp(-np.clip(lg, -40, 40)))
            out.append({
                "q_norm": float(q.norm().item()),
                "b_q": float(b_qs[i]),
                "logits": lg,
                "probs": ps,
                "e_norms": menu.norm(dim=-1).cpu().numpy(),
                "p_null_sum_clip": float(np.clip(1.0 - ps.sum(), 0.0, 1.0)),
                "p_null_noisy_or": float(np.prod(1.0 - ps)),
            })
        return out

    dev_turns = build_m4_turns("dev", 2026 + 101)
    test_turns = build_m4_turns("test", 2026 + 202)
    dev_scores = score_turns(dev_turns)
    test_scores = score_turns(test_turns)

    def tune_tau(key: str):
        pnull = np.array([s[key] for s in dev_scores])
        is_null = np.array([t["true_slot"] == -1 for t in dev_turns])
        top_ok = np.array([
            (int(np.argmax(s["logits"])) == t["true_slot"]) if t["true_slot"] >= 0 else False
            for s, t in zip(dev_scores, dev_turns)
        ])
        best_tau, best_acc = 0.5, -1.0
        for tau in np.linspace(0.05, 0.95, 91):
            pred_null = pnull > tau
            acc = float(np.where(is_null, pred_null, (~pred_null) & top_ok).mean())
            if acc > best_acc:
                best_acc, best_tau = acc, float(tau)
        return best_tau, best_acc

    tau_sum, dev_acc_sum = tune_tau("p_null_sum_clip")
    tau_or, dev_acc_or = tune_tau("p_null_noisy_or")

    # Also log steer_cued bucket stats cleanly
    sc_recs = {
        "q_norm": [], "b_q": [], "e_pos_norm": [], "dot_pos": [], "cos_pos": [], "logit_pos": [],
        "logit_max_neg": [], "margin_pos_minus_max_neg": [], "p_null_sum_clip": [], "p_null_noisy_or": [],
    }
    for t, s in zip(test_turns, test_scores):
        if t["kind"] != "steer_cued":
            continue
        ts = t["true_slot"]
        lg = s["logits"]
        neg_idx = [j for j in range(len(lg)) if j != ts]
        max_neg = neg_idx[int(np.argmax(lg[neg_idx]))]
        dot_pos = float(lg[ts] - b_opt)
        sc_recs["q_norm"].append(s["q_norm"])
        sc_recs["b_q"].append(s["b_q"])
        sc_recs["e_pos_norm"].append(float(s["e_norms"][ts]))
        sc_recs["dot_pos"].append(dot_pos)
        sc_recs["cos_pos"].append(dot_pos / max(s["q_norm"] * float(s["e_norms"][ts]), 1e-8))
        sc_recs["logit_pos"].append(float(lg[ts]))
        sc_recs["logit_max_neg"].append(float(lg[max_neg]))
        sc_recs["margin_pos_minus_max_neg"].append(float(lg[ts] - lg[max_neg]))
        sc_recs["p_null_sum_clip"].append(s["p_null_sum_clip"])
        sc_recs["p_null_noisy_or"].append(s["p_null_noisy_or"])
    buckets["steer_cued_test"] = summarize_bucket("steer_cued", sc_recs)

    # Run exact M4 test generations under baseline sum_clip tau*
    p_ids_list, rv_list, decisions = [], [], []
    for t, s in zip(test_turns, test_scores):
        p_ids = tok.encode(t["prompt"], add_special_tokens=False)[-192:]
        abstain = s["p_null_sum_clip"] > tau_sum
        m_star = -1 if abstain else int(np.argmax(s["logits"]))
        rv = None if abstain else t["reinj_vecs"][m_star]
        p_ids_list.append(p_ids)
        rv_list.append(rv)
        decisions.append((abstain, m_star))

    m4_gens, _ = model.generate_batch_with_reinjection(
        p_ids_list, rv_list, eos_id, device, max_new_tokens=64, batch_size=32
    )

    # Tally M4 breakdown + collect steer_cued failures
    stats = {k: {"n": 0, "route_ok": 0, "joint_ok": 0} for k in ("tool_pos", "null_all", "null_del", "null_chat_prose", "steer_cued")}
    sc_exec_fails = []
    sc_route_fails = []
    sc_mode_counts = {m: {"n": 0, "route_ok": 0, "exec_ok_given_route": 0, "abstain_fail": 0, "wrong_mode_fail": 0} for m in STEERING_MODES}

    for i, (t, s, (abstain, m_star)) in enumerate(zip(test_turns, test_scores, decisions)):
        gen_txt = tok.decode(m4_gens[i], skip_special_tokens=True)
        kind = t["kind"]
        if kind == "tool_pos":
            r_ok = (not abstain) and (m_star == t["true_slot"])
            g_ok = parse_tool_json(gen_txt) is not None
            stats["tool_pos"]["n"] += 1
            stats["tool_pos"]["route_ok"] += int(r_ok)
            stats["tool_pos"]["joint_ok"] += int(r_ok and g_ok)
        elif kind.startswith("null_"):
            r_ok = abstain
            g_ok = (len(gen_txt.strip()) >= 15) and (parse_tool_json(gen_txt) is None)
            stats["null_all"]["n"] += 1
            stats["null_all"]["route_ok"] += int(r_ok)
            stats["null_all"]["joint_ok"] += int(r_ok and g_ok)
            sub = "null_del" if kind == "null_del" else "null_chat_prose"
            stats[sub]["n"] += 1
            stats[sub]["route_ok"] += int(r_ok)
            stats[sub]["joint_ok"] += int(r_ok and g_ok)
        else:
            mode = t["mode"]
            r_ok = (not abstain) and (m_star == t["true_slot"])
            g_ok = verify_mode(mode, gen_txt, fr_model)
            stats["steer_cued"]["n"] += 1
            stats["steer_cued"]["route_ok"] += int(r_ok)
            stats["steer_cued"]["joint_ok"] += int(r_ok and g_ok)

            mc = sc_mode_counts[mode]
            mc["n"] += 1
            if r_ok:
                mc["route_ok"] += 1
                mc["exec_ok_given_route"] += int(g_ok)
                if not g_ok:
                    sc_exec_fails.append((i, t, s, gen_txt, len(m4_gens[i])))
            else:
                if abstain:
                    mc["abstain_fail"] += 1
                else:
                    mc["wrong_mode_fail"] += 1
                sc_route_fails.append({
                    "turn_idx": i,
                    "true_mode": mode,
                    "routed_mode": "NULL" if abstain else t["slot_modes"][m_star],
                    "p_null_sum_clip": s["p_null_sum_clip"],
                    "p_null_noisy_or": s["p_null_noisy_or"],
                    "probs_by_mode": {m: round(float(p), 4) for m, p in zip(t["slot_modes"], s["probs"])},
                    "logits_by_mode": {m: round(float(l), 3) for m, l in zip(t["slot_modes"], s["logits"])},
                    "cue": t["cue"],
                    "prompt_head": t["prompt"][:160],
                })

    # 2-way counterfactual ablation on all steer_cued execution failures:
    # (1) neutral_prompt + same R_in (does R_in work without the text cue?)
    # (2) cued_prompt + R_in=None (does the text cue alone work without R_in?)
    exec_traces = []
    if sc_exec_fails:
        neut_ids = [tok.encode(t["neutral_prompt"], add_special_tokens=False)[-192:] for _, t, _, _, _ in sc_exec_fails]
        cued_ids = [tok.encode(t["prompt"], add_special_tokens=False)[-192:] for _, t, _, _, _ in sc_exec_fails]
        true_rvs = [t["reinj_vecs"][t["true_slot"]] for _, t, _, _, _ in sc_exec_fails]
        gen_neut_rin, _ = model.generate_batch_with_reinjection(neut_ids, true_rvs, eos_id, device, max_new_tokens=64, batch_size=32)
        gen_cued_norin, _ = model.generate_batch_with_reinjection(cued_ids, [None] * len(cued_ids), eos_id, device, max_new_tokens=64, batch_size=32)

        n_neut_pass = 0
        n_cued_norin_pass = 0
        for idx_f, (turn_idx, t, s, gen_txt, n_tok) in enumerate(sc_exec_fails):
            txt_nr = tok.decode(gen_neut_rin[idx_f], skip_special_tokens=True)
            txt_cn = tok.decode(gen_cued_norin[idx_f], skip_special_tokens=True)
            ok_nr = verify_mode(t["mode"], txt_nr, fr_model)
            ok_cn = verify_mode(t["mode"], txt_cn, fr_model)
            n_neut_pass += int(ok_nr)
            n_cued_norin_pass += int(ok_cn)
            other_modes_fired = [m for m in STEERING_MODES if m != t["mode"] and verify_mode(m, gen_txt, fr_model)]
            if len(exec_traces) < 20:
                exec_traces.append({
                    "turn_idx": turn_idx,
                    "mode": t["mode"],
                    "cue": t["cue"],
                    "desc_used": t["desc_used"],
                    "prompt": t["prompt"],
                    "p_null_sum_clip": round(s["p_null_sum_clip"], 4),
                    "p_null_noisy_or": round(s["p_null_noisy_or"], 4),
                    "probs_by_mode": {m: round(float(p), 4) for m, p in zip(t["slot_modes"], s["probs"])},
                    "cued_plus_rin_n_tok": n_tok,
                    "cued_plus_rin_gen": gen_txt,
                    "other_modes_fired": other_modes_fired,
                    "ablation_neutral_plus_rin_pass": ok_nr,
                    "ablation_neutral_plus_rin_gen": txt_nr[:160],
                    "ablation_cued_no_rin_pass": ok_cn,
                    "ablation_cued_no_rin_gen": txt_cn[:160],
                })
        sc_ablation_summary = {
            "n_exec_fails_total": len(sc_exec_fails),
            "empty_eos_in_exec_fails": sum(1 for _, _, _, _, nt in sc_exec_fails if nt == 0),
            "neutral_plus_rin_pass_rate": n_neut_pass / len(sc_exec_fails),
            "cued_no_rin_pass_rate": n_cued_norin_pass / len(sc_exec_fails),
        }
    else:
        sc_ablation_summary = {"n_exec_fails_total": 0}

    # Counterfactual M4 routing accuracy with Noisy-OR (and with domain-oracle tau on test just as upper bound)
    or_route = {}
    for k in ("tool_pos", "null_del", "null_chat_prose", "steer_cued"):
        or_route[k] = [0, 0]
    for t, s in zip(test_turns, test_scores):
        abstain = s["p_null_noisy_or"] > tau_or
        m_star = -1 if abstain else int(np.argmax(s["logits"]))
        if t["kind"] == "tool_pos":
            ok = (not abstain) and (m_star == t["true_slot"])
            k = "tool_pos"
        elif t["kind"].startswith("null_"):
            ok = abstain
            k = "null_del" if t["kind"] == "null_del" else "null_chat_prose"
        else:
            ok = (not abstain) and (m_star == t["true_slot"])
            k = "steer_cued"
        or_route[k][0] += int(ok)
        or_route[k][1] += 1

    tot_n = stats["tool_pos"]["n"] + stats["null_all"]["n"] + stats["steer_cued"]["n"]
    tot_r = stats["tool_pos"]["route_ok"] + stats["null_all"]["route_ok"] + stats["steer_cued"]["route_ok"]
    tot_j = stats["tool_pos"]["joint_ok"] + stats["null_all"]["joint_ok"] + stats["steer_cued"]["joint_ok"]

    out = {
        "label": "12f Phase 1 Task 1.3: M4 logit-shift & steer_cued diagnostic (frozen 12a)",
        **get_git_info(),
        "ckpt": ck_meta,
        "b_opt_scalar": b_opt,
        "out_gain_stats": summarize_dist(out_gain),
        "formula_max_abs_err": max_formula_err,
        "option_geometry": tool_geom,
        "buckets": buckets,
        "seen_vs_unseen_shift_decomp": shift_decomp,
        "m4_repro": {
            "tau_star_sum_clip": tau_sum,
            "dev_route_acc_sum_clip": dev_acc_sum,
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
            "noisy_or_counterfactual_routing": {
                "tau_star_noisy_or": tau_or,
                "dev_route_acc_noisy_or": dev_acc_or,
                "overall_test_route_acc": sum(v[0] for v in or_route.values()) / sum(v[1] for v in or_route.values()),
                "breakdown": {k: v[0] / max(v[1], 1) for k, v in or_route.items()},
            },
        },
        "steer_cued_diag": {
            "per_mode": sc_mode_counts,
            "exec_fail_ablation": sc_ablation_summary,
            "n_route_fails_total": len(sc_route_fails),
            "route_fail_samples": sc_route_fails[:10],
            "exec_fail_traces": exec_traces,
        },
        "total_seconds": round(time.time() - t0, 1),
    }
    write_json("diag_12f.json", out)

    # Compact console printout
    print(f"\n=== 12f Task 1.3 Diagnostic (formula max err = {max_formula_err:.2e}, b_opt = {b_opt:.4f}) ===")
    print("\n[A] Option embedding L2 norms ||e_m|| (all options):")
    for k, g in tool_geom.items():
        e = g["e_l2_norm"]
        c = g["pairwise_cos"]
        print(f"  {k:18s} n={g['n_options']:4d} | ||e||={e['mean']:.4f}±{e['std']:.4f} [p10={e['p10']:.4f}, p90={e['p90']:.4f}] | pair_cos={c['mean']:.4f}±{c['std']:.4f}")

    print("\n[B] Bucket scoring decomposition (mean ± std [median]):")
    for name in ("seen_tools_train", "unseen_tools_test", "deleted_tool_null_test", "chat_null_test", "prose_null_test", "steer_cued_test"):
        b = buckets[name]
        line = f"  {name:24s} ||q||={b['q_norm']['mean']:.2f} b(q)={b['b_q']['mean']:.2f}"
        if "logit_pos" in b:
            line += (
                f" | POS: ||e||={b['e_pos_norm']['mean']:.4f} cos={b['cos_pos']['mean']:.4f} "
                f"dot={b['dot_pos']['mean']:.2f} lg={b['logit_pos']['mean']:.2f} (med {b['logit_pos']['median']:.2f})"
            )
        line += (
            f" | MAX_NEG: lg={b['logit_max_neg']['mean']:.2f} (med {b['logit_max_neg']['median']:.2f})"
            f" | P_null(sum/OR)={b['p_null_sum_clip']['mean']:.3f}/{b['p_null_noisy_or']['mean']:.3f}"
        )
        print(line)

    print("\n[B2] Seen -> Unseen positive-tool logit shift decomposition:")
    for k, v in shift_decomp.items():
        print(f"  {k:34s}: {v:+.4f}")

    print(f"\n[C] M4 Repro (tau_sum={tau_sum:.3f}, overall route={tot_r/tot_n*100:.1f}%, joint={tot_j/tot_n*100:.1f}%):")
    for k, v in out["m4_repro"]["breakdown"].items():
        print(f"  {k:16s} n={v['n']:3d} route={v['route_acc']*100:5.1f}%  joint={v['joint_success']*100:5.1f}%")
    nc = out["m4_repro"]["noisy_or_counterfactual_routing"]
    print(f"  Noisy-OR counterfactual (tau_or={nc['tau_star_noisy_or']:.3f}): test route={nc['overall_test_route_acc']*100:.1f}% | "
          + " ".join(f"{k}={v*100:.1f}%" for k, v in nc["breakdown"].items()))

    print("\n[D] steer_cued per-mode breakdown & execution-failure ablation:")
    for m, mc in sc_mode_counts.items():
        print(f"  {m:16s} n={mc['n']:2d} route_ok={mc['route_ok']:2d} exec_ok|route={mc['exec_ok_given_route']:2d} abstain_fail={mc['abstain_fail']:2d} wrong_mode={mc['wrong_mode_fail']:2d}")
    print(f"  Exec-fail ablation: {sc_ablation_summary}")
    print(f"  First 5 exec-fail traces (total logged={len(exec_traces)}):")
    for tr in exec_traces[:5]:
        print(f"    - turn={tr['turn_idx']} mode={tr['mode']} p_null={tr['p_null_sum_clip']} tok={tr['cued_plus_rin_n_tok']} "
              f"neut+Rin={tr['ablation_neutral_plus_rin_pass']} cued_only={tr['ablation_cued_no_rin_pass']} "
              f"| gen={tr['cued_plus_rin_gen'][:90]!r}")


if __name__ == "__main__":
    main()
