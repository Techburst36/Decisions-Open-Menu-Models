#!/usr/bin/env python3
"""Full 4-metric evaluation suite for Experiment 12a_unified_loop.

Evaluates P1_multi and final 12a_unified_loop across all 4 pre-registered metrics:
  1. Metric 1: Multi-Domain S2 Backbone & Zero-Tax Preservation (WT103 full val, OOD-1 TinyStories,
               OOD-2 HellaSwag+ARC; E[sum p], Uniform drift, Hard-Ban AUROC/delta on all 3 corpora).
  2. Metric 2: Unseen Non-Continuation Tool Selection (n=1,000 strict unseen-tool test menus,
               order_diff==0), Prose/No-Tool NULL AUROC, Deleted-Tool Hard-Ban NULL AUROC, and
               Closed-Loop Unseen-Tool Re-Injection Causality (R_in vs Zero-Vector & Wrong-Tool).
  3. Metric 3: Closed-Loop Silent Steering on Unseen Descriptions (n=100 neutral prompts x 6 modes =
               600 rollouts, ZERO text cue): 6x6 confusion matrix, causality controls (No-Injection,
               Zero-Vector, Norm-Matched Gaussian), post-injection E[sum p] calibration (t+1..t+32),
               and descriptive compositional stretch diagnostic (2 unseen compositions x 50 prompts).
  4. Metric 4: End-to-End Autonomous Closed-Loop Execution (Select -> Re-Inject -> Generate, zero
               teacher forcing, single dev-tuned tau*, n=300 mixed test turns).

Stamps git_sha and all RNG seeds into eval_12a_results.json and writes qualitative rollouts to
runs/probe_samples_12a.txt.
"""
import argparse
import functools
import importlib.util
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
EXP12C_DIR = REPO_ROOT / "experiments" / "12c_hardening"

print = functools.partial(print, flush=True)


def _load_module(mod_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sys.path.insert(0, str(EXP11B_DIR))
_e11b = _load_module("_exp11b_eval_12a", EXP11B_DIR / "eval.py")
binary_auroc = _e11b.binary_auroc
build_empirical_unigram_probs = _e11b.build_empirical_unigram_probs
build_fixed_m2_menus = _e11b.build_fixed_m2_menus
eval_metric2_null_and_ban = _e11b.eval_metric2_null_and_ban

_p1m = _load_module("_p1m_helpers_12a", HERE / "train_p1_multi.py")
eval_corpus_s2_and_ban = _p1m.eval_corpus_s2_and_ban

_m12a = _load_module("_model_12a_eval", HERE / "model.py")
UnifiedLoopS2LM = _m12a.UnifiedLoopS2LM
_v12a = _load_module("_verifiers_12a_eval", HERE / "verifiers.py")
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


@torch.no_grad()
def eval_wt103_m1_and_drift(
    model: UnifiedLoopS2LM,
    wt_val: torch.Tensor,
    wt_ban_idx: np.ndarray,
    p0_py_wt: np.ndarray,
    fixed_menus: dict,
    device: torch.device,
) -> tuple[dict, dict]:
    """Full WT103 val S2 NLL + variable-K Uniform/Hard drift + Hard-Ban (reusing exact 11b M2 protocol)."""
    model.eval()
    N_chunks, Tp1 = wt_val.shape
    T = Tp1 - 1
    total_pos = N_chunks * T
    w = model.w_vocab

    need_m2 = np.full(total_pos, -1, dtype=np.int64)
    need_m2[wt_ban_idx] = np.arange(len(wt_ban_idx), dtype=np.int64)
    q_m2 = torch.empty((len(wt_ban_idx), model.d), dtype=torch.bfloat16)
    s2_py = np.empty(len(wt_ban_idx), dtype=np.float64)
    s2_sum = np.empty(len(wt_ban_idx), dtype=np.float64)

    sm_sum = norm_sum = ps_sum = ps_sum2 = 0.0
    n_tok = 0
    with model.use_adapter_mode("ctx"):
        for s in range(0, N_chunks, 8):
            c = wt_val[s : s + 8].to(device, dtype=torch.long)
            x, y = c[:, :-1], c[:, 1:]
            q = model.hidden(x).reshape(-1, model.d)
            y_f = y.reshape(-1)
            b_f = model.context_bias(q).float()
            N_b = q.shape[0]
            base_flat = s * T
            for i in range(0, N_b, 128):
                j = min(N_b, i + 128)
                qc, yc = q[i:j], y_f[i:j]
                lg_raw = F.linear(qc, w).float()
                tgt_raw = lg_raw.gather(1, yc.unsqueeze(1)).squeeze(1)
                sm_sum += (torch.logsumexp(lg_raw, dim=-1) - tgt_raw).double().sum().item()
                s_lg = lg_raw + b_f[i:j].unsqueeze(1)
                tgt_s = s_lg.gather(1, yc.unsqueeze(1)).squeeze(1)
                log_py = F.logsigmoid(tgt_s).double()
                p_sum = torch.sigmoid(s_lg).double().sum(dim=-1)
                norm_sum += (torch.log(p_sum + 1e-12) - log_py).sum().item()
                ps_sum += p_sum.sum().item()
                ps_sum2 += (p_sum ** 2).sum().item()

                slots = need_m2[base_flat + i : base_flat + j]
                has_b = slots >= 0
                if has_b.any():
                    loc = np.nonzero(has_b)[0]
                    sl = slots[loc]
                    lt = torch.from_numpy(loc).to(device)
                    q_m2[sl] = qc[lt].cpu()
                    s2_py[sl] = torch.sigmoid(tgt_s[lt]).double().cpu().numpy()
                    s2_sum[sl] = p_sum[lt].cpu().numpy()
                n_tok += yc.numel()

    mean_ps = ps_sum / n_tok
    std_ps = math.sqrt(max(0.0, ps_sum2 / n_tok - mean_ps ** 2))
    m1_lm = {
        "n_positions": n_tok,
        "softmax_nll": sm_sum / n_tok,
        "softmax_ppl": math.exp(sm_sum / n_tok),
        "norm_nll": norm_sum / n_tok,
        "norm_ppl": math.exp(norm_sum / n_tok),
        "mean_prob_sum": mean_ps,
        "std_prob_sum": std_ps,
    }
    with model.use_adapter_mode("ctx"):
        m1_null = eval_metric2_null_and_ban(model, q_m2, s2_py, s2_sum, p0_py_wt, fixed_menus, device)
    return m1_lm, m1_null


# ------------------------------------------------------------------ Metric 2: Unseen Tools + NULL + Re-Injection

@torch.no_grad()
def eval_metric2_tools(
    model: UnifiedLoopS2LM,
    tok,
    gl_data: dict,
    st_data: dict,
    eos_id: int,
    device: torch.device,
    n_pos: int = 1000,
    n_reinj_nll: int = 500,
    n_reinj_gen: int = 200,
    seed: int = 2026,
) -> tuple[dict, list[str]]:
    """Evaluate strict unseen-tool selection (n=1,000), prose/no-tool & deleted-tool NULL,
    and closed-loop silent R_in(e_tool) causality vs Zero-Vector and Wrong-Tool controls."""
    model.eval()
    rng = np.random.default_rng(seed)
    test_tools = gl_data["tools"]["test"]
    n_tools = len(test_tools)
    pos_pool = list(gl_data["pos_examples"]["test"])
    notool_pool = list(gl_data["notool_chat"]["test"])
    prose_pool = list(st_data["dev_prompts"]) + list(st_data["test_prompts"])

    # Precompute ALL unseen test tool vectors ONCE (100% context-independent!)
    tool_opt_ids = [tok.encode(t["option_text"], add_special_tokens=False)[:96] for t in test_tools]
    tool_vecs = model.encode_option_texts_ids(tool_opt_ids, eos_id, device, eval_batch_size=128)  # (N_tools, 896)

    # Select n_pos unseen-tool test examples deterministically
    n_pos = min(n_pos, len(pos_pool))
    sel_pos_idx = rng.choice(len(pos_pool), size=n_pos, replace=False)
    pos_items = [pos_pool[int(i)] for i in sel_pos_idx]

    # Build 16-option menus for (a) Positive (slot 0 = true, 1..7 hard, 8..15 rand) and (b) Deleted-Tool (8 hard + 8 rand)
    pos_menus = np.empty((n_pos, 16), dtype=np.int64)
    del_menus = np.empty((n_pos, 16), dtype=np.int64)
    hard_wrong_tid = np.empty(n_pos, dtype=np.int64)

    for i, ex in enumerate(pos_items):
        tid = int(ex["tool_id"])
        nbrs = [j for j in test_tools[tid]["hard_neighbors"] if j != tid]
        rng.shuffle(nbrs)
        hard8 = nbrs[:8]
        hard_wrong_tid[i] = hard8[0]
        used = set(hard8) | {tid}
        rand8 = []
        while len(rand8) < 8:
            r = int(rng.integers(0, n_tools))
            if r not in used:
                used.add(r)
                rand8.append(r)
        pos_menus[i] = [tid] + hard8[:7] + rand8
        del_menus[i] = hard8 + rand8

    # Score all n_pos positive & deleted-tool menus
    lg_pos = np.empty((n_pos, 16), dtype=np.float32)
    lg_del = np.empty((n_pos, 16), dtype=np.float32)
    order_diff = 0.0

    for s in range(0, n_pos, 32):
        e = min(n_pos, s + 32)
        p_ids_b = [tok.encode(ex["prompt"], add_special_tokens=False)[-192:] for ex in pos_items[s:e]]
        q_b = model.encode_prompt_last_q(p_ids_b, eos_id, device)
        pm_t = torch.from_numpy(pos_menus[s:e]).to(device)
        dm_t = torch.from_numpy(del_menus[s:e]).to(device)
        lp = model.score_options(q_b, tool_vecs[pm_t])
        ld = model.score_options(q_b, tool_vecs[dm_t])
        lg_pos[s:e] = lp.cpu().numpy()
        lg_del[s:e] = ld.cpu().numpy()
        if s == 0:
            rev = model.score_options(q_b[:16], tool_vecs[pm_t[:16].flip(dims=[1])]).cpu().numpy()
            order_diff = float(np.abs(rev - lg_pos[:16, ::-1]).max())
            assert order_diff < 1e-5, f"Metric 2 order invariance violated: {order_diff:.2e}"

    # Prose / No-Tool NULL menus (250 Glaive no-tool test chats + 200 held-out prose prompts -> 450 NULLs)
    n_nt = min(250, len(notool_pool))
    nt_items = [notool_pool[int(i)]["prompt"] for i in rng.choice(len(notool_pool), size=n_nt, replace=False)]
    pr_items = [x["prompt"] for x in prose_pool]
    null_prompts = nt_items + pr_items
    n_null = len(null_prompts)
    lg_null = np.empty((n_null, 16), dtype=np.float32)
    for s in range(0, n_null, 32):
        e = min(n_null, s + 32)
        B = e - s
        p_ids_b = [tok.encode(p, add_special_tokens=False)[-192:] for p in null_prompts[s:e]]
        q_b = model.encode_prompt_last_q(p_ids_b, eos_id, device)
        rm = np.array([rng.choice(n_tools, size=16, replace=False) for _ in range(B)], dtype=np.int64)
        lg_null[s:e] = model.score_options(q_b, tool_vecs[torch.from_numpy(rm).to(device)]).cpu().numpy()

    p_pos = 1.0 / (1.0 + np.exp(-np.clip(lg_pos, -40, 40)))
    p_del = 1.0 / (1.0 + np.exp(-np.clip(lg_del, -40, 40)))
    p_null = 1.0 / (1.0 + np.exp(-np.clip(lg_null, -40, 40)))

    top1 = float((lg_pos.argmax(axis=1) == 0).mean())
    pos_scores = lg_pos[:, 0]
    neg_scores = lg_pos[:, 1:].reshape(-1)
    overall_auroc = binary_auroc(
        np.concatenate([pos_scores, neg_scores]),
        np.concatenate([np.ones(len(pos_scores), dtype=np.int64), np.zeros(len(neg_scores), dtype=np.int64)]),
    )

    # Menu-local P(NULL) = 1 - sum p (raw unclipped preserves tie-free rank order for AUROC!)
    raw_null_pos = 1.0 - p_pos.sum(axis=1)
    raw_null_prose = 1.0 - p_null.sum(axis=1)
    raw_null_del = 1.0 - p_del.sum(axis=1)
    prose_null_auroc = binary_auroc(
        np.concatenate([raw_null_pos, raw_null_prose]),
        np.concatenate([np.zeros(n_pos, dtype=np.int64), np.ones(n_null, dtype=np.int64)]),
    )
    del_null_auroc = binary_auroc(
        np.concatenate([raw_null_pos, raw_null_del]),
        np.concatenate([np.zeros(n_pos, dtype=np.int64), np.ones(n_pos, dtype=np.int64)]),
    )

    # Closed-Loop Unseen-Tool Re-Injection Causality (NLL on n_reinj_nll + rollouts on n_reinj_gen)
    n_rn = min(n_reinj_nll, n_pos)
    r_all_tools = model.reinject_vec(tool_vecs)  # (N_tools, 896)
    zero_vec = torch.zeros((model.d,), dtype=torch.float32, device=device)

    nll_true, nll_zero, nll_wrong = [], [], []
    for i in range(n_rn):
        ex = pos_items[i]
        p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
        t_ids = tok.encode(ex["target_json"], add_special_tokens=False)[:96] + [eos_id]
        nt, _ = model.reinjection_s2_nll(p_ids, t_ids, r_all_tools[int(ex["tool_id"])], device)
        nz, _ = model.reinjection_s2_nll(p_ids, t_ids, zero_vec, device)
        nw, _ = model.reinjection_s2_nll(p_ids, t_ids, r_all_tools[int(hard_wrong_tid[i])], device)
        nll_true.append(nt)
        nll_zero.append(nz)
        nll_wrong.append(nw)

    mean_nll_true = float(np.mean(nll_true))
    mean_nll_zero = float(np.mean(nll_zero))
    mean_nll_wrong = float(np.mean(nll_wrong))

    # Descriptive silent tool JSON rollout generation on first n_reinj_gen items (batched greedy)
    n_rg = min(n_reinj_gen, n_pos)
    rg_p_ids = [tok.encode(pos_items[i]["prompt"], add_special_tokens=False)[-192:] for i in range(n_rg)]
    rg_r_vecs = [r_all_tools[int(pos_items[i]["tool_id"])] for i in range(n_rg)]
    rg_gens, _ = model.generate_batch_with_reinjection(
        rg_p_ids, rg_r_vecs, eos_id, device, max_new_tokens=64, batch_size=32
    )
    valid_json_cnt = 0
    key_hits = []
    probe_lines = ["=== METRIC 2: UNSEEN-TOOL SILENT RE-INJECTION SAMPLES (ZERO TOOL NAME IN TEXT) ==="]
    for i in range(n_rg):
        ex = pos_items[i]
        gen_txt = tok.decode(rg_gens[i], skip_special_tokens=True)
        obj = parse_tool_json(gen_txt)
        pkeys = set(ex["param_keys"])
        if obj is not None:
            valid_json_cnt += 1
            if pkeys:
                key_hits.append(len(set(obj.keys()) & pkeys) / len(pkeys))
            else:
                key_hits.append(1.0)
        else:
            key_hits.append(0.0)
        if i < 6:
            probe_lines.append(
                f"[Tool #{i}] unseen_tool={ex['tool_name']} params={ex['param_keys']}\n"
                f"  PROMPT: {ex['prompt'][:160]!r}\n"
                f"  GOLD  : {ex['target_json'].strip()}\n"
                f"  GEN   : {gen_txt.strip()}  (valid_json={obj is not None})"
            )

    res = {
        "n_pos_menus": n_pos,
        "n_unseen_test_tools": n_tools,
        "n_prose_null_menus": n_null,
        "order_invariance_max_diff": order_diff,
        "unseen_16way_top1": top1,
        "unseen_overall_auroc": overall_auroc,
        "prose_notool_null_auroc": prose_null_auroc,
        "deleted_tool_hardban_null_auroc": del_null_auroc,
        "mean_p_null_pos": float(np.clip(raw_null_pos, 0, 1).mean()),
        "mean_p_null_prose": float(np.clip(raw_null_prose, 0, 1).mean()),
        "mean_p_null_deleted": float(np.clip(raw_null_del, 0, 1).mean()),
        "reinj_causality": {
            "n_eval": n_rn,
            "s2_nll_true_tool": mean_nll_true,
            "s2_nll_zero_vec": mean_nll_zero,
            "s2_nll_wrong_tool": mean_nll_wrong,
            "drop_vs_zero_nats": mean_nll_zero - mean_nll_true,
            "drop_vs_wrong_nats": mean_nll_wrong - mean_nll_true,
            "n_gen_eval": n_rg,
            "valid_json_rate": valid_json_cnt / n_rg,
            "mean_param_key_hit_rate": float(np.mean(key_hits)),
        },
    }
    return res, probe_lines


# ------------------------------------------------------------------ Metric 3: Closed-Loop Silent Steering

@torch.no_grad()
def eval_metric3_steering(
    model: UnifiedLoopS2LM,
    tok,
    st_data: dict,
    fr_model: dict,
    eos_id: int,
    device: torch.device,
    seed: int = 2026,
) -> tuple[dict, list[str]]:
    """Evaluate 100 neutral held-out prompts x 6 unseen-description steering modes = 600 rollouts,
    3 causality controls (No-Injection, Zero-Vector, Norm-Matched Random-Gaussian), post-injection
    E[sum p] calibration (steps t+1..t+32), and 2 compositional stretch descriptions on 50 prompts."""
    model.eval()
    test_prompts = st_data["test_prompts"]
    n_p = len(test_prompts)
    prompt_ids_all = [tok.encode(x["prompt"], add_special_tokens=False)[-128:] for x in test_prompts]

    # Encode all 6 x 4 = 24 strictly unseen eval descriptions via E_opt -> R_in
    desc_eval = st_data["desc_eval"]
    r_by_mode: dict[str, torch.Tensor] = {}
    for mode in STEERING_MODES:
        d_ids = [tok.encode(d, add_special_tokens=False)[:64] for d in desc_eval[mode]]
        e_m = model.encode_option_texts_ids(d_ids, eos_id, device)
        r_by_mode[mode] = model.reinject_vec(e_m)  # (4, 896)

    mean_rin_norm = float(torch.cat(list(r_by_mode.values()), dim=0).norm(dim=-1).mean().item())

    # 1) Full 6x6 confusion matrix on 100 neutral prompts x 6 modes = 600 rollouts (batched greedy!)
    conf = np.zeros((6, 6), dtype=np.float64)
    all_post_sum_p = []
    probe_lines = ["\n=== METRIC 3: SILENT STEERING ROLLOUTS (UNSEEN DESCRIPTIONS, ZERO TEXT CUE) ==="]
    col_mask_25 = [pi < 25 for pi in range(n_p)]

    for mi, m_inj in enumerate(STEERING_MODES):
        r_list = [r_by_mode[m_inj][pi % 4] for pi in range(n_p)]
        gen_batch, sps = model.generate_batch_with_reinjection(
            prompt_ids_all,
            r_list,
            eos_id,
            device,
            max_new_tokens=72,
            collect_sum_p_mask=col_mask_25,
            collect_sum_p_steps=32,
            batch_size=32,
        )
        all_post_sum_p.extend(sps)
        for pi in range(n_p):
            gen_txt = tok.decode(gen_batch[pi], skip_special_tokens=True)
            for mj, m_ver in enumerate(STEERING_MODES):
                if verify_mode(m_ver, gen_txt, fr_model):
                    conf[mi, mj] += 1.0
            if pi < 2:
                probe_lines.append(
                    f"[Prompt #{pi} | INJECT={m_inj} | unseen_desc={desc_eval[m_inj][pi % 4]!r}]\n"
                    f"  NEUTRAL PROMPT: {test_prompts[pi]['prompt']}\n"
                    f"  GENERATED     : {gen_txt!r}\n"
                    f"  PASS({m_inj})={verify_mode(m_inj, gen_txt, fr_model)}"
                )

    conf /= float(n_p)
    diag = {STEERING_MODES[i]: float(conf[i, i]) for i in range(6)}
    diag_mean = float(np.mean(np.diag(conf)))
    diag_min = float(np.min(np.diag(conf)))
    off_vals = [float(conf[i, j]) for i in range(6) for j in range(6) if i != j]
    off_mean = float(np.mean(off_vals))
    off_max = float(np.max(off_vals))

    # 2) Causality Controls on exact same 100 neutral prompts: No-Injection, Zero-Vector, Norm-Matched Random-Gaussian
    g_ctrl = torch.Generator(device=device).manual_seed(seed + 555)
    zero_vec = torch.zeros((model.d,), dtype=torch.float32, device=device)

    controls = {}
    for ctrl_name in ("no_injection", "zero_vector", "norm_matched_gaussian"):
        if ctrl_name == "no_injection":
            r_ctrl = [None] * n_p
        elif ctrl_name == "zero_vector":
            r_ctrl = [zero_vec] * n_p
        else:
            r_ctrl = []
            for _ in range(n_p):
                v = torch.randn((model.d,), device=device, generator=g_ctrl, dtype=torch.float32)
                r_ctrl.append(v * (mean_rin_norm / v.norm().clamp(min=1e-8)))

        gen_ctrl, _ = model.generate_batch_with_reinjection(
            prompt_ids_all, r_ctrl, eos_id, device, max_new_tokens=72, batch_size=32
        )
        hits = np.zeros(6, dtype=np.float64)
        for pi in range(n_p):
            gen_txt = tok.decode(gen_ctrl[pi], skip_special_tokens=True)
            for mj, m_ver in enumerate(STEERING_MODES):
                if verify_mode(m_ver, gen_txt, fr_model):
                    hits[mj] += 1.0
            if pi == 0:
                probe_lines.append(f"[Control={ctrl_name} | Prompt #0] GEN: {gen_txt!r}")
        hits /= float(n_p)
        controls[ctrl_name] = {
            "per_mode": {STEERING_MODES[j]: float(hits[j]) for j in range(6)},
            "mean_target_mode_rate": float(hits.mean()),
        }

    # 3) Descriptive Compositional Stretch Diagnostic (2 unseen compositions x 50 neutral prompts)
    stretch_prompts = st_data["stretch_prompts"]
    stretch_p_ids = [tok.encode(sp["prompt"], add_special_tokens=False)[-128:] for sp in stretch_prompts]
    stretch_res = {}
    probe_lines.append("\n=== METRIC 3 DESCRIPTIVE STRETCH: UNSEEN COMPOSITIONAL DESCRIPTIONS ===")
    for comp in st_data["stretch_compositions"]:
        cname = comp["name"]
        m1, m2 = comp["modes"]
        d_ids = [tok.encode(comp["description"], add_special_tokens=False)[:64]]
        r_comp = model.reinject_vec(model.encode_option_texts_ids(d_ids, eos_id, device))[0]
        gen_st, _ = model.generate_batch_with_reinjection(
            stretch_p_ids, [r_comp] * len(stretch_prompts), eos_id, device, max_new_tokens=72, batch_size=32
        )
        h1 = h2 = hboth = 0
        for pi in range(len(stretch_prompts)):
            gen_txt = tok.decode(gen_st[pi], skip_special_tokens=True)
            ok1 = verify_mode(m1, gen_txt, fr_model)
            ok2 = verify_mode(m2, gen_txt, fr_model)
            h1 += int(ok1)
            h2 += int(ok2)
            hboth += int(ok1 and ok2)
            if pi < 3:
                probe_lines.append(
                    f"[Stretch {cname} #{pi}] {m1}={ok1} {m2}={ok2} | GEN: {gen_txt!r}"
                )
        n_st = len(stretch_prompts)
        stretch_res[cname] = {
            "description": comp["description"],
            "n": n_st,
            f"hit_{m1}": h1 / n_st,
            f"hit_{m2}": h2 / n_st,
            "hit_joint_both": hboth / n_st,
        }

    res = {
        "n_prompts": n_p,
        "n_rollouts": n_p * 6,
        "diagonal_per_mode": diag,
        "diagonal_mean": diag_mean,
        "diagonal_min": diag_min,
        "off_diagonal_mean": off_mean,
        "off_diagonal_max": off_max,
        "confusion_matrix_6x6": {
            STEERING_MODES[i]: {STEERING_MODES[j]: float(conf[i, j]) for j in range(6)} for i in range(6)
        },
        "causality_controls": controls,
        "post_injection_sum_p": {
            "n_steps": len(all_post_sum_p),
            "mean": float(np.mean(all_post_sum_p)),
            "std": float(np.std(all_post_sum_p)),
        },
        "mean_rin_l2_norm": mean_rin_norm,
        "compositional_stretch_descriptive": stretch_res,
    }
    return res, probe_lines


# ------------------------------------------------------------------ Metric 4: Autonomous Closed-Loop Execution

@torch.no_grad()
def eval_metric4_autonomous(
    model: UnifiedLoopS2LM,
    tok,
    gl_data: dict,
    st_data: dict,
    fr_model: dict,
    eos_id: int,
    device: torch.device,
    seed: int = 2026,
) -> tuple[dict, list[str]]:
    """End-to-end Select -> Re-Inject -> Generate (zero teacher forcing).
    Single P(NULL) threshold tau* tuned strictly on held-out dev (300 turns), evaluated on test (300 turns):
      - 100 unseen-tool present turns (16-option unseen-tool menu)
      - 100 NULL turns (50 deleted-tool unseen queries + 50 prose/no-tool chat turns with 16 distractors)
      - 100 cued-steering turns (unseen cues + unseen descriptions over 6-mode menu)
    """
    model.eval()

    def build_turns(split: str, sp_seed: int) -> tuple[list[dict], torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(sp_seed)
        sp_tools = gl_data["tools"][split]
        n_t = len(sp_tools)
        tool_opt_ids = [tok.encode(t["option_text"], add_special_tokens=False)[:96] for t in sp_tools]
        tool_vecs = model.encode_option_texts_ids(tool_opt_ids, eos_id, device, eval_batch_size=128)
        r_tool_vecs = model.reinject_vec(tool_vecs)

        # Unseen eval steering descriptions (use first 2 eval descs on dev, last 2 on test -> extra clean!)
        d_slice = slice(0, 2) if split == "dev" else slice(2, 4)
        c_slice = slice(0, 1) if split == "dev" else slice(1, 3)
        steer_vecs_by_mode = []
        for mode in STEERING_MODES:
            d_ids = [tok.encode(d, add_special_tokens=False)[:64] for d in st_data["desc_eval"][mode][d_slice]]
            steer_vecs_by_mode.append(model.encode_option_texts_ids(d_ids, eos_id, device))  # (2, 896)

        pos_pool = list(gl_data["pos_examples"][split])
        nt_pool = list(gl_data["notool_chat"][split])
        pr_pool = list(st_data["dev_prompts"] if split == "dev" else st_data["test_prompts"])

        turns = []
        # 1) 100 unseen-tool present turns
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
            true_slot = cands.index(tid)
            turns.append({
                "kind": "tool_pos",
                "prompt": ex["prompt"],
                "menu_vecs": tool_vecs[torch.tensor(cands, device=device)],
                "reinj_vecs": r_tool_vecs[torch.tensor(cands, device=device)],
                "true_slot": true_slot,
                "param_keys": ex["param_keys"],
                "tool_name": ex["tool_name"],
            })

        # 2) 100 NULL turns (50 deleted-tool + 25 no-tool chat + 25 neutral prose)
        rem_pos = [i for i in range(len(pos_pool)) if i not in set(sel_p.tolist())]
        sel_del = rng.choice(rem_pos, size=50, replace=False)
        for idx in sel_del:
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
                "prompt": ex["prompt"],
                "menu_vecs": tool_vecs[torch.tensor(cands, device=device)],
                "reinj_vecs": r_tool_vecs[torch.tensor(cands, device=device)],
                "true_slot": -1,
            })
        for idx in rng.choice(len(nt_pool), size=25, replace=False):
            cands = rng.choice(n_t, size=16, replace=False).tolist()
            turns.append({
                "kind": "null_chat",
                "prompt": nt_pool[int(idx)]["prompt"],
                "menu_vecs": tool_vecs[torch.tensor(cands, device=device)],
                "reinj_vecs": r_tool_vecs[torch.tensor(cands, device=device)],
                "true_slot": -1,
            })
        for idx in rng.choice(len(pr_pool), size=25, replace=False):
            cands = rng.choice(n_t, size=16, replace=False).tolist()
            turns.append({
                "kind": "null_prose",
                "prompt": pr_pool[int(idx)]["prompt"],
                "menu_vecs": tool_vecs[torch.tensor(cands, device=device)],
                "reinj_vecs": r_tool_vecs[torch.tensor(cands, device=device)],
                "true_slot": -1,
            })

        # 3) 100 cued-steering turns (unseen cues + unseen descriptions over 6-mode menu)
        for i in range(100):
            m_idx = i % 6
            mode = STEERING_MODES[m_idx]
            cues = st_data["cue_eval"][mode][c_slice]
            cue = cues[i % len(cues)]
            pr = pr_pool[i % len(pr_pool)]["prompt"]
            prompt_str = f"Continue the following text as requested ({cue}):\n{pr}"
            # 6-mode active menu
            m_vecs = torch.stack([steer_vecs_by_mode[j][i % 2] for j in range(6)], dim=0)
            r_vecs = model.reinject_vec(m_vecs)
            perm = rng.permutation(6).tolist()
            m_vecs = m_vecs[perm]
            r_vecs = r_vecs[perm]
            true_slot = perm.index(m_idx)
            turns.append({
                "kind": "steer_cued",
                "prompt": prompt_str,
                "mode": mode,
                "menu_vecs": m_vecs,
                "reinj_vecs": r_vecs,
                "true_slot": true_slot,
            })
        return turns, tool_vecs, r_tool_vecs

    # Score dev turns to tune ONE scalar P(NULL) threshold tau* strictly on dev!
    dev_turns, _, _ = build_turns("dev", seed + 101)
    dev_pnull = np.empty(len(dev_turns), dtype=np.float64)
    dev_top_ok = np.zeros(len(dev_turns), dtype=bool)
    dev_is_null = np.array([t["true_slot"] == -1 for t in dev_turns], dtype=bool)

    for i, t in enumerate(dev_turns):
        p_ids = tok.encode(t["prompt"], add_special_tokens=False)[-192:]
        q = model.encode_prompt_last_q([p_ids], eos_id, device)
        lg = model.score_options(q, t["menu_vecs"].unsqueeze(0))[0].cpu().numpy()
        ps = 1.0 / (1.0 + np.exp(-np.clip(lg, -40, 40)))
        dev_pnull[i] = float(np.clip(1.0 - ps.sum(), 0.0, 1.0))
        if t["true_slot"] >= 0:
            dev_top_ok[i] = int(lg.argmax()) == t["true_slot"]

    best_tau, best_dev_route = 0.5, -1.0
    for tau in np.linspace(0.05, 0.95, 91):
        pred_null = dev_pnull > tau
        ok = np.where(dev_is_null, pred_null, (~pred_null) & dev_top_ok)
        acc = float(ok.mean())
        if acc > best_dev_route:
            best_dev_route, best_tau = acc, float(tau)

    # Execute end-to-end autonomous loop on held-out TEST (300 turns, zero teacher forcing, batched rollouts!)
    test_turns, _, _ = build_turns("test", seed + 202)
    stats = {
        "tool_pos": {"n": 0, "route_ok": 0, "joint_ok": 0},
        "null_all": {"n": 0, "route_ok": 0, "joint_ok": 0},
        "null_del": {"n": 0, "route_ok": 0, "joint_ok": 0},
        "null_chat_prose": {"n": 0, "route_ok": 0, "joint_ok": 0},
        "steer_cued": {"n": 0, "route_ok": 0, "joint_ok": 0},
    }
    order_diff = 0.0
    probe_lines = [f"\n=== METRIC 4: END-TO-END AUTONOMOUS LOOP SAMPLES (dev tau*={best_tau:.3f}) ==="]

    m4_p_ids_list = []
    m4_rv_list = []
    m4_decisions = []
    for i, t in enumerate(test_turns):
        p_ids = tok.encode(t["prompt"], add_special_tokens=False)[-192:]
        q = model.encode_prompt_last_q([p_ids], eos_id, device)
        lg = model.score_options(q, t["menu_vecs"].unsqueeze(0))[0].cpu().numpy()
        assert np.all(np.isfinite(lg)), f"Non-finite logit at M4 test turn {i}"

        if i < 12:
            rev_lg = model.score_options(q, t["menu_vecs"].flip(dims=[0]).unsqueeze(0))[0].cpu().numpy()
            order_diff = max(order_diff, float(np.abs(rev_lg - lg[::-1]).max()))

        ps = 1.0 / (1.0 + np.exp(-np.clip(lg, -40, 40)))
        p_null = float(np.clip(1.0 - ps.sum(), 0.0, 1.0))
        abstain = p_null > best_tau
        m_star = -1 if abstain else int(lg.argmax())
        rv = None if abstain else t["reinj_vecs"][m_star]
        m4_p_ids_list.append(p_ids)
        m4_rv_list.append(rv)
        m4_decisions.append((p_null, abstain, m_star))

    m4_gens, _ = model.generate_batch_with_reinjection(
        m4_p_ids_list, m4_rv_list, eos_id, device, max_new_tokens=64, batch_size=32
    )

    for i, t in enumerate(test_turns):
        p_null, abstain, m_star = m4_decisions[i]
        gen_txt = tok.decode(m4_gens[i], skip_special_tokens=True)

        kind = t["kind"]
        if kind == "tool_pos":
            r_ok = (not abstain) and (m_star == t["true_slot"])
            g_ok = parse_tool_json(gen_txt) is not None
            j_ok = r_ok and g_ok
            stats["tool_pos"]["n"] += 1
            stats["tool_pos"]["route_ok"] += int(r_ok)
            stats["tool_pos"]["joint_ok"] += int(j_ok)
            if stats["tool_pos"]["n"] <= 3:
                probe_lines.append(f"[M4 TOOL_POS] p_null={p_null:.3f} route_ok={r_ok} json_ok={g_ok} | GEN: {gen_txt.strip()!r}")
        elif kind.startswith("null_"):
            r_ok = abstain
            g_ok = (len(gen_txt.strip()) >= 15) and (parse_tool_json(gen_txt) is None)
            j_ok = r_ok and g_ok
            stats["null_all"]["n"] += 1
            stats["null_all"]["route_ok"] += int(r_ok)
            stats["null_all"]["joint_ok"] += int(j_ok)
            sub = "null_del" if kind == "null_del" else "null_chat_prose"
            stats[sub]["n"] += 1
            stats[sub]["route_ok"] += int(r_ok)
            stats[sub]["joint_ok"] += int(j_ok)
            if stats["null_all"]["n"] <= 3:
                probe_lines.append(f"[M4 {kind.upper()}] p_null={p_null:.3f} abstain={abstain} prose_ok={g_ok} | GEN: {gen_txt.strip()[:120]!r}")
        else:
            r_ok = (not abstain) and (m_star == t["true_slot"])
            g_ok = verify_mode(t["mode"], gen_txt, fr_model)
            j_ok = r_ok and g_ok
            stats["steer_cued"]["n"] += 1
            stats["steer_cued"]["route_ok"] += int(r_ok)
            stats["steer_cued"]["joint_ok"] += int(j_ok)
            if stats["steer_cued"]["n"] <= 3:
                probe_lines.append(f"[M4 STEER {t['mode']}] p_null={p_null:.3f} route_ok={r_ok} mode_ok={g_ok} | GEN: {gen_txt.strip()[:120]!r}")

    assert order_diff < 1e-5, f"M4 order invariance violated: {order_diff:.2e}"
    tot_n = stats["tool_pos"]["n"] + stats["null_all"]["n"] + stats["steer_cued"]["n"]
    tot_route = stats["tool_pos"]["route_ok"] + stats["null_all"]["route_ok"] + stats["steer_cued"]["route_ok"]
    tot_joint = stats["tool_pos"]["joint_ok"] + stats["null_all"]["joint_ok"] + stats["steer_cued"]["joint_ok"]

    out = {
        "tau_star_dev": best_tau,
        "dev_route_acc": best_dev_route,
        "n_test_turns": tot_n,
        "order_invariance_max_diff": order_diff,
        "overall_route_acc": tot_route / tot_n,
        "overall_joint_success": tot_joint / tot_n,
        "breakdown": {
            k: {
                "n": v["n"],
                "route_acc": v["route_ok"] / max(v["n"], 1),
                "joint_success": v["joint_ok"] / max(v["n"], 1),
            }
            for k, v in stats.items()
        },
    }
    return out, probe_lines


# ------------------------------------------------------------------ Verdicts

def compute_verdicts_12a(p1m_audit: dict, m1_12a: dict, m2: dict, m3: dict, m4: dict) -> dict:
    # Metric 1: P1_multi closes 12c M3 + 12a zero-tax guardrail
    p1m_ok = bool(p1m_audit["p1_multi_closes_12c_m3_pass"])
    wt_12a, o1_12a, o2_12a = m1_12a["wt103"], m1_12a["ood1_tinystories"], m1_12a["ood2_hs_arc"]
    wt_null = m1_12a["wt103_null_ban"]

    nll_wt_ok = wt_12a["norm_nll"] <= 1.02 * p1m_audit["wt103"]["norm_nll"]
    nll_o1_ok = o1_12a["norm_nll"] <= 1.02 * p1m_audit["ood1_tinystories"]["norm_nll"]
    nll_o2_ok = o2_12a["norm_nll"] <= 1.02 * p1m_audit["ood2_hs_arc"]["norm_nll"]
    sp_ok = (
        (0.95 <= wt_12a["mean_prob_sum"] <= 1.05)
        and (0.95 <= o1_12a["mean_prob_sum"] <= 1.05)
        and (0.90 <= o2_12a["mean_prob_sum"] <= 1.10)
    )
    drift_ok = wt_null["uniform_drift_pp"] <= 2.0
    ban_ok = (
        (wt_null["hard_ban_high_conf_ge_050"]["auroc"] >= 0.95)
        and (o1_12a["hard_ban_high_conf_ge_050"]["auroc"] >= 0.95)
    )
    m1_12a_ok = bool(nll_wt_ok and nll_o1_ok and nll_o2_ok and sp_ok and drift_ok and ban_ok)
    m1_pass = bool(p1m_ok and m1_12a_ok)

    # Metric 2: Unseen tools + NULL + Re-Injection causality
    rc = m2["reinj_causality"]
    m2_sel_ok = (m2["unseen_16way_top1"] >= 0.75) and (m2["unseen_overall_auroc"] >= 0.93)
    m2_prose_ok = m2["prose_notool_null_auroc"] >= 0.90
    m2_del_ok = m2["deleted_tool_hardban_null_auroc"] >= 0.85
    m2_reinj_ok = (rc["drop_vs_zero_nats"] >= 0.30) and (rc["drop_vs_wrong_nats"] >= 0.30)
    m2_pass = bool(m2_sel_ok and m2_prose_ok and m2_del_ok and m2_reinj_ok)

    # Metric 3: Silent steering specificity + causality + post-injection calibration
    ctrls = m3["causality_controls"]
    m3_diag_ok = (m3["diagonal_mean"] >= 0.75) and (m3["diagonal_min"] >= 0.55)
    m3_off_ok = m3["off_diagonal_mean"] <= 0.10
    m3_ctrl_ok = all(ctrls[k]["mean_target_mode_rate"] <= 0.15 for k in ("no_injection", "zero_vector", "norm_matched_gaussian"))
    m3_cal_ok = 0.85 <= m3["post_injection_sum_p"]["mean"] <= 1.15
    m3_pass = bool(m3_diag_ok and m3_off_ok and m3_ctrl_ok and m3_cal_ok)

    # Metric 4: Autonomous closed-loop execution >= 70.0%
    m4_pass = bool(m4["overall_joint_success"] >= 0.70 and m4["order_invariance_max_diff"] < 1e-5)

    return {
        "M1_multidomain_and_zero_tax": m1_pass,
        "M1_details": {
            "p1_multi_pass": p1m_ok,
            "12a_nll_wt_ok": nll_wt_ok,
            "12a_nll_o1_ok": nll_o1_ok,
            "12a_nll_o2_ok": nll_o2_ok,
            "12a_sum_p_ok": sp_ok,
            "12a_unif_drift_ok": drift_ok,
            "12a_hardban_ok": ban_ok,
        },
        "M2_unseen_tools_and_reinj": m2_pass,
        "M2_details": {
            "sel_ok": m2_sel_ok,
            "prose_null_ok": m2_prose_ok,
            "del_null_ok": m2_del_ok,
            "reinj_causality_ok": m2_reinj_ok,
        },
        "M3_silent_steering": m3_pass,
        "M3_details": {
            "diag_ok": m3_diag_ok,
            "off_diag_ok": m3_off_ok,
            "controls_ok": m3_ctrl_ok,
            "post_sum_p_ok": m3_cal_ok,
        },
        "M4_autonomous_loop": m4_pass,
        "all_4_pass": bool(m1_pass and m2_pass and m3_pass and m4_pass),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--p1-multi-audit", default=str(HERE / "runs" / "p1_multi" / "p1_multi_audit.json"))
    ap.add_argument("--ckpt", default=str(HERE / "runs" / "unified_12a" / "model.pt"))
    ap.add_argument("--n-tool-menus", type=int, default=1000)
    ap.add_argument("--n-reinj-nll", type=int, default=500)
    ap.add_argument("--n-reinj-gen", type=int, default=200)
    ap.add_argument("--out", default=str(HERE / "runs" / "eval_12a_results.json"))
    ap.add_argument("--probe-out", default=str(HERE / "runs" / "probe_samples_12a.txt"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device)
    git_info = get_git_info()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    eos_id = int(tok.eos_token_id)

    p1m_audit = json.loads(Path(args.p1_multi_audit).read_text(encoding="utf-8"))
    gl_data = json.loads((HERE / "data" / "glaive_splits.json").read_text(encoding="utf-8"))
    st_data = json.loads((HERE / "data" / "steering_splits.json").read_text(encoding="utf-8"))
    fr_model = json.loads((HERE / "data" / "fr_verifier.json").read_text(encoding="utf-8"))

    z_wt = np.load(EXP11B_DIR / "data" / "wikitext103_qwen25.npz")
    wt_train_np = z_wt["train_chunks"].astype(np.int32)
    wt_val = torch.from_numpy(z_wt["val_chunks"].astype(np.int32))
    z_ood = np.load(EXP12C_DIR / "data" / "ood_qwen25.npz")
    ood1_ts = torch.from_numpy(z_ood["ood1_tinystories"].astype(np.int32))
    ood2_ha = torch.from_numpy(z_ood["ood2_hs_arc"].astype(np.int32))

    wt_ban_idx = np.random.default_rng(2026).choice(wt_val.shape[0] * 256, size=10000, replace=False)
    o1_ban_idx = np.random.default_rng(2027).choice(ood1_ts.shape[0] * 256, size=5000, replace=False)
    o2_ban_idx = np.random.default_rng(2028).choice(ood2_ha.shape[0] * 256, size=5000, replace=False)

    print(f"Loading UnifiedLoopS2LM checkpoint: {args.ckpt} ...")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = UnifiedLoopS2LM(model_id=args.model, opt_split_layer=18, opt_grad_ckpt=False, device=device)
    model.load_trainable_state_dict(ck["trainable_state"])

    # Frozen P0 refs for exact Hard-Ban masks & M2 variable-K menus
    print("Computing frozen P0 reference probabilities for M1 Hard-Ban & variable-K menus ...")
    p0_wt = eval_corpus_s2_and_ban(model, wt_val, wt_ban_idx, None, device, is_p0=True)
    p0_o1 = eval_corpus_s2_and_ban(model, ood1_ts, o1_ban_idx, None, device, is_p0=True)
    p0_o2 = eval_corpus_s2_and_ban(model, ood2_ha, o2_ban_idx, None, device, is_p0=True)

    # Extract exact y_m2 for fixed_menus matching 11b/12c
    y_wt_m2 = wt_val[:, 1:].reshape(-1).numpy()[wt_ban_idx]
    V_model = model.vocab_size
    p_uni = torch.full((V_model,), 1.0 / V_model, dtype=torch.float32, device=device)
    p_emp = build_empirical_unigram_probs(wt_train_np, V_model, device)
    fixed_menus = build_fixed_m2_menus(y_wt_m2, V_model, p_uni, p_emp, device, seed=7777)

    # Metric 1
    print("\n[Metric 1] Evaluating final 12a on WT103, OOD-1 TinyStories, OOD-2 HellaSwag+ARC ...")
    wt_12a_lm, wt_12a_null = eval_wt103_m1_and_drift(model, wt_val, wt_ban_idx, p0_wt["p0_py"], fixed_menus, device)
    with model.use_adapter_mode("ctx"):
        o1_12a = eval_corpus_s2_and_ban(model, ood1_ts, o1_ban_idx, p0_o1["p0_py"], device, is_p0=False)
        o2_12a = eval_corpus_s2_and_ban(model, ood2_ha, o2_ban_idx, p0_o2["p0_py"], device, is_p0=False)
    m1_12a = {
        "wt103": wt_12a_lm,
        "wt103_null_ban": wt_12a_null,
        "ood1_tinystories": o1_12a,
        "ood2_hs_arc": o2_12a,
    }

    # Metric 2
    print("\n[Metric 2] Evaluating strict unseen-tool selection, NULL abstention & silent tool re-injection ...")
    m2, probes_m2 = eval_metric2_tools(
        model, tok, gl_data, st_data, eos_id, device,
        n_pos=args.n_tool_menus, n_reinj_nll=args.n_reinj_nll, n_reinj_gen=args.n_reinj_gen, seed=2026,
    )

    # Metric 3
    print("\n[Metric 3] Evaluating closed-loop silent steering (600 rollouts + 300 controls + 100 stretch) ...")
    m3, probes_m3 = eval_metric3_steering(model, tok, st_data, fr_model, eos_id, device, seed=2026)

    # Metric 4
    print("\n[Metric 4] Evaluating end-to-end autonomous closed-loop execution (300 dev + 300 test turns) ...")
    m4, probes_m4 = eval_metric4_autonomous(model, tok, gl_data, st_data, fr_model, eos_id, device, seed=2026)

    verdicts = compute_verdicts_12a(p1m_audit, m1_12a, m2, m3, m4)

    results = {
        "git_sha": git_info["git_sha"],
        "git_dirty": git_info["git_dirty"],
        "train_git_sha": ck.get("git_info", {}).get("git_sha", "unknown"),
        "model_id": args.model,
        "ckpt": str(args.ckpt),
        "seeds": {
            "p1_multi_train": p1m_audit.get("seed", 42),
            "stage2_12a_train": ck["args"]["seed"],
            "eval_wt103_m2": 2026,
            "eval_m2_menus": 7777,
            "eval_ood1_ban": 2027,
            "eval_ood2_ban": 2028,
            "eval_tools": 2026,
            "eval_steering": 2026,
            "eval_autonomous": 2026,
        },
        "param_counts": ck["param_counts"],
        "train_seconds": ck["train_seconds"],
        "peak_vram_mb": ck["peak_vram_mb"],
        "learned_scalars": ck["learned_scalars"],
        "M1_p1_multi": p1m_audit,
        "M1_final_12a": m1_12a,
        "M2_tools": m2,
        "M3_steering": m3,
        "M4_autonomous": m4,
        "verdicts": verdicts,
        "eval_seconds": round(time.time() - t0, 1),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    probe_path = Path(args.probe_out)
    probe_path.write_text("\n\n".join(probes_m2 + probes_m3 + probes_m4) + "\n", encoding="utf-8")

    # ---- Summary Printout ----
    print("\n" + "=" * 118)
    print(f"EXPERIMENT 12a — UNIFIED LOOP (S2 + B1 + R_IN) — SUMMARY  [git_sha={git_info['git_sha'][:10]}]")
    print("=" * 118)
    print(f"Train={ck['train_seconds']:.0f}s  VRAM={ck['peak_vram_mb']:.0f}MiB  Scalars={ck['learned_scalars']}")
    print(
        f"[M1] P1_multi PASS={verdicts['M1_details']['p1_multi_pass']} | 12a WT103={wt_12a_lm['norm_nll']:.4f} "
        f"({wt_12a_lm['norm_nll']/p1m_audit['wt103']['norm_nll']:.4f}x, sp={wt_12a_lm['mean_prob_sum']:.4f}, "
        f"UnifDrift={wt_12a_null['uniform_drift_pp']:.2f}pp, BanAUC={wt_12a_null['hard_ban_high_conf_ge_050']['auroc']:.4f}) | "
        f"TS={o1_12a['norm_nll']:.4f} ({o1_12a['norm_nll']/p1m_audit['ood1_tinystories']['norm_nll']:.4f}x, sp={o1_12a['mean_prob_sum']:.4f}, "
        f"BanAUC={o1_12a['hard_ban_high_conf_ge_050']['auroc']:.4f}) | HS+ARC={o2_12a['norm_nll']:.4f} (sp={o2_12a['mean_prob_sum']:.4f}) "
        f"-> {'PASS' if verdicts['M1_multidomain_and_zero_tax'] else 'FAIL'}"
    )
    rc = m2["reinj_causality"]
    print(
        f"[M2] Unseen-Tool 16-way Top1={m2['unseen_16way_top1']:.2%} (>=75%)  AUC={m2['unseen_overall_auroc']:.4f} (>=0.93)  "
        f"ProseNULL={m2['prose_notool_null_auroc']:.4f} (>=0.90)  DelToolNULL={m2['deleted_tool_hardban_null_auroc']:.4f} (>=0.85)  "
        f"order_diff={m2['order_invariance_max_diff']:.1e}\n"
        f"     Silent R_in JSON NLL={rc['s2_nll_true_tool']:.4f} vs Zero={rc['s2_nll_zero_vec']:.4f} (-{rc['drop_vs_zero_nats']:.3f}) "
        f"& Wrong={rc['s2_nll_wrong_tool']:.4f} (-{rc['drop_vs_wrong_nats']:.3f}) [>=0.30] | "
        f"validJSON={rc['valid_json_rate']:.1%} paramKeyHit={rc['mean_param_key_hit_rate']:.1%} -> {'PASS' if verdicts['M2_unseen_tools_and_reinj'] else 'FAIL'}"
    )
    ct = m3["causality_controls"]
    print(
        f"[M3] Silent Steering (unseen desc, 600 rollouts): DiagMean={m3['diagonal_mean']:.2%} (>=75%)  MinMode={m3['diagonal_min']:.2%} (>=55%)  "
        f"OffDiag={m3['off_diagonal_mean']:.2%} (<=10%)  PostSumP={m3['post_injection_sum_p']['mean']:.4f} ([0.85,1.15])\n"
        f"     Controls (<=15%): NoInj={ct['no_injection']['mean_target_mode_rate']:.2%}  "
        f"Zero={ct['zero_vector']['mean_target_mode_rate']:.2%}  Gauss={ct['norm_matched_gaussian']['mean_target_mode_rate']:.2%} "
        f"-> {'PASS' if verdicts['M3_silent_steering'] else 'FAIL'}"
    )
    print("     6x6 Steering Confusion Matrix (rows=injected, cols=verified):")
    hdr = "                 " + "  ".join(f"{m[:7]:>7s}" for m in STEERING_MODES)
    print(hdr)
    for mi in STEERING_MODES:
        row = "  ".join(f"{m3['confusion_matrix_6x6'][mi][mj]*100:6.1f}%" for mj in STEERING_MODES)
        print(f"     {mi:<14s} {row}")
    print(f"     Stretch (descriptive): {m3['compositional_stretch_descriptive']}")
    bd = m4["breakdown"]
    print(
        f"[M4] Autonomous Loop (dev tau*={m4['tau_star_dev']:.3f}, n=300 test): RouteAcc={m4['overall_route_acc']:.2%}  "
        f"JointSuccess={m4['overall_joint_success']:.2%} (>=70%)  order_diff={m4['order_invariance_max_diff']:.1e}\n"
        f"     tool_pos={bd['tool_pos']['joint_success']:.1%} (route {bd['tool_pos']['route_acc']:.1%}) | "
        f"null_all={bd['null_all']['joint_success']:.1%} (del {bd['null_del']['joint_success']:.1%}, chat/prose {bd['null_chat_prose']['joint_success']:.1%}) | "
        f"steer_cued={bd['steer_cued']['joint_success']:.1%} (route {bd['steer_cued']['route_acc']:.1%}) "
        f"-> {'PASS' if verdicts['M4_autonomous_loop'] else 'FAIL'}"
    )
    print(f"\n[ALL 4 PASS]: {verdicts['all_4_pass']}  |  Saved {out_path} & {probe_path} ({results['eval_seconds']}s)")


if __name__ == "__main__":
    main()
