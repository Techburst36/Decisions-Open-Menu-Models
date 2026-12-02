#!/usr/bin/env python3
"""Pre-registered Experiment 12f_v6_level2_embedded_menu (Work Order 3B):
Full M1 / M3 / M4 + Reviewer Sec 2 / 3 / 4 / 5 / 8 audit for unified_12f_v6_level2/model.pt.

Eval-only (zero training). Strictly asserts `git status --porcelain == ""` at startup,
fits ALL calibration parameters (tau_tool*, tau_steer*, delta_done*, G2) STRICTLY on dev,
freezes them, evaluates held-out test ONCE, and stamps git_sha + RNG seeds into
experiments/12f_v1_1_fixes/results/eval_12f_v6_level2.json.

Pre-registered 4-Gate Suite + 2 Descriptive Audits + v1.1 Architectural Selection:
  - Gate 1 (M1): Zero-Tax LM Guardrail (WT103 261,120 pos, TinyStories 50,176 pos, HS+ARC 50,176 pos).
  - Gate 2 (M3 + Sec 5): 6x6 Neutral Silent Steering (>=88% diag) + Suffix-Cue 2x2 (>=4/6 NS, >=15/18 tot).
  - Gate 3 (M4 + Sec 3 + L2 Fidelity): 300 aligned test turns (overall >=85%, tool_pos >=90%, null >=80%,
    steer_cued >=90%, L1 & L2 order_diff == 0.0; 100 unseen tools: T<=C/valid == 100%, valid >=97%,
    exact >=90%, recall >=95%, F1 >=96%) + 3-arm Oracle Ladder + Level 2 error decomposition.
  - Gate 4 (Sec 2): Paraphrase vs Key-Swap Invariance (12 families, zero prompt schema text:
    A vs B == 12/12 [24/24 hits], A vs A' >= 11/12).
  - Descriptive Audit 1 (Sec 4): Routing & G2 Gate across M=16, M=80, Mixed M=16, Adversarial M=16.
  - Descriptive Audit 2 (Sec 8): Merged-ctx Batch-1 RTX 3080 latency (n=100 timed unseen-tool turns at M=16,
    reusing Work Order 3A's FP32-then-BF16 FusedOptEncoder & MergedCtxServer) with 0.0 schema tokens.
"""
import argparse
import gc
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
EXP12C_DIR = REPO_ROOT / "experiments" / "12c_hardening"

sys.path.insert(0, str(HERE))
from common import MODEL_ID, load_mod, print, summarize_dist, write_json  # noqa: E402
from diag_alignment import KEY_SWAP_PAIRS, key_f1  # noqa: E402
import eval_12f_v5_merged_ctx_latency as m3a  # noqa: E402
import eval_12f_v5_full_audit as fa5  # noqa: E402
import eval_12f_v5_dev_cal as dc5  # noqa: E402
import eval_12f_v5_sec468_closure as s468  # noqa: E402
import train_12f_v6_level2 as tl2  # noqa: E402

# Share the exact UnifiedLoopS2LM / FusedOptEncoder / MergedCtxServer class identity from m3a
UnifiedLoopS2LM = m3a.UnifiedLoopS2LM
FusedOptEncoder = m3a.FusedOptEncoder
MergedCtxServer = m3a.MergedCtxServer

STEERING_MODES = fa5.STEERING_MODES
verify_mode = fa5.verify_mode
parse_tool_json = fa5.parse_tool_json
parse_strict_json_object = fa5.parse_strict_json_object
KEY_SWAP_PARAPHRASES = fa5.KEY_SWAP_PARAPHRASES

DONE_OPT_TEXT = tl2.DONE_OPT_TEXT
param_opt_text = tl2.param_opt_text
key_prefix_ids = tl2.key_prefix_ids
decode_level2_kv = tl2.decode_level2_kv

P1_REF_WT103 = fa5.P1_REF_WT103
P1_REF_TINYSTORIES = fa5.P1_REF_TINYSTORIES
P1_REF_HS_ARC = fa5.P1_REF_HS_ARC

SEEDS = {
    "dev_tau_tool": 1111,
    "dev_tau_steer": 2127,
    "dev_delta_done": 2026,
    "dev_sec4_menus": 1111,
    "test_sec4_menus": 12345,
    "m1_wt103_ban": 2026,
    "m1_ood1_ban": 2027,
    "m1_ood2_ban": 2028,
    "m1_wt103_fixed_menus": 7777,
    "m3_steering": 2026,
    "m4_test_turns": 2228,
    "m4_order_perm": 9001,
    "m4_l2_order_perm": 9002,
    "sec8_latency_turns": 2026,
}

# Logged v5_fork2 & P-LoRA headline baselines for side-by-side comparison
REF_V5_FORK2 = {
    "m1_wt103_nll": 2.7730,
    "m1_ts_nll": 1.6028,
    "m3_neutral_diag": 0.9000,
    "m3_suffix_total": "17/18",
    "m4_overall_joint": 0.9233,
    "m4_tool_pos_joint": 0.9900,
    "m4_tool_pos_exact_keys": 0.9800,
    "m4_tool_pos_key_f1_micro": 0.9948,
    "m4_null_all_joint": 0.8300,
    "m4_steer_cued_joint": 0.9500,
    "sec2_ab_switched": "12/12",
    "sec2_ap_exact_keyset": "12/12",
    "sec8_merged_m16_dec_hyd_ms": 93.126,
    "sec8_merged_m16_warm_e2e_ms": 967.718,
    "sec8_hydrated_schema_tokens": 9.49,
}
REF_PLORA_12E = {
    "m4_overall_joint": 0.8100,
    "sec8_decision_ms": 348.58,
    "sec8_menu_prompt_tokens": 402.58,
}


def check_clean_git() -> dict:
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip()
    assert status == "", f"Refusing to run test evaluation on dirty git tree:\n{status}"
    sha_full = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    sha_short = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    return {
        "git_sha": sha_full,
        "git_sha_short": sha_short,
        "git_branch": branch,
        "git_dirty": False,
    }


@torch.no_grad()
def precompute_param_option_bank(encoder, ifaces: list[dict], tok, eos_id: int, device: torch.device) -> tuple[dict[tuple[str, str], torch.Tensor], torch.Tensor]:
    """Precompute E_opt vectors for all unique (tool_name, key) pairs + DONE_OPT_TEXT."""
    uniq_pairs = sorted({(it["name"], k) for it in ifaces for k in it["param_keys"]})
    texts = [param_opt_text(tn, k) for tn, k in uniq_pairs] + [DONE_OPT_TEXT]
    ids = [tok.encode(t, add_special_tokens=False)[:48] for t in texts]
    vecs = encoder.encode_option_texts_ids(ids, eos_id, device, eval_batch_size=128).float()
    pair_map = {pair: vecs[i] for i, pair in enumerate(uniq_pairs)}
    e_done = vecs[-1]
    return pair_map, e_done


def get_iface_param_vecs(iface: dict, pair_map: dict[tuple[str, str], torch.Tensor], d: int, device: torch.device) -> torch.Tensor:
    keys = list(iface["param_keys"])
    if not keys:
        return torch.empty((0, d), dtype=torch.float32, device=device)
    tn = iface["name"]
    return torch.stack([pair_map[(tn, k)] for k in keys], dim=0)


# ==============================================================================
# DEV-ONLY CALIBRATION (ZERO TEST ACCESS): tau_tool*, tau_steer*, delta_done*
# ==============================================================================

@torch.no_grad()
def fit_tau_tool_dev_only(model: UnifiedLoopS2LM, gl_data: dict, st_data: dict, tok, eos_id: int, device: torch.device) -> dict:
    """Exact dev_cal protocol on dev M=16 (subject to chat>=0.95 and prose>=0.95)."""
    model.eval()
    b_opt = float(model.opt_head.b_opt.item())
    dev_pack = dc5.encode_split_routing_tensors(model, gl_data, st_data, "dev", tok, eos_id, device)
    d_pos, d_neg, d_nt, d_pr = dc5.collect_menu_logits(dev_pack, b_opt, M=16, seed=SEEDS["dev_tau_tool"])

    best_tau, best_bal, best_m = 0.0, -1.0, {}
    for tau in np.linspace(-6.0, 2.0, 161):
        m = dc5.score_at_tau(d_pos, d_neg, d_nt, d_pr, float(tau))
        if m["notool_chat_null"] >= 0.95 and m["prose_null"] >= 0.95 and m["bal_pos_del"] > best_bal:
            best_bal = m["bal_pos_del"]
            best_tau = round(float(tau), 4)
            best_m = m
    assert best_bal >= 0.0, "No feasible tau_tool found on dev!"
    return {"tau_tool_star": best_tau, "b_opt": round(b_opt, 4), "dev_M16": best_m}


@torch.no_grad()
def fit_delta_done_dev_only(
    model: UnifiedLoopS2LM,
    gl_data: dict,
    tok,
    eos_id: int,
    device: torch.device,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    n_dev: int = 200,
    max_new_tokens: int = 128,
) -> dict:
    """Exact zero-approximation sweep of additive DONE logit offset `delta_done` on n=200 DEV tool turns.

    Theorem: Adding `delta_done` ONLY to `lg[DONE]` never changes the relative order of non-DONE
    parameters, so a single full-schema rollout per dev turn (`delta_done=-1e9`) yields the EXACT
    margin sequence `m_s = max_k lg_s[k] - lg_s[DONE]` and `(key_s, val_s)` pairs, enabling exact
    simulation over a 161-point grid [-4.0, +4.0] in milliseconds. Verified against full decode on 10 turns!
    """
    model.eval()
    dev_ifaces = gl_data["interfaces"]["dev"]
    pos_dev = list(gl_data["pos_examples"]["dev"])
    rng = np.random.default_rng(SEEDS["dev_delta_done"])
    sel = rng.choice(len(pos_dev), size=min(n_dev, len(pos_dev)), replace=False)

    dev_iface_vecs = model.encode_option_texts_ids(
        [tok.encode(it["option_text"], add_special_tokens=False)[:96] for it in dev_ifaces],
        eos_id, device, eval_batch_size=128,
    ).float()
    dev_r_vecs = model.reinject_vec(dev_iface_vecs)
    dev_pair_map, e_done = precompute_param_option_bank(model, dev_ifaces, tok, eos_id, device)

    # Run ONE full-schema rollout per dev example (delta_done=-1e9) capturing per-step margins & filled_parts
    rollout_traces = []
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    comma_emb = emb_layer(torch.tensor(comma_sep_ids, dtype=torch.long, device=device)).unsqueeze(0)
    L_comma = int(comma_emb.shape[1])

    with model.use_adapter_mode("ctx"):
        for idx in sel:
            ex = pos_dev[int(idx)]
            iid = int(ex["interface_id"])
            iface = dev_ifaces[iid]
            schema_keys = list(iface["param_keys"])
            gold_keys = set(json.loads(ex["target_json"]).keys())
            p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
            r_tool = dev_r_vecs[iid]
            e_p = get_iface_param_vecs(iface, dev_pair_map, model.d, device)
            K = len(schema_keys)

            if K == 0:
                rollout_traces.append({
                    "ex_idx": int(idx), "p_ids": p_ids, "iid": iid, "schema_keys": schema_keys,
                    "gold_keys": gold_keys, "margins": [], "parts": [],
                })
                continue

            e_bank = torch.cat([e_p, e_done.unsqueeze(0)], dim=0)
            L_p = len(p_ids)
            out_p = model.base.model(input_ids=torch.tensor([p_ids], dtype=torch.long, device=device), use_cache=True)
            past = out_p.past_key_values
            e_open = emb_layer(torch.tensor(open_brace_ids, dtype=torch.long, device=device))
            init_slots = torch.cat([r_tool.to(w_dtype).unsqueeze(0), e_open], dim=0).unsqueeze(0)
            L_init = int(init_slots.shape[1])
            out_init = model.base.model(
                inputs_embeds=init_slots,
                position_ids=torch.arange(L_p, L_p + L_init, dtype=torch.long, device=device).unsqueeze(0),
                past_key_values=past, use_cache=True,
            )
            past = out_init.past_key_values
            q_cut = out_init.last_hidden_state[:, -1, :]
            cur_pos = L_p + L_init

            rem = list(range(K))
            margins, parts = [], []
            n_val_toks = 0
            for _ in range(min(8, K)):
                if not rem:
                    break
                cand_idx = rem + [K]
                e_cand = e_bank[torch.tensor(cand_idx, dtype=torch.long, device=device)].unsqueeze(0)
                lg = model.score_options(q_cut, e_cand)[0]
                best_p_pos = int(lg[:-1].argmax().item())
                margins.append(float((lg[best_p_pos] - lg[-1]).item()))
                win_idx = cand_idx[best_p_pos]
                win_key = schema_keys[win_idx]
                rem.remove(win_idx)

                k_ids = key_prefix_ids(tok, win_key)
                k_emb = emb_layer(torch.tensor(k_ids, dtype=torch.long, device=device)).unsqueeze(0)
                L_k = int(k_emb.shape[1])
                out_k = model.base.model(
                    inputs_embeds=k_emb,
                    position_ids=torch.arange(cur_pos, cur_pos + L_k, dtype=torch.long, device=device).unsqueeze(0),
                    past_key_values=past, use_cache=True,
                )
                past = out_k.past_key_values
                h_v = out_k.last_hidden_state[:, -1:, :]
                cur_pos += L_k

                val_ids = []
                budget = max(0, max_new_tokens - n_val_toks)
                for _ in range(budget):
                    nxt = int(F.linear(h_v, model.w_vocab).argmax(dim=-1).item())
                    if nxt == eos_id:
                        break
                    val_ids.append(nxt)
                    n_val_toks += 1
                    nxt_emb = emb_layer(torch.tensor([[nxt]], dtype=torch.long, device=device))
                    out_s = model.base.model(
                        inputs_embeds=nxt_emb,
                        position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=device),
                        past_key_values=past, use_cache=True,
                    )
                    past = out_s.past_key_values
                    h_v = out_s.last_hidden_state[:, -1:, :]
                    cur_pos += 1
                val_str = tok.decode(val_ids, skip_special_tokens=True).strip()
                parts.append(f"{json.dumps(win_key)}: {val_str}")
                if n_val_toks >= max_new_tokens or not rem:
                    break
                out_c = model.base.model(
                    inputs_embeds=comma_emb,
                    position_ids=torch.arange(cur_pos, cur_pos + L_comma, dtype=torch.long, device=device).unsqueeze(0),
                    past_key_values=past, use_cache=True,
                )
                past = out_c.past_key_values
                q_cut = out_c.last_hidden_state[:, -1, :]
                cur_pos += L_comma

            rollout_traces.append({
                "ex_idx": int(idx), "p_ids": p_ids, "iid": iid, "schema_keys": schema_keys,
                "gold_keys": gold_keys, "margins": margins, "parts": parts,
            })

    def eval_delta(d_val: float) -> dict:
        n = len(rollout_traces)
        n_valid = n_exact = tp = fp = fn = 0
        for tr in rollout_traces:
            stop_s = len(tr["parts"])
            for s, m_s in enumerate(tr["margins"]):
                if d_val > m_s:
                    stop_s = s
                    break
            j_str = "{" + ", ".join(tr["parts"][:stop_s]) + "}"
            obj = parse_strict_json_object(j_str)
            gk = tr["gold_keys"]
            if obj is not None:
                n_valid += 1
                pk = set(obj.keys())
                n_exact += int(pk == gk)
                tp += len(pk & gk)
                fp += len(pk - gk)
                fn += len(gk - pk)
            else:
                fn += len(gk)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
        return {
            "delta_done": round(float(d_val), 4),
            "valid_json": round(n_valid / n, 4),
            "exact_key_match": round(n_exact / n, 4),
            "key_precision": round(prec, 4),
            "key_recall": round(rec, 4),
            "key_f1": round(f1, 4),
        }

    grid = np.linspace(-4.0, 4.0, 161)
    m_zero = eval_delta(0.0)
    best_rec = None
    best_key = (-1.0, -1.0, -1e9)
    for d in grid:
        r = eval_delta(float(d))
        k_score = (r["exact_key_match"], r["key_f1"], -abs(float(d)))
        if k_score > best_key:
            best_key = k_score
            best_rec = r
    delta_star = float(best_rec["delta_done"])

    # Exact verification on first 10 dev turns: direct decode_level2_kv(delta_done*) == simulated JSON string
    n_verify_ok = 0
    for tr in rollout_traces[:10]:
        iface = dev_ifaces[tr["iid"]]
        e_p = get_iface_param_vecs(iface, dev_pair_map, model.d, device)
        dec = decode_level2_kv(
            model, tr["p_ids"], dev_r_vecs[tr["iid"]], e_p, e_done, tr["schema_keys"],
            tok, eos_id, device, open_brace_ids, comma_sep_ids,
            delta_done=delta_star, max_new_tokens=max_new_tokens,
        )
        stop_s = len(tr["parts"])
        for s, m_s in enumerate(tr["margins"]):
            if delta_star > m_s:
                stop_s = s
                break
        sim_str = "{" + ", ".join(tr["parts"][:stop_s]) + "}"
        if dec["json_str"] == sim_str:
            n_verify_ok += 1
    assert n_verify_ok == 10, f"delta_done simulation mismatch: {n_verify_ok}/10 matched direct decode!"

    return {
        "n_dev": len(rollout_traces),
        "delta_done_star": delta_star,
        "dev_at_delta_0": m_zero,
        "dev_at_delta_star": best_rec,
        "sim_vs_direct_verify_10": f"{n_verify_ok}/10",
    }


# ==============================================================================
# GATE 2 — M3 NEUTRAL SILENT STEERING (>=88%) + SEC 5 SUFFIX-CUE 2x2
# ==============================================================================

@torch.no_grad()
def run_gate2_m3(model: UnifiedLoopS2LM, tok, st_data: dict, fr_model: dict, eos_id: int, device: torch.device) -> tuple[dict, dict, bool, dict]:
    print("\n[GATE 2 / M3] Closed-Loop Silent Steering (6x6 neutral >=88%) + Sec 5 Suffix-Cue 2x2 ...")
    model.eval()
    m3_res, _ = fa5._e12a.eval_metric3_steering(model, tok, st_data, fr_model, eos_id, device, seed=SEEDS["m3_steering"])
    model.eval()

    ctrls = m3_res["causality_controls"]
    max_ctrl = max(ctrls[k]["mean_target_mode_rate"] for k in ("no_injection", "zero_vector", "norm_matched_gaussian"))
    post_sp = m3_res["post_injection_sum_p"]["mean"]

    diag_ok = m3_res["diagonal_mean"] >= 0.88
    off_ok = m3_res["off_diagonal_mean"] <= 0.05
    ctrl_ok = max_ctrl <= 0.05
    sp_ok = 0.90 <= post_sp <= 1.10

    suffix_2x2, suffix_pass = fa5.run_suffix_cue_2x2(model, tok, st_data, fr_model, eos_id, device)
    gate2_pass = bool(diag_ok and off_ok and ctrl_ok and sp_ok and suffix_pass)
    det = {
        "diag_mean": round(m3_res["diagonal_mean"], 4),
        "diag_ok_ge_88": diag_ok,
        "off_diag_ok_le_5": off_ok,
        "max_control": round(max_ctrl, 4),
        "controls_ok_le_5": ctrl_ok,
        "post_sum_p_ok": sp_ok,
        "suffix_2x2_pass": suffix_pass,
        "suffix_checks": suffix_2x2["gate_checks"],
    }
    print(
        f"  M3 6x6 Neutral: DiagMean={m3_res['diagonal_mean']*100:.2f}% (>=88%, v5_fork2=90.00%), "
        f"OffDiag={m3_res['off_diagonal_mean']*100:.2f}%, MaxCtrl={max_ctrl*100:.2f}%, PostSumP={post_sp:.4f}"
    )
    print("  Per-mode diagonal: " + " | ".join(f"{m}={m3_res['diagonal_per_mode'][m]*100:.1f}%" for m in STEERING_MODES))
    print(
        f"  Sec 5 Suffix-Cue 2x2: NS={suffix_2x2['gate_checks']['numbered_steps_suffix_plus_vector']}, "
        f"Tot={suffix_2x2['gate_checks']['total_3mode_suffix_plus_vector']} -> [GATE 2]: {'PASS' if gate2_pass else 'FAIL'}"
    )
    return m3_res, suffix_2x2, gate2_pass, det


# ==============================================================================
# GATE 3 — M4 AUTONOMOUS LOOP (n=300) + SEC 3 ORACLE LADDER + LEVEL 2 FIDELITY
# ==============================================================================

@torch.no_grad()
def run_gate3_m4_level2(
    model: UnifiedLoopS2LM,
    tok,
    gl_data: dict,
    st_data: dict,
    fr_model: dict,
    eos_id: int,
    device: torch.device,
    tau_tool: float,
    tau_steer: float,
    delta_done: float,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    max_new_tokens: int = 128,
) -> tuple[dict, bool, dict]:
    print(f"\n[GATE 3 / M4] Autonomous Closed-Loop Execution (n=300 aligned test turns, Level 2 zero-text, max_tok={max_new_tokens}) ...")
    model.eval()

    rng = np.random.default_rng(SEEDS["m4_test_turns"])
    test_tools = gl_data["tools"]["test"]
    test_ifaces = gl_data["interfaces"]["test"]
    pos_test = list(gl_data["pos_examples"]["test"])
    notool_test = list(gl_data["notool_chat"]["test"])
    prose_test = list(st_data["test_prompts"])

    tool_fam = [int(t["family_id"]) for t in test_tools]
    fam_to_def_tid: dict[int, int] = {}
    for tid, f in enumerate(tool_fam):
        fam_to_def_tid.setdefault(f, tid)
    all_fam_tids = list(fam_to_def_tid.values())

    all_iface_vecs = model.encode_option_texts_ids(
        [tok.encode(it["option_text"], add_special_tokens=False)[:96] for it in test_ifaces],
        eos_id, device, eval_batch_size=128,
    ).float()
    r_iface_vecs = model.reinject_vec(all_iface_vecs)
    test_pair_map, e_done = precompute_param_option_bank(model, test_ifaces, tok, eos_id, device)

    steer_vecs_test = [
        model.encode_option_texts_ids(
            [tok.encode(d, add_special_tokens=False)[:64] for d in st_data["desc_eval"][m][2:4]],
            eos_id, device,
        ).float()
        for m in STEERING_MODES
    ]

    # Exact same 300 held-out TEST turns as eval_12f_v5_full_audit.py (SEEDS["m4_test_turns"]=2228)
    turns = []
    sel_p = rng.choice(len(pos_test), size=100, replace=False)
    for idx in sel_p:
        ex = pos_test[int(idx)]
        tid = int(ex["tool_id"])
        pos_iid = int(ex["interface_id"])
        fam = tool_fam[tid]
        gold_obj = json.loads(ex["target_json"])
        assert set(gold_obj.keys()) <= set(test_ifaces[pos_iid]["param_keys"])
        dist_iids = fa5._sample_family_disjoint_distractors(
            rng, test_tools, tool_fam, all_fam_tids, tid_exclude=tid, fam_exclude=fam, n_hard=7, total_need=15
        )
        cands = [pos_iid] + dist_iids
        perm = rng.permutation(16).tolist()
        cands = [cands[k] for k in perm]
        turns.append({
            "kind": "tool_pos",
            "prompt": ex["prompt"],
            "menu_iids": cands,
            "menu_vecs": all_iface_vecs[torch.tensor(cands, device=device)],
            "true_slot": cands.index(pos_iid),
            "true_iid": pos_iid,
            "tool_name": ex["tool_name"],
            "target_json": ex["target_json"],
            "schema_keys": list(test_ifaces[pos_iid]["param_keys"]),
        })

    rem_pos = [i for i in range(len(pos_test)) if i not in set(sel_p.tolist())]
    for idx in rng.choice(rem_pos, size=50, replace=False):
        ex = pos_test[int(idx)]
        tid = int(ex["tool_id"])
        fam = tool_fam[tid]
        cands = fa5._sample_family_disjoint_distractors(
            rng, test_tools, tool_fam, all_fam_tids, tid_exclude=tid, fam_exclude=fam, n_hard=8, total_need=16
        )
        rng.shuffle(cands)
        turns.append({
            "kind": "null_del",
            "prompt": ex["prompt"],
            "menu_iids": cands,
            "menu_vecs": all_iface_vecs[torch.tensor(cands, device=device)],
            "true_slot": -1,
        })

    for idx in rng.choice(len(notool_test), size=25, replace=False):
        cands = fa5._sample_family_disjoint_distractors(
            rng, test_tools, tool_fam, all_fam_tids, tid_exclude=None, fam_exclude=None, n_hard=0, total_need=16
        )
        rng.shuffle(cands)
        turns.append({
            "kind": "null_chat",
            "prompt": notool_test[int(idx)]["prompt"],
            "menu_iids": cands,
            "menu_vecs": all_iface_vecs[torch.tensor(cands, device=device)],
            "true_slot": -1,
        })

    for idx in rng.choice(len(prose_test), size=25, replace=False):
        cands = fa5._sample_family_disjoint_distractors(
            rng, test_tools, tool_fam, all_fam_tids, tid_exclude=None, fam_exclude=None, n_hard=0, total_need=16
        )
        rng.shuffle(cands)
        turns.append({
            "kind": "null_prose",
            "prompt": prose_test[int(idx)]["prompt"],
            "menu_iids": cands,
            "menu_vecs": all_iface_vecs[torch.tensor(cands, device=device)],
            "true_slot": -1,
        })

    for i in range(100):
        m_idx = i % 6
        mode = STEERING_MODES[m_idx]
        cues = st_data["cue_eval"][mode][1:3]
        cue = cues[i % len(cues)]
        pr = prose_test[i % len(prose_test)]["prompt"]
        m_vecs = torch.stack([steer_vecs_test[j][i % 2] for j in range(6)], dim=0)
        r_vecs = model.reinject_vec(m_vecs)
        perm = rng.permutation(6).tolist()
        turns.append({
            "kind": "steer_cued",
            "prompt": f"Continue the following text as requested ({cue}):\n{pr}",
            "mode": mode,
            "cue": cue,
            "slot_modes": [STEERING_MODES[k] for k in perm],
            "menu_vecs": m_vecs[perm],
            "reinj_vecs": r_vecs[perm],
            "true_slot": perm.index(m_idx),
        })

    assert len(turns) == 300

    # Score all 300 turns + assert EXACT Level 1 order_diff == 0.0
    p_ids_all = [tok.encode(t["prompt"], add_special_tokens=False)[-192:] for t in turns]
    qs = []
    for s in range(0, len(turns), 32):
        qs.append(model.encode_prompt_last_q(p_ids_all[s : s + 32], eos_id, device))
    q_all = torch.cat(qs, dim=0)

    perm_rng = np.random.default_rng(SEEDS["m4_order_perm"])
    l2_perm_rng = np.random.default_rng(SEEDS["m4_l2_order_perm"])
    l1_order_diff = 0.0
    logits_all = []
    for i, t in enumerate(turns):
        q_i = q_all[i : i + 1]
        mv = t["menu_vecs"]
        lg = model.score_options(q_i, mv.unsqueeze(0))[0].cpu().numpy()
        logits_all.append(lg)
        p_ord = perm_rng.permutation(len(mv)).tolist()
        lg_perm = model.score_options(q_i, mv[p_ord].unsqueeze(0))[0].cpu().numpy()
        diff = float(np.abs(lg_perm - lg[p_ord]).max())
        if diff > l1_order_diff:
            l1_order_diff = diff
    assert l1_order_diff == 0.0, f"Level 1 order invariance violated: {l1_order_diff}"

    # Memoized Level 2 zero-text decode (or plain prose when chosen_iid is None)
    l2_cache: dict[tuple[int, int | None], dict] = {}
    l2_order_diff_max = 0.0

    def gen_l2_or_plain(turn_idx: int, chosen_iid: int | None) -> dict:
        nonlocal l2_order_diff_max
        key = (turn_idx, chosen_iid)
        if key in l2_cache:
            return l2_cache[key]
        p_ids = p_ids_all[turn_idx]
        if chosen_iid is None:
            g_ids, _ = model.generate_with_reinjection(p_ids, None, eos_id, device, max_new_tokens=64)
            res = {
                "json_str": tok.decode(g_ids, skip_special_tokens=True).strip(),
                "emitted_keys": [], "n_l2_hops": 0, "n_val_tokens": len(g_ids),
                "hit_token_cap": False, "l2_order_diff": 0.0,
            }
        else:
            iface = test_ifaces[chosen_iid]
            e_p = get_iface_param_vecs(iface, test_pair_map, model.d, device)
            res = decode_level2_kv(
                model, p_ids, r_iface_vecs[chosen_iid], e_p, e_done, list(iface["param_keys"]),
                tok, eos_id, device, open_brace_ids, comma_sep_ids,
                delta_done=delta_done, max_new_tokens=max_new_tokens,
                check_l2_order_perm=l2_perm_rng,
            )
            if res["l2_order_diff"] > l2_order_diff_max:
                l2_order_diff_max = res["l2_order_diff"]
        l2_cache[key] = res
        return res

    # Verify single-turn KV-cached Level 2 equivalence vs full-prefix recomputation on turn 0
    t0_chk = turns[0]
    res0 = gen_l2_or_plain(0, t0_chk["true_iid"])
    assert res0["l2_order_diff"] == 0.0

    def score_tool_arm(arm_name: str) -> dict:
        n = 100
        n_route_ok = n_joint_ok = n_valid_json = n_t_sub_c = n_t_sub_c_chosen = n_exact_keys = 0
        tp = fp = fn = 0
        macro_f1s = []
        hops_list, val_tok_list = [], []

        # Exact Level 2 error decomposition
        err_abstain = err_wrong_tool = 0
        err_premature_done = err_extra_opt_key = err_both_miss_extra = 0
        err_malformed_val = err_truncation = 0
        fail_samples = []

        for i in range(100):
            t = turns[i]
            lg = logits_all[i]
            argmax_slot = int(lg.argmax())
            abstain = float(lg.max()) <= tau_tool

            if arm_name == "a_actual_closed_loop":
                if abstain:
                    err_abstain += 1
                    r_ok = False
                    chosen_iid = None
                else:
                    r_ok = argmax_slot == t["true_slot"]
                    if not r_ok:
                        err_wrong_tool += 1
                    chosen_iid = t["menu_iids"][argmax_slot]
            elif arm_name == "b_oracle_accept_reject":
                r_ok = argmax_slot == t["true_slot"]
                if not r_ok:
                    err_wrong_tool += 1
                chosen_iid = t["menu_iids"][argmax_slot]
            elif arm_name == "c_oracle_option":
                r_ok = True
                chosen_iid = t["true_iid"]
            else:
                raise ValueError(arm_name)

            dec = gen_l2_or_plain(i, chosen_iid)
            gen_txt = dec["json_str"]
            hops_list.append(dec["n_l2_hops"])
            val_tok_list.append(dec["n_val_tokens"])

            gold_keys = set(json.loads(t["target_json"]).keys())
            true_schema = set(t["schema_keys"])
            chosen_schema = set(test_ifaces[chosen_iid]["param_keys"]) if chosen_iid is not None else set()
            pred_obj = parse_strict_json_object(gen_txt)

            valid = pred_obj is not None
            if valid:
                pred_keys = set(pred_obj.keys())
                t_sub_c = pred_keys <= true_schema
                t_sub_c_ch = pred_keys <= chosen_schema
                exact = pred_keys == gold_keys
                tp += len(pred_keys & gold_keys)
                fp += len(pred_keys - gold_keys)
                fn += len(gold_keys - pred_keys)
                macro_f1s.append(key_f1(pred_keys, gold_keys))
            else:
                pred_keys = set()
                t_sub_c = False
                t_sub_c_ch = False
                exact = False
                fn += len(gold_keys)
                macro_f1s.append(0.0)

            j_ok = r_ok and t_sub_c
            n_route_ok += int(r_ok)
            n_joint_ok += int(j_ok)
            n_valid_json += int(valid)
            n_t_sub_c += int(t_sub_c)
            n_t_sub_c_chosen += int(t_sub_c_ch)
            n_exact_keys += int(exact)

            if r_ok:
                if not valid:
                    if dec["hit_token_cap"]:
                        err_truncation += 1
                    else:
                        err_malformed_val += 1
                else:
                    missed = gold_keys - pred_keys
                    extra = pred_keys - gold_keys
                    if missed and extra:
                        err_both_miss_extra += 1
                    elif missed:
                        err_premature_done += 1
                    elif extra:
                        err_extra_opt_key += 1

            if (not j_ok or not exact) and len(fail_samples) < 15:
                fail_samples.append({
                    "turn_idx": i,
                    "tool": t["tool_name"],
                    "true_schema": t["schema_keys"],
                    "chosen_tool": None if chosen_iid is None else test_ifaces[chosen_iid]["name"],
                    "route_ok": r_ok,
                    "valid_json_no_dup": valid,
                    "t_sub_c": t_sub_c,
                    "exact_keys": exact,
                    "hit_token_cap": dec["hit_token_cap"],
                    "gold": t["target_json"].strip(),
                    "pred": gen_txt[:240],
                })

        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1_micro = 2.0 * prec * rec / max(1e-9, prec + rec)
        t_sub_c_over_valid_chosen = (n_t_sub_c_chosen / n_valid_json) if n_valid_json > 0 else 0.0
        t_sub_c_over_valid_true = (n_t_sub_c / n_valid_json) if n_valid_json > 0 else 0.0
        return {
            "n": n,
            "route_acc": round(n_route_ok / n, 4),
            "strict_joint_success": round(n_joint_ok / n, 4),
            "valid_json_no_dup": round(n_valid_json / n, 4),
            "schema_compliant_T_sub_C": round(n_t_sub_c / n, 4),
            "schema_compliant_T_sub_C_over_valid_chosen": round(t_sub_c_over_valid_chosen, 4),
            "schema_compliant_T_sub_C_over_valid_true": round(t_sub_c_over_valid_true, 4),
            "exact_key_match": round(n_exact_keys / n, 4),
            "key_precision_micro": round(prec, 4),
            "key_recall_micro": round(rec, 4),
            "key_f1_micro": round(f1_micro, 4),
            "key_f1_macro": round(float(np.mean(macro_f1s)), 4),
            "mean_l2_hops": round(float(np.mean(hops_list)), 2),
            "mean_val_tokens": round(float(np.mean(val_tok_list)), 2),
            "error_decomposition": {
                "n_abstain_miss": err_abstain,
                "n_wrong_tool": err_wrong_tool,
                "n_premature_done_only": err_premature_done,
                "n_extra_optional_key_only": err_extra_opt_key,
                "n_both_miss_and_extra": err_both_miss_extra,
                "n_malformed_json_value": err_malformed_val,
                "n_truncation_128tok": err_truncation,
            },
            "fail_samples": fail_samples,
        }

    ladder_a = score_tool_arm("a_actual_closed_loop")
    ladder_b = score_tool_arm("b_oracle_accept_reject")
    ladder_c = score_tool_arm("c_oracle_option")
    assert l2_order_diff_max == 0.0, f"Level 2 parameter submenu order invariance violated: {l2_order_diff_max}"
    print(f"  Exact menu-permutation order_diff: L1={l1_order_diff:.1f}, L2={l2_order_diff_max:.1f} (BOTH == 0.0)")

    # NULL turns (100..199)
    null_abstain_idxs, null_fire_idxs, null_decisions = [], [], {}
    for i in range(100, 200):
        lg = logits_all[i]
        abstain = float(lg.max()) <= tau_tool
        m_star = -1 if abstain else int(lg.argmax())
        null_decisions[i] = (abstain, m_star)
        (null_abstain_idxs if abstain else null_fire_idxs).append(i)

    null_txts = {}
    if null_abstain_idxs:
        gens_na, _ = model.generate_batch_with_reinjection(
            [p_ids_all[i] for i in null_abstain_idxs],
            [None] * len(null_abstain_idxs),
            eos_id, device, max_new_tokens=64, batch_size=32,
        )
        for idx_i, g_ids in zip(null_abstain_idxs, gens_na):
            null_txts[idx_i] = tok.decode(g_ids, skip_special_tokens=True)
    for i in null_fire_idxs:
        _, m_star = null_decisions[i]
        null_txts[i] = gen_l2_or_plain(i, turns[i]["menu_iids"][m_star])["json_str"]

    null_stats = {
        k: {"n": 0, "route_ok": 0, "joint_ok": 0}
        for k in ("null_all", "null_del", "null_chat_prose", "null_chat", "null_prose")
    }
    for i in range(100, 200):
        t = turns[i]
        abstain, _ = null_decisions[i]
        gen_txt = null_txts[i]
        r_ok = abstain
        g_ok = (len(gen_txt.strip()) >= 15) and (parse_tool_json(gen_txt) is None)
        j_ok = r_ok and g_ok
        kind = t["kind"]
        for bk in ("null_all", kind, "null_chat_prose" if kind in ("null_chat", "null_prose") else None):
            if bk is not None:
                null_stats[bk]["n"] += 1
                null_stats[bk]["route_ok"] += int(r_ok)
                null_stats[bk]["joint_ok"] += int(j_ok)

    # Cued-steering turns (200..299)
    sc_p_ids = [p_ids_all[i] for i in range(200, 300)]
    sc_rvs, sc_decs = [], []
    for i in range(200, 300):
        t = turns[i]
        lg = logits_all[i]
        abstain = float(lg.max()) <= tau_steer
        m_star = -1 if abstain else int(lg.argmax())
        sc_decs.append((abstain, m_star))
        sc_rvs.append(None if abstain else t["reinj_vecs"][m_star])

    sc_gens, _ = model.generate_batch_with_reinjection(sc_p_ids, sc_rvs, eos_id, device, max_new_tokens=64, batch_size=32)
    sc_route_ok = sc_joint_ok = 0
    sc_per_mode = {m: {"n": 0, "route_ok": 0, "joint_ok": 0} for m in STEERING_MODES}
    for offset in range(100):
        i = 200 + offset
        t = turns[i]
        abstain, m_star = sc_decs[offset]
        gen_txt = tok.decode(sc_gens[offset], skip_special_tokens=True)
        mode = t["mode"]
        r_ok = (not abstain) and (m_star == t["true_slot"])
        g_ok = bool(verify_mode(mode, gen_txt, fr_model))
        j_ok = r_ok and g_ok
        sc_route_ok += int(r_ok)
        sc_joint_ok += int(j_ok)
        sc_per_mode[mode]["n"] += 1
        sc_per_mode[mode]["route_ok"] += int(r_ok)
        sc_per_mode[mode]["joint_ok"] += int(j_ok)

    # Aggregate + Pre-registered Gate 3 checks
    tp_r = int(round(ladder_a["route_acc"] * 100))
    tp_j = int(round(ladder_a["strict_joint_success"] * 100))
    na_r = null_stats["null_all"]["route_ok"]
    na_j = null_stats["null_all"]["joint_ok"]
    overall_route = (tp_r + na_r + sc_route_ok) / 300.0
    overall_joint = (tp_j + na_j + sc_joint_ok) / 300.0
    tool_pos_joint = tp_j / 100.0
    null_all_joint = na_j / 100.0
    steer_cued_joint = sc_joint_ok / 100.0

    # Structural T<=C/valid_json check: 100.0% on valid calls (against chosen tool schema AND on arm (c) oracle option)
    t_sub_c_over_valid_ok = (
        abs(ladder_a["schema_compliant_T_sub_C_over_valid_chosen"] - 1.0) <= 1e-9
        and abs(ladder_c["schema_compliant_T_sub_C_over_valid_true"] - 1.0) <= 1e-9
    )

    gate3_det = {
        "overall_joint_ge_85": overall_joint >= 0.85,
        "tool_pos_ge_90": tool_pos_joint >= 0.90,
        "null_all_ge_80": null_all_joint >= 0.80,
        "steer_cued_ge_90": steer_cued_joint >= 0.90,
        "order_diff_l1_eq_0": l1_order_diff == 0.0,
        "order_diff_l2_eq_0": l2_order_diff_max == 0.0,
        "t_sub_c_over_valid_eq_100": t_sub_c_over_valid_ok,
        "valid_json_ge_97": ladder_a["valid_json_no_dup"] >= 0.97,
        "exact_key_match_ge_90": ladder_a["exact_key_match"] >= 0.90,
        "key_recall_ge_95": ladder_a["key_recall_micro"] >= 0.95,
        "key_f1_ge_96": ladder_a["key_f1_micro"] >= 0.96,
    }
    gate3_pass = bool(all(gate3_det.values()))

    m4_res = {
        "n_test_turns": 300,
        "max_new_tokens": max_new_tokens,
        "hydrated_prompt_schema_tokens": 0.0,
        "order_invariance_l1_max_diff": l1_order_diff,
        "order_invariance_l2_max_diff": l2_order_diff_max,
        "overall_route_acc": round(overall_route, 4),
        "overall_joint_success": round(overall_joint, 4),
        "breakdown": {
            "tool_pos": {
                "n": 100,
                "route_acc": ladder_a["route_acc"],
                "joint_success": ladder_a["strict_joint_success"],
                "valid_json_no_dup": ladder_a["valid_json_no_dup"],
                "schema_compliant_T_sub_C": ladder_a["schema_compliant_T_sub_C"],
                "schema_compliant_T_sub_C_over_valid_chosen": ladder_a["schema_compliant_T_sub_C_over_valid_chosen"],
                "exact_key_match": ladder_a["exact_key_match"],
                "key_recall_micro": ladder_a["key_recall_micro"],
                "key_f1_micro": ladder_a["key_f1_micro"],
                "key_f1_macro": ladder_a["key_f1_macro"],
            },
            **{
                k: {"n": v["n"], "route_acc": round(v["route_ok"] / max(1, v["n"]), 4), "joint_success": round(v["joint_ok"] / max(1, v["n"]), 4)}
                for k, v in null_stats.items()
            },
            "steer_cued": {"n": 100, "route_acc": round(sc_route_ok / 100.0, 4), "joint_success": round(sc_joint_ok / 100.0, 4)},
        },
        "steer_cued_per_mode": sc_per_mode,
        "oracle_ladder_100_unseen_tools": {
            "a_actual_closed_loop": ladder_a,
            "b_oracle_accept_reject": ladder_b,
            "c_oracle_option": ladder_c,
        },
    }

    print(
        f"  M4 Autonomous (n=300): Route={overall_route*100:.2f}% | Joint={overall_joint*100:.2f}% (>=85%) | "
        f"tool_pos={tool_pos_joint*100:.1f}% (>=90%) | null_all={null_all_joint*100:.1f}% (>=80%; "
        f"del={null_stats['null_del']['joint_ok']/50*100:.1f}%, chat={null_stats['null_chat']['joint_ok']/25*100:.1f}%, "
        f"prose={null_stats['null_prose']['joint_ok']/25*100:.1f}%) | steer_cued={steer_cued_joint*100:.1f}% (>=90%) "
        f"-> [GATE 3]: {'PASS' if gate3_pass else 'FAIL'}"
    )
    print("  Sec 3 Oracle Ladder (100 unseen-tool turns, Level 2 zero-text):")
    for tag, arm in (
        ("(a) Actual closed loop ", ladder_a),
        ("(b) Oracle accept/rej  ", ladder_b),
        ("(c) Oracle option      ", ladder_c),
    ):
        print(
            f"    {tag}: route={arm['route_acc']*100:5.1f}%  joint={arm['strict_joint_success']*100:5.1f}%  "
            f"valid={arm['valid_json_no_dup']*100:5.1f}%  T<=C/val={arm['schema_compliant_T_sub_C_over_valid_chosen']*100:5.1f}%  "
            f"exact={arm['exact_key_match']*100:5.1f}%  rec={arm['key_recall_micro']*100:5.1f}%  F1={arm['key_f1_micro']*100:5.1f}%  "
            f"err={arm['error_decomposition']}"
        )
    return m4_res, gate3_pass, gate3_det


# ==============================================================================
# GATE 4 — SEC 2 PARAPHRASE vs KEY-SWAP INVARIANCE (12 FAMILIES, ZERO TEXT)
# ==============================================================================

@torch.no_grad()
def run_gate4_paraphrase_keyswap_level2(
    model: UnifiedLoopS2LM,
    tok,
    eos_id: int,
    device: torch.device,
    delta_done: float,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    max_new_tokens: int = 128,
) -> tuple[dict, bool, dict]:
    print("\n[GATE 4 / Sec 2] Paraphrase (A vs A') vs Key-Swap (A vs B) Invariance (12 families, Level 2 ZERO text) ...")
    model.eval()
    e_done = model.encode_option_texts_ids([tok.encode(DONE_OPT_TEXT, add_special_tokens=False)[:48]], eos_id, device)[0].float()

    n_ab_switched = n_ab_identical = n_ab_key_hits = 0
    n_ap_keyset_match = n_ap_exact_text = n_ap_hit_kA = 0
    cos_e_ap, cos_r_ap, cos_e_ab, cos_r_ab = [], [], [], []
    details = []

    for name, desc, query, kA, kB, _ in KEY_SWAP_PAIRS:
        desc_p = KEY_SWAP_PARAPHRASES[name]
        oA = f"TOOL: {name} | {desc} | params: {kA}"
        oAp = f"TOOL: {name} | {desc_p} | params: {kA}"
        oB = f"TOOL: {name} | {desc} | params: {kB}"

        ep = model.encode_option_texts_ids(
            [
                tok.encode(oA, add_special_tokens=False)[:96],
                tok.encode(oAp, add_special_tokens=False)[:96],
                tok.encode(oB, add_special_tokens=False)[:96],
                tok.encode(param_opt_text(name, kA), add_special_tokens=False)[:48],
                tok.encode(param_opt_text(name, kB), add_special_tokens=False)[:48],
            ],
            eos_id, device,
        ).float()
        rp = model.reinject_vec(ep[:3])
        e_kA = ep[3:4]
        e_kB = ep[4:5]

        cos_e_ap.append(F.cosine_similarity(ep[0:1], ep[1:2]).item())
        cos_r_ap.append(F.cosine_similarity(rp[0:1], rp[1:2]).item())
        cos_e_ab.append(F.cosine_similarity(ep[0:1], ep[2:3]).item())
        cos_r_ab.append(F.cosine_similarity(rp[0:1], rp[2:3]).item())

        p_ids = tok.encode(f"USER: {query}\n\nASSISTANT:", add_special_tokens=False)[-192:]
        gA = decode_level2_kv(model, p_ids, rp[0], e_kA, e_done, [kA], tok, eos_id, device, open_brace_ids, comma_sep_ids, delta_done=delta_done, max_new_tokens=max_new_tokens)["json_str"]
        gAp = decode_level2_kv(model, p_ids, rp[1], e_kA, e_done, [kA], tok, eos_id, device, open_brace_ids, comma_sep_ids, delta_done=delta_done, max_new_tokens=max_new_tokens)["json_str"]
        gB = decode_level2_kv(model, p_ids, rp[2], e_kB, e_done, [kB], tok, eos_id, device, open_brace_ids, comma_sep_ids, delta_done=delta_done, max_new_tokens=max_new_tokens)["json_str"]

        oA_d = parse_strict_json_object(gA)
        oAp_d = parse_strict_json_object(gAp)
        oB_d = parse_strict_json_object(gB)

        hitA = bool(oA_d is not None and kA in oA_d)
        hitAp = bool(oAp_d is not None and kA in oAp_d)
        hitB = bool(oB_d is not None and kB in oB_d)
        ident_ab = gA == gB
        switched_ab = hitA and hitB and (not ident_ab) and (set(oA_d.keys()) != set(oB_d.keys()))
        ap_keyset_eq = bool(oA_d is not None and oAp_d is not None and set(oA_d.keys()) == set(oAp_d.keys()))
        ap_text_eq = gA == gAp

        n_ab_identical += int(ident_ab)
        n_ab_switched += int(switched_ab)
        n_ab_key_hits += int(hitA) + int(hitB)
        n_ap_keyset_match += int(ap_keyset_eq)
        n_ap_exact_text += int(ap_text_eq)
        n_ap_hit_kA += int(hitAp)

        details.append({
            "tool": name, "kA": kA, "kB": kB,
            "ab_switched": switched_ab, "ap_exact_keyset_match": ap_keyset_eq, "ap_exact_text_match": ap_text_eq,
            "gA": gA, "gA_prime": gAp, "gB": gB,
        })
        print(f"  {name:16s} ({kA} vs {kB:14s}) sw={int(switched_ab)} ap={int(ap_keyset_eq)} | A={gA} | A'={gAp} | B={gB}")

    gate4_det = {
        "ab_switched_eq_12": n_ab_switched == 12,
        "ab_key_hits_eq_24": n_ab_key_hits == 24,
        "ap_keyset_ge_11": n_ap_keyset_match >= 11,
    }
    gate4_pass = bool(all(gate4_det.values()))
    res = {
        "n_families": 12,
        "ab_switched": f"{n_ab_switched}/12",
        "ab_switched_count": n_ab_switched,
        "ab_identical": f"{n_ab_identical}/12",
        "ab_key_hits": f"{n_ab_key_hits}/24",
        "ab_key_hits_count": n_ab_key_hits,
        "a_vs_aprime_exact_keyset_match": f"{n_ap_keyset_match}/12",
        "a_vs_aprime_exact_keyset_count": n_ap_keyset_match,
        "a_vs_aprime_exact_text_match": f"{n_ap_exact_text}/12",
        "aprime_hit_kA": f"{n_ap_hit_kA}/12",
        "mean_cos_e_A_Ap": round(float(np.mean(cos_e_ap)), 4),
        "mean_cos_r_A_Ap": round(float(np.mean(cos_r_ap)), 4),
        "mean_cos_e_A_B": round(float(np.mean(cos_e_ab)), 4),
        "mean_cos_r_A_B": round(float(np.mean(cos_r_ab)), 4),
        "details": details,
    }
    print(
        f"  [GATE 4 / Sec 2]: A vs B={n_ab_switched}/12 (hits={n_ab_key_hits}/24), "
        f"A vs A'={n_ap_keyset_match}/12 (exact_text={n_ap_exact_text}/12) -> {'PASS' if gate4_pass else 'FAIL'}"
    )
    return res, gate4_pass, gate4_det


# ==============================================================================
# DESCRIPTIVE AUDIT 1 — SEC 4 ROUTING & G2 GATE (M=16, M=80, MIXED, ADVERSARIAL)
# ==============================================================================

@torch.no_grad()
def run_desc_sec4_routing(
    model: UnifiedLoopS2LM,
    gl_data: dict,
    st_data: dict,
    tok,
    eos_id: int,
    device: torch.device,
    tau_tool: float,
) -> dict:
    print("\n[DESCRIPTIVE 1 / Sec 4] Routing & G2 Gate Audit (M=16, M=80, Mixed Seen/Unseen M=16, Adv M=16) ...")
    model.eval()
    b_opt = float(model.opt_head.b_opt.item())

    # 1) Dev-calibrated static tau_tool* on Test M=16, M=80, and Mixed Seen/Unseen M=16
    test_pack_dc = dc5.encode_split_routing_tensors(model, gl_data, st_data, "test", tok, eos_id, device)
    t16 = dc5.collect_menu_logits(test_pack_dc, b_opt, M=16, seed=SEEDS["test_sec4_menus"])
    t80 = dc5.collect_menu_logits(test_pack_dc, b_opt, M=len(test_pack_dc["all_fam_tids"]), seed=SEEDS["test_sec4_menus"])
    tr_tools = gl_data["tools"]["train"]
    tr_ifaces = gl_data["interfaces"]["train"]
    tr_def_vecs = model.encode_option_texts_ids(
        [tok.encode(tr_ifaces[int(t["default_interface_id"])]["option_text"], add_special_tokens=False)[:96] for t in tr_tools],
        eos_id, device, eval_batch_size=128,
    ).float()
    tmix = dc5.collect_menu_logits(test_pack_dc, b_opt, M=16, seed=SEEDS["test_sec4_menus"], extra_seen_vecs=tr_def_vecs)

    static_out = {
        "tau_tool_star": tau_tool,
        "test_M16_uniform": dc5.score_at_tau(*t16, tau_tool),
        "test_M80_uniform": dc5.score_at_tau(*t80, tau_tool),
        "test_M16_mixed_seen_unseen": dc5.score_at_tau(*tmix, tau_tool),
    }

    # 2) Dev-fit G2 logistic gate across uniform & adversarial M in {16, 32, 64, 80}
    dev_pack_s4 = s468.encode_split_sec4(model, gl_data, st_data, "dev", tok, eos_id, device)
    test_pack_s4 = s468.encode_split_sec4(model, gl_data, st_data, "test", tok, eos_id, device)
    dev_menus = s468.build_sec4_menus(dev_pack_s4, seed=SEEDS["dev_sec4_menus"])
    test_menus = s468.build_sec4_menus(test_pack_s4, seed=SEEDS["test_sec4_menus"])
    g2_params = s468.fit_g2_on_dev(dev_menus)

    g0_fn = lambda d: d["s1"] > tau_tool
    g2_fn = lambda d: (
        g2_params["w_s1"] * d["s1"]
        + g2_params["w_margin"] * d["margin"]
        + g2_params["w_logM"] * d["log_M"]
        + g2_params["b_intercept"]
    ) > g2_params["tau_logit_star"]

    test_g0 = s468._eval_gate_on_menus(test_menus, g0_fn)
    test_g2 = s468._eval_gate_on_menus(test_menus, g2_fn)

    print(
        f"  Static tau*={tau_tool:.2f} (top1 / fire+top1 / del / chat / prose): "
        f"M16={static_out['test_M16_uniform']['pos_top1']*100:.1f}/{static_out['test_M16_uniform']['pos_fire_and_top1']*100:.1f}/"
        f"{static_out['test_M16_uniform']['del_tool_null']*100:.1f}/{static_out['test_M16_uniform']['notool_chat_null']*100:.1f}/"
        f"{static_out['test_M16_uniform']['prose_null']*100:.1f}% | "
        f"Mixed16={static_out['test_M16_mixed_seen_unseen']['pos_fire_and_top1']*100:.1f}/{static_out['test_M16_mixed_seen_unseen']['del_tool_null']*100:.1f}%"
    )
    print(
        f"  Dev-fit G2: w=[s1:{g2_params['w_s1']:.3f}, mrg:{g2_params['w_margin']:.3f}, logM:{g2_params['w_logM']:.3f}] tau={g2_params['tau_logit_star']:.3f}\n"
        f"    M16 Unif: G2 fire+top1={test_g2['uniform']['16']['pos_fire_and_top1']*100:.1f}% del={test_g2['uniform']['16']['del_tool_null']*100:.1f}% bal={test_g2['uniform']['16']['bal_pos_del']*100:.1f}%\n"
        f"    M80 Unif: G2 fire+top1={test_g2['uniform']['80']['pos_fire_and_top1']*100:.1f}% del={test_g2['uniform']['80']['del_tool_null']*100:.1f}% bal={test_g2['uniform']['80']['bal_pos_del']*100:.1f}%\n"
        f"    M16 Adv : G0 bal={test_g0['adversarial']['16']['bal_pos_del']*100:.1f}% vs G2 fire+top1={test_g2['adversarial']['16']['pos_fire_and_top1']*100:.1f}% del={test_g2['adversarial']['16']['del_tool_null']*100:.1f}% bal={test_g2['adversarial']['16']['bal_pos_del']*100:.1f}%"
    )

    return {
        "static_dev_cal": static_out,
        "g2_dev_fit_params": g2_params,
        "test_G0_at_tau_tool": {
            "uniform_M16": test_g0["uniform"]["16"],
            "uniform_M80": test_g0["uniform"]["80"],
            "adversarial_M16": test_g0["adversarial"]["16"],
        },
        "test_G2_logistic": {
            "uniform_M16": test_g2["uniform"]["16"],
            "uniform_M80": test_g2["uniform"]["80"],
            "adversarial_M16": test_g2["adversarial"]["16"],
        },
    }


# ==============================================================================
# DESCRIPTIVE AUDIT 2 — SEC 8 MERGED-ctx BATCH-1 LATENCY (n=100, M=16)
# ==============================================================================

@torch.no_grad()
def run_desc_sec8_merged_latency(
    unmerged: UnifiedLoopS2LM,
    gl_data: dict,
    tok,
    eos_id: int,
    device: torch.device,
    delta_done: float,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    n_warmup: int = 25,
    n_timed: int = 100,
    max_new_tokens: int = 128,
) -> dict:
    """Reuse Work Order 3A's FP32-then-BF16 merge helpers to time Level 2 Batch-1 RTX 3080 latency."""
    print(f"\n[DESCRIPTIVE 2 / Sec 8] Merged-ctx Batch-1 RTX 3080 Latency ({n_warmup} warmup + {n_timed} timed, M=16, Level 2) ...")
    t0 = time.time()

    # Build isolated FusedOptEncoder + pure MergedCtxServer
    opt_fused = FusedOptEncoder(unmerged, MODEL_ID, device)
    ctx_merged = MergedCtxServer(unmerged, MODEL_ID, device)

    # Exact Audit 3 M=16 turn set (turns[0:25] warmup, turns[50:150] = first 100 timed turns of Audit 3!)
    pack = m3a.build_audit3_turns(gl_data, tok, device, n_warmup=50, n_timed=200)
    turns_m16 = pack["turns_by_M"][16][:n_warmup] + pack["turns_by_M"][16][50 : 50 + n_timed]
    test_ifaces = pack["test_ifaces"]

    # Precompute Level 1 tool vectors & Level 2 param option bank cleanly with FusedOptEncoder
    all_iface_vecs = opt_fused.encode_option_texts_ids(pack["all_iface_opt_ids"], eos_id, device, eval_batch_size=128).float()
    test_pair_map, e_done = precompute_param_option_bank(opt_fused, test_ifaces, tok, eos_id, device)
    iface_param_bank = [get_iface_param_vecs(it, test_pair_map, ctx_merged.d, device) for it in test_ifaces]

    # Release unmerged & opt_fused -> pure serving-only resident state!
    del unmerged, opt_fused
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    serving_static_mb = torch.cuda.memory_allocated(device) / (1024.0 * 1024.0)

    emb_layer = ctx_merged.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    e_open = emb_layer(torch.tensor(open_brace_ids, dtype=torch.long, device=device))
    comma_emb = emb_layer(torch.tensor(comma_sep_ids, dtype=torch.long, device=device)).unsqueeze(0)
    L_comma = int(comma_emb.shape[1])

    m_vecs_list = [
        all_iface_vecs[torch.tensor(trn["cands"], dtype=torch.long, device=device)].unsqueeze(0)
        for trn in turns_m16
    ]

    s2_ms, s3_l2_menu_ms, s3_val_ms, s4_val_ms, e2e_ms = [], [], [], [], []
    hops_list, val_toks_list, user_toks_list = [], [], []
    n_top1 = n_valid = n_t_sub_c = n_exact = 0

    for i, trn in enumerate(turns_m16):
        ids_t = trn["ids_t"]
        m_vecs = m_vecs_list[i]
        L_p = trn["n_user_tok"]

        # --- Stage 2: Warm Context Prefill + Level 1 O(1) Routing ---
        torch.cuda.synchronize(device)
        t2_0 = time.perf_counter()
        out_ctx = ctx_merged.base.model(input_ids=ids_t, use_cache=True)
        past = out_ctx.past_key_values
        q = out_ctx.last_hidden_state[:, -1, :]
        lg1 = ctx_merged.score_options(q, m_vecs)[0]
        m_star = int(lg1.argmax().item())
        torch.cuda.synchronize(device)
        el_s2 = (time.perf_counter() - t2_0) * 1000.0

        chosen_iid = trn["cands"][m_star]
        iface = test_ifaces[chosen_iid]
        schema_keys = list(iface["param_keys"])
        K = len(schema_keys)

        # --- Stage 3a (Level 2 Menu & Key Prefills) + Stage 3b (Value Decode) ---
        el_l2_menu = 0.0
        el_val_dec = 0.0
        n_hops = 0
        n_vtok = 0
        filled_parts: list[str] = []

        if K > 0:
            e_p = iface_param_bank[chosen_iid]
            e_bank = torch.cat([e_p, e_done.unsqueeze(0)], dim=0)
            done_idx = K

            torch.cuda.synchronize(device)
            tm0 = time.perf_counter()
            r_tool = ctx_merged.reinject_vec(m_vecs[0, m_star])
            init_slots = torch.cat([r_tool.to(w_dtype).unsqueeze(0), e_open], dim=0).unsqueeze(0)
            L_init = int(init_slots.shape[1])
            out_init = ctx_merged.base.model(
                inputs_embeds=init_slots,
                position_ids=torch.arange(L_p, L_p + L_init, dtype=torch.long, device=device).unsqueeze(0),
                past_key_values=past, use_cache=True,
            )
            past = out_init.past_key_values
            q_cut = out_init.last_hidden_state[:, -1, :]
            cur_pos = L_p + L_init
            torch.cuda.synchronize(device)
            el_l2_menu += (time.perf_counter() - tm0) * 1000.0

            rem = list(range(K))
            for _ in range(min(8, K)):
                if not rem:
                    break
                torch.cuda.synchronize(device)
                tm1 = time.perf_counter()
                cand_idx = rem + [done_idx]
                e_cand = e_bank[torch.tensor(cand_idx, dtype=torch.long, device=device)].unsqueeze(0)
                lg2 = ctx_merged.score_options(q_cut, e_cand)[0].clone()
                lg2[-1] = lg2[-1] + float(delta_done)
                win_pos = int(lg2.argmax().item())
                win_idx = cand_idx[win_pos]
                n_hops += 1
                if win_idx == done_idx:
                    torch.cuda.synchronize(device)
                    el_l2_menu += (time.perf_counter() - tm1) * 1000.0
                    break

                win_key = schema_keys[win_idx]
                rem.remove(win_idx)
                k_ids = key_prefix_ids(tok, win_key)
                k_emb = emb_layer(torch.tensor(k_ids, dtype=torch.long, device=device)).unsqueeze(0)
                L_k = int(k_emb.shape[1])
                out_k = ctx_merged.base.model(
                    inputs_embeds=k_emb,
                    position_ids=torch.arange(cur_pos, cur_pos + L_k, dtype=torch.long, device=device).unsqueeze(0),
                    past_key_values=past, use_cache=True,
                )
                past = out_k.past_key_values
                h_v = out_k.last_hidden_state[:, -1:, :]
                cur_pos += L_k
                torch.cuda.synchronize(device)
                el_l2_menu += (time.perf_counter() - tm1) * 1000.0

                # Stage 3b: Value tokens
                torch.cuda.synchronize(device)
                tv0 = time.perf_counter()
                val_ids = []
                budget = max(0, max_new_tokens - n_vtok)
                for _ in range(budget):
                    nxt = int(F.linear(h_v, ctx_merged.w_vocab).argmax(dim=-1).item())
                    if nxt == eos_id:
                        break
                    val_ids.append(nxt)
                    n_vtok += 1
                    nxt_emb = emb_layer(torch.tensor([[nxt]], dtype=torch.long, device=device))
                    out_s = ctx_merged.base.model(
                        inputs_embeds=nxt_emb,
                        position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=device),
                        past_key_values=past, use_cache=True,
                    )
                    past = out_s.past_key_values
                    h_v = out_s.last_hidden_state[:, -1:, :]
                    cur_pos += 1
                torch.cuda.synchronize(device)
                el_val_dec += (time.perf_counter() - tv0) * 1000.0

                val_str = tok.decode(val_ids, skip_special_tokens=True).strip()
                filled_parts.append(f"{json.dumps(win_key)}: {val_str}")
                if n_vtok >= max_new_tokens or not rem:
                    break

                torch.cuda.synchronize(device)
                tm2 = time.perf_counter()
                out_c = ctx_merged.base.model(
                    inputs_embeds=comma_emb,
                    position_ids=torch.arange(cur_pos, cur_pos + L_comma, dtype=torch.long, device=device).unsqueeze(0),
                    past_key_values=past, use_cache=True,
                )
                past = out_c.past_key_values
                q_cut = out_c.last_hidden_state[:, -1, :]
                cur_pos += L_comma
                torch.cuda.synchronize(device)
                el_l2_menu += (time.perf_counter() - tm2) * 1000.0

        # --- Stage 4b: Assemble + Strict JSON (no-dup) & T<=C Validation ---
        t4v0 = time.perf_counter()
        gen_txt = "{" + ", ".join(filled_parts) + "}"
        pred_obj = parse_strict_json_object(gen_txt)
        valid_j = pred_obj is not None
        _ = valid_j and (set(pred_obj.keys()) <= set(schema_keys))
        el_s4v = (time.perf_counter() - t4v0) * 1000.0

        if i >= n_warmup:
            s2_ms.append(el_s2)
            s3_l2_menu_ms.append(el_l2_menu)
            s3_val_ms.append(el_val_dec)
            s4_val_ms.append(el_s4v)
            e2e_ms.append(el_s2 + el_l2_menu + el_val_dec + el_s4v)
            hops_list.append(n_hops)
            val_toks_list.append(n_vtok)
            user_toks_list.append(L_p)

            top1_hit = m_star == trn["true_slot"]
            n_top1 += int(top1_hit)
            n_valid += int(valid_j)
            n_t_sub_c += int(top1_hit and valid_j and (set(pred_obj.keys()) <= trn["true_schema"]))
            n_exact += int(top1_hit and valid_j and (set(pred_obj.keys()) == trn["gold_keys"]))

    serving_peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    s2_st = m3a._ms_stats(s2_ms)
    s3m_st = m3a._ms_stats(s3_l2_menu_ms)
    s3v_st = m3a._ms_stats(s3_val_ms)
    s4v_st = m3a._ms_stats(s4_val_ms)
    e2e_st = m3a._ms_stats(e2e_ms)
    mean_vtok = float(np.mean(val_toks_list))
    mean_hops = float(np.mean(hops_list))

    out = {
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "M": 16,
        "n_warmup": n_warmup,
        "n_timed": n_timed,
        "max_new_tokens": max_new_tokens,
        "serving_only_static_vram_mb": round(serving_static_mb, 1),
        "serving_only_peak_vram_mb": round(serving_peak_mb, 1),
        "tokens": {
            "mean_user_prompt_tokens": round(float(np.mean(user_toks_list)), 2),
            "hydrated_prompt_schema_tokens": 0.0,
            "menu_token_reduction_vs_plora_pct": 100.0,
            "mean_l2_menu_hops": round(mean_hops, 2),
            "mean_generated_value_tokens": round(mean_vtok, 2),
        },
        "stage2_warm_prefill_and_l1_routing_ms": s2_st,
        "stage3a_l2_init_menu_and_key_prefills_ms": s3m_st,
        "stage3b_l2_value_token_decode_ms": s3v_st,
        "stage4b_strict_json_validation_ms": s4v_st,
        "warm_full_end_to_end_ms": e2e_st,
        "ms_per_value_token": round(s3v_st["mean"] / max(mean_vtok, 1e-6), 3),
        "ratio_e2e_vs_v5_fork2_merged": round(e2e_st["mean"] / REF_V5_FORK2["sec8_merged_m16_warm_e2e_ms"], 3),
        "speedup_stage2_vs_plora_348_58ms": round(REF_PLORA_12E["sec8_decision_ms"] / max(s2_st["mean"], 1e-6), 2),
        "quality_check_on_100_turns": {
            "top1_acc": round(n_top1 / n_timed, 4),
            "valid_json_no_dup": round(n_valid / n_timed, 4),
            "top1_and_T_sub_C": round(n_t_sub_c / n_timed, 4),
            "top1_and_exact_keys": round(n_exact / n_timed, 4),
        },
        "seconds": round(time.time() - t0, 1),
    }
    print(
        f"  Merged L2 (M=16, n={n_timed}): Stage2={s2_st['mean']:.2f}ms (p50={s2_st['p50']:.2f}) | "
        f"L2_menu+keys={s3m_st['mean']:.2f}ms ({mean_hops:.2f} hops) | val_dec={s3v_st['mean']:.1f}ms ({mean_vtok:.1f} tok) | "
        f"Warm E2E={e2e_st['mean']:.1f}ms (p50={e2e_st['p50']:.1f}, {out['ratio_e2e_vs_v5_fork2_merged']:.2f}x v5_fork2 967.7ms) | "
        f"0.0 schema tok | peak_VRAM={serving_peak_mb:.1f}MiB | "
        f"Q(100): top1={n_top1}% valid={n_valid}% T<=C={n_t_sub_c}% exact={n_exact}%"
    )
    return out


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="experiments/12f_v1_1_fixes/runs/unified_12f_v6_level2/model.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    git_info = check_clean_git()
    t0 = time.time()
    device = torch.device(args.device)
    print(f"=== PRE-REGISTERED FULL AUDIT: unified_12f_v6_level2 [git_sha={git_info['git_sha_short']} clean=True] ===")

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    eos_id = int(tok.eos_token_id)
    open_brace_ids = tok.encode(" {", add_special_tokens=False)
    comma_sep_ids = tok.encode(", ", add_special_tokens=False)

    p1m_audit = json.loads((EXP12A_DIR / "runs" / "p1_multi" / "p1_multi_audit.json").read_text(encoding="utf-8"))
    gl_data = json.loads((EXP12A_DIR / "data" / "glaive_splits_aligned.json").read_text(encoding="utf-8"))
    st_data = json.loads((EXP12A_DIR / "data" / "steering_splits.json").read_text(encoding="utf-8"))
    fr_model = json.loads((EXP12A_DIR / "data" / "fr_verifier.json").read_text(encoding="utf-8"))

    model = UnifiedLoopS2LM(
        model_id=MODEL_ID,
        opt_split_layer=18,
        ctx_lora_r=16,
        ctx_lora_alpha=32.0,
        opt_lora_r=8,
        opt_lora_alpha=16.0,
        lora_dropout=0.05,
        head_dropout=0.10,
        opt_grad_ckpt=False,
        device=device,
    )
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_trainable_state_dict(ck["trainable_state"])
    model.eval()
    ckpt_meta = {
        "ckpt": args.ckpt,
        "train_git_sha": ck.get("git_info", {}).get("git_sha", "unknown"),
        "train_seed": int(ck.get("args", {}).get("seed", 0)),
        "train_seconds": round(float(ck.get("train_seconds", 0.0)), 1),
        "peak_vram_mb": round(float(ck.get("peak_vram_mb", 0.0)), 1),
        "learned_scalars": ck.get("learned_scalars", {}),
    }
    del ck

    # ------------------------------------------------------------------
    # DEV-ONLY CALIBRATION (tau_tool*, tau_steer*, delta_done*)
    # ------------------------------------------------------------------
    print("\n[DEV CALIBRATION] Fitting tau_tool*, tau_steer*, delta_done* STRICTLY on dev ...")
    dev_tool_cal = fit_tau_tool_dev_only(model, gl_data, st_data, tok, eos_id, device)
    dev_steer_cal = fa5.fit_tau_steer_dev_only(model, tok, st_data, eos_id, device)
    dev_done_cal = fit_delta_done_dev_only(
        model, gl_data, tok, eos_id, device, open_brace_ids, comma_sep_ids, n_dev=200, max_new_tokens=128
    )
    tau_tool = float(dev_tool_cal["tau_tool_star"])
    tau_steer = float(dev_steer_cal["tau_steer_star"])
    delta_done = float(dev_done_cal["delta_done_star"])
    print(
        f"  Frozen DEV params: tau_tool*={tau_tool:.2f} (dev M16 bal={dev_tool_cal['dev_M16']['bal_pos_del']*100:.1f}%) | "
        f"tau_steer*={tau_steer:.2f} (dev acc={dev_steer_cal['dev_steer_acc']*100:.1f}%) | "
        f"delta_done*={delta_done:+.2f} (dev200 exact: {dev_done_cal['dev_at_delta_0']['exact_key_match']*100:.1f}% -> "
        f"{dev_done_cal['dev_at_delta_star']['exact_key_match']*100:.1f}%, F1: {dev_done_cal['dev_at_delta_star']['key_f1']*100:.1f}%)"
    )

    # ------------------------------------------------------------------
    # 4 PRE-REGISTERED GATES + 2 DESCRIPTIVE AUDITS
    # ------------------------------------------------------------------
    m1_res, gate1_pass, gate1_det = fa5.run_check1_m1(model, p1m_audit, device)
    m3_res, suffix_2x2, gate2_pass, gate2_det = run_gate2_m3(model, tok, st_data, fr_model, eos_id, device)
    m4_res, gate3_pass, gate3_det = run_gate3_m4_level2(
        model, tok, gl_data, st_data, fr_model, eos_id, device,
        tau_tool=tau_tool, tau_steer=tau_steer, delta_done=delta_done,
        open_brace_ids=open_brace_ids, comma_sep_ids=comma_sep_ids, max_new_tokens=128,
    )
    sec2_res, gate4_pass, gate4_det = run_gate4_paraphrase_keyswap_level2(
        model, tok, eos_id, device, delta_done=delta_done,
        open_brace_ids=open_brace_ids, comma_sep_ids=comma_sep_ids, max_new_tokens=128,
    )
    desc_sec4 = run_desc_sec4_routing(model, gl_data, st_data, tok, eos_id, device, tau_tool=tau_tool)

    # Descriptive Audit 2 releases `model` to measure serving-only VRAM on MergedCtxServer
    desc_sec8 = run_desc_sec8_merged_latency(
        model, gl_data, tok, eos_id, device, delta_done=delta_done,
        open_brace_ids=open_brace_ids, comma_sep_ids=comma_sep_ids,
        n_warmup=25, n_timed=100, max_new_tokens=128,
    )

    all_4_pass = bool(gate1_pass and gate2_pass and gate3_pass and gate4_pass)
    m4_joint = m4_res["overall_joint_success"]
    l2_exact = m4_res["oracle_ladder_100_unseen_tools"]["a_actual_closed_loop"]["exact_key_match"]
    promote_co_headline = bool(all_4_pass and m4_joint >= 0.90 and l2_exact >= 0.92)
    arch_selection = {
        "all_4_gates_pass": all_4_pass,
        "m4_overall_joint": m4_joint,
        "m4_overall_joint_ge_90": m4_joint >= 0.90,
        "exact_key_match": l2_exact,
        "exact_key_match_ge_92": l2_exact >= 0.92,
        "promote_level2_co_headline": promote_co_headline,
        "decision": (
            "PROMOTE v6_level2 to co-headline pure-zero-text OMM v1.1 (retain v5_fork2 as single-pass hybrid)"
            if promote_co_headline
            else "RETAIN v5_fork2 as sole OMM v1.1 headline; v6_level2 failure modes guide v2"
        ),
    }

    out = {
        **git_info,
        "ckpt_meta": ckpt_meta,
        "seeds": SEEDS,
        "dev_calibration": {
            "tau_tool_dev": dev_tool_cal,
            "tau_steer_dev": dev_steer_cal,
            "delta_done_dev": dev_done_cal,
        },
        "Gate1_M1_zero_tax": m1_res,
        "Gate2_M3_silent_steering": m3_res,
        "Gate2_M3_suffix_cue_2x2": suffix_2x2,
        "Gate3_M4_autonomous_and_level2": m4_res,
        "Gate4_Sec2_paraphrase_vs_keyswap": sec2_res,
        "Descriptive_Sec4_routing_and_G2": desc_sec4,
        "Descriptive_Sec8_merged_latency": desc_sec8,
        "references": {
            "v5_fork2": REF_V5_FORK2,
            "p_lora_12e": REF_PLORA_12E,
        },
        "gates": {
            "Gate1_M1_zero_tax": gate1_pass,
            "Gate2_M3_and_suffix_cue": gate2_pass,
            "Gate3_M4_and_level2_fidelity": gate3_pass,
            "Gate4_Sec2_paraphrase_keyswap": gate4_pass,
            "all_4_pass": all_4_pass,
            "details": {
                "Gate1": gate1_det,
                "Gate2": gate2_det,
                "Gate3": gate3_det,
                "Gate4": gate4_det,
            },
        },
        "architectural_selection_v1_1": arch_selection,
        "total_seconds": round(time.time() - t0, 1),
    }

    write_json("eval_12f_v6_level2.json", out)

    print("\n" + "=" * 96)
    print(f"SUMMARY — 4 PRE-REGISTERED GATES [git_sha={git_info['git_sha_short']}, {out['total_seconds']}s]")
    print("=" * 96)
    for k in (
        "Gate1_M1_zero_tax",
        "Gate2_M3_and_suffix_cue",
        "Gate3_M4_and_level2_fidelity",
        "Gate4_Sec2_paraphrase_keyswap",
    ):
        print(f"  {k:32s}: {'PASS' if out['gates'][k] else 'FAIL'}")
    print(f"  {'ALL_4_PASS':32s}: {all_4_pass}")
    print(f"  ARCHITECTURAL SELECTION         : {arch_selection['decision']}")


if __name__ == "__main__":
    main()
