#!/usr/bin/env python3
"""Pre-registered 7-Gate + 3-Bonus Evaluation Suite for Experiment 14c_qwen35_08b_final.

Keeps ALL 7 pre-registered gate thresholds IDENTICAL to 14b (zero moved goalposts), instantiates
`HybridOMM35LM14c`, and adds the `comp >= 0.88` preference tier in `dev` `delta_missing*` fallback.
"""
import argparse
import functools
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EXP14A_DIR = REPO_ROOT / "experiments" / "14a_qwen35_08b_hybrid"
EXP14B_DIR = REPO_ROOT / "experiments" / "14b_qwen35_08b_fix"
EXP12A_DIR = REPO_ROOT / "experiments" / "12a_unified_loop"
RESULTS_DIR = HERE / "results"

for _p in (str(HERE), str(EXP14B_DIR), str(EXP14A_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hybrid_omm_model import (  # noqa: E402
    OPT_MAX_TOK_L1,
    QWEN35_MODEL_ID,
    FusedHybridOptEncoder14a,
    MergedHybridCtxServer14a,
    check_clean_git,
    format_clarify_cue_14a,
    score_l2_completeness_14a,
)
from hybrid_omm_model_14c import HybridOMM35LM14c  # noqa: E402
from prep_data_14a import wrap_qwen35_followup, wrap_qwen35_user  # noqa: E402
from train_14a_stage2_omm import (  # noqa: E402
    CHAINS_2HOP_13D_PATH,
    CLARIFY_PAIRS_13D_PATH,
    GL_13D_PATH,
    POST_THINK_14A_PATH,
    STEER_CUES_13D_PATH,
    TYPED_NESTED_13D_PATH,
)
import eval_14a_qwen35_08b_hybrid as e14a  # noqa: E402
from eval_14a_qwen35_08b_hybrid import (  # noqa: E402
    SEEDS,
    get_tool_completeness_vecs_14a,
    get_tool_l2_vecs_14a,
    precompute_completeness_bank_14a,
    precompute_param_bank_14a,
)
from eval_14b_qwen35_08b_fix import (  # noqa: E402
    _quantiles_dict,
    fit_tau_tool_dev_unified_14b,
    run_bonus_cos_and_prose_audit_14b,
    run_gate4_chaining_14b,
    run_gate7_qwen35_hybrid_parity_14b,
    run_m4_and_sec2_14b,
)

print = functools.partial(print, flush=True)


@torch.no_grad()
def fit_delta_missing_dev_14c(
    model: HybridOMM35LM14c, gl13d: dict, clarify2: dict, typed2: dict, tok, pad_id: int, device: torch.device,
    n_dev_gl: int = 200, max_pairs: int | None = None,
) -> dict:
    """Dev-only `delta_missing*` calibration: primary (miss>=0.85, comp>=0.90, gl>=0.90); fallback prefers comp>=0.88."""
    model.eval()
    rng = np.random.default_rng(SEEDS["dev_delta_missing"])
    dev_ifaces = gl13d["interfaces"]["dev"]
    cl_dev_tools = clarify2["tools"]["dev"]
    cl_dev_pairs = clarify2["pairs"]["dev"][:max_pairs] if max_pairs else clarify2["pairs"]["dev"]
    tn_dev_tools = typed2["tools"]["dev"]

    comp_bank = precompute_completeness_bank_14a(model, list(dev_ifaces) + list(cl_dev_tools) + list(tn_dev_tools), tok, pad_id, device)

    cl_comp_margins, cl_t2_margins, cl_miss_margins, cl_miss_top1_exact = [], [], [], []
    with model.use_adapter_mode("ctx"):
        for cp in cl_dev_pairs:
            tm = cl_dev_tools[int(cp["tool_id"])]
            rks, e_pr, e_ms = get_tool_completeness_vecs_14a(tm, comp_bank, model.d, device)
            if not rks:
                continue
            mk = cp["missing_key"]
            cue_txt = format_clarify_cue_14a(mk, (tm.get("param_specs") or {}).get(mk))
            p_comp = tok.encode(wrap_qwen35_user(cp["complete_prompt"]), add_special_tokens=False)[-224:]
            p_miss = tok.encode(wrap_qwen35_user(cp["missing_prompt"]), add_special_tokens=False)[-224:]
            p_t2 = p_miss + tok.encode(cue_txt, add_special_tokens=False)[:48] + tok.encode(cp["clarify_question"], add_special_tokens=False)[:72] + tok.encode(wrap_qwen35_followup(cp["t2_followup"]), add_special_tokens=False)[-112:]
            sc_c = score_l2_completeness_14a(model, model.encode_prompt_last_q([p_comp], pad_id, device), e_pr, e_ms, rks, delta_missing=0.0)
            sc_m = score_l2_completeness_14a(model, model.encode_prompt_last_q([p_miss], pad_id, device), e_pr, e_ms, rks, delta_missing=0.0)
            sc_t2 = score_l2_completeness_14a(model, model.encode_prompt_last_q([p_t2], pad_id, device), e_pr, e_ms, rks, delta_missing=0.0)
            cl_comp_margins.append(sc_c["margin_proceed_minus_missing"])
            cl_t2_margins.append(sc_t2["margin_proceed_minus_missing"])
            cl_miss_margins.append(sc_m["margin_proceed_minus_missing"])
            cl_miss_top1_exact.append(sc_m["best_missing_key_raw"] == mk)

    pos_dev_req = [ex for ex in gl13d["pos_examples"]["dev"] if len(dev_ifaces[int(ex["interface_id"])].get("required_keys") or []) >= 1]
    sel_gl = rng.choice(len(pos_dev_req), size=min(n_dev_gl, len(pos_dev_req)), replace=False)
    gl_comp_margins = []
    with model.use_adapter_mode("ctx"):
        for idx in sel_gl:
            ex = pos_dev_req[int(idx)]
            it = dev_ifaces[int(ex["interface_id"])]
            rks, e_pr, e_ms = get_tool_completeness_vecs_14a(it, comp_bank, model.d, device)
            q = model.encode_prompt_last_q([tok.encode(wrap_qwen35_user(ex["prompt"]), add_special_tokens=False)[-224:]], pad_id, device)
            gl_comp_margins.append(score_l2_completeness_14a(model, q, e_pr, e_ms, rks, delta_missing=0.0)["margin_proceed_minus_missing"])

    cl_comp_m, cl_t2_m = np.array(cl_comp_margins), np.array(cl_t2_margins)
    cl_miss_m, cl_miss_ex = np.array(cl_miss_margins), np.array(cl_miss_top1_exact, dtype=bool)
    gl_comp_m = np.array(gl_comp_margins)

    recs = []
    for d_val in np.linspace(-6.0, 10.0, 321):
        dv = round(float(d_val), 4)
        s_comp = float((cl_comp_m >= dv).mean())
        s_t2 = float((cl_t2_m >= dv).mean())
        s_gl = float((gl_comp_m >= dv).mean()) if len(gl_comp_m) else 1.0
        s_miss_any = float((cl_miss_m < dv).mean())
        s_miss_key = float(((cl_miss_m < dv) & cl_miss_ex).mean())
        obj = 0.5 * s_comp + 0.5 * s_miss_any
        recs.append((dv, obj, {
            "delta_missing": dv,
            "dev_complete_proceed": round(s_comp, 4),
            "dev_t2_proceed": round(s_t2, 4),
            "dev_glaive_proceed": round(s_gl, 4),
            "dev_missing_any_detect": round(s_miss_any, 4),
            "dev_missing_exact_key_detect": round(s_miss_key, 4),
            "objective": round(obj, 4),
        }))

    primary = [
        r for r in recs
        if r[2]["dev_missing_any_detect"] >= 0.85
        and r[2]["dev_complete_proceed"] >= 0.90
        and r[2]["dev_glaive_proceed"] >= 0.90
    ]
    comp88 = [r for r in recs if r[2]["dev_complete_proceed"] >= 0.88 and r[2]["dev_glaive_proceed"] >= 0.90]
    if primary:
        best_d, _, best_m = max(primary, key=lambda r: (r[1], r[2]["dev_missing_exact_key_detect"], -abs(r[0])))
        feas = "primary_feasible_miss85_comp90"
    elif comp88:
        best_d, _, best_m = max(
            comp88,
            key=lambda r: (
                min(r[2]["dev_complete_proceed"], r[2]["dev_missing_any_detect"]),
                r[2]["dev_missing_exact_key_detect"],
                r[1],
                -abs(r[0]),
            ),
        )
        feas = "fallback_comp88_max_min_tie_key"
    else:
        best_d, _, best_m = max(
            recs,
            key=lambda r: (
                min(r[2]["dev_complete_proceed"], r[2]["dev_missing_any_detect"]),
                r[2]["dev_missing_exact_key_detect"],
                r[1],
                -abs(r[0]),
            ),
        )
        feas = "fallback_max_min_comp_miss_tie_key"

    return {
        "n_dev_pairs": len(cl_comp_m),
        "delta_missing_star": best_d,
        "feasibility_status": feas,
        "dev_at_delta_star": best_m,
        "dev_margin_quantiles": {
            "complete": _quantiles_dict(cl_comp_m),
            "missing": _quantiles_dict(cl_miss_m),
            "t2": _quantiles_dict(cl_t2_m),
            "glaive": _quantiles_dict(gl_comp_m),
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=str(HERE / "runs" / "v2_14c_qwen35_08b_final" / "model.pt"))
    ap.add_argument("--p1-ckpt", default=str(EXP14A_DIR / "runs" / "p1_qwen35_08b_s2" / "model.pt"))
    ap.add_argument("--p1-audit", default=str(EXP14A_DIR / "runs" / "p1_qwen35_08b_s2" / "p1_audit.json"))
    ap.add_argument("--out", default=str(RESULTS_DIR / "eval_14c_qwen35_08b_final.json"))
    ap.add_argument("--dry-run-smoke", action="store_true")
    ap.add_argument("--allow-dirty-dryrun", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out_path = Path(args.out)
    git_info = check_clean_git(allow_dirty_smoke=(args.allow_dirty_dryrun and args.dry_run_smoke), out_path=out_path, mode="eval")
    t0 = time.time()
    device = torch.device(args.device)
    print(f"=== PRE-REGISTERED 7-GATE AUDIT: 14c_qwen35_08b_final [git={git_info['git_sha_short']} clean={not git_info['git_dirty']}] ===")

    tok = AutoTokenizer.from_pretrained(QWEN35_MODEL_ID, local_files_only=True)
    eos_id = int(tok.eos_token_id)
    pad_id = int(tok.pad_token_id)
    open_brace_ids = tok.encode(" {", add_special_tokens=False)
    comma_sep_ids = tok.encode(", ", add_special_tokens=False)
    close_brace_ids = tok.encode("}", add_special_tokens=False)

    p1_audit = json.loads(Path(args.p1_audit).read_text(encoding="utf-8"))
    st_data = json.loads((EXP12A_DIR / "data" / "steering_splits.json").read_text(encoding="utf-8"))
    fr_model = json.loads((EXP12A_DIR / "data" / "fr_verifier.json").read_text(encoding="utf-8"))
    gl13d = json.loads(GL_13D_PATH.read_text(encoding="utf-8"))
    pt14a = json.loads(POST_THINK_14A_PATH.read_text(encoding="utf-8"))
    cues13d = json.loads(STEER_CUES_13D_PATH.read_text(encoding="utf-8"))
    chains2 = json.loads(CHAINS_2HOP_13D_PATH.read_text(encoding="utf-8"))
    clarify2 = json.loads(CLARIFY_PAIRS_13D_PATH.read_text(encoding="utf-8"))
    typed2 = json.loads(TYPED_NESTED_13D_PATH.read_text(encoding="utf-8"))

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    arch = ck.get("architecture_14c", {})
    model = HybridOMM35LM14c(
        model_id=QWEN35_MODEL_ID, opt_split_layer=16,
        ctx_lora_r=32, ctx_lora_alpha=64.0, opt_lora_r=8, opt_lora_alpha=16.0,
        opt_dropout=0.15, head_dropout=0.15,
        opt_bi_dim=int(arch.get("opt_bi_dim", 512)),
        opt_bi_ffn=int(arch.get("opt_bi_ffn", 1024)),
        opt_bi_dropout=0.20,
        opt_grad_ckpt=False, ctx_grad_ckpt=False, device=device,
    )
    model.load_trainable_state_dict(ck["trainable_state"])
    model.eval()
    ckpt_meta = {
        "ckpt": args.ckpt,
        "train_git_sha": ck.get("git_info", {}).get("git_sha", "unknown"),
        "train_seed": int(ck.get("args", {}).get("seed", 0)),
        "train_steps": int(ck.get("args", {}).get("steps", 0)),
        "train_seconds": round(float(ck.get("train_seconds", 0.0)), 1),
        "peak_vram_mb": round(float(ck.get("peak_vram_mb", 0.0)), 1),
        "param_counts": ck.get("param_counts", {}),
        "wrap_counts": ck.get("wrap_counts", model.wrap_counts),
        "learned_scalars": ck.get("learned_scalars", {}),
    }
    del ck

    if args.dry_run_smoke:
        print("\n[DRY-RUN SMOKE] Verifying 14c dev calibrations, Sec 2 key-swap, Gate 4, Merged/Fused, Gate 7B, Bonus 3 ...")
        cal_t = fit_tau_tool_dev_unified_14b(model, gl13d, pt14a, st_data, chains2, clarify2, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, device, max_per_sub=8)
        cal_m = fit_delta_missing_dev_14c(model, gl13d, clarify2, typed2, tok, pad_id, device, n_dev_gl=10, max_pairs=8)
        _, _, _, ce_st = e14a.run_gate3_resident_steering_14a(model, tok, st_data, fr_model, pad_id, eos_id, device, n_prompts=4, max_new_tokens=24)
        _, _, _, ce_2h = run_gate4_chaining_14b(model, tok, gl13d, chains2, pad_id, eos_id, device, cal_t["tau_tool_star"], 0.0, open_brace_ids, comma_sep_ids, close_brace_ids, n_1hop=3, n_2hop_dd=2, n_2hop_dual=2, max_new_tokens=24)
        ctx_m = MergedHybridCtxServer14a(model, QWEN35_MODEL_ID, device)
        opt_f = FusedHybridOptEncoder14a(model, QWEN35_MODEL_ID, device)
        # Verify fused opt encoder matches unmerged bottleneck opt_bi/opt_head
        o_4 = [tok.encode(it["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for it in gl13d["interfaces"]["test"][:4]]
        e_u = model.encode_option_texts_ids(o_4, pad_id, device)
        e_f = opt_f.encode_option_texts_ids(o_4, pad_id, device)
        e_cos = float(F.cosine_similarity(e_u.float(), e_f.float(), dim=-1).min().item())
        assert e_cos >= 0.999, f"Fused 14c opt encoder mismatch: {e_cos}"
        g7_r, _, _ = run_gate7_qwen35_hybrid_parity_14b(model, ctx_m, args.p1_ckpt, tok, gl13d, pt14a, pad_id, eos_id, device, cal_t["tau_tool_star"], 0.0, open_brace_ids, comma_sep_ids, close_brace_ids, ce_st, ce_2h, max_new_tokens=24)
        bc = run_bonus_cos_and_prose_audit_14b(model, gl13d, pt14a, st_data, chains2, clarify2, typed2, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, cal_t["tau_tool_star"], device)
        del ctx_m, opt_f
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({
            "dry_run_ok": True, "tau_tool": cal_t["tau_tool_star"], "delta_missing": cal_m["delta_missing_star"],
            "fused_opt_cos_min": round(e_cos, 6),
            "g7b_exact_vqa": g7_r["7B_vision_non_regression"]["exact_vqa_match_vs_stock"],
            "g7b_p1_top100_cos": g7_r["7B_vision_non_regression"]["mean_p1_top100_logit_cos"],
            "prose_audit": bc["wrapped_vs_raw_t1_prose_audit"],
        }, indent=2) + "\n")
        print(f"[DRY-RUN SMOKE PASS] 14c eval verified (fused_opt_cos={e_cos:.6f}, p1_vlm_cos={g7_r['7B_vision_non_regression']['mean_p1_top100_logit_cos']:.5f}) in {time.time() - t0:.1f}s -> {out_path}")
        return

    # 1) STRICTLY DEV-ONLY 4-SCALAR CALIBRATION
    print("\n[DEV CALIBRATION] Fitting 4 scalars (tau_tool*, tau_steer*, delta_done*, delta_missing*) strictly on dev ...")
    dev_tool_cal = fit_tau_tool_dev_unified_14b(model, gl13d, pt14a, st_data, chains2, clarify2, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, device)
    dev_steer_cal = e14a.fit_tau_steer_dev_multicue_14a(model, tok, st_data, cues13d, pad_id, device)
    dev_done_cal = e14a.fit_delta_done_dev_14a(model, gl13d, typed2, tok, pad_id, eos_id, device, open_brace_ids, comma_sep_ids, close_brace_ids)
    dev_miss_cal = fit_delta_missing_dev_14c(model, gl13d, clarify2, typed2, tok, pad_id, device)

    tau_tool = float(dev_tool_cal["tau_tool_star"])
    tau_steer = float(dev_steer_cal["tau_steer_star"])
    delta_done = float(dev_done_cal["delta_done_star"])
    delta_missing = float(dev_miss_cal["delta_missing_star"])
    print(
        f"  Frozen DEV scalars: tau_tool*={tau_tool:.2f} (bal={dev_tool_cal['dev_states_at_tau_star']['unified_bal']*100:.1f}%), "
        f"tau_steer*={tau_steer:.2f} (bal={dev_steer_cal['dev_steer_bal_acc']*100:.1f}%), "
        f"delta_done*={delta_done:+.2f} (dev200={dev_done_cal['dev_at_delta_star']['exact_key_match']*100:.1f}%), "
        f"delta_missing*={delta_missing:+.2f} (comp={dev_miss_cal['dev_at_delta_star']['dev_complete_proceed']*100:.1f}%, "
        f"miss={dev_miss_cal['dev_at_delta_star']['dev_missing_any_detect']*100:.1f}%, key={dev_miss_cal['dev_at_delta_star']['dev_missing_exact_key_detect']*100:.1f}%)"
    )

    # 2) GATES 1..6 (IDENTICAL PASS/FAIL BARS TO 14b)
    g1_res, g1_pass, g1_det = e14a.run_gate1_m1_14a(model, p1_audit, device)
    m3_res, sec5_res, m3_pass, m3_det = e14a.run_m3_and_sec5_14a(model, tok, st_data, fr_model, pad_id, eos_id, device)
    m4_res, sec2_res = run_m4_and_sec2_14b(model, tok, gl13d, st_data, fr_model, pad_id, eos_id, device, tau_tool, tau_steer, delta_done, open_brace_ids, comma_sep_ids, close_brace_ids)
    la, lc = m4_res["oracle_ladder_100_unseen_tools"]["a_actual_closed_loop"], m4_res["oracle_ladder_100_unseen_tools"]["c_oracle_option"]
    g2_det = {
        **m3_det,
        "m4_overall_ge_90": m4_res["overall_joint_success"] >= 0.90,
        "m4_tool_pos_ge_94": m4_res["breakdown"]["tool_pos"]["joint_success"] >= 0.94,
        "m4_null_all_ge_80": m4_res["breakdown"]["null_all"]["joint_success"] >= 0.80,
        "m4_steer_cued_ge_92": m4_res["breakdown"]["steer_cued"]["joint_success"] >= 0.92,
        "l1_order_diff_eq_0": m4_res["order_invariance_l1_max_diff"] == 0.0,
        "l2_order_diff_eq_0": m4_res["order_invariance_l2_max_diff"] == 0.0,
        "t_sub_c_over_valid_eq_100": abs(la["schema_compliant_T_sub_C_over_valid_chosen"] - 1.0) <= 1e-9 and abs(lc["schema_compliant_T_sub_C_over_valid_true"] - 1.0) <= 1e-9,
        "valid_json_ge_94": la["valid_json_no_dup"] >= 0.94,
        "exact_key_match_ge_93": la["exact_key_match"] >= 0.93,
        "key_f1_ge_96": la["key_f1_micro"] >= 0.96,
        "sec2_ab_switched_eq_12": sec2_res["ab_switched_count"] == 12,
        "sec2_ab_key_hits_eq_24": sec2_res["ab_key_hits_count"] == 24,
        "sec2_ap_keyset_ge_11": sec2_res["a_vs_aprime_exact_keyset_count"] >= 11,
    }
    g2_pass = bool(m3_pass and all(g2_det.values()))
    print(f"  [GATE 2 / Core v1.1 Parity]: {'PASS' if g2_pass else 'FAIL'}")

    g3_res, g3_pass, g3_det, ce_steer = e14a.run_gate3_resident_steering_14a(model, tok, st_data, fr_model, pad_id, eos_id, device)
    g4_res, g4_pass, g4_det, ce_2hop = run_gate4_chaining_14b(model, tok, gl13d, chains2, pad_id, eos_id, device, tau_tool, delta_done, open_brace_ids, comma_sep_ids, close_brace_ids)
    g5_res, g5_pass, g5_det = e14a.run_gate5_clarify_14a(model, tok, gl13d, clarify2, pad_id, eos_id, device, tau_tool, delta_done, delta_missing, open_brace_ids, comma_sep_ids, close_brace_ids)
    g6_res, g6_pass, g6_det = e14a.run_gate6_typed_nested_14a(model, tok, gl13d, typed2, pad_id, eos_id, device, tau_tool, delta_done, open_brace_ids, comma_sep_ids, close_brace_ids)

    # 3) BONUS 3 & BONUS 2
    bonus_cos = run_bonus_cos_and_prose_audit_14b(model, gl13d, pt14a, st_data, chains2, clarify2, typed2, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, tau_tool, device)
    bonus_fp8 = e14a.run_bonus_fp8_recal_14a(model, device)

    # 4) Merged / Fused -> GATE 7 + Merged Parity + Bonus 1
    ctx_merged = MergedHybridCtxServer14a(model, QWEN35_MODEL_ID, device)
    opt_fused = FusedHybridOptEncoder14a(model, QWEN35_MODEL_ID, device)

    g7_res, g7_pass, g7_det = run_gate7_qwen35_hybrid_parity_14b(
        model, ctx_merged, args.p1_ckpt, tok, gl13d, pt14a, pad_id, eos_id, device, tau_tool, delta_done,
        open_brace_ids, comma_sep_ids, close_brace_ids, ce_steer, ce_2hop,
    )

    test_ifaces = gl13d["interfaces"]["test"]
    pos_test = gl13d["pos_examples"]["test"]
    o_16 = [tok.encode(it["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for it in test_ifaces[:16]]
    e_u16 = model.encode_option_texts_ids(o_16, pad_id, device)
    e_f16 = opt_fused.encode_option_texts_ids(o_16, pad_id, device)
    e_cos_min = float(F.cosine_similarity(e_u16.float(), e_f16.float(), dim=-1).min().item())
    e_max_diff = float((e_u16.float() - e_f16.float()).abs().max().item())
    max_menu_diff = max_ctx_only_diff = max_q_diff = 0.0
    q_cos_min = 1.0
    top1_agree = 0
    for ex in pos_test[:16]:
        p_t = tok.encode(wrap_qwen35_user(ex["prompt"]), add_special_tokens=False)[-224:]
        q_u = model.encode_prompt_last_q([p_t], pad_id, device)
        q_m = ctx_merged.lm(input_ids=torch.tensor([p_t], dtype=torch.long, device=device)).last_hidden_state[:, -1, :]
        max_q_diff = max(max_q_diff, float((q_u.float() - q_m.float()).abs().max().item()))
        q_cos_min = min(q_cos_min, float(F.cosine_similarity(q_u.float(), q_m.float()).item()))
        lg_u = model.score_options(q_u, e_u16.unsqueeze(0))[0]
        lg_ctx_only = ctx_merged.score_options(q_m, e_u16.unsqueeze(0))[0]
        lg_m = ctx_merged.score_options(q_m, e_f16.unsqueeze(0))[0]
        max_ctx_only_diff = max(max_ctx_only_diff, float((lg_u - lg_ctx_only).abs().max().item()))
        max_menu_diff = max(max_menu_diff, float((lg_u - lg_m).abs().max().item()))
        top1_agree += int(int(lg_u.argmax().item()) == int(lg_m.argmax().item()))
    parity_meta = {
        "n_fused_ctx_linears": ctx_merged.merge_meta["n_fused_linears"],
        "n_fused_opt_linears": opt_fused.merge_meta["n_fused_linears"],
        "q_hidden_cos_min": round(q_cos_min, 6),
        "e_opt_cos_min": round(e_cos_min, 6),
        "max_abs_e_opt_diff": round(e_max_diff, 6),
        "max_abs_hidden_diff": round(max_q_diff, 6),
        "max_abs_ctx_only_logit_diff": round(max_ctx_only_diff, 6),
        "max_abs_menu_logit_diff": round(max_menu_diff, 6),
        "top1_agreement": f"{top1_agree}/16",
        "passed_lt_1e2": bool(max_menu_diff < 1e-2),
    }

    all_iface_vecs = opt_fused.encode_option_texts_ids(
        [tok.encode(it["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for it in test_ifaces], pad_id, device, eval_batch_size=64
    ).float()
    pbank_m, e_done_m = precompute_param_bank_14a(opt_fused, test_ifaces, tok, pad_id, device)
    iface_l2_bank = [get_tool_l2_vecs_14a(it, pbank_m, ctx_merged.d, device) for it in test_ifaces]

    del model, opt_fused, pbank_m, e_u16, e_f16
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    bonus_merged = e14a.run_bonus_merged_serving_14a(
        ctx_merged, all_iface_vecs, iface_l2_bank, e_done_m, test_ifaces, pos_test,
        tok, eos_id, device, delta_done, open_brace_ids, comma_sep_ids, close_brace_ids, parity_meta,
    )

    all_7_pass = bool(g1_pass and g2_pass and g3_pass and g4_pass and g5_pass and g6_pass and g7_pass)
    out = {
        **git_info, "ckpt_meta": ckpt_meta, "seeds": SEEDS,
        "dev_calibration": {
            "tau_tool_dev_unified": dev_tool_cal, "tau_steer_dev_multicue": dev_steer_cal,
            "delta_done_dev": dev_done_cal, "delta_missing_dev": dev_miss_cal,
        },
        "Gate1_M1_zero_tax": g1_res,
        "Gate2_M3_silent_steering": m3_res,
        "Gate2_M3_suffix_cue_2x2": sec5_res,
        "Gate2_M4_autonomous_and_level2": m4_res,
        "Gate2_Sec2_paraphrase_vs_keyswap": sec2_res,
        "Gate3_resident_deltanet_turn2_steering": g3_res,
        "Gate4_conditional_1hop_2hop_chaining": g4_res,
        "Gate5_l2_missing_clarify_execute": g5_res,
        "Gate6_typed_nested_mock_executor": g6_res,
        "Gate7_qwen35_hybrid_parity": g7_res,
        "Bonus1_merged_ctx_serving_latency": bonus_merged,
        "Bonus2_fp8_e4m3_2s_ridge_recal": bonus_fp8,
        "Bonus3_seen_unseen_cosine_and_prose_audit": bonus_cos,
        "gates": {
            "Gate1_M1_zero_tax": g1_pass,
            "Gate2_Core_v11_parity": g2_pass,
            "Gate3_resident_deltanet_turn2": g3_pass,
            "Gate4_conditional_1hop_2hop": g4_pass,
            "Gate5_l2_missing_clarify": g5_pass,
            "Gate6_typed_nested_mock_exec": g6_pass,
            "Gate7_qwen35_hybrid_parity": g7_pass,
            "all_7_pass": all_7_pass,
            "details": {
                "Gate1": g1_det, "Gate2": g2_det, "Gate3": g3_det,
                "Gate4": g4_det, "Gate5": g5_det, "Gate6": g6_det, "Gate7": g7_det,
            },
        },
        "total_seconds": round(time.time() - t0, 1),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {out_path}")
    print("\n" + "=" * 96)
    print(f"SUMMARY — 7 PRE-REGISTERED GATES (14c_qwen35_08b_final) [git={git_info['git_sha_short']}, {out['total_seconds']}s]")
    print("=" * 96)
    for k in (
        "Gate1_M1_zero_tax", "Gate2_Core_v11_parity", "Gate3_resident_deltanet_turn2",
        "Gate4_conditional_1hop_2hop", "Gate5_l2_missing_clarify",
        "Gate6_typed_nested_mock_exec", "Gate7_qwen35_hybrid_parity",
    ):
        print(f"  {k:36s}: {'PASS' if out['gates'][k] else 'FAIL'}")
    print(f"  {'ALL_7_PASS':36s}: {all_7_pass}")


if __name__ == "__main__":
    main()
