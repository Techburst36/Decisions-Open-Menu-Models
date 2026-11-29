#!/usr/bin/env python3
"""Check H4 of Experiment 12e_hardening: 3-Seed Reproducibility of 12a_unified_loop on Qwen2.5-0.5B.

Runs 2 fresh full Stage-2 12a_unified_loop seeds (seed=1337 and seed=2027) warm-started from
P1_multi (experiments/12a_unified_loop/runs/p1_multi/model.pt) using the EXACT locked
experiments/12a_unified_loop/train_12a.py and eval.py scripts (zero hyperparameter changes),
plus H1 dev-only calibration audit on each seed.

Combines with existing Stage-2 seed 0 (experiments/12a_unified_loop/runs/eval_12a_results.json +
experiments/12e_hardening/runs/h1_calibration.json) into a complete 3-seed mean ± std / min / max
report stamped with git_sha and all RNG seeds in experiments/12e_hardening/runs/h4_multiseed_12a.json.

Usage:
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python experiments/12e_hardening/h4_multiseed_12a.py
"""
import argparse
import functools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EXP12A_DIR = REPO_ROOT / "experiments" / "12a_unified_loop"
PYTHON = sys.executable

print = functools.partial(print, flush=True)


def get_git_info() -> dict:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip())
    except Exception:
        sha, dirty = "unknown", True
    return {"git_sha": sha, "git_dirty": dirty}


def run_cmd(cmd: list[str], label: str):
    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    print(f"\n[H4 RUN {label}] {' '.join(cmd)}")
    t0 = time.time()
    subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)
    print(f"[H4 DONE {label}] {time.time() - t0:.1f}s")


def summarize(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "values": [float(x) for x in a],
        "mean": float(a.mean()),
        "std": float(a.std(ddof=0)),  # population std across 3 seeds
        "std_sample": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "min": float(a.min()),
        "max": float(a.max()),
    }


def extract_seed_metrics(ev: dict, h1: dict) -> dict:
    p1m = ev["M1_p1_multi"]
    m1 = ev["M1_final_12a"]
    m2 = ev["M2_tools"]
    m3 = ev["M3_steering"]
    m4 = ev["M4_autonomous"]
    ct = m3["causality_controls"]
    max_ctrl = max(
        ct["no_injection"]["mean_target_mode_rate"],
        ct["zero_vector"]["mean_target_mode_rate"],
        ct["norm_matched_gaussian"]["mean_target_mode_rate"],
    )
    max_od = max(
        float(m2["order_invariance_max_diff"]),
        float(m4["order_invariance_max_diff"]),
        float(h1["m4_test_comparison"]["variant_a"]["order_invariance_max_diff"]),
    )
    return {
        "seed": int(ev["seeds"]["stage2_12a_train"]),
        "train_seconds": float(ev["train_seconds"]),
        "peak_vram_mb": float(ev["peak_vram_mb"]),
        "wt103_nll": float(m1["wt103"]["norm_nll"]),
        "wt103_nll_ratio_vs_p1m": float(m1["wt103"]["norm_nll"] / p1m["wt103"]["norm_nll"]),
        "wt103_sum_p": float(m1["wt103"]["mean_prob_sum"]),
        "wt103_unif_drift_pp": float(m1["wt103_null_ban"]["uniform_drift_pp"]),
        "wt103_hardban_auroc": float(m1["wt103_null_ban"]["hard_ban_high_conf_ge_050"]["auroc"]),
        "ts_nll": float(m1["ood1_tinystories"]["norm_nll"]),
        "ts_nll_ratio_vs_p1m": float(m1["ood1_tinystories"]["norm_nll"] / p1m["ood1_tinystories"]["norm_nll"]),
        "ts_sum_p": float(m1["ood1_tinystories"]["mean_prob_sum"]),
        "ts_hardban_auroc": float(m1["ood1_tinystories"]["hard_ban_high_conf_ge_050"]["auroc"]),
        "hs_arc_nll": float(m1["ood2_hs_arc"]["norm_nll"]),
        "hs_arc_sum_p": float(m1["ood2_hs_arc"]["mean_prob_sum"]),
        "m2_unseen_top1": float(m2["unseen_16way_top1"]),
        "m2_unseen_auroc": float(m2["unseen_overall_auroc"]),
        "m2_prose_null_auroc": float(m2["prose_notool_null_auroc"]),
        "m2_del_tool_null_auroc": float(m2["deleted_tool_hardban_null_auroc"]),
        "m2_reinj_drop_vs_zero": float(m2["reinj_causality"]["drop_vs_zero_nats"]),
        "m2_reinj_drop_vs_wrong": float(m2["reinj_causality"]["drop_vs_wrong_nats"]),
        "m2_valid_json_rate": float(m2["reinj_causality"]["valid_json_rate"]),
        "m2_param_key_hit_rate": float(m2["reinj_causality"]["mean_param_key_hit_rate"]),
        "m3_diag_mean": float(m3["diagonal_mean"]),
        "m3_diag_min": float(m3["diagonal_min"]),
        "m3_off_diag_mean": float(m3["off_diagonal_mean"]),
        "m3_ctrl_no_inj": float(ct["no_injection"]["mean_target_mode_rate"]),
        "m3_ctrl_zero": float(ct["zero_vector"]["mean_target_mode_rate"]),
        "m3_ctrl_gauss": float(ct["norm_matched_gaussian"]["mean_target_mode_rate"]),
        "m3_max_control": float(max_ctrl),
        "m3_post_rin_sum_p": float(m3["post_injection_sum_p"]["mean"]),
        "m4_raw_route_acc": float(m4["overall_route_acc"]),
        "m4_raw_joint_success": float(m4["overall_joint_success"]),
        "m4_h1_var_a_joint": float(h1["m4_test_comparison"]["variant_a"]["overall_joint_success"]),
        "m4_h1_var_a_null_all": float(h1["m4_test_comparison"]["variant_a"]["breakdown"]["null_all"]["joint_success"]),
        "m4_h1_var_b_joint": float(h1["m4_test_comparison"]["variant_b"]["overall_joint_success"]),
        "m4_h1_best_joint": float(h1["verdict"]["best_calibrated_joint_success"]),
        "max_order_diff": max_od,
        "verdicts_12a": ev["verdicts"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fresh-seeds", type=int, nargs="+", default=[1337, 2027])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    git_info = get_git_info()
    runs_h4 = HERE / "runs" / "h4_seeds"
    runs_h4.mkdir(parents=True, exist_ok=True)

    # 1) Train, eval (locked 12a/eval.py), and H1-audit each fresh seed
    for sd in args.fresh_seeds:
        name = f"unified_12a_s{sd}"
        ckpt_path = EXP12A_DIR / "runs" / name / "model.pt"
        eval_out = runs_h4 / f"eval_12a_s{sd}.json"
        probe_out = runs_h4 / f"probe_samples_12a_s{sd}.txt"
        h1_out = runs_h4 / f"h1_cal_s{sd}.json"

        if not args.aggregate_only:
            if not ckpt_path.exists():
                run_cmd(
                    [
                        PYTHON,
                        str(EXP12A_DIR / "train_12a.py"),
                        "--name",
                        name,
                        "--seed",
                        str(sd),
                        "--steps",
                        str(args.steps),
                        "--resume",
                    ],
                    f"train seed={sd}",
                )
            else:
                print(f"[H4] Found existing checkpoint {ckpt_path}, skipping train.")

            if not eval_out.exists():
                run_cmd(
                    [
                        PYTHON,
                        str(EXP12A_DIR / "eval.py"),
                        "--ckpt",
                        str(ckpt_path),
                        "--out",
                        str(eval_out),
                        "--probe-out",
                        str(probe_out),
                    ],
                    f"eval_12a seed={sd}",
                )
            else:
                print(f"[H4] Found existing eval {eval_out}, skipping eval.")

            if not h1_out.exists():
                run_cmd(
                    [
                        PYTHON,
                        str(HERE / "h1_calibration.py"),
                        "--ckpt",
                        str(ckpt_path),
                        "--out",
                        str(h1_out),
                    ],
                    f"h1_cal seed={sd}",
                )
            else:
                print(f"[H4] Found existing H1 calibration {h1_out}, skipping H1.")

    # 2) Aggregate all 3 seeds: existing seed 0 + fresh seeds
    seed_rows = []
    ev0 = json.loads((EXP12A_DIR / "runs" / "eval_12a_results.json").read_text(encoding="utf-8"))
    h1_0 = json.loads((HERE / "runs" / "h1_calibration.json").read_text(encoding="utf-8"))
    seed_rows.append(extract_seed_metrics(ev0, h1_0))

    for sd in args.fresh_seeds:
        ev_s = json.loads((runs_h4 / f"eval_12a_s{sd}.json").read_text(encoding="utf-8"))
        h1_s = json.loads((runs_h4 / f"h1_cal_s{sd}.json").read_text(encoding="utf-8"))
        seed_rows.append(extract_seed_metrics(ev_s, h1_s))

    scalar_keys = [k for k in seed_rows[0] if k not in ("seed", "verdicts_12a")]
    agg = {k: summarize([r[k] for r in seed_rows]) for k in scalar_keys}

    # 3) Check exact pre-registered H4 pass/fail lines (check BOTH pop std and sample std honestly!)
    # Pre-registered H4 lines:
    #  * min Silent Steering diagonal >= 90.0%, max off-diag <= 5.0%, max control <= 5.0%, all post-R_in E[sum p] in [0.90, 1.10].
    #  * min Unseen-Tool Top-1 >= 88.0%, min AUROC >= 0.97, min Prose NULL >= 0.95, min Deleted-Tool NULL >= 0.80.
    #  * std across 3 seeds <= 3.0 pp on Unseen-Tool Top-1 AND Silent Steering diagonal.
    #  * WT103 and TinyStories NLL <= 1.01 * P1_multi on all 3 seeds, order_diff == 0 everywhere.
    steer_ok = bool(
        (agg["m3_diag_mean"]["min"] >= 0.90)
        and (agg["m3_off_diag_mean"]["max"] <= 0.05)
        and (agg["m3_max_control"]["max"] <= 0.05)
        and (agg["m3_post_rin_sum_p"]["min"] >= 0.90)
        and (agg["m3_post_rin_sum_p"]["max"] <= 1.10)
    )
    tools_ok = bool(
        (agg["m2_unseen_top1"]["min"] >= 0.88)
        and (agg["m2_unseen_auroc"]["min"] >= 0.97)
        and (agg["m2_prose_null_auroc"]["min"] >= 0.95)
        and (agg["m2_del_tool_null_auroc"]["min"] >= 0.80)
    )
    # Check stricter sample std (ddof=1) as well as ddof=0; report both!
    std_ok = bool(
        (agg["m2_unseen_top1"]["std_sample"] <= 0.03)
        and (agg["m3_diag_mean"]["std_sample"] <= 0.03)
    )
    lm_and_order_ok = bool(
        (agg["wt103_nll_ratio_vs_p1m"]["max"] <= 1.01)
        and (agg["ts_nll_ratio_vs_p1m"]["max"] <= 1.01)
        and (agg["max_order_diff"]["max"] < 1e-5)
    )
    h4_pass = bool(steer_ok and tools_ok and std_ok and lm_and_order_ok)

    out = {
        "git_sha": git_info["git_sha"],
        "git_dirty": git_info["git_dirty"],
        "backbone": "Qwen/Qwen2.5-0.5B",
        "p1_multi_seed": 42,
        "stage2_seeds": [r["seed"] for r in seed_rows],
        "per_seed": seed_rows,
        "aggregate_3seed": agg,
        "verdict": {
            "steering_all_seeds_pass": steer_ok,
            "tools_all_seeds_pass": tools_ok,
            "std_le_3pp_pass": std_ok,
            "lm_zero_tax_and_order_pass": lm_and_order_ok,
            "H4_pass": h4_pass,
        },
        "total_seconds": round(time.time() - t0, 1),
    }

    out_path = HERE / "runs" / "h4_multiseed_12a.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 116)
    print(f"CHECK H4 — 3-SEED REPRODUCIBILITY OF 12a_unified_loop (seeds={out['stage2_seeds']})  [git_sha={git_info['git_sha'][:10]}]")
    print("=" * 116)
    for k, label, is_pct in [
        ("wt103_nll", "WT103 NLL", False),
        ("wt103_nll_ratio_vs_p1m", "WT103/P1m ratio", False),
        ("ts_nll", "TinyStories NLL", False),
        ("ts_nll_ratio_vs_p1m", "TS/P1m ratio", False),
        ("m2_unseen_top1", "M2 Unseen Top-1", True),
        ("m2_unseen_auroc", "M2 Unseen AUROC", False),
        ("m2_prose_null_auroc", "M2 Prose NULL", False),
        ("m2_del_tool_null_auroc", "M2 DelTool NULL", False),
        ("m3_diag_mean", "M3 Steer Diag", True),
        ("m3_off_diag_mean", "M3 Off-Diag", True),
        ("m3_max_control", "M3 Max Control", True),
        ("m3_post_rin_sum_p", "M3 Post-R_in sumP", False),
        ("m4_raw_joint_success", "M4 Raw Joint", True),
        ("m4_h1_best_joint", "M4 H1 Cal Joint", True),
    ]:
        s = agg[k]
        if is_pct:
            print(f"  {label:<18s}: {s['mean']*100:6.2f}% ± {s['std_sample']*100:4.2f}% (ddof=0: {s['std']*100:4.2f}%)  [min={s['min']*100:6.2f}%, max={s['max']*100:6.2f}%]  vals={[round(v*100,2) for v in s['values']]}")
        else:
            print(f"  {label:<18s}: {s['mean']:7.4f} ± {s['std_sample']:6.4f} (ddof=0: {s['std']:6.4f})  [min={s['min']:7.4f}, max={s['max']:7.4f}]  vals={[round(v,4) for v in s['values']]}")
    print(f"\n[H4 VERDICT]: {out['verdict']} -> {out_path}")


if __name__ == "__main__":
    main()
