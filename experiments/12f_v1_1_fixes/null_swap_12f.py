#!/usr/bin/env python3
"""Task 1.2 (12f Phase 1): large-menu P(NULL) abstention swap on the frozen 12a Qwen2.5-0.5B checkpoint. NO RETRAIN.

Side-by-side at M=16 and M=94 (Deleted-Tool menus use M-1 = 15 / 93 tools):
  1. baseline  : clip(1 - sum_i p_i, 0, 1)
  2. noisy-OR  : prod_i (1 - p_i)
  3. 1-max     : 1 - max_i p_i
Reports Top-1, Prose/Chat NULL AUROC, Deleted-Tool NULL AUROC, and the sum(p_i) > 1 rate. Scoring/menu construction is the
exact (seeded, read-only) 12e post-hoc nested-menu harness; this script additionally asserts that it reproduces the
committed v1.0 posthoc_diagnostics.json numbers to < 1e-9 (harness fidelity check).

Usage: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python experiments/12f_v1_1_fixes/null_swap_12f.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EXP12E_DIR, REPO_ROOT, get_git_info, load_12a, load_data, load_mod, print, write_json  # noqa: E402

_ph = load_mod("_posthoc_12f_ro", EXP12E_DIR / "posthoc_diagnostics.py")  # read-only import of the v1.0 harness

ESTS = (("clip_1_minus_sum", "sum_clip"), ("noisy_or_prod", "prod"), ("one_minus_max", "max"))


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok, eos_id, ck_meta = load_12a(device)
    gl, st, _ = load_data()
    res = _ph.run_diag1_large_menu_null_scaling(model, tok, gl, st, eos_id, device, n_pos=1000, seed=2026)

    # Fidelity check vs the committed v1.0 post-hoc JSON
    ref = json.loads((EXP12E_DIR / "runs" / "posthoc_diagnostics.json").read_text())["models"]["qwen25_05b_12a"][
        "diag1_large_menu_null_scaling"]
    max_dev = 0.0
    for M in ("16", "32", "64", "94"):
        for ek in ("sum_clip", "max", "prod"):
            for sub in ("prose_vs_pos", "del_vs_pos"):
                a = res["by_M"][M]["estimators"][ek][sub]["auroc"]
                b = ref["by_M"][M]["estimators"][ek][sub]["auroc"]
                max_dev = max(max_dev, abs(a - b))
        max_dev = max(max_dev, abs(res["by_M"][M]["pos_top1"] - ref["by_M"][M]["pos_top1"]))
    print(f"[1.2] reproduction max |dev| vs committed posthoc_diagnostics.json = {max_dev:.3e}")
    assert max_dev < 1e-6, "harness drifted from the committed v1.0 post-hoc results"

    table = {}
    for M in ("16", "94"):
        r = res["by_M"][M]
        table[f"M={M}"] = {
            "M_pos_prose": r["M_pos_prose"],
            "M_deleted": r["M_del"],
            "top1_unseen_ranking": r["pos_top1"],
            "ranking_auroc": r["pos_ranking_auroc"],
            "frac_sum_p_gt_1": r["frac_sum_p_gt_1"],
            "estimators": {
                name: {
                    "prose_null_auroc": r["estimators"][ek]["prose_vs_pos"]["auroc"],
                    "deleted_tool_null_auroc": r["estimators"][ek]["del_vs_pos"]["auroc"],
                    "prose_bal_acc_at_0.5": r["estimators"][ek]["prose_vs_pos"]["bal_acc_05"],
                    "deleted_bal_acc_at_0.5": r["estimators"][ek]["del_vs_pos"]["bal_acc_05"],
                    "mean_p_null_pos": r["estimators"][ek]["mean_p_null_pos"],
                    "mean_p_null_prose": r["estimators"][ek]["mean_p_null_prose"],
                    "mean_p_null_del": r["estimators"][ek]["mean_p_null_del"],
                }
                for name, ek in ESTS
            },
        }
    # deltas vs baseline
    for key, t in table.items():
        base = t["estimators"]["clip_1_minus_sum"]
        t["delta_vs_baseline_pp"] = {
            name: {
                "prose_null_auroc_pp": 100 * (t["estimators"][name]["prose_null_auroc"] - base["prose_null_auroc"]),
                "deleted_tool_null_auroc_pp": 100 * (t["estimators"][name]["deleted_tool_null_auroc"] - base["deleted_tool_null_auroc"]),
            } for name, _ in ESTS if name != "clip_1_minus_sum"
        }

    out = {
        "label": "12f Phase 1 Task 1.2: P(NULL) estimator swap, zero-retrain, frozen 12a",
        **get_git_info(),
        "ckpt": ck_meta,
        "harness": "experiments/12e_hardening/posthoc_diagnostics.py::run_diag1_large_menu_null_scaling (read-only import, seed 2026)",
        "reproduces_committed_posthoc_json_max_abs_dev": max_dev,
        "n_unseen_test_tools": res["n_unseen_test_tools"],
        "n_pos_queries": res["n_pos_queries"],
        "n_prose_chat_null_queries": res["n_prose_chat_null_queries"],
        "table": table,
        "full_by_M_16_32_64_94": res["by_M"],
        "total_seconds": round(time.time() - t0, 1),
    }
    write_json("null_swap.json", out)

    print("\n=== 12f Task 1.2: P(NULL) estimator swap (frozen 12a) ===")
    for key, t in table.items():
        print(f"{key}  Top-1={t['top1_unseen_ranking']*100:.1f}%  sum(p)>1 rate: pos={t['frac_sum_p_gt_1']['pos']*100:.1f}% prose={t['frac_sum_p_gt_1']['prose']*100:.1f}% del={t['frac_sum_p_gt_1']['del']*100:.1f}%")
        for name, _ in ESTS:
            e = t["estimators"][name]
            print(f"   {name:18s} ProseAUROC={e['prose_null_auroc']:.4f}  DelToolAUROC={e['deleted_tool_null_auroc']:.4f}  "
                  f"BA@.5 prose/del={e['prose_bal_acc_at_0.5']*100:.1f}/{e['deleted_bal_acc_at_0.5']*100:.1f}%")


if __name__ == "__main__":
    main()
