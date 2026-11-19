#!/usr/bin/env python3
"""Summarise the cross-validation folds written by run_cv.sh.

  python cv_summary.py --run runs/code_lm

Per fold and mean +- sd: LM alone, the no-learning baseline, and the head.
Then every held-out file across all folds, sorted by how much of it already exists in the
rest of your repo (own_coverage = share of its 8-token windows found in the store),
to test whether the gains come from near-copies.
"""
import argparse
import glob
import json
import os

import numpy as np


def rate(pf, key):
    tokens = sum(f["tokens"] for f in pf)
    steps = sum(f["steps"] for f in pf)
    errors = sum(f["errors"] for f in pf)
    return {"tps": tokens / steps, "err": 1000 * errors / tokens}[key]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--baseline", default="m4_own")
    ap.add_argument("--tau", default="0.7")
    ap.add_argument("--pattern", default="head2_*_cv*.json", help="which fold files to summarise")
    args = ap.parse_args()
    paths = sorted(glob.glob(os.path.join(args.run, args.pattern)))
    if not paths:
        raise SystemExit("no head2_*_cv*.json files found")
    rows, files = [], []
    for p in paths:
        r = json.load(open(p))
        lm, bl = r["lm"], r["baseline"][args.baseline]
        hd = r["head"].get(args.tau)
        rows.append((os.path.basename(p), lm["errors_per_1k_tokens"], bl["tokens_per_step"], bl["errors_per_1k_tokens"],
                     hd["tokens_per_step"] if hd else np.nan, hd["errors_per_1k_tokens"] if hd else np.nan))
        by_i = lambda w: {f["i"]: f for f in w["per_file"]}
        L, B, H = by_i(lm), by_i(bl), by_i(hd) if hd else {}
        for i, f in enumerate(r["files"]):
            if i in L and i in B:
                files.append((f["own_coverage"], os.path.basename(f["path"]), L[i], B[i], H.get(i)))

    print(f"{'fold':<28} {'LM err':>7} | {'base tok':>8} {'base err':>8} | {'head tok':>8} {'head err':>8}")
    for r in rows:
        print(f"{r[0]:<28} {r[1]:>7.0f} | {r[2]:>8.3f} {r[3]:>8.0f} | {r[4]:>8.3f} {r[5]:>8.0f}")
    a = np.array([r[1:] for r in rows], dtype=float)
    m, s = np.nanmean(a, 0), np.nanstd(a, 0)
    print(f"{'mean':<28} {m[0]:>7.0f} | {m[1]:>8.3f} {m[2]:>8.0f} | {m[3]:>8.3f} {m[4]:>8.0f}")
    print(f"{'sd':<28} {s[0]:>7.0f} | {s[1]:>8.3f} {s[2]:>8.0f} | {s[3]:>8.3f} {s[4]:>8.0f}")
    print(f"\nerror change vs LM: baseline {100 * (m[2] / m[0] - 1):+.1f}%   head {100 * (m[4] / m[0] - 1):+.1f}%")

    files.sort(key=lambda x: -x[0])
    print(f"\n{len(files)} files, by own_coverage (share already present in the rest of your repo)")
    print(f"{'coverage':>8} {'tokens':>7} {'LM err':>7} {'base tok':>8} {'base err':>8} {'head tok':>8} {'head err':>8}  file")
    for cov, name, l, b, h in files:
        ht = f"{h['tokens'] / h['steps']:>8.2f} {1000 * h['errors'] / h['tokens']:>8.0f}" if h else f"{'':>8} {'':>8}"
        print(f"{cov:>8.2f} {l['tokens']:>7} {1000 * l['errors'] / l['tokens']:>7.0f}"
              f" {b['tokens'] / b['steps']:>8.2f} {1000 * b['errors'] / b['tokens']:>8.0f} {ht}  {name}")

    third = max(1, len(files) // 3)
    for label, grp in (("most covered third", files[:third]), ("least covered third", files[-third:])):
        lm = [x[2] for x in grp]
        bl = [x[3] for x in grp]
        hd = [x[4] for x in grp if x[4]]
        line = (f"{label:>20}: LM err {rate(lm, 'err'):.0f} | baseline {rate(bl, 'tps'):.2f} tok/step,"
                f" {rate(bl, 'err'):.0f} err")
        if hd:
            line += f" | head {rate(hd, 'tps'):.2f} tok/step, {rate(hd, 'err'):.0f} err"
        unk = [x[2].get("unk") for x in grp if x[2].get("unk") is not None]
        if unk:
            line += f" | <unk> share {np.mean(unk):.1%}"
        print(line)
    cov = np.array([x[0] for x in files])
    gain = np.array([1000 * (x[2]["errors"] / x[2]["tokens"] - x[3]["errors"] / x[3]["tokens"]) for x in files])
    print(f"\ncorrelation(coverage, baseline error reduction): {np.corrcoef(cov, gain)[0, 1]:+.2f}")


if __name__ == "__main__":
    main()
