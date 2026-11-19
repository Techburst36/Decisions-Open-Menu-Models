#!/usr/bin/env python3
"""Ranker vs the zero-parameter rule (m4 own+self) and the LM, per fold and mean, strict scoring."""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="runs/code_lm")
ap.add_argument("--name", default="lmeval")
ap.add_argument("--size", default="r32")
ap.add_argument("--folds", type=int, default=5)
a = ap.parse_args()
run = Path(a.run)
rows = []
print(f"{'fold':>4} {'LM err':>7} {'rule tok':>9} {'rule err':>9} | " + " | ".join(
    f"tau {t} tok   err" for t in ("0.5", "0.7", "0.9")) + " | recall")
for i in range(a.folds):
    b = json.loads((run / f"head2_baseline_{a.name}_strict_cv{i}.json").read_text())
    r = json.loads((run / f"ranker_{a.size}_{a.name}_cv{i}.json").read_text())
    rule = b["baseline"]["m4_own"]
    row = {"lm": b["lm"]["errors_per_1k_tokens"], "rule_tok": rule["tokens_per_step"],
           "rule_err": rule["errors_per_1k_tokens"],
           "ranker": {t: (w["tokens_per_step"], w["errors_per_1k_tokens"]) for t, w in r["ranker"].items()},
           "recall": next(iter(r["ranker"].values()))["menu_recall2"], "nonzero": r["nonzero"]}
    rows.append(row)
    print(f"{i:>4} {row['lm']:>7.0f} {row['rule_tok']:>9.3f} {row['rule_err']:>9.0f} | " + " | ".join(
        f"{row['ranker'][t][0]:>9.3f} {row['ranker'][t][1]:>5.0f}" for t in sorted(row["ranker"])) +
        f" | {row['recall']:.3f}")
m = lambda k: np.mean([x[k] for x in rows])
print(f"mean {m('lm'):>7.0f} {m('rule_tok'):>9.3f} {m('rule_err'):>9.0f} | " + " | ".join(
    f"{np.mean([x['ranker'][t][0] for x in rows]):>9.3f} {np.mean([x['ranker'][t][1] for x in rows]):>5.0f}"
    for t in sorted(rows[0]["ranker"])) + f" | {m('recall'):.3f}")
print(f"\nranker {a.size}: {rows[0]['nonzero']:,} nonzero ternary weights (fold 0)")
best = []
for t in sorted(rows[0]["ranker"]):
    tok = np.mean([x["ranker"][t][0] for x in rows])
    err = np.mean([x["ranker"][t][1] for x in rows])
    ok = tok >= m("rule_tok") and err < m("rule_err")
    best.append(ok)
    print(f"tau {t}: tok/step {tok:.3f} vs rule {m('rule_tok'):.3f}, err/1k {err:.0f} vs rule {m('rule_err'):.0f}"
          f" -> {'BEATS the rule' if ok else 'does not beat the rule'}")
print("LINE:", "PASS" if any(best) else "FAIL", "(fewer errors than the rule at >= its tok/step, fold means)")

# descriptive: the rule's own trade-off curve (m0 = 4 and 8, own+self), to see whether the ranker beats the rule's
# curve or just sits on it at a more conservative point
pts = {}
for key in ("m4_own", "m8_own"):
    tok, err = [], []
    for i in range(a.folds):
        b = json.loads((run / f"head2_baseline_{a.name}_strict_cv{i}.json").read_text())["baseline"].get(key)
        if b:
            tok.append(b["tokens_per_step"]); err.append(b["errors_per_1k_tokens"])
    if tok:
        pts[key] = (np.mean(tok), np.mean(err))
print("\nrule curve (descriptive):", "  ".join(f"{k}: {t:.3f} tok/step, {e:.0f} err/1k" for k, (t, e) in pts.items()))
if len(pts) == 2:
    (t4, e4), (t8, e8) = pts["m4_own"], pts["m8_own"]
    for t in sorted(rows[0]["ranker"]):
        tok = np.mean([x["ranker"][t][0] for x in rows]); err = np.mean([x["ranker"][t][1] for x in rows])
        if min(t4, t8) <= tok <= max(t4, t8) and t4 != t8:
            e_rule = e8 + (e4 - e8) * (tok - t8) / (t4 - t8)
            print(f"  tau {t}: rule interpolated at {tok:.3f} tok/step -> {e_rule:.0f} err/1k; ranker {err:.0f}"
                  f" ({'below' if err < e_rule else 'above'} the rule's curve)")
        else:
            print(f"  tau {t}: {tok:.3f} tok/step is outside the rule's m4-m8 range; no interpolation")
