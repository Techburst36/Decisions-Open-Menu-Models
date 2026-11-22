"""Phase 0 of the MoE->dense family spec: are experts domain-specific, layer by layer?

Usage: python domain_overlap.py DIR
  DIR holds Buffalo route traces named <domain>_<anything>.csv (e.g. code_a.csv, math_b.csv, prose_x.csv).
  Rows used: prefill (phase 0), step >= 8, same columns as Wick's audit script
  (t[1] phase, t[2] step, t[3] layer, t[5] expert, t[6] weight).

For every layer it reports:
  within  = mean routing-MASS overlap between two prompts of the SAME domain
  across  = mean mass overlap between prompts of DIFFERENT domains
            (mass overlap = sum over experts of min(p1(e), p2(e)), each p normalised to 1)
  cov_dom = share of a held-out prompt's routing mass covered by the top-k experts chosen from the
            OTHER prompts of its own domain (leave-one-out)
  cov_gen = the same, with top-k chosen from ALL other prompts (general calibration)
  k defaults to the model's top_k (gpt-oss: 4), i.e. what an active-size dense student keeps per layer.
cov_dom - cov_gen is the structural value of domain calibration (the brief's Phase 1 ablation, priced for free).
"""
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path


def load(p):
    mass = defaultdict(lambda: defaultdict(float))
    k = 4
    for line in Path(p).open():
        if line.startswith("#"):
            for tok in line[1:].split():
                if tok.startswith("n_expert_used="):
                    k = int(tok.split("=")[1])
            continue
        if line.startswith("turn,"):
            continue
        t = line.strip().split(",")
        if int(t[1]) != 0 or int(t[2]) < 8:
            continue
        w = float(t[6]) if t[6] not in ("nan", "") else 1.0
        mass[int(t[3])][int(t[5])] += w
    out = {}
    for l, d in mass.items():
        z = sum(d.values()) or 1.0
        out[l] = {e: v / z for e, v in d.items()}
    return out, k


def overlap(a, b):
    return sum(min(a.get(e, 0.0), b.get(e, 0.0)) for e in set(a) | set(b))


def topk_cover(target, pool, k):
    agg = defaultdict(float)
    for p in pool:
        for e, v in p.items():
            agg[e] += v
    keep = {e for e, _ in sorted(agg.items(), key=lambda kv: -kv[1])[:k]}
    return sum(v for e, v in target.items() if e in keep)


def main(d, k_override=None):
    files = sorted(Path(d).glob("*.csv"))
    prompts = []
    k = 4
    for f in files:
        m, k = load(f)
        prompts.append((f.stem.split("_")[0], f.stem, m))
    k = k_override or k
    domains = sorted({p[0] for p in prompts})
    layers = sorted(set.intersection(*[set(p[2]) for p in prompts]))
    print(f"{len(prompts)} prompts, domains {domains}, k = {k}, {len(layers)} layers")
    print(f"{'layer':>5} {'within':>7} {'across':>7} {'cov_dom':>8} {'cov_gen':>8} {'gain':>6}")
    rows = []
    for l in layers:
        w, a = [], []
        for (d1, _, m1), (d2, _, m2) in combinations(prompts, 2):
            (w if d1 == d2 else a).append(overlap(m1[l], m2[l]))
        cd, cg = [], []
        for i, (dom, _, m) in enumerate(prompts):
            same = [p[2][l] for j, p in enumerate(prompts) if j != i and p[0] == dom]
            alln = [p[2][l] for j, p in enumerate(prompts) if j != i]
            if same:
                cd.append(topk_cover(m[l], same, k))
                cg.append(topk_cover(m[l], alln, k))
        r = (l, sum(w) / len(w) if w else float("nan"), sum(a) / len(a),
             sum(cd) / len(cd), sum(cg) / len(cg))
        rows.append(r)
        print(f"{r[0]:>5} {r[1]:>7.2f} {r[2]:>7.2f} {r[3]:>8.2f} {r[4]:>8.2f} {r[3]-r[4]:>+6.2f}")
    n = len(rows)
    thirds = [rows[: n // 3], rows[n // 3: 2 * n // 3], rows[2 * n // 3:]]
    for name, part in zip(("early", "middle", "late"), thirds):
        if part:
            f = lambda i: sum(r[i] for r in part) / len(part)
            print(f"{name:>6}: within {f(1):.2f}  across {f(2):.2f}  cov_dom {f(3):.2f}  cov_gen {f(4):.2f}  gain {f(3)-f(4):+.2f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
