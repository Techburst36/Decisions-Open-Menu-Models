"""Session-dense coverage replay (Gemini/Wick 'session-locked sub-MoE' idea).

Usage: python session_set.py trace.csv [warm_decode_tokens]
Builds, per layer, a session set = the M most-used experts during prefill (+ the first W decode tokens),
then measures on the REMAINING decode tokens the share of routed slots, and of router weight, that land
inside the set, for M in 8/12/16/24/32. Upper-bound proxy only: a masked router would re-route the
missing slots to resident experts, which the trace cannot price; quality needs --ppl-step in the engine.
"""
import csv, sys
from collections import Counter, defaultdict

path = sys.argv[1]; W = int(sys.argv[2]) if len(sys.argv) > 2 else 0
meta, rows = {}, []
for line in open(path):
    if line.startswith("#"):
        for t in line[1:].split():
            if "=" in t: k, v = t.split("=", 1); meta.setdefault(k, v)
    else:
        rows.append(line)
rows = list(csv.DictReader(rows))
dec_steps = sorted({int(r["step"]) for r in rows if r["phase"] == "1"})
warm = set(dec_steps[:W])
use = defaultdict(Counter)
test = []
for r in rows:
    s, l, e = int(r["step"]), int(r["layer"]), int(r["expert"])
    w = float(r["weight"]) if r["weight"] not in ("nan", "") else 1.0
    if r["phase"] == "0" or s in warm:
        use[l][e] += 1
    else:
        test.append((l, e, w))
n_pre = len({int(r['step']) for r in rows if r['phase'] == '0'})
print(f"{path}: n_expert={meta['n_expert']} top_k={meta['n_expert_used']}, prefill tokens={n_pre}, warm decode={W}, test slots={len(test)}")
print(f"{'M':>4} {'slots in set':>13} {'weight in set':>14}")
tw = sum(w for _, _, w in test)
for M in (8, 12, 16, 24, 32):
    S = {l: {e for e, _ in c.most_common(M)} for l, c in use.items()}
    hit = [(e in S.get(l, ())) for l, e, _ in test]
    wh = sum(w for (l, e, w), h in zip(test, hit) if h)
    print(f"{M:>4} {sum(hit)/len(hit):>12.1%} {wh/tw:>13.1%}")
