"""Expert-overlap replay for speed 0B (Buffalo route traces, no engine needed).

Usage:
  python route_overlap.py block  trace.csv               # K consecutive tokens of ONE stream (speculative block)
  python route_overlap.py streams trace1.csv trace2.csv ...  # B parallel streams, same decode step (parallel attempts)

Reads Buffalo's `--route-trace` v1 files (by column name), decode rows only (phase == 1).
Reports, per group size, the mean number of unique experts per layer, against:
  - no sharing:   size * top_k
  - random:       n_expert * (1 - (1 - top_k / n_expert) ** size)
and the implied flash bytes per token if every expert in the union had to be read once (no cache):
  union * expert_bytes / size, relative to a single token (= top_k * expert_bytes).
"""
import csv
import sys
from collections import defaultdict


def load(path):
    meta, cells = {}, defaultdict(set)  # (step, layer) -> experts
    with open(path) as f:
        rows = []
        for line in f:
            if line.startswith("#"):
                for tok in line[1:].split():
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        meta.setdefault(k, v)
                continue
            rows.append(line)
    for r in csv.DictReader(rows):
        if r.get("phase") != "1":
            continue
        cells[(int(r["step"]), int(r["layer"]))].add(int(r["expert"]))
    n_exp, k = int(meta["n_expert"]), int(meta["n_expert_used"])
    return cells, n_exp, k


def report(label, sizes, unions, n_exp, k):
    print(f"{label}  (n_expert={n_exp}, top_k={k})")
    print(f"{'size':>4} {'unique/layer':>13} {'no-sharing':>11} {'random':>8} {'bytes/token vs 1 token':>24}")
    for s in sizes:
        u = unions.get(s)
        if not u:
            continue
        mean_u = sum(u) / len(u)
        rnd = n_exp * (1 - (1 - k / n_exp) ** s)
        print(f"{s:>4} {mean_u:>13.2f} {s * k:>11} {rnd:>8.2f} {mean_u / (s * k):>23.2f}x")
    print()


def block(path, sizes=(1, 2, 4, 8, 16)):
    cells, n_exp, k = load(path)
    steps = sorted({s for s, _ in cells})
    layers = sorted({l for _, l in cells})
    unions = defaultdict(list)
    for K in sizes:
        for i in range(0, len(steps) - K + 1, K):
            win = steps[i:i + K]
            for l in layers:
                u = set()
                for s in win:
                    u |= cells.get((s, l), set())
                unions[K].append(len(u))
    report(f"block: {path}", sizes, unions, n_exp, k)


def streams(paths):
    loaded = [load(p) for p in paths]
    n_exp, k = loaded[0][1], loaded[0][2]
    # align by decode-step index within each stream (all share the prompt, so step numbers line up)
    common = set.intersection(*[{s for s, _ in c} for c, _, _ in loaded])
    layers = sorted({l for _, l in loaded[0][0]})
    sizes = [s for s in (1, 2, 4, 8) if s <= len(loaded)]
    unions = defaultdict(list)
    for B in sizes:
        for s in sorted(common):
            for l in layers:
                u = set()
                for c, _, _ in loaded[:B]:
                    u |= c.get((s, l), set())
                unions[B].append(len(u))
    report(f"streams: {len(paths)} files, {len(common)} shared decode steps", sizes, unions, n_exp, k)


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("block", "streams"):
        sys.exit(__doc__)
    if sys.argv[1] == "block":
        for p in sys.argv[2:]:
            block(p)
    else:
        streams(sys.argv[2:])
