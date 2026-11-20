"""How low-rank are our trained models? (prior check before LittleBit-style factorized binary layers)

  python rank_energy.py runs/sudoku_small runs/sudoku_t128x2_tern runs/sudoku_t64x2_tern runs/sudoku_t64x2 ...

For every weight matrix of every encoder layer (q, k, v, attention output, MLP up, MLP down) it computes the share of
the squared singular-value energy captured by the top k directions, k = min_dim/16, /8, /4. A random Gaussian matrix
of the same shape is the reference: training makes matrices low-rank only if they beat it clearly.
For ternary models it reports both the latent (full-precision) weights and the ternary weights actually used.
CPU is fine (seconds).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from sudoku import load_solver

FRACS = (16, 8, 4)


def matrices(model):
    out = []
    for i, layer in enumerate(model.enc.layers):
        att = layer.self_attn
        if hasattr(att, "parametrizations") and "in_proj_weight" in att.parametrizations:
            w_in_lat = att.parametrizations["in_proj_weight"].original
        else:
            w_in_lat = att.in_proj_weight
        named = {"in_proj": (w_in_lat, att.in_proj_weight), "out_proj": None, "linear1": None, "linear2": None}
        for name, mod in (("out_proj", att.out_proj), ("linear1", layer.linear1), ("linear2", layer.linear2)):
            lat = mod.parametrizations["weight"].original if hasattr(mod, "parametrizations") else mod.weight
            named[name] = (lat, mod.weight)
        for name, (lat, used) in named.items():
            lat, used = lat.detach().float().cpu(), used.detach().float().cpu()
            if name == "in_proj":
                d = lat.shape[1]
                for j, part in enumerate("qkv"):
                    out.append((f"L{i}.{part}", lat[j * d:(j + 1) * d], used[j * d:(j + 1) * d]))
            else:
                out.append((f"L{i}.{name}", lat, used))
    return out


def energy(w):
    s = torch.linalg.svdvals(w).double()
    e = (s ** 2).cumsum(0) / (s ** 2).sum()
    n = len(s)
    return [float(e[max(1, math.ceil(n / f)) - 1]) for f in FRACS]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    torch.manual_seed(0)
    res = {}
    head = " ".join(f"top 1/{f:<3}" for f in FRACS)
    print(f"{'model':>24} {'weights':>8}  {head}   (share of energy; mean over matrices)")
    for r in args.runs:
        model, ck = load_solver(r, "cpu")
        mats = matrices(model)
        tern = ck.get("ternary", False)
        rows = {"latent": [energy(lat) for _, lat, _ in mats], "random": [energy(torch.randn_like(lat)) for _, lat, _ in mats]}
        if tern:
            rows["ternary"] = [energy(used) for _, _, used in mats]
        name = Path(r).name
        res[name] = {k: np.mean(v, 0).tolist() for k, v in rows.items()}
        res[name]["per_matrix"] = {n: energy(lat) for n, lat, _ in mats}
        for kind in ("latent", "ternary", "random"):
            if kind in rows:
                m = np.mean(rows[kind], 0)
                print(f"{name:>24} {kind:>8}  " + " ".join(f"{v:>9.3f}" for v in m))
        print()
    out = Path("runs") / "rank_energy.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
