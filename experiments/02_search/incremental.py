"""Incremental evaluation during repair (ChatGPT's idea 5): how much of the model actually has to be recomputed?

  python incremental.py --run runs/sudoku_small

Between repair rounds only ~10% of cells change. Per layer, we compare each position's layer input with the
cached one from the previous round. A position whose input moved by less than tau (relative L2) keeps its
cached layer output (stale reuse); the rest are recomputed. Compute share = recomputed position-layers / total
(over unfinished puzzles). tau < 0 = full recompute (exact reference). tau = 0 already approximates: a cell whose
input is unchanged still sees changed cells through attention, so its true output does move. This simulates the decision with full knowledge of the change, so the compute share is a
CEILING on savings for this policy (a real design must decide what to recompute without computing it first).

Reports: exact repair (full) with the measured change per layer, and the stale policy (changed cells only)
on puzzles that greedy iterative solving gets wrong (same setup as latency.py part 2).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sudoku import SIZES, Solver, amp, conflicts, pool, puzzles, solutions, solve, valid


TAUS = (0.01, 0.03, 0.1, 0.3)


class Cached:
    """Layer-by-layer forward over a batch whose rows stay aligned across repair rounds.
    mode 'full':  exact forward; also records, per layer, the share of positions whose EXACT layer input moved
                  by more than each tau since the previous round (the measurement: how sparse is the change?).
    mode 'stale': recompute only positions whose layer input changed at all; every other position reuses its
                  cached output. Staleness propagates (an unrecomputed position feeds identical input to the next
                  layer), so in practice this recomputes the changed cells only. Approximate; accuracy shows the cost."""

    def __init__(self, model, mode):
        self.m, self.mode = model, mode
        self.cache = None

    @torch.no_grad()
    def __call__(self, x, rows=None):
        m = self.m
        h = m.tok(x) + m.row(m.r) + m.col(m.c) + m.box(m.b)
        new_cache, share, moved = [], [], []
        for i, layer in enumerate(m.enc.layers):
            with amp(x.device):
                out = layer(h).float()
            if self.cache is not None:
                old_in, old_out = self.cache[i]
                rel = (h - old_in).norm(dim=-1) / old_in.norm(dim=-1).clamp_min(1e-6)
                if rows is not None:
                    rel_r = rel[rows]
                else:
                    rel_r = rel
                moved.append([(rel_r > t).float().mean().item() if rel_r.numel() else 0.0 for t in TAUS])
                if self.mode == "stale":
                    act = rel > 0
                    out = torch.where(act[..., None], out, old_out)
                    a = act[rows] if rows is not None else act
                    share.append(a.float().mean().item() if a.numel() else 0.0)
                else:
                    share.append(1.0)
            new_cache.append((h, out))
            h = out
        self.cache = new_cache
        with amp(x.device):
            logits = m.out(m.ln(h)).float()
        return F.softmax(logits, -1), share, moved


def repair_cached(model, puz, grid, conf, device, rounds, frac, rng, temp, mode):
    """Same randomized repair as sudoku.repair, but all puzzles stay in the batch (so caches line up) and
    finished puzzles are frozen. Returns final grids, mean recomputed share per layer, and (full mode) the
    mean share of positions per layer whose exact input moved by more than each tau."""
    g, cf = grid.copy(), conf.copy()
    fw = Cached(model, mode)
    done = valid(g, puz)
    fw(torch.tensor(g, device=device))                    # setup: full compute of the starting grids
    shares, moves = [], []
    for _ in range(rounds):
        if done.all():
            break
        sub = g.copy()
        bad = conflicts(sub) & (puz == 0)
        free = puz == 0
        n_low = (free.sum(1) * frac).astype(int)
        for j in range(len(sub)):
            order = np.argsort(np.where(free[j], cf[j], 2.0))
            bad[j, order[:n_low[j]]] = True
        bad[done] = False                                 # frozen
        sub[bad] = 0
        p, sh, mv = fw(torch.tensor(sub, device=device), torch.tensor(~done, device=device))
        p = p.cpu().numpy()
        shares.append(sh)
        moves.append(mv)
        q = p ** (1 / temp)
        q /= q.sum(-1, keepdims=True)
        u = rng.random(q.shape[:2])[..., None]
        fill = np.minimum((q.cumsum(-1) < u).sum(-1), 8) + 1
        new = np.where(sub == 0, fill, sub)
        cf = np.where(bad, p.max(-1), cf)
        g = np.where(done[:, None], g, new)
        done = valid(g, puz)
    L = len(model.enc.layers)
    return (g, np.mean(shares, 0) if shares else np.ones(L),
            np.mean(moves, 0) if moves else np.zeros((L, len(TAUS))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/sudoku_small")
    ap.add_argument("--clues", type=int, default=30)
    ap.add_argument("--puzzles", type=int, default=200)
    ap.add_argument("--depth", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    ck = torch.load(Path(args.run) / "model.pt", map_location=device)
    model = Solver(**SIZES[ck["size"]]).to(device).eval()
    model.load_state_dict(ck["model"])

    rng = np.random.default_rng(args.seed + 7)
    base = pool("runs/sudoku_pool_eval.npy", 1000, seed=2)
    sol = solutions(2048, rng, base)
    puz = puzzles(sol, args.clues, rng)
    gi, ci, _ = solve(model, puz, device, max(1, math.ceil((81 - args.clues) / 10)), 0, rng)
    fail = np.nonzero(~valid(gi, puz))[0][:args.puzzles]
    puz, gi, ci = puz[fail], gi[fail], ci[fail]
    print(f"{ck['size']}: {len(fail)} puzzles that greedy iterative fails; randomized repair <= {args.depth} rounds\n")
    res = {}
    for mode in ("full", "stale"):
        r = np.random.default_rng(args.seed + 11)                 # same random stream for both modes
        g, share, moved = repair_cached(model, puz, gi, ci, device, args.depth, 0.1, r, 0.7, mode)
        res[mode] = {"solved": float(valid(g, puz).mean()), "compute_share": float(np.mean(share)),
                     "per_layer_share": [float(v) for v in share], "moved": moved.tolist()}
        print(f"{mode:>5}: solved {res[mode]['solved']:.3f}   compute share {np.mean(share):.3f}   "
              f"per layer " + " ".join(f"{v:.2f}" for v in share), flush=True)
        if mode == "full":
            print("       exact change between rounds: share of positions whose layer input moved by > tau")
            print(f"       {'layer':>5} " + " ".join(f"{'>' + str(t):>7}" for t in TAUS))
            for i, row in enumerate(moved):
                print(f"       {i:>5} " + " ".join(f"{v:>7.2f}" for v in row))
    out = Path(args.run) / "incremental.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
