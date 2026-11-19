"""Cascade: a tiny (wireable) model handles the decisions it is confident about, a bigger model the rest.

  python cascade.py --tiny runs/sudoku_t64x2_tern --big runs/sudoku_small

The FPGA picture: the tiny model is wired into logic (~microseconds per pass), the big one is read from on-chip
RAM (TerEffic-style, ~0.6 ms per pass on a KV260-class board). Each pass, the tiny model runs first; if its
confidence on the cells it is about to fill is below c, that puzzle's pass "escalates" to the big model.
Same solve + randomized repair loop as sudoku.py (repair <= 100 rounds, temperature 0.7, 30 clues).

Reports per threshold c: solved, passes per puzzle, escalation rate (share of passes that needed the big model),
and an ESTIMATED time per puzzle from assumed pass times (labelled; Vivado replaces them).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from sudoku import conflicts, load_solver, params, pool, probs, puzzles, solutions, valid


def cascade_probs(tiny, big, x, device, c, cells):
    """x: (B, 81) grids with blanks. cells: (B, 81) bool, the cells this pass will fill.
    Returns probs (B, 81, 9) and a bool (B,) escalation mask."""
    if c > 1:
        return probs(big, x, device), np.ones(len(x), dtype=bool)
    p = probs(tiny, x, device)
    if c <= 0:
        return p, np.zeros(len(x), dtype=bool)
    conf = np.where(cells, p.max(-1), 1.0)
    esc = conf.min(1) < c
    if esc.any():
        p[esc] = probs(big, x[esc], device)
    return p, esc


def pick_cells(p, sub, k):
    top = np.where(sub == 0, p.max(-1), -1.0)
    order = np.argsort(-top, 1)[:, :k]
    cells = np.zeros_like(sub, dtype=bool)
    np.put_along_axis(cells, order, True, 1)
    return cells & (sub == 0)


def run(tiny, big, puz, device, c, per_pass, depth, frac, temp, rng, big_picks=False):
    B = len(puz)
    g = puz.copy()
    cf = np.where(puz > 0, 1.0, 0.0)
    passes = np.zeros(B, dtype=np.int64)
    escs = np.zeros(B, dtype=np.int64)
    # iterative solve: fill the per_pass most confident blanks (confidence from the tiny model's view)
    while (g == 0).any():
        todo = np.nonzero((g == 0).any(1))[0]
        sub = g[todo]
        pt = probs(big if c > 1 else tiny, sub, device)   # big-only: the big model also picks the cells
        top = np.where(sub == 0, pt.max(-1), -1.0)
        k = min(per_pass, 81)
        order = np.argsort(-top, 1)[:, :k]
        cells = np.zeros_like(sub, dtype=bool)
        np.put_along_axis(cells, order, True, 1)
        cells &= sub == 0
        if c > 1:
            p, esc = pt, np.ones(len(sub), dtype=bool)
        elif c > 0:
            p, esc = cascade_probs(tiny, big, sub, device, c, cells)
        else:
            p, esc = pt, np.zeros(len(sub), dtype=bool)
        if big_picks and c <= 1 and esc.any():          # escalated rows: the big model also chooses the cells
            cells[esc] = pick_cells(p[esc], sub[esc], min(per_pass, 81))
        d = p.argmax(-1) + 1
        sub = np.where(cells, d, sub)
        cf[todo] = np.where(cells, p.max(-1), cf[todo])
        g[todo] = sub
        passes[todo] += 1
        escs[todo] += esc
    # randomized repair
    done = valid(g, puz)
    for _ in range(depth):
        todo = np.nonzero(~done)[0]
        if len(todo) == 0:
            break
        sub, sp, scf = g[todo].copy(), puz[todo], cf[todo]
        bad = conflicts(sub) & (sp == 0)
        free = sp == 0
        n_low = (free.sum(1) * frac).astype(int)
        for j in range(len(todo)):
            o = np.argsort(np.where(free[j], scf[j], 2.0))
            bad[j, o[:n_low[j]]] = True
        sub[bad] = 0
        p, esc = cascade_probs(tiny, big, sub, device, c, bad)
        q = p ** (1 / temp)
        q /= q.sum(-1, keepdims=True)
        u = rng.random(q.shape[:2])[..., None]
        fill = np.minimum((q.cumsum(-1) < u).sum(-1), 8) + 1
        sub = np.where(sub == 0, fill, sub)
        g[todo], cf[todo] = sub, np.where(bad, p.max(-1), scf)
        passes[todo] += 1
        escs[todo] += esc
        done = valid(g, puz)
    return done, passes, escs


def run_checker_gate(tiny, big, puz, device, per_pass, depth, frac, temp, rng):
    """Checker-gated cascade: the tiny model proposes each pass; the rule checker looks at the cells it just
    filled; if any of them is in a rule conflict, that puzzle's pass is redone by the big model, which also
    chooses its own cells. No confidence threshold anywhere."""
    B = len(puz)
    g = puz.copy()
    cf = np.where(puz > 0, 1.0, 0.0)
    passes = np.zeros(B, dtype=np.int64)
    escs = np.zeros(B, dtype=np.int64)
    k = min(per_pass, 81)
    while (g == 0).any():
        todo = np.nonzero((g == 0).any(1))[0]
        sub = g[todo]
        pt = probs(tiny, sub, device)
        cells = pick_cells(pt, sub, k)
        prop = np.where(cells, pt.argmax(-1) + 1, sub)
        esc = (conflicts(prop) & cells).any(1)
        p, new = pt, prop
        if esc.any():
            pb = probs(big, sub[esc], device)
            cb = pick_cells(pb, sub[esc], k)
            cells[esc] = cb
            new = prop.copy()
            new[esc] = np.where(cb, pb.argmax(-1) + 1, sub[esc])
            p = pt.copy()
            p[esc] = pb
        cf[todo] = np.where(cells, p.max(-1), cf[todo])
        g[todo] = new
        passes[todo] += 1
        escs[todo] += esc
    done = valid(g, puz)
    for _ in range(depth):
        todo = np.nonzero(~done)[0]
        if len(todo) == 0:
            break
        sub, sp, scf = g[todo].copy(), puz[todo], cf[todo]
        bad = conflicts(sub) & (sp == 0)
        free = sp == 0
        n_low = (free.sum(1) * frac).astype(int)
        for j in range(len(todo)):
            o = np.argsort(np.where(free[j], scf[j], 2.0))
            bad[j, o[:n_low[j]]] = True
        sub[bad] = 0

        def fill(p):
            q = p ** (1 / temp)
            q /= q.sum(-1, keepdims=True)
            u = rng.random(q.shape[:2])[..., None]
            return np.where(sub_ == 0, np.minimum((q.cumsum(-1) < u).sum(-1), 8) + 1, sub_)

        sub_ = sub
        pt = probs(tiny, sub, device)
        new = fill(pt)
        esc = (conflicts(new) & bad).any(1)
        p = pt
        if esc.any():
            pb = probs(big, sub[esc], device)
            p = pt.copy()
            p[esc] = pb
            sub_ = sub[esc]
            new[esc] = fill(pb)
        g[todo], cf[todo] = new, np.where(bad, p.max(-1), scf)
        passes[todo] += 1
        escs[todo] += esc
        done = valid(g, puz)
    return done, passes, escs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiny", required=True)
    ap.add_argument("--big", default="runs/sudoku_small")
    ap.add_argument("--puzzles", type=int, default=1000)
    ap.add_argument("--clues", type=int, default=30)
    ap.add_argument("--passes", type=int, default=10)
    ap.add_argument("--depth", type=int, default=100)
    ap.add_argument("--thresholds", default="0.5,0.7,0.8,0.9,0.95,0.99")
    ap.add_argument("--t-wired-us", type=float, default=1.0, help="ASSUMED tiny-model pass time, wired logic")
    ap.add_argument("--t-bram-us", type=float, default=600.0, help="ASSUMED big-model pass time, on-chip RAM (KV260)")
    ap.add_argument("--big-picks", action="store_true", help="confidence gate: escalated passes let the big model pick cells")
    ap.add_argument("--gate", choices=["confidence", "checker", "puzzle"], default="confidence")
    ap.add_argument("--tiny-depth", default="10,25,50,100", help="puzzle gate: repair rounds the tiny model gets")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    tiny, ckt = load_solver(args.tiny, device)
    big, ckb = load_solver(args.big, device)
    rng = np.random.default_rng(args.seed + 1000)              # same puzzles as sudoku.py eval
    base = pool("runs/sudoku_pool_eval.npy", max(args.puzzles, 1000), seed=2)
    puz = puzzles(solutions(args.puzzles, rng, base), args.clues, rng)
    per_pass = max(1, math.ceil((81 - args.clues) / args.passes))
    nz = ckt.get("nonzero_weights")
    print(f"tiny {ckt['size']}{' ternary' if ckt.get('ternary') else ''}: {params(tiny):,} params"
          + (f", {nz:,} nonzero ternary weights" if nz else "") + f"   big {ckb['size']}: {params(big):,} params")
    print(f"{args.puzzles} puzzles, {args.clues} clues, repair <= {args.depth}. Time estimate assumes "
          f"{args.t_wired_us:g} us wired pass, {args.t_bram_us:g} us RAM pass (NOT measured)\n")
    print(f"{'policy':>12} {'solved':>7} {'passes':>7} {'escalated':>10} {'est. us/puzzle':>15}")
    res = {"tiny": args.tiny, "big": args.big, "rows": []}
    if args.gate == "puzzle":
        # puzzle-level cascade: the tiny model solves + repairs alone for up to D rounds; the complete Sudoku checker
        # (valid grid) decides; unsolved puzzles go to the big model FROM THE ORIGINAL PUZZLE (tiny's grid discarded).
        rb = np.random.default_rng(args.seed + 5)
        dbig, pbig, _ = run(tiny, big, puz, device, 2.0, per_pass, args.depth, 0.1, 0.7, rb)
        print(f"{'tiny depth':>10} {'solved':>7} {'tiny solved':>12} {'tiny passes':>12} {'big passes':>11} "
              f"{'big passes saved':>17}")
        print(f"{'big only':>10} {dbig.mean():>7.3f} {'-':>12} {0:>12.1f} {pbig.mean():>11.1f} {'-':>17}")
        res = {"tiny": args.tiny, "big": args.big, "gate": "puzzle", "big_only": {"solved": float(dbig.mean()),
               "big_passes": float(pbig.mean())}, "rows": []}
        for D in [int(x) for x in args.tiny_depth.split(",")]:
            rt = np.random.default_rng(args.seed + 5)
            dt, pt, _ = run(tiny, big, puz, device, 0.0, per_pass, D, 0.1, 0.7, rt)
            rest = np.nonzero(~dt)[0]
            rb2 = np.random.default_rng(args.seed + 6)
            db, pb, _ = run(tiny, big, puz[rest], device, 2.0, per_pass, args.depth, 0.1, 0.7, rb2) if len(rest) \
                else (np.zeros(0, bool), np.zeros(0), None)
            solved = (dt.sum() + db.sum()) / len(puz)
            big_pp = pb.sum() / len(puz)
            row = {"tiny_depth": D, "solved": float(solved), "tiny_solved": float(dt.mean()),
                   "tiny_passes": float(pt.mean()), "big_passes": float(big_pp),
                   "big_passes_saved": float(1 - big_pp / pbig.mean())}
            res["rows"].append(row)
            print(f"{D:>10} {solved:>7.3f} {dt.mean():>12.3f} {pt.mean():>12.1f} {big_pp:>11.1f} "
                  f"{row['big_passes_saved']:>16.1%}", flush=True)
        out = Path(args.tiny) / "cascade_puzzle.json"
        out.write_text(json.dumps(res, indent=2))
        print(f"\nsaved {out}")
        return
    if args.gate == "checker":
        pols = [("tiny only", 0.0), ("checker gate", 0.5), ("big only", 2.0)]
    else:
        pols = [("tiny only", 0.0)] + [(f"c={c:g}", c) for c in map(float, args.thresholds.split(","))] + [("big only", 2.0)]
    for name, c in pols:
        r = np.random.default_rng(args.seed + 5)
        if name == "checker gate":
            done, passes, escs = run_checker_gate(tiny, big, puz, device, per_pass, args.depth, 0.1, 0.7, r)
        else:
            done, passes, escs = run(tiny, big, puz, device, c, per_pass, args.depth, 0.1, 0.7, r, args.big_picks)
        rate = escs.sum() / passes.sum()
        if c > 1:
            est = passes.mean() * args.t_bram_us
        else:
            est = passes.mean() * args.t_wired_us + escs.mean() * args.t_bram_us
        res["rows"].append({"policy": name, "c": c, "solved": float(done.mean()), "passes": float(passes.mean()),
                            "escalation_rate": float(rate), "est_us": float(est)})
        print(f"{name:>12} {done.mean():>7.3f} {passes.mean():>7.1f} {rate:>10.3f} {est:>15.0f}", flush=True)
    out = Path(args.tiny) / f"cascade_{args.gate}{'_bigpicks' if args.big_picks else ''}.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
