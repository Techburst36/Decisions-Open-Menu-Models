"""Latency and branch diversity for Sudoku refinement (plan item 4).

  python latency.py --run runs/sudoku_small

Part 1, latency: wall time of one model pass (= one refinement round) on the GPU at batch 1, 8, 32, 128, 1024,
  model only and model + the CPU-side repair bookkeeping. Reports per-round latency (what a sequential chain
  waits) and per-puzzle-round throughput (what a batch gets). Plus an analytic FPGA estimate from stated
  assumptions (MAC lanes, clock); this is a placeholder for the Vivado number, not a measurement.
Part 2, branch diversity: for puzzles where greedy iterative solving fails, run N randomized repairs from the
  same start and count distinct end grids and how many of the N succeed. If N branches collapse to a few
  outcomes, parallel branches are worth little and sequential depth is what matters (and vice versa).
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from sudoku import SIZES, Solver, amp, conflicts, pool, probs, puzzles, repair, solutions, solve, valid


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def time_pass(model, x, device, reps):
    xt = torch.tensor(x, device=device)
    for _ in range(3):                                   # warm-up
        with amp(device):
            model(xt)
    sync(device)
    t0 = time.perf_counter()
    for _ in range(reps):
        with amp(device):
            model(xt)
    sync(device)
    return (time.perf_counter() - t0) / reps


@torch.no_grad()
def time_pass_graphed(model, x, device, reps):
    """Same pass, captured once as a CUDA graph and replayed: removes Python and kernel-launch overhead,
    which is what dominates batch-1 latency. This is the tuned GPU number (fair baseline for an FPGA)."""
    if device.type != "cuda":
        return float("nan")
    static_x = torch.tensor(x, device=device)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):                               # warm-up on a side stream, required before capture
            with amp(device):
                model(static_x)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        with amp(device):
            static_out = model(static_x)
    for _ in range(3):
        graph.replay()
    sync(device)
    t0 = time.perf_counter()
    for _ in range(reps):
        graph.replay()
    sync(device)
    return (time.perf_counter() - t0) / reps


def time_round(model, puz, grid, conf, device, reps, rng):
    """One full randomized repair round including CPU bookkeeping (conflicts, blanking, sampling)."""
    t0 = time.perf_counter()
    for _ in range(reps):
        repair(model, puz, grid, conf, device, 1, 0.1, rng, 0.7)
    sync(device)
    return (time.perf_counter() - t0) / reps


def macs_per_pass(d, layers):
    """Multiply-accumulates for one forward pass over 81 cells (linear layers + attention)."""
    linear = layers * (4 * d * d + 8 * d * d)            # qkvo + MLP (4d hidden, two matrices)
    attn = layers * 2 * 81 * d                           # QK^T and AV per token
    return 81 * (linear + attn) + 81 * d * 9


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/sudoku_small")
    ap.add_argument("--clues", type=int, default=30)
    ap.add_argument("--batches", default="1,8,32,128,1024")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--branch-puzzles", type=int, default=200, help="failed puzzles to branch from")
    ap.add_argument("--branches", type=int, default=16)
    ap.add_argument("--depth", type=int, default=100)
    ap.add_argument("--lanes", type=int, default=2048, help="ASSUMED ternary MAC lanes on the FPGA")
    ap.add_argument("--mhz", type=float, default=200.0, help="ASSUMED FPGA clock")
    ap.add_argument("--latency-only", action="store_true", help="skip the branch-diversity part")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    rng = np.random.default_rng(args.seed + 7)
    ck = torch.load(Path(args.run) / "model.pt", map_location=device)
    cfg = SIZES[ck["size"]]
    model = Solver(**cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    name = torch.cuda.get_device_name() if device.type == "cuda" else "cpu"
    print(f"{ck['size']}: {ck['params'] / 1e6:.2f}M params on {name}\n")

    base = pool("runs/sudoku_pool_eval.npy", 1000, seed=2)
    sol = solutions(2048, rng, base)
    puz = puzzles(sol, args.clues, rng)
    g, cf, _ = solve(model, puz, device, 81, 0, rng)    # a filled starting grid for round timing

    # ---------------------------------------------------------------- part 1: latency
    res = {"model": ck["size"], "params": ck["params"], "gpu": name, "latency": [], "branches": {}}
    print(f"{'batch':>6} {'pass ms':>9} {'graphed ms':>11} {'round ms':>9} {'us / puzzle-round':>18}")
    for b in [int(x) for x in args.batches.split(",")]:
        x = puz[:b]
        tp = time_pass(model, x, device, args.reps)
        try:
            tg = time_pass_graphed(model, x, device, args.reps)
        except Exception as ex:                          # graph capture can fail on some setups; report, don't die
            print(f"  (CUDA graph capture failed at batch {b}: {type(ex).__name__}: {ex})")
            tg = float("nan")
        tr = time_round(model, puz[:b], g[:b], cf[:b], device, max(5, args.reps // 5), rng)
        res["latency"].append({"batch": b, "pass_s": tp, "graphed_pass_s": tg, "round_s": tr})
        print(f"{b:>6} {tp * 1e3:>9.3f} {tg * 1e3:>11.3f} {tr * 1e3:>9.3f} {tr / b * 1e6:>18.1f}")

    macs = macs_per_pass(cfg["d"], cfg["layers"])
    fpga = macs / (args.lanes * args.mhz * 1e6)
    gpu1 = res["latency"][0]["round_s"]
    res["fpga_estimate"] = {"macs": macs, "lanes": args.lanes, "mhz": args.mhz, "pass_s": fpga}
    print(f"\nFPGA ESTIMATE (assumptions, not measured): {macs / 1e6:.0f}M MACs/pass, {args.lanes} lanes "
          f"@ {args.mhz:.0f} MHz -> {fpga * 1e3:.3f} ms/pass")
    print(f"GPU batch-1 round / FPGA estimate = {gpu1 / fpga:.1f}x   (pre-registered line: >= 10x)")
    g1 = res["latency"][0]["graphed_pass_s"]
    print(f"tuned GPU batch-1 graphed pass / FPGA estimate = {g1 / fpga:.1f}x   (pass vs pass; the comparison "
          f"that will be used against the Vivado number)")

    if args.latency_only:
        out = Path(args.run) / "latency_tuned.json"
        out.write_text(json.dumps(res, indent=2))
        print(f"\nsaved {out}")
        return

    # ---------------------------------------------------------------- part 2: branch diversity
    gi, ci, _ = solve(model, puz, device, max(1, math.ceil((81 - args.clues) / 10)), 0, rng)
    fail = np.nonzero(~valid(gi, puz))[0][:args.branch_puzzles]
    print(f"\nbranch diversity: {len(fail)} puzzles that greedy iterative fails, "
          f"{args.branches} randomized repairs each (<= {args.depth} rounds)")
    ends, oks = [], []
    for k in range(args.branches):
        gr, _ = repair(model, puz[fail], gi[fail], ci[fail], device, args.depth, 0.1, rng, 0.7)
        ends.append(gr)
        oks.append(valid(gr, puz[fail]))
    ends, oks = np.stack(ends, 1), np.stack(oks, 1)             # (P, N, 81), (P, N)
    distinct = np.array([len({tuple(e) for e in ends[i]}) for i in range(len(fail))])
    n_ok = oks.sum(1)
    one = oks[:, 0].mean()
    anyk = {n: oks[:, :n].any(1).mean() for n in (1, 2, 4, 8, args.branches) if n <= args.branches}
    res["branches"] = {"puzzles": int(len(fail)), "N": args.branches, "depth": args.depth,
                       "distinct_mean": float(distinct.mean()), "success_per_branch": float(oks.mean()),
                       "any_of_n": {str(k): float(v) for k, v in anyk.items()},
                       "all_or_nothing_share": float(((n_ok == 0) | (n_ok == args.branches)).mean())}
    print(f"  distinct end grids per puzzle: mean {distinct.mean():.1f} of {args.branches}")
    print(f"  success per single branch: {oks.mean():.3f}   " +
          "   ".join(f"any of {n}: {v:.3f}" for n, v in anyk.items()))
    print(f"  puzzles where branches all agree on success/failure: {res['branches']['all_or_nothing_share']:.3f}")
    print(f"  (independent branches would give any-of-{args.branches} = {1 - (1 - oks.mean()) ** args.branches:.3f})")

    out = Path(args.run) / "latency.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
