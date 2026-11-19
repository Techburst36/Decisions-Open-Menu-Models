"""Candidates checking each other: group sampled programs by BEHAVIOUR on fresh unlabeled inputs.

  python agree.py --run runs/pbe_small

For each task: sample N programs; generate R fresh random inputs (same distribution as the task inputs, never
the hidden tests, no outputs known); run every candidate on them; programs with identical outputs form a cluster.
Wrong programs tend to disagree with each other, right ones agree. Selection rules compared at the same N:
  visible-first     first sample passing the 5 visible tests (the stage-A baseline)
  visible+behaviour among samples passing the visible tests, pick from the largest behaviour cluster
  behaviour only    largest behaviour cluster over all samples, no checker at all (vs. text voting, which failed)
Scored on the hidden tests as in pbe.py. Reports false accepts too.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from pbe import N_EX, SIZES, Coder, decode, encode_examples, eval_set, passes, random_inputs, run


def solved(p, t):
    return passes(p, t, "visible") == N_EX and passes(p, t, "hidden") == len(t["ins"]) - N_EX


def signature(prog, inputs):
    return tuple(str(run(prog, xs)) for xs in inputs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/pbe_small")
    ap.add_argument("--samples", default="8,16,32,64")
    ap.add_argument("--fresh", type=int, default=20, help="fresh unlabeled inputs per task")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--eval-tasks", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    ck = torch.load(Path(args.run) / "model.pt", map_location=device)
    m = Coder(**SIZES[ck["size"]]).to(device).eval()
    m.load_state_dict(ck["model"])
    tasks = eval_set(args.eval_tasks, seed=2)
    pre = torch.tensor([encode_examples(t["ins"][:N_EX], t["outs"][:N_EX]) for t in tasks])
    rng = np.random.default_rng(args.seed + 77)
    fresh = [random_inputs(rng, args.fresh) for _ in tasks]
    Ns = [int(x) for x in args.samples.split(",")]
    samples = []
    rows = []
    print(f"{ck['size']}: {len(tasks)} tasks, {args.fresh} fresh unlabeled inputs per task\n")
    print(f"{'N':>4} {'visible-first':>14} {'vis+behaviour':>14} {'behaviour only':>15} {'text vote':>10} "
          f"{'ceiling':>8}   false accepts: vis-first / vis+beh")
    for i in range(max(Ns)):
        samples.append(decode(m, pre, device, args.temp))
        N = i + 1
        if N not in Ns:
            continue
        vf, vb, bo, tv, ce, fa_vf, fa_vb = ([] for _ in range(7))
        for j, t in enumerate(tasks):
            cand = [s[j] for s in samples]
            vis = [c for c in cand if passes(c, t, "visible") == N_EX]
            sig = [signature(c, fresh[j]) for c in cand]
            # visible-first
            pick = vis[0] if vis else None
            vf.append(pick is not None and solved(pick, t))
            fa_vf.append(pick is not None and not solved(pick, t))
            # visible + behaviour: largest cluster among visible-passing candidates
            if vis:
                vsig = Counter(signature(c, fresh[j]) for c in vis)
                best = vsig.most_common(1)[0][0]
                pick = next(c for c in vis if signature(c, fresh[j]) == best)
            else:
                pick = None
            vb.append(pick is not None and solved(pick, t))
            fa_vb.append(pick is not None and not solved(pick, t))
            # behaviour only (no checker)
            best = Counter(sig).most_common(1)[0][0]
            bo.append(solved(cand[sig.index(best)], t))
            tv.append(solved(Counter(map(tuple, cand)).most_common(1)[0][0], t))
            ce.append(any(solved(c, t) for c in cand))
        r = {"N": N, "visible_first": float(np.mean(vf)), "visible_behaviour": float(np.mean(vb)),
             "behaviour_only": float(np.mean(bo)), "text_vote": float(np.mean(tv)), "ceiling": float(np.mean(ce)),
             "false_accept_visible_first": float(np.mean(fa_vf)), "false_accept_visible_behaviour": float(np.mean(fa_vb))}
        rows.append(r)
        print(f"{N:>4} {r['visible_first']:>14.3f} {r['visible_behaviour']:>14.3f} {r['behaviour_only']:>15.3f} "
              f"{r['text_vote']:>10.3f} {r['ceiling']:>8.3f}   {r['false_accept_visible_first']:.3f} / "
              f"{r['false_accept_visible_behaviour']:.3f}", flush=True)
    out = Path(args.run) / "agree.json"
    out.write_text(json.dumps(rows, indent=2))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
