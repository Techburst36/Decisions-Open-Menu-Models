"""Experiment 03, stage A: programming by example (PBE) over a small typed list DSL.

A task is a hidden program (1-5 list->list ops, optionally ending in a list->int reducer). The model sees 5
input/output examples (the VISIBLE tests) and writes the program token by token. Success means the program
also matches 10 HIDDEN tests. Two checker tiers come for free:
  visible tier: run the candidate on the 5 examples (fast, incomplete: can accept a wrong program)
  hidden tier:  the 10 held-out tests (slow oracle; used only for scoring, never for selection)

Same question as 02 (C4), on a task with structure (programs) instead of grids or digits:
  none   greedy, sample+vote (vote by program text): no checker
  select sample N, keep the first that passes the visible tests (C4a)
  refine repair: cut the program at a random point, resample the rest, keep it if it passes at least as many
         visible tests (C4b, hill-climbing on the visible checker)
Compute unit: one program decode by the small model; the large model costs params_large / params_small.

  python pbe.py train --size small
  python pbe.py train --size large --lr 2e-4
  python pbe.py eval --runs runs/pbe_small runs/pbe_large
"""
import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------- DSL

LO, HI = -64, 64                      # all values saturate to this range (part of the DSL's semantics)


def clamp(v):
    return max(LO, min(HI, v))


LIST_OPS = {
    "sort": sorted,
    "reverse": lambda xs: xs[::-1],
    "inc": lambda xs: [x + 1 for x in xs],
    "dec": lambda xs: [x - 1 for x in xs],
    "double": lambda xs: [2 * x for x in xs],
    "neg": lambda xs: [-x for x in xs],
    "square": lambda xs: [x * x for x in xs],
    "abs": lambda xs: [abs(x) for x in xs],
    "half": lambda xs: [x // 2 for x in xs],
    "keep_pos": lambda xs: [x for x in xs if x > 0],
    "keep_neg": lambda xs: [x for x in xs if x < 0],
    "keep_even": lambda xs: [x for x in xs if x % 2 == 0],
    "keep_odd": lambda xs: [x for x in xs if x % 2 != 0],
    "drop1": lambda xs: xs[1:],
    "take3": lambda xs: xs[:3],
    "cumsum": lambda xs: [sum(xs[:i + 1]) for i in range(len(xs))],
}
REDUCERS = {
    "sum": sum,
    "max": lambda xs: max(xs) if xs else 0,
    "min": lambda xs: min(xs) if xs else 0,
    "len": len,
    "head": lambda xs: xs[0] if xs else 0,
    "last": lambda xs: xs[-1] if xs else 0,
    "count_pos": lambda xs: sum(x > 0 for x in xs),
}
OPS = list(LIST_OPS) + list(REDUCERS)
N_LIST = len(LIST_OPS)


def run(prog, xs):
    """prog: list of op indices. Returns a list or an int."""
    for o in prog:
        name = OPS[o]
        if o < N_LIST:
            xs = [clamp(v) for v in LIST_OPS[name](xs)]
        else:
            return clamp(REDUCERS[name](xs))
    return xs


# ----------------------------------------------------------------- tokens

N_EX, N_HIDDEN, MAX_LEN, MAX_OPS = 5, 10, 8, 5
V0 = 0                                          # value tokens 0..128 for -64..64
PAD, ARROW, INT, SEP, PROG, END = range(129, 135)
OP0 = 135                                        # op tokens
VOCAB = OP0 + len(OPS)
PREFIX = N_EX * (MAX_LEN + 1 + 1 + MAX_LEN + 1)  # in, ->, [INT], out, | per example (upper bound)
PROG_STEPS = MAX_OPS + 2                         # ops, optional reducer, END
SEQ = PREFIX + 1 + PROG_STEPS


def vtok(v):
    return V0 + v - LO


def encode_examples(ins, outs):
    t = []
    for xs, y in zip(ins, outs):
        t += [vtok(v) for v in xs] + [ARROW]
        t += [INT, vtok(y)] if isinstance(y, int) else [vtok(v) for v in y]
        t += [SEP]
    return [PAD] * (PREFIX - len(t)) + t + [PROG]   # left-padded so the program always starts at column PREFIX+1


def random_inputs(rng, n):
    return [[int(v) for v in rng.integers(-9, 10, size=rng.integers(3, MAX_LEN + 1))] for _ in range(n)]


def random_program(rng, min_ops, max_ops):
    k = int(rng.integers(min_ops, max_ops + 1))
    prog = [int(o) for o in rng.integers(0, N_LIST, size=k)]
    if rng.random() < 0.4:
        prog.append(int(rng.integers(N_LIST, len(OPS))))
    return prog


def make_task(rng, min_ops, max_ops, banned=()):
    """A program plus visible and hidden tests. Rejects degenerate tasks (constant output, identity,
    outputs too long to encode) and banned program texts (the eval set, kept out of training)."""
    while True:
        prog = random_program(rng, min_ops, max_ops)
        if tuple(prog) in banned:
            continue
        ins = random_inputs(rng, N_EX + N_HIDDEN)
        outs = [run(prog, xs) for xs in ins]
        if any(isinstance(y, list) and len(y) > MAX_LEN for y in outs):
            continue
        if len({str(y) for y in outs}) < 3 or all(y == xs for y, xs in zip(outs, ins)):
            continue
        return {"prog": prog, "ins": ins, "outs": outs}


def passes(prog, task, which):
    """Number of tests passed. which: 'visible' (first N_EX) or 'hidden' (the rest)."""
    sl = slice(0, N_EX) if which == "visible" else slice(N_EX, None)
    return sum(run(prog, xs) == y for xs, y in zip(task["ins"][sl], task["outs"][sl]))


def prog_tokens(prog):
    t = [OP0 + o for o in prog] + [END]
    return t + [PAD] * (PROG_STEPS - len(t))


def batch_tensors(tasks, device):
    x = [encode_examples(t["ins"][:N_EX], t["outs"][:N_EX]) + prog_tokens(t["prog"]) for t in tasks]
    return torch.tensor(x, device=device)


# ----------------------------------------------------------------- model

SIZES = {"small": dict(d=256, layers=6, heads=8), "large": dict(d=512, layers=8, heads=8),
         "tiny": dict(d=64, layers=2, heads=4)}


class Coder(nn.Module):
    """Decoder-only transformer over [examples | PROG | program tokens]."""

    def __init__(self, d, layers, heads):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(SEQ, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        self.register_buffer("causal", torch.triu(torch.full((SEQ, SEQ), float("-inf")), 1))
        nn.init.normal_(self.tok.weight, std=0.02)    # tied output: default std 1 gives huge initial logits
        nn.init.normal_(self.pos.weight, std=0.02)

    def forward(self, x):
        T = x.shape[1]
        h = self.tok(x) + self.pos(torch.arange(T, device=x.device))
        h = self.enc(h, mask=self.causal[:T, :T], is_causal=True)
        return self.ln(h) @ self.tok.weight.T


def params(m):
    return sum(p.numel() for p in m.parameters())


def amp(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)


def type_mask(prev, step):
    """Allowed next tokens given the previous program token (exact typing; no wrong-type program is ever produced).
    prev: (B,) previous token (PROG at step 0). Returns a bool mask (B, VOCAB)."""
    B = prev.shape[0]
    m = torch.zeros(B, VOCAB, dtype=torch.bool, device=prev.device)
    done = (prev == END) | (prev == PAD)
    reduced = (prev >= OP0 + N_LIST) & (prev < OP0 + len(OPS))
    m[:, OP0:OP0 + N_LIST] = step < MAX_OPS          # list ops so far == step (a reducer ends the program)
    m[:, OP0 + N_LIST:OP0 + len(OPS)] = step > 0
    m[:, END] = step > 0
    m[reduced] = False
    m[reduced, END] = True                           # after a reducer (int result) only END type-checks
    m[done] = False
    m[done, PAD] = True                              # finished sequences emit padding
    return m


@torch.no_grad()
def decode(model, prefixes, device, temp, prog_prefix=None, bs=4096):
    """Generate programs. prefixes: (N, PREFIX+1) long tensor. prog_prefix: optional list of token lists to
    force at the start (for repair). Returns a list of op-index lists."""
    out = []
    for i in range(0, len(prefixes), bs):
        seq = prefixes[i:i + bs].to(device)
        forced = prog_prefix[i:i + bs] if prog_prefix is not None else None
        for step in range(PROG_STEPS):
            with amp(device):
                lg = model(seq)[:, -1].float()
            lg = lg.masked_fill(~type_mask(seq[:, -1], step), float("-inf"))
            if temp > 0:
                nxt = torch.multinomial(F.softmax(lg / temp, -1), 1)[:, 0]
            else:
                nxt = lg.argmax(-1)
            if forced is not None:
                f = torch.tensor([p[step] if step < len(p) else -1 for p in forced], device=device)
                nxt = torch.where(f >= 0, f, nxt)
            seq = torch.cat([seq, nxt[:, None]], 1)
        for row in seq[:, PREFIX + 1:].tolist():
            out.append([t - OP0 for t in row if OP0 <= t < OP0 + len(OPS)])
    return out


# ----------------------------------------------------------------- data sets

def eval_set(n, seed, min_ops=3, max_ops=5):
    rng = np.random.default_rng(seed)
    return [make_task(rng, min_ops, max_ops) for _ in range(n)]


def train(args):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed + 1)
    banned = {tuple(t["prog"]) for t in eval_set(args.eval_tasks, seed=2)}
    model = Coder(**SIZES[args.size]).to(device)
    n = params(model)
    print(f"{args.size}: {n / 1e6:.2f}M params   device {device}   eval programs banned: {len(banned)}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps))))
    run_dir = Path("runs") / f"pbe_{args.size}{args.tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for step in range(args.steps):
        tasks = [make_task(rng, 1, MAX_OPS, banned) for _ in range(args.batch)]
        x = batch_tensors(tasks, device)
        with amp(device):
            lg = model(x[:, :-1])
        tgt = x[:, 1:].clone()
        tgt[:, :PREFIX] = -100                        # loss on program tokens only
        tgt[tgt == PAD] = -100
        loss = F.cross_entropy(lg.float().reshape(-1, VOCAB), tgt.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == args.steps - 1:
            print(f"step {step:>6}  loss {loss.item():.4f}  ({time.time() - t0:.0f}s)", flush=True)
    torch.save({"model": model.state_dict(), "size": args.size, "params": n, "final_loss": loss.item()},
               run_dir / "model.pt")
    print(f"saved {run_dir / 'model.pt'}", flush=True)


# ----------------------------------------------------------------- eval

def repair(model, tasks, pre, progs, device, rounds, temp, rng):
    """C4b: for tasks whose program fails a visible test, cut at a random op, resample the rest; keep the new
    program if it passes at least as many visible tests. Returns programs and decodes used per task."""
    progs = [list(p) for p in progs]
    score = np.array([passes(p, t, "visible") for p, t in zip(progs, tasks)])
    used = np.zeros(len(tasks), dtype=np.int64)
    for _ in range(rounds):
        todo = np.nonzero(score < N_EX)[0]
        if len(todo) == 0:
            break
        forced = []
        for i in todo:
            p = progs[i]
            cut = int(rng.integers(0, len(p))) if p else 0
            forced.append([OP0 + o for o in p[:cut]])
        new = decode(model, pre[todo], device, temp, forced)
        for j, i in enumerate(todo):
            s = passes(new[j], tasks[i], "visible")
            if s >= score[i]:
                progs[i], score[i] = new[j], s
        used[todo] += 1
    return progs, used


def evaluate(args):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed + 3)
    tasks = eval_set(args.eval_tasks, seed=2)
    pre = torch.tensor([encode_examples(t["ins"][:N_EX], t["outs"][:N_EX]) for t in tasks])
    models = {}
    for r in args.runs:
        ck = torch.load(Path(r) / "model.pt", map_location=device)
        m = Coder(**SIZES[ck["size"]]).to(device)
        m.load_state_dict(ck["model"])
        m.eval()
        models[ck["size"]] = (m, ck["params"], ck.get("final_loss"))
    unit = min(p for _, p, _ in models.values())
    Ns = [int(x) for x in args.samples.split(",")]
    res = {"tasks": len(tasks), "rows": [], "tiers": {}, "final_loss": {k: v[2] for k, v in models.items()}}
    solved = lambda p, t: passes(p, t, "visible") == N_EX and passes(p, t, "hidden") == N_HIDDEN
    print(f"{len(tasks)} eval tasks (3-5 ops), {N_EX} visible + {N_HIDDEN} hidden tests\n")
    print(f"{'model':>6} {'method':>20} {'N':>4} {'compute':>9} {'solved':>8}")
    for name, (m, n, _) in models.items():
        ratio = n / unit
        t0 = time.time()

        def row(method, kind, N, cost, acc):
            res["rows"].append({"model": name, "params": n, "method": method, "kind": kind, "N": N,
                                "compute_small_decodes": cost * ratio, "solved": float(acc)})
            print(f"{name:>6} {method:>20} {N:>4} {cost * ratio:>9.1f} {acc:>8.3f}", flush=True)

        greedy = decode(m, pre, device, 0)
        row("greedy", "none", 1, 1, np.mean([solved(p, t) for p, t in zip(greedy, tasks)]))
        for depth in [int(x) for x in args.repair_depths.split(",")]:
            pr, used = repair(m, tasks, pre, greedy, device, depth, args.temp, rng)
            row(f"repair<={depth}", "refine", 1, 1 + used.mean(), np.mean([solved(p, t) for p, t in zip(pr, tasks)]))
        samples = []
        acc_vis, false_acc, hidden_ceiling = [], [], []
        for i in range(max(Ns)):
            samples.append(decode(m, pre, device, args.temp))
            N = i + 1
            if N not in Ns:
                continue
            vote, pick, ceil, fa = [], [], [], []
            for j, t in enumerate(tasks):
                cand = [s[j] for s in samples]
                vote.append(solved(Counter(map(tuple, cand)).most_common(1)[0][0], t))
                vis = [c for c in cand if passes(c, t, "visible") == N_EX]
                pick.append(bool(vis) and solved(vis[0], t))
                fa.append(bool(vis) and not solved(vis[0], t))
                ceil.append(any(solved(c, t) for c in cand))
            row("sample+vote", "none", N, N, np.mean(vote))
            row("sample+visible-check", "select", N, N, np.mean(pick))
            row("sample+hidden(ceiling)", "ceiling", N, N, np.mean(ceil))
            res["tiers"].setdefault(name, {})[str(N)] = {
                "accepted": float(np.mean([p or f for p, f in zip(pick, fa)])), "false_accept": float(np.mean(fa))}
        print(f"       visible-tier false accepts (passes 5 visible, fails hidden): " +
              "  ".join(f"N={k}: {v['false_accept']:.3f}" for k, v in res["tiers"][name].items()))
        print(f"       ({time.time() - t0:.0f}s)\n", flush=True)

    out = Path(args.runs[0]).parent / "pbe_eval.json"
    out.write_text(json.dumps(res, indent=2))
    names = list(models)
    families = (("no checker (greedy, vote)", {"none"}),
                ("+ refinement on visible tests (C4b)", {"none", "refine"}),
                ("+ selection on visible tests (C4a)", {"none", "refine", "select"}))
    levels = sorted({r["compute_small_decodes"] for r in res["rows"]})
    for title, kinds in families:
        print(f"best solved at <= compute (small-model decodes): {title}")
        print(f"{'compute':>9} " + " ".join(f"{n:>8}" for n in names))
        for c in levels:
            best = [max([r["solved"] for r in res["rows"] if r["model"] == n and r["kind"] in kinds
                         and r["compute_small_decodes"] <= c + 1e-9], default=float("nan")) for n in names]
            print(f"{c:>9.1f} " + " ".join(f"{b:>8.3f}" for b in best))
        print()
    print(f"saved {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--size", choices=list(SIZES), required=True)
    t.add_argument("--steps", type=int, default=20000)
    t.add_argument("--batch", type=int, default=256)
    t.add_argument("--lr", type=float, default=5e-4)
    t.add_argument("--tag", default="")
    e = sub.add_parser("eval")
    e.add_argument("--runs", nargs="+", required=True)
    e.add_argument("--samples", default="1,2,4,8,16,32,64")
    e.add_argument("--repair-depths", default="5,10,20,50,100")
    e.add_argument("--temp", type=float, default=1.0)
    for p in (t, e):
        p.add_argument("--eval-tasks", type=int, default=1000)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    train(args) if args.cmd == "train" else evaluate(args)


if __name__ == "__main__":
    main()
