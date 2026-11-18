#!/usr/bin/env python3
"""Experiment 02b (claim C4, size half): multi-digit multiplication.

Sudoku is search-bound (5x params bought ~2 points), so it can't say whether extra decisions
substitute for parameters. Multiplication is the classic task where bigger models really are
better. An exact checker would just recompute the product and bypass the model, so methods are
grouped by what they may know:

  no checker     one-shot, iterative (one digit per pass), sample + vote, self-repair
                 (re-mask the least confident digits and refill, stop when nothing changes)
  weak checker   remainder checks (casting out nines, mod 11, mod 7): cheap, catch most wrong
                 answers, never reveal the right one.
                 sample + modcheck (vote among samples that pass), rand-repair + modcheck

Numbers are written least-significant digit first. The model sees  a * b = c  with c's digits
masked, and predicts every masked digit in one pass (so it can fill, refill and repair).

  python arith.py train --size small --digits 5
  python arith.py train --size large --digits 5
  python arith.py eval --runs runs/arith5_small runs/arith5_large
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

SIZES = {"small": dict(d=256, layers=6, heads=8), "large": dict(d=512, layers=8, heads=8),
         "tiny": dict(d=64, layers=2, heads=4)}
MASK, TIMES, EQ = 10, 11, 12
MODS = (9, 11, 7)


def log(*a):
    print(*a, flush=True)


def amp(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)


def digits_of(x, n):
    """(N,) ints -> (N, n) digits, least significant first."""
    return np.stack([(x // 10 ** i) % 10 for i in range(n)], 1)


def value(d):
    return (d * (10 ** np.arange(d.shape[1]))).sum(1)


def problems(n, digits, rng):
    a = rng.integers(0, 10 ** digits, size=n, dtype=np.int64)
    b = rng.integers(0, 10 ** digits, size=n, dtype=np.int64)
    return a, b


def layout(a, b, digits):
    """Token rows: a-digits * b-digits = [product slots]. Returns tokens and product slice."""
    n = len(a)
    toks = np.concatenate([digits_of(a, digits), np.full((n, 1), TIMES), digits_of(b, digits),
                           np.full((n, 1), EQ), np.full((n, 2 * digits), MASK)], 1)
    start = 2 * digits + 2
    return toks, slice(start, start + 2 * digits)


def modcheck(a, b, c):
    ok = np.ones(len(a), dtype=bool)
    for m in MODS:
        ok &= (c % m) == ((a % m) * (b % m)) % m
    return ok


class Net(nn.Module):
    def __init__(self, d, layers, heads, length):
        super().__init__()
        self.tok = nn.Embedding(13, d)
        self.pos = nn.Embedding(length, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, 10)

    def forward(self, x):
        h = self.tok(x) + self.pos(torch.arange(x.shape[1], device=x.device))
        return self.out(self.ln(self.enc(h)))


def params(m):
    return sum(p.numel() for p in m.parameters())


# ----------------------------------------------------------------- train

def train(args):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    D = args.digits
    model = Net(**SIZES[args.size], length=4 * D + 2).to(device)
    n = params(model)
    log(f"{args.size}: {n / 1e6:.2f}M params, {D}-digit x {D}-digit   device {device}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps))))
    run = Path("runs") / f"arith{D}_{args.size}{args.tag}"
    run.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for step in range(args.steps):
        a, b = problems(args.batch, D, rng)
        toks, sl = layout(a, b, D)
        prod = digits_of(a * b, 2 * D)
        # reveal a random subset of product digits so the model learns to fill and to repair
        hide = rng.random((args.batch, 2 * D)) < rng.random((args.batch, 1))
        hide[np.arange(args.batch), rng.integers(0, 2 * D, args.batch)] = True
        toks[:, sl] = np.where(hide, MASK, prod)
        x = torch.tensor(toks, device=device)
        y = torch.tensor(prod, device=device)
        m = torch.tensor(hide, device=device)
        with amp(device):
            lg = model(x)[:, sl]
        loss = F.cross_entropy(lg.float()[m], y[m])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0:
            log(f"step {step:>6}  loss {loss.item():.4f}  ({time.time() - t0:.0f}s)")
    torch.save({"model": model.state_dict(), "size": args.size, "params": n, "digits": D}, run / "model.pt")
    log(f"saved {run / 'model.pt'}")


# ----------------------------------------------------------------- decoding

@torch.no_grad()
def probs(model, toks, sl, device, bs=4096):
    out = []
    for i in range(0, len(toks), bs):
        with amp(device):
            out.append(F.softmax(model(torch.tensor(toks[i:i + bs], device=device))[:, sl].float(), -1).cpu().numpy())
    return np.concatenate(out)


def sample_digits(p, temp, rng):
    q = p ** (1 / temp)
    q /= q.sum(-1, keepdims=True)
    u = rng.random(q.shape[:-1])[..., None]
    return np.minimum((q.cumsum(-1) < u).sum(-1), 9)


def solve(model, toks, sl, device, per_pass, temp, rng):
    t = toks.copy()
    L = sl.stop - sl.start
    conf = np.zeros((len(t), L))
    passes = 0
    while (t[:, sl] == MASK).any():
        p = probs(model, t, sl, device)
        passes += 1
        top = p.max(-1)
        top[t[:, sl] != MASK] = -1
        cells = np.argsort(-top, 1)[:, :per_pass]
        pick = sample_digits(p, temp, rng) if temp > 0 else p.argmax(-1)
        rows = np.arange(len(t))[:, None]
        still = t[rows, sl.start + cells] == MASK
        t[rows, sl.start + cells] = np.where(still, pick[rows, cells], t[rows, sl.start + cells])
        conf[rows, cells] = np.where(still, p[rows, cells, pick[rows, cells]], conf[rows, cells])
    return t, conf, passes


def repair(model, a, b, toks, conf, sl, device, rounds, frac, rng, temp=0.0, use_check=False):
    """Re-mask the least confident product digits and refill. Without a checker: stop when nothing
    changes. With the weak checker: stop once the remainder checks pass."""
    t, cf = toks.copy(), conf.copy()
    L = sl.stop - sl.start
    k = max(1, int(round(frac * L)))
    used = np.zeros(len(t), dtype=np.int64)
    active = np.ones(len(t), dtype=bool)
    if use_check:
        active &= ~modcheck(a, b, value(t[:, sl]))
    for _ in range(rounds):
        idx = np.nonzero(active)[0]
        if len(idx) == 0:
            break
        sub = t[idx].copy()
        low = np.argsort(cf[idx], 1)[:, :k]
        rows = np.arange(len(idx))[:, None]
        before = sub[:, sl].copy()
        sub[rows, sl.start + low] = MASK
        p = probs(model, sub, sl, device)
        pick = sample_digits(p, temp, rng) if temp > 0 else p.argmax(-1)
        sub[rows, sl.start + low] = pick[rows, low]
        cf[idx[:, None], low] = p[rows, low, pick[rows, low]]
        t[idx] = sub
        used[idx] += 1
        changed = (sub[:, sl] != before).any(1)
        if use_check:
            active[idx] = ~modcheck(a[idx], b[idx], value(sub[:, sl]))
        else:
            active[idx] = changed
    return t, used


# ----------------------------------------------------------------- eval

def evaluate(args):
    device = torch.device(args.device)
    rng = np.random.default_rng(args.seed + 1000)
    models = {}
    for r in args.runs:
        ck = torch.load(Path(r) / "model.pt", map_location=device)
        D = ck["digits"]
        m = Net(**SIZES[ck["size"]], length=4 * D + 2).to(device)
        m.load_state_dict(ck["model"])
        m.eval()
        models[ck["size"]] = (m, ck["params"])
    a, b = problems(args.problems, D, rng)
    toks, sl = layout(a, b, D)
    truth = a * b
    unit = min(p for _, p in models.values())
    Ns = [int(x) for x in args.samples.split(",")]
    res = {"digits": D, "problems": args.problems, "rows": []}
    log(f"{args.problems} problems, {D}-digit x {D}-digit, one product digit per pass\n")
    log(f"{'model':>6} {'method':>22} {'N':>4} {'compute':>9} {'accuracy':>9}")
    for name, (m, n) in models.items():
        ratio = n / unit
        t0 = time.time()

        def row(method, kind, N, cost, acc):
            res["rows"].append({"model": name, "params": n, "method": method, "kind": kind, "N": N,
                                "compute_small_passes": cost * ratio, "accuracy": float(acc)})
            log(f"{name:>6} {method:>22} {N:>4} {cost * ratio:>9.1f} {acc:>9.3f}")

        g, cf, p0 = solve(m, toks, sl, device, 2 * D, 0, rng)
        row("one-shot", "none", 1, p0, (value(g[:, sl]) == truth).mean())
        g, cf, p1 = solve(m, toks, sl, device, 1, 0, rng)
        row("iterative", "none", 1, p1, (value(g[:, sl]) == truth).mean())
        for depth in [int(x) for x in args.repair_depths.split(",")]:
            gr, used = repair(m, a, b, g, cf, sl, device, depth, args.repair_frac, rng)
            row(f"self-repair<={depth}", "none", 1, p1 + used.mean(), (value(gr[:, sl]) == truth).mean())
            gr, used = repair(m, a, b, g, cf, sl, device, depth, args.repair_frac, rng, args.repair_temp, True)
            row(f"rand-repair+mod<={depth}", "weak", 1, p1 + used.mean(), (value(gr[:, sl]) == truth).mean())
        answers = []
        for i in range(max(Ns)):
            gs, _, ps = solve(m, toks, sl, device, 1, args.temp, rng)
            answers.append(value(gs[:, sl]))
            if i + 1 in Ns:
                N = i + 1
                A = np.stack(answers, 1)
                vote = np.array([Counter(r).most_common(1)[0][0] for r in A])
                ok = np.stack([modcheck(a, b, A[:, j]) for j in range(N)], 1)
                chk = np.array([Counter(A[j][ok[j]] if ok[j].any() else A[j]).most_common(1)[0][0]
                                for j in range(len(A))])
                row("sample+vote", "none", N, N * ps, (vote == truth).mean())
                row("sample+modcheck", "weak", N, N * ps, (chk == truth).mean())
        log(f"       ({time.time() - t0:.0f}s)")
    out = Path(args.runs[0]).parent / f"arith{D}_eval.json"
    out.write_text(json.dumps(res, indent=2))

    names = list(models)
    levels = sorted({r["compute_small_passes"] for r in res["rows"]})
    for title, kinds in (("no checker", {"none"}), ("+ weak remainder checks", {"none", "weak"})):
        log(f"\nbest accuracy at <= compute (small-model passes): {title}")
        log(f"{'compute':>9} " + " ".join(f"{n:>8}" for n in names))
        for c in levels:
            best = [max([r["accuracy"] for r in res["rows"] if r["model"] == n and r["kind"] in kinds
                         and r["compute_small_passes"] <= c + 1e-9], default=float("nan")) for n in names]
            log(f"{c:>9.1f} " + " ".join(f"{b:>8.3f}" for b in best))
    log(f"\nsaved {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--size", choices=list(SIZES), required=True)
    t.add_argument("--digits", type=int, default=5)
    t.add_argument("--steps", type=int, default=20000)
    t.add_argument("--batch", type=int, default=256)
    t.add_argument("--lr", type=float, default=5e-4)
    t.add_argument("--tag", default="")
    e = sub.add_parser("eval")
    e.add_argument("--runs", nargs="+", required=True)
    e.add_argument("--problems", type=int, default=2000)
    e.add_argument("--samples", default="1,4,16,64")
    e.add_argument("--temp", type=float, default=0.5)
    e.add_argument("--repair-depths", default="5,20,100")
    e.add_argument("--repair-frac", type=float, default=0.2)
    e.add_argument("--repair-temp", type=float, default=0.7)
    for p in (t, e):
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    train(args) if args.cmd == "train" else evaluate(args)


if __name__ == "__main__":
    main()
