#!/usr/bin/env python3
"""Experiment 02 (claim C4): do many cheap decisions substitute for parameters?  Sudoku.

One "decision" = one forward pass of the model over the 81 cells. A small model (~5M) and a
larger one (~25M, 5x) are trained identically on locally generated puzzles. At test time each
spends extra decisions in three ways:

  sample + vote   solve N times with sampling; answer = the most common full grid (no checker)
  sample + check  solve N times; answer = any grid that passes the Sudoku rules and keeps the
                  clues. The checker never sees the solution (checking is easier than solving).
  repair          solve once, then repeatedly blank the cells that break a rule plus the least
                  confident cells and refill them (refinement with the same model)

Compute is counted in small-model passes: a large-model pass costs (large params / small params).
Accuracy = the answer is a valid completion of the puzzle (rows, columns, boxes, clues).

  python sudoku.py train --size small
  python sudoku.py train --size large
  python sudoku.py eval --runs runs/sudoku_small runs/sudoku_large
"""
import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SIZES = {"small": dict(d=256, layers=6, heads=8), "large": dict(d=512, layers=8, heads=8),
         "tiny": dict(d=64, layers=2, heads=4),
         # tiny-model sweep (what could be wired directly into FPGA logic)
         "t32x1": dict(d=32, layers=1, heads=2), "t32x2": dict(d=32, layers=2, heads=2),
         "t64x1": dict(d=64, layers=1, heads=4), "t64x2": dict(d=64, layers=2, heads=4),
         "t128x2": dict(d=128, layers=2, heads=4),
         # same widths, Mamba-style (bidirectional selective scan, no attention)
         "m32x1": dict(d=32, layers=1, arch="mamba"), "m32x2": dict(d=32, layers=2, arch="mamba"),
         "m64x1": dict(d=64, layers=1, arch="mamba"), "m64x2": dict(d=64, layers=2, arch="mamba"),
         "m128x2": dict(d=128, layers=2, arch="mamba")}
ROW = np.repeat(np.arange(9), 9)
COL = np.tile(np.arange(9), 9)
BOX = (ROW // 3) * 3 + COL // 3


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------- puzzles

def random_grid(r):
    """A random full Sudoku grid by randomized backtracking (r: random.Random)."""
    g = [0] * 81
    rows, cols, boxes = [0] * 9, [0] * 9, [0] * 9
    sys.setrecursionlimit(10000)

    def bt(c):
        if c == 81:
            return True
        ro, co = divmod(c, 9)
        b = (ro // 3) * 3 + co // 3
        used = rows[ro] | cols[co] | boxes[b]
        cand = [d for d in range(1, 10) if not (used >> d) & 1]
        r.shuffle(cand)
        for d in cand:
            m = 1 << d
            g[c] = d
            rows[ro] |= m; cols[co] |= m; boxes[b] |= m
            if bt(c + 1):
                return True
            rows[ro] ^= m; cols[co] ^= m; boxes[b] ^= m
        g[c] = 0
        return False

    bt(0)
    return g


def pool(path, n, seed):
    """Base grids from backtracking, cached. Train and eval use different seeds (different grids)."""
    path = Path(path)
    if path.exists():
        return np.load(path)
    r = random.Random(seed)
    t0 = time.time()
    out = np.array([random_grid(r) for _ in range(n)], dtype=np.int64)
    np.save(path, out)
    log(f"generated {n:,} base grids in {time.time() - t0:.0f}s -> {path}")
    return out


def solutions(n, rng, base):
    """n grids: random base grid + random symmetry (digit relabel, row/col shuffles within bands, transpose)."""
    g = base[rng.integers(0, len(base), size=n)].reshape(n, 9, 9) - 1
    out = np.empty((n, 81), dtype=np.int64)
    for i in range(n):
        x = rng.permutation(9)[g[i]]
        rows = np.concatenate([rng.permutation(3) + 3 * b for b in rng.permutation(3)])
        cols = np.concatenate([rng.permutation(3) + 3 * b for b in rng.permutation(3)])
        x = x[rows][:, cols]
        if rng.random() < 0.5:
            x = x.T
        out[i] = x.reshape(-1) + 1
    return out


def puzzles(sol, clues, rng):
    p = sol.copy()
    for i in range(len(p)):
        p[i, rng.permutation(81)[clues:]] = 0
    return p


def valid(grid, puzzle):
    """grid, puzzle: (N, 81). True where grid is a full valid Sudoku that keeps the clues."""
    g = grid.reshape(-1, 9, 9)
    ok = (grid > 0).all(1) & ((puzzle == 0) | (grid == puzzle)).all(1)
    target = np.arange(1, 10)
    rows = (np.sort(g, 2) == target).all((1, 2))
    cols = (np.sort(g.transpose(0, 2, 1), 2) == target).all((1, 2))
    boxes = g.reshape(-1, 3, 3, 3, 3).transpose(0, 1, 3, 2, 4).reshape(-1, 9, 9)
    bx = (np.sort(boxes, 2) == target).all((1, 2))
    return ok & rows & cols & bx


def conflicts(grid):
    """(N, 81) bool: cells whose digit repeats in their row, column or box."""
    out = np.zeros(grid.shape, dtype=bool)
    for group in (ROW, COL, BOX):
        for k in range(9):
            idx = np.nonzero(group == k)[0]
            sub = grid[:, idx]
            for a in range(9):
                dup = (sub == sub[:, a:a + 1]).sum(1) > 1
                out[:, idx[a]] |= dup & (sub[:, a] > 0)
    return out


# ----------------------------------------------------------------- model

class Ternary(nn.Module):
    """Weight parametrization: forward uses absmean-ternary weights {-s, 0, +s}, gradients pass straight through
    (BitNet b1.58 style). This is what makes the weights wireable: each one is +, - or absent."""

    def forward(self, w):
        s = w.abs().mean().clamp_min(1e-8)
        q = (w / s).round().clamp(-1, 1) * s
        return w + (q - w).detach()


TERNARY_WEIGHTS = ("self_attn.in_proj_weight", "self_attn.out_proj.weight", "linear1.weight", "linear2.weight")


def ternary_counts(model):
    """(ternary weights, nonzero ternary weights) over every ternary-parametrized matrix in the model."""
    tot = nz = 0
    with torch.no_grad():
        for mod in model.modules():
            for name, plist in getattr(mod, "parametrizations", {}).items():
                w = plist.original
                q = (w / w.abs().mean().clamp_min(1e-8)).round().clamp(-1, 1)
                tot += q.numel()
                nz += int((q != 0).sum())
    return tot, nz


class LowRankBinary(nn.Module):
    """LittleBit-style weight: W = s_out * sign(U) diag(s_lat) sign(V)^T * s_in, U (out x r), V (in x r) trained in
    full precision but used as +/-1 (straight-through); three small scale vectors. In wires: r*(out+in) +/-1 wires
    plus constant multipliers for the scales. The parametrized `original` weight is ignored (kept only as a slot)."""

    beta = None                                       # set during annealed training: soft tanh(beta*x) instead of sign
    continuous = False                                # default; set per instance (diagnostic: full-precision factors)

    def __init__(self, out_f, in_f, r):
        super().__init__()
        self.U = nn.Parameter(torch.randn(out_f, r))
        self.V = nn.Parameter(torch.randn(in_f, r))
        self.s_out = nn.Parameter(torch.ones(out_f))
        self.s_in = nn.Parameter(torch.ones(in_f))
        self.s_lat = nn.Parameter(torch.full((r,), 1.0 / math.sqrt(r * in_f)))

    def sgn(self, x):
        if self.continuous:                              # instance attribute when set by lowrankify
            return x
        if LowRankBinary.beta is not None:              # continuation: smooth early, hardens as beta grows
            return torch.tanh(LowRankBinary.beta * x)
        return x + (torch.where(x >= 0, 1.0, -1.0).to(x.dtype) - x).detach()

    def forward(self, w):
        Ub = self.sgn(self.U) * self.s_out[:, None]
        Vb = self.sgn(self.V) * self.s_in[:, None]
        return (Ub * self.s_lat) @ Vb.T

    @torch.no_grad()
    def init_from(self, W):
        """Dual-SVID-style: top-r SVD factors split into signs and rank-1 magnitudes."""
        r = self.U.shape[1]
        u, sv, vh = torch.linalg.svd(W.float(), full_matrices=False)
        A, B = u[:, :r] * sv[:r].sqrt(), vh[:r].T * sv[:r].sqrt()

        def rank1(M):
            a, b, c = torch.linalg.svd(M.abs(), full_matrices=False)
            return a[:, 0].abs() * b[0].sqrt(), c[0].abs() * b[0].sqrt()

        h, la = rank1(A)
        g, lb = rank1(B)
        self.U.copy_(A); self.V.copy_(B)
        self.s_out.copy_(h); self.s_in.copy_(g); self.s_lat.copy_(la * lb)


def lowrank_counts(model, scales=False):
    wires = mult = 0
    for mod in model.modules():
        for name, pl in getattr(mod, "parametrizations", {}).items():
            for f in pl:
                if isinstance(f, LowRankBinary):
                    wires += f.U.numel() + f.V.numel()
                    mult += f.s_out.numel() + f.s_in.numel() + f.s_lat.numel()
    return (wires, mult) if scales else wires


def lowrankify(model, r):
    import torch.nn.utils.parametrize as P
    for layer in model.enc.layers:
        for name in TERNARY_WEIGHTS:
            mod = layer
            for part in name.split(".")[:-1]:
                mod = getattr(mod, part)
            leaf = name.split(".")[-1]
            out_f, in_f = getattr(mod, leaf).shape
            P.register_parametrization(mod, leaf, LowRankBinary(out_f, in_f, r), unsafe=True)
    return model


def ternarize(module, names):
    import torch.nn.utils.parametrize as P
    for name in names:
        mod = module
        for part in name.split(".")[:-1]:
            mod = getattr(mod, part)
        P.register_parametrization(mod, name.split(".")[-1], Ternary())


class Solver(nn.Module):
    def __init__(self, d, layers, heads, ternary=False):
        super().__init__()
        self.tok = nn.Embedding(10, d)
        self.row, self.col, self.box = nn.Embedding(9, d), nn.Embedding(9, d), nn.Embedding(9, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, 9)
        for buf, arr in (("r", ROW), ("c", COL), ("b", BOX)):
            self.register_buffer(buf, torch.tensor(arr))
        self.ternary = ternary
        if ternary:
            for layer in self.enc.layers:
                ternarize(layer, TERNARY_WEIGHTS)

    def forward(self, x):
        h = self.tok(x) + self.row(self.r) + self.col(self.c) + self.box(self.b)
        return self.out(self.ln(self.enc(h)))        # (B, 81, 9): logits for digits 1..9


# ----------------------------------------------------------------- Mamba-style solver (no attention)

class SSM(nn.Module):
    """One direction of a selective state-space block (Mamba-1 style, simplified, pure PyTorch).
    Projections are plain matrices (ternarizable, i.e. wireable). The scan itself is elementwise with a tiny
    fixed-size state (d_inner x N), which is what would live in FPGA registers."""

    def __init__(self, d, N=8, expand=2, ternary=False):
        super().__init__()
        di = expand * d
        self.di, self.N, self.r = di, N, max(1, d // 16)
        self.ln = nn.LayerNorm(d)
        self.in_proj = nn.Linear(d, 2 * di, bias=False)
        self.conv = nn.Conv1d(di, di, 3, padding=2, groups=di)       # causal (trimmed), tiny, not ternary
        self.x_proj = nn.Linear(di, self.r + 2 * N, bias=False)
        self.dt_proj = nn.Linear(self.r, di)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, N + 1).float()).repeat(di, 1))
        self.D = nn.Parameter(torch.ones(di))
        self.out_proj = nn.Linear(di, d, bias=False)
        if ternary:
            ternarize(self, ("in_proj.weight", "x_proj.weight", "dt_proj.weight", "out_proj.weight"))

    def forward(self, x, chunk=9):
        B, T, _ = x.shape
        u, z = self.in_proj(self.ln(x)).chunk(2, -1)
        u = F.silu(self.conv(u.transpose(1, 2))[..., :T].transpose(1, 2))
        dt, Bm, Cm = self.x_proj(u).split([self.r, self.N, self.N], -1)
        delta = F.softplus(self.dt_proj(dt)).float()                    # (B, T, di)
        A = -torch.exp(self.A_log.float())                              # (di, N)
        a = delta[..., None] * A                                        # (B, T, di, N), log decay per step
        b = (delta * u.float())[..., None] * Bm.float()[:, :, None, :]  # (B, T, di, N), input to the state
        h = torch.zeros(B, self.di, self.N, device=x.device)
        ys = []
        tri = torch.tril(torch.ones(chunk, chunk, dtype=torch.bool, device=x.device))
        for c0 in range(0, T, chunk):                                   # chunked scan: exact, stable
            ac, bc, cc = a[:, c0:c0 + chunk], b[:, c0:c0 + chunk], Cm[:, c0:c0 + chunk].float()
            L = ac.shape[1]
            S = ac.cumsum(1)                                            # (B, L, di, N)
            seg = S[:, :, None] - S[:, None, :]                         # (B, t, s, di, N) = S_t - S_s
            seg = seg.masked_fill(~tri[:L, :L, None, None], float("-inf"))
            hs = torch.exp(S) * h[:, None] + (torch.exp(seg) * bc[:, None]).sum(2)   # h_t for t in chunk
            ys.append((hs * cc[:, :, None, :]).sum(-1))                # (B, L, di)
            h = hs[:, -1]
        y = torch.cat(ys, 1) + self.D * u.float()
        y = y.to(x.dtype) * F.silu(z)
        return self.out_proj(y)


class MambaSolver(nn.Module):
    """Same interface as Solver; each layer = a forward scan + a backward scan over the 81 cells (raster order),
    both added to the residual stream. No attention anywhere."""

    def __init__(self, d, layers, N=8, ternary=False, **_):
        super().__init__()
        self.tok = nn.Embedding(10, d)
        self.row, self.col, self.box = nn.Embedding(9, d), nn.Embedding(9, d), nn.Embedding(9, d)
        self.fwd = nn.ModuleList(SSM(d, N, ternary=ternary) for _ in range(layers))
        self.bwd = nn.ModuleList(SSM(d, N, ternary=ternary) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, 9)
        self.ternary = ternary
        for buf, arr in (("r", ROW), ("c", COL), ("b", BOX)):
            self.register_buffer(buf, torch.tensor(arr))

    def forward(self, x):
        h = self.tok(x) + self.row(self.r) + self.col(self.c) + self.box(self.b)
        for f, bk in zip(self.fwd, self.bwd):
            h = h + f(h) + bk(h.flip(1)).flip(1)
        return self.out(self.ln(h))


def make_model(size, ternary=False, rank=0, continuous=False):
    cfg = dict(SIZES[size])
    arch = cfg.pop("arch", "attn")
    m = (MambaSolver if arch == "mamba" else Solver)(**cfg, ternary=ternary and not rank)
    m = lowrankify(m, rank) if rank else m
    for f in m.modules():
        if isinstance(f, LowRankBinary):
            f.continuous = continuous                    # per instance, so mixed evals stay correct
    return m


def params(m):
    return sum(p.numel() for p in m.parameters())


def load_solver(run, device):
    """Load a trained Solver from a run dir. Returns (model, checkpoint dict)."""
    ck = torch.load(Path(run) / "model.pt", map_location=device)
    m = make_model(ck["size"], ck.get("ternary", False), ck.get("rank", 0), ck.get("continuous", False)).to(device)
    if ck.get("littlebit_rank"):                       # faithful LittleBit students (lb_faithful.py)
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
        from littlebit import attach
        tg = []
        for layer in m.enc.layers:
            tg += [(layer.self_attn, "in_proj_weight"), (layer.self_attn.out_proj, "weight"),
                   (layer.linear1, "weight"), (layer.linear2, "weight")]
        attach(m, tg, ck["littlebit_rank"], init=False, continuous=ck.get("littlebit_continuous", False))
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck


def amp(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)


# ----------------------------------------------------------------- train

def train(args):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = make_model(args.size, args.ternary, args.rank, args.continuous).to(device)
    if args.init_from:
        src, _ = load_solver(args.init_from, "cpu")
        sd = {k: v for k, v in src.state_dict().items() if "parametrizations" not in k}
        missing = model.load_state_dict(sd, strict=False)
        src_mods = dict(src.named_modules())            # match by name: parametrized models have extra submodules
        for name, mod in model.named_modules():
            if name not in src_mods:
                continue
            smod = src_mods[name]
            for leaf, pl in getattr(mod, "parametrizations", {}).items():
                for f in pl:
                    if isinstance(f, LowRankBinary):
                        sp = getattr(smod, "parametrizations", {})
                        W = sp[leaf].original if leaf in sp else getattr(smod, leaf)
                        f.init_from(W.detach().cpu())
        log(f"initialised from {args.init_from} (SVD of its {'latent ' if 'parametrizations' in str(sd.keys()) else ''}"
            f"weights; {len(missing.missing_keys)} keys left to the factorization)")
    if args.scales_only:                             # NanoQuant-style phase 3: freeze binary factors and everything else
        for name, p_ in model.named_parameters():
            p_.requires_grad_(name.split(".")[-1] in ("s_out", "s_in", "s_lat"))
    n = params(model)
    wires = lowrank_counts(model) if args.rank else 0
    log(f"{args.size}{' ternary' if args.ternary and not args.rank else ''}"
        f"{f' low-rank binary r={args.rank} ({wires:,} +/-1 wires)' if args.rank else ''}: {n / 1e6:.3f}M params"
        f"   device {device}")
    opt = torch.optim.AdamW([p_ for p_ in model.parameters() if p_.requires_grad], lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1, s / max(1, args.steps)))))
    suffix = (f"_lb{args.rank}{'svd' if args.init_from else ''}{'ann' if args.anneal else ''}"
              f"{'sc' if args.scales_only else ''}{'0' if args.rank and args.steps == 0 else ''}"
              f"{'fpf' if args.continuous else ''}" if args.rank
              else ("_tern" if args.ternary else ""))
    run = Path("runs") / f"sudoku_{args.size}{suffix}{args.tag}"
    run.mkdir(parents=True, exist_ok=True)
    base = pool("runs/sudoku_pool_train.npy", args.pool, seed=1)
    t0 = time.time()
    for step in range(args.steps):
        sol = solutions(args.batch, rng, base)
        visible = rng.integers(args.min_visible, 81, size=args.batch)
        x = sol.copy()
        for i in range(args.batch):
            x[i, rng.permutation(81)[visible[i]:]] = 0
        x, y = torch.tensor(x, device=device), torch.tensor(sol - 1, device=device)
        if args.rank and args.anneal:                   # tanh(beta x), beta 1 -> 100 over the first half, then hard sign
            frac = step / max(1, args.steps // 2)
            LowRankBinary.beta = None if frac >= 1 else float(100 ** frac)
        with amp(device):
            lg = model(x)
        mask = x == 0
        loss = F.cross_entropy(lg.float()[mask], y[mask])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0:
            log(f"step {step:>6}  loss {loss.item():.4f}  ({time.time() - t0:.0f}s)")
    info = {"model": model.state_dict(), "size": args.size, "params": n, "ternary": args.ternary and not args.rank,
            "rank": args.rank, "init_from": args.init_from, "anneal": args.anneal, "scales_only": args.scales_only,
            "steps": args.steps, "continuous": args.continuous}
    LowRankBinary.beta = None
    if args.rank:
        info["wires"], info["scale_multipliers"] = lowrank_counts(model, scales=True)
        log(f"low-rank binary: {info['wires']:,} +/-1 wires, {info['scale_multipliers']:,} scale multipliers "
            f"(constant multiplies, not in the wire count)")
    if args.ternary and not args.rank:
        info["ternary_weights"], info["nonzero_weights"] = ternary_counts(model)
        log(f"ternary encoder weights {info['ternary_weights']:,}, nonzero {info['nonzero_weights']:,}")
    torch.save(info, run / "model.pt")
    log(f"saved {run / 'model.pt'}")


# ----------------------------------------------------------------- decoding

@torch.no_grad()
def probs(model, x, device, bs=2048):
    out = []
    for i in range(0, len(x), bs):
        with amp(device):
            out.append(F.softmax(model(torch.tensor(x[i:i + bs], device=device)).float(), -1).cpu().numpy())
    return np.concatenate(out)


def solve(model, puz, device, per_pass, temp, rng):
    """Fill blanks, per_pass most confident cells per pass. Returns grids, confidence, passes used."""
    g = puz.copy()
    conf = np.where(puz > 0, 1.0, 0.0)
    passes = 0
    while (g == 0).any():
        p = probs(model, g, device)
        passes += 1
        top = p.max(-1)
        top[g > 0] = -1
        k = min(per_pass, 81)
        cells = np.argsort(-top, 1)[:, :k]
        for i in range(len(g)):
            for c in cells[i]:
                if g[i, c] != 0:
                    continue
                if temp > 0:
                    q = p[i, c] ** (1 / temp)
                    d = rng.choice(9, p=q / q.sum())
                else:
                    d = p[i, c].argmax()
                g[i, c] = d + 1
                conf[i, c] = p[i, c, d]
    return g, conf, passes


def repair(model, puz, grid, conf, device, rounds, frac, rng, temp=0.0):
    """Refinement: blank rule-breaking cells + the least confident non-clue cells, refill in one pass.
    temp > 0 samples the refill (can escape loops that greedy refills fall into)."""
    g, cf = grid.copy(), conf.copy()
    used = np.zeros(len(g), dtype=np.int64)
    done = valid(g, puz)
    for _ in range(rounds):
        todo = np.nonzero(~done)[0]
        if len(todo) == 0:
            break
        sub, sp, scf = g[todo].copy(), puz[todo], cf[todo]
        bad = conflicts(sub) & (sp == 0)
        free = sp == 0
        n_low = (free.sum(1) * frac).astype(int)
        for j in range(len(todo)):
            order = np.argsort(np.where(free[j], scf[j], 2.0))
            bad[j, order[:n_low[j]]] = True
        sub[bad] = 0
        p = probs(model, sub, device)
        if temp > 0:
            q = p ** (1 / temp)
            q /= q.sum(-1, keepdims=True)
            u = rng.random(q.shape[:2])[..., None]
            fill = np.minimum((q.cumsum(-1) < u).sum(-1), 8) + 1
        else:
            fill = p.argmax(-1) + 1
        sub = np.where(sub == 0, fill, sub)
        scf = np.where(bad, p.max(-1), scf)
        g[todo], cf[todo] = sub, scf
        used[todo] += 1
        done = valid(g, puz)
    return g, used


# ----------------------------------------------------------------- eval

def evaluate(args):
    device = torch.device(args.device)
    rng = np.random.default_rng(args.seed + 1000)
    base = pool("runs/sudoku_pool_eval.npy", max(args.puzzles, 1000), seed=2)
    sol = solutions(args.puzzles, rng, base)
    puz = puzzles(sol, args.clues, rng)
    blanks = 81 - args.clues
    per_pass = max(1, math.ceil(blanks / args.passes))
    models = {}
    for r in args.runs:
        m, ck = load_solver(r, device)
        key = Path(r).name.removeprefix("sudoku_")     # the run dir name: unique, so no two runs share a key
        models[key] = (m, ck["params"])
    unit = min(p for _, p in models.values())
    Ns = [int(x) for x in args.samples.split(",")]
    res = {"clues": args.clues, "puzzles": args.puzzles, "passes_per_solve": args.passes, "rows": []}
    log(f"{args.puzzles} puzzles, {args.clues} clues, {per_pass} cells per pass (~{args.passes} passes per solve)\n")
    log(f"{'model':>6} {'method':>14} {'N':>4} {'compute':>9} {'accuracy':>9}")
    for name, (m, n) in models.items():
        ratio = n / unit
        t0 = time.time()

        def row(method, N, cost, acc):
            kind = "select" if "check" in method else "refine" if "repair" in method else "none"
            res["rows"].append({"model": name, "params": n, "method": method, "kind": kind, "N": N,
                                "compute_small_passes": cost * ratio, "accuracy": float(acc)})
            log(f"{name:>6} {method:>14} {N:>4} {cost * ratio:>9.1f} {acc:>9.3f}")

        g, cf, p0 = solve(m, puz, device, 81, 0, rng)                 # one pass, all cells
        row("one-shot", 1, p0, valid(g, puz).mean())
        g, cf, p1 = solve(m, puz, device, per_pass, 0, rng)            # iterative greedy
        row("iterative", 1, p1, valid(g, puz).mean())
        for depth in [int(x) for x in args.repair_depths.split(",")]:
            gr, used = repair(m, puz, g, cf, device, depth, args.repair_frac, rng)
            row(f"repair<={depth}", 1, p1 + used.mean(), valid(gr, puz).mean())
            if args.repair_temp > 0:
                gr, used = repair(m, puz, g, cf, device, depth, args.repair_frac, rng, args.repair_temp)
                row(f"rand-repair<={depth}", 1, p1 + used.mean(), valid(gr, puz).mean())
        samples, ok = [], []
        for i in range(max(Ns)):
            gs, _, ps = solve(m, puz, device, per_pass, args.temp, rng)
            samples.append(gs)
            ok.append(valid(gs, puz))
            if i + 1 in Ns:
                N = i + 1
                vote = np.zeros(len(puz), dtype=bool)
                for j in range(len(puz)):
                    grid, _ = Counter(tuple(s[j]) for s in samples).most_common(1)[0]
                    vote[j] = valid(np.array([grid]), puz[j:j + 1])[0]
                row("sample+vote", N, N * ps, vote.mean())
                row("sample+check", N, N * ps, np.any(ok, 0).mean())
        log(f"       ({time.time() - t0:.0f}s)")
    out = Path(args.runs[0]).parent / f"sudoku_eval_c{args.clues}.json"
    out.write_text(json.dumps(res, indent=2))

    # equal-compute comparison: best accuracy reachable at <= each compute level, per family of methods
    names = list(models)
    families = (("no rule knowledge (one-shot, iterative, vote)", {"none"}),
                ("+ rule-guided refinement (C4b: repair)", {"none", "refine"}),
                ("+ rule-based selection (C4a: check)", {"none", "refine", "select"}))
    levels = sorted({r["compute_small_passes"] for r in res["rows"]})
    for title, kinds in families:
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
    t.add_argument("--steps", type=int, default=20000)
    t.add_argument("--batch", type=int, default=256)
    t.add_argument("--lr", type=float, default=5e-4)
    t.add_argument("--min-visible", type=int, default=20)
    t.add_argument("--tag", default="")
    t.add_argument("--ternary", action="store_true", help="train with ternary (absmean, straight-through) weights")
    t.add_argument("--rank", type=int, default=0, help="LittleBit-style low-rank binary layers of this rank (0 = off)")
    t.add_argument("--init-from", default="", help="run dir: SVD-initialise the factors from its trained weights")
    t.add_argument("--anneal", action="store_true", help="low-rank binary: tanh(beta x) continuation before hard signs")
    t.add_argument("--scales-only", action="store_true", help="train only the scale vectors (PTQ-style alignment)")
    t.add_argument("--continuous", action="store_true", help="diagnostic: low-rank factors in full precision (no signs)")
    t.add_argument("--pool", type=int, default=20000, help="base grids generated once and cached")
    e = sub.add_parser("eval")
    e.add_argument("--runs", nargs="+", required=True)
    e.add_argument("--puzzles", type=int, default=1000)
    e.add_argument("--clues", type=int, default=30)
    e.add_argument("--passes", type=int, default=10, help="target passes per iterative solve")
    e.add_argument("--samples", default="1,2,4,8,16,32,64")
    e.add_argument("--temp", type=float, default=1.0)
    e.add_argument("--repair-depths", default="5,10,20,50,100", help="repair round caps to sweep")
    e.add_argument("--repair-temp", type=float, default=0.7, help="also run randomized repair (0 = off)")
    e.add_argument("--repair-frac", type=float, default=0.1)
    for p in (t, e):
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    train(args) if args.cmd == "train" else evaluate(args)


if __name__ == "__main__":
    main()
