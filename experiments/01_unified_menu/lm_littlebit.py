#!/usr/bin/env python3
"""Faithful LittleBit QAT on our 5M code LM, measured the papers' way (held-out perplexity), at matched bits per weight.

  python lm_littlebit.py --run runs/code_lm --data data/code --bpw 0.55
  python lm_littlebit.py --run runs/code_lm --data data/code --ternary        # same distillation, ternary student

Teacher = the trained full-precision LM. Student = a copy whose transformer matrices (qkv, attention out, MLP up/down)
are replaced by LittleBit parametrizations (../lib/littlebit.py: primary + residual binary paths, Dual-SVID init,
SmoothSign), with the rank chosen so bits per weight INCLUDING the FP16 scales (as the paper counts them) fit --bpw.
Training: distillation only, KL(teacher || student) on next-token distributions + lambda * MSE(hidden after each
block), lambda = 10, Adam without weight decay, cosine with 2% warm-up. Embeddings / norms / option head unchanged.
--ternary: the same copy with absmean-ternary matrices (1.58 bits), same distillation: the fair control.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as P

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from littlebit import attach, budget, freeze_originals  # noqa: E402

from train import Decider, autocast  # noqa: E402


class Ternary(nn.Module):
    def forward(self, w):
        s = w.abs().mean().clamp_min(1e-8)
        return w + ((w / s).round().clamp(-1, 1) * s - w).detach()


def targets(model):
    out = []
    for b in model.blocks:
        out += [(b.qkv, "weight"), (b.out, "weight"), (b.mlp[0], "weight"), (b.mlp[2], "weight")]
    return out


def rank_for(model, bpw):
    """Largest rank whose bits (binary + 16 * FP16 scales, both paths) per replaced weight is <= bpw."""
    shapes = [getattr(m, n).shape for m, n in targets(model)]
    dense = sum(o * i for o, i in shapes)
    best = 0
    for r in range(1, 1025):
        bits = sum(r * (o + i) + 16 * (2 * (o + i) + r) for o, i in shapes)
        if bits / dense <= bpw:
            best = r
    return best, dense


@torch.no_grad()
def perplexity(model, stream, T, device, windows=400, seed=0):
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(stream) - T - 1, size=windows)
    nll = n = 0
    for i in range(0, windows, 32):
        x = torch.tensor(np.stack([stream[s:s + T + 1] for s in starts[i:i + 32]]).astype(np.int64), device=device)
        with autocast(device):
            lg = model.vocab_logits(model.hidden(x[:, :-1])).float()
        nll += F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="sum").item()
        n += x[:, 1:].numel()
    return math.exp(nll / n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/code_lm")
    ap.add_argument("--data", default="data/code")
    ap.add_argument("--bpw", type=float, default=0.0)
    ap.add_argument("--ternary", action="store_true")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lam", type=float, default=10.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    assert args.bpw or args.ternary
    device = torch.device(args.device)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    ck = torch.load(Path(args.run) / "model.pt", map_location=device)
    a = ck["args"]
    z = np.load(Path(args.data) / "data.npz")
    chunks, val_s = z["chunks"].astype(np.int64), z["val_stream"].astype(np.int64)     # training windows, held-out stream
    mk = lambda: Decider(ck["model"]["emb.weight"].shape[0], a["d"], a["layers"], a["heads"], a["seq"], a["span"])
    teacher = mk().to(device)
    teacher.load_state_dict(ck["model"])
    teacher.eval().requires_grad_(False)
    student = mk().to(device)
    student.load_state_dict(ck["model"])
    T = min(a["seq"], 256, chunks.shape[1] - 1)
    t0 = time.time()
    ppl_t = perplexity(teacher, val_s, T, device)
    if args.ternary:
        for m, n in targets(student):
            P.register_parametrization(m, n, Ternary())
        tag, desc = "tern", "ternary (1.58 bits)"
    else:
        r, dense = rank_for(student, args.bpw)
        assert r > 0, f"no rank fits {args.bpw} bpw: the FP16 scales alone exceed it at d = {a['d']}"
        attach(student, targets(student), r)
        freeze_originals(student)
        b, s, d = budget(student)
        tag, desc = f"lb{args.bpw:g}", f"LittleBit rank {r}: {b:,} binary + {s:,} FP16 scales = {(b + 16 * s) / d:.3f} bpw"
    ppl0 = perplexity(student, val_s, T, device)
    print(f"teacher ppl {ppl_t:.2f}   student {desc}: ppl at init {ppl0:.2f}", flush=True)

    hs_t, hs_s = [], []
    for b in teacher.blocks:
        b.register_forward_hook(lambda m, i, o: hs_t.append(o))
    for b in student.blocks:
        b.register_forward_hook(lambda m, i, o: hs_s.append(o))
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=args.lr)
    warm = max(1, int(0.02 * args.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps))))
    for step in range(args.steps):
        x = torch.tensor(chunks[rng.integers(0, len(chunks), size=args.batch), :T], device=device)
        hs_t.clear(); hs_s.clear()
        with autocast(device):
            with torch.no_grad():
                lt = teacher.vocab_logits(teacher.hidden(x))
            ls = student.vocab_logits(student.hidden(x))
        kl = F.kl_div(F.log_softmax(ls.float(), -1).flatten(0, 1), F.log_softmax(lt.float(), -1).flatten(0, 1),
                      log_target=True, reduction="batchmean")
        inter = sum(F.mse_loss(p.float(), q.float()) for p, q in zip(hs_s, hs_t)) / len(hs_s)
        loss = kl + args.lam * inter
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == args.steps - 1:
            print(f"step {step:>5}  kl {kl.item():.4f}  hidden-mse {inter.item():.5f}  ({time.time() - t0:.0f}s)",
                  flush=True)
    student.eval()
    ppl = perplexity(student, val_s, T, device)
    print(f"RESULT {desc}: val ppl {ppl:.2f} (teacher {ppl_t:.2f}, x{ppl / ppl_t:.2f})", flush=True)
    out = Path(args.run) / f"lm_littlebit_{tag}.json"
    out.write_text(json.dumps({"desc": desc, "ppl": ppl, "ppl_init": ppl0, "teacher_ppl": ppl_t, "steps": args.steps,
                               "bpw_target": args.bpw, "ternary": args.ternary}, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
