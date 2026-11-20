"""Faithful LittleBit QAT on Sudoku (paper recipe; see ../lib/littlebit.py for what is and isn't included).

  python lb_faithful.py --teacher runs/sudoku_t128x2 --rank 14
  python lb_faithful.py --teacher runs/sudoku_t128x2 --ternary          # same distillation, ternary student (control)

Student = copy of the full-precision teacher, every encoder matrix replaced by a LittleBit parametrization
(primary + residual binary paths, Dual-SVID init, SmoothSign gradients), trained ONLY by distillation:
L = KL(teacher || student) on the 9-way cell distributions of blank cells + lambda * MSE(hidden states after each
layer), lambda = 10; Adam without weight decay; cosine decay with 2% warm-up. With --ternary the student is the same
copy with absmean-ternary weights instead, trained by the same distillation (so ternary gets the teacher too).
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from littlebit import attach, budget, freeze_originals  # noqa: E402

from sudoku import (TERNARY_WEIGHTS, amp, load_solver, log, make_model, pool, solutions,  # noqa: E402
                    ternarize, ternary_counts)


def targets(model):
    out = []
    for layer in model.enc.layers:
        out += [(layer.self_attn, "in_proj_weight"), (layer.self_attn.out_proj, "weight"),
                (layer.linear1, "weight"), (layer.linear2, "weight")]
    return out


def hidden_hooks(model, store):
    hs = []
    for layer in model.enc.layers:
        hs.append(layer.register_forward_hook(lambda m, i, o: store.append(o)))
    return hs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--ternary", action="store_true")
    ap.add_argument("--continuous", action="store_true", help="diagnostic: LittleBit structure without signs")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lam", type=float, default=10.0)
    ap.add_argument("--min-visible", type=int, default=20)
    ap.add_argument("--pool", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    assert args.rank or args.ternary, "give --rank R or --ternary"
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    teacher, tck = load_solver(args.teacher, device)
    teacher.eval().requires_grad_(False)
    size = tck["size"]
    student = make_model(size).to(device)
    student.load_state_dict(teacher.state_dict())
    if args.ternary:
        for layer in student.enc.layers:
            ternarize(layer, TERNARY_WEIGHTS)
        what = "ternary"
    else:
        attach(student, targets(student), args.rank, init=True, continuous=args.continuous)
        freeze_originals(student)
        b, s, d = budget(student)
        what = (f"LittleBit rank {args.rank}{' (continuous)' if args.continuous else ''}: {b:,} binary weights, "
                f"{s:,} scales, {(b + 16 * s) / d:.3f} bpw incl. FP16 scales")
    log(f"student {size} {what}; teacher {args.teacher}")

    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=args.lr)
    warm = max(1, int(0.02 * args.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / max(1, args.steps)))))
    hs_t, hs_s = [], []
    hidden_hooks(teacher, hs_t)
    hidden_hooks(student, hs_s)
    base = pool("runs/sudoku_pool_train.npy", args.pool, seed=1)
    t0 = time.time()
    for step in range(args.steps):
        sol = solutions(args.batch, rng, base)
        visible = rng.integers(args.min_visible, 81, size=args.batch)
        x = sol.copy()
        for i in range(args.batch):
            x[i, rng.permutation(81)[visible[i]:]] = 0
        x = torch.tensor(x, device=device)
        hs_t.clear(); hs_s.clear()
        with amp(device):
            with torch.no_grad():
                lt = teacher(x)
            ls = student(x)
        mask = x == 0
        out = F.kl_div(F.log_softmax(ls.float()[mask], -1), F.log_softmax(lt.float()[mask], -1),
                       log_target=True, reduction="batchmean")
        inter = sum(F.mse_loss(a.float(), b.float()) for a, b in zip(hs_s, hs_t)) / len(hs_s)
        loss = out + args.lam * inter
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == args.steps - 1:
            log(f"step {step:>6}  kl {out.item():.4f}  hidden-mse {inter.item():.5f}  ({time.time() - t0:.0f}s)")

    name = (f"sudoku_{size}_kdtern" if args.ternary else
            f"sudoku_{size}_lbf{args.rank}{'c' if args.continuous else ''}")
    run = Path("runs") / name
    run.mkdir(parents=True, exist_ok=True)
    info = {"model": student.state_dict(), "size": size, "params": sum(p.numel() for p in student.parameters()),
            "ternary": args.ternary, "littlebit_rank": 0 if args.ternary else args.rank,
            "littlebit_continuous": args.continuous, "teacher": args.teacher}
    if args.ternary:
        info["ternary_weights"], info["nonzero_weights"] = ternary_counts(student)
        log(f"ternary weights {info['ternary_weights']:,}, nonzero {info['nonzero_weights']:,}")
    else:
        info["binary"], info["scales"], info["dense"] = budget(student)
    torch.save(info, run / "model.pt")
    log(f"saved {run / 'model.pt'}")


if __name__ == "__main__":
    main()
