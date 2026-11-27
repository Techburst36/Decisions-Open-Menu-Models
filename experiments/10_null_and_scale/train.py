#!/usr/bin/env python3
"""Train S0 (softmax_naive), S1 (softmax_logk), or S2 (sigmoid_noul) for Experiment 10.

Usage:
  python train.py --arm s0_softmax_naive --name s0_softmax_naive --steps 20000
  python train.py --arm s1_softmax_logk  --name s1_softmax_logk  --steps 20000
  python train.py --arm s2_sigmoid_noul  --name s2_sigmoid_noul  --steps 20000

Reuses experiments/01_unified_menu/data/tinystories/{data.npz,meta.json,vocab.json}.
Bitwise-identical 5.322M trunk init and identical batch sequence to 09 Arm A (lm_base).
"""
import argparse
import functools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DATA_DIR_DEFAULT = HERE.parent / "01_unified_menu" / "data" / "tinystories"
sys.path.insert(0, str(HERE))
from model import NullScaleLM  # noqa: E402

print = functools.partial(print, flush=True)

TRAIN_K_CHOICES = (4, 16, 64, 256)


def autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


def build_empirical_unigram_probs(chunks_np: np.ndarray, V: int, device: torch.device) -> torch.Tensor:
    """Empirical training unigram distribution over V (excluding PAD=0)."""
    counts = np.bincount(chunks_np[:, 1:].ravel(), minlength=V).astype(np.float64)
    counts[0] = 0.0  # never sample PAD as a distractor
    probs = counts + 1e-6
    probs[0] = 0.0
    probs /= probs.sum()
    return torch.tensor(probs, dtype=torch.float32, device=device)


def sample_sub_menus_gpu(
    y_flat: torch.Tensor,
    k: int,
    V: int,
    p_uni: torch.Tensor,
    p_emp: torch.Tensor,
    gen: torch.Generator,
    verify_assertions: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact without-replacement per-position K-item menus on GPU.

    - Half of positions use Uniform distractors over V; half use Empirical unigram distractors.
    - Exact conditional sampling without replacement from V \\ {y} via Plackett-Luce
      (draw K+1 without replacement, drop y if present else drop the (K+1)-th item).
    - 50% Present (insert y at a random slot, target = slot) / 50% Absent (target = K = NULL).

    Returns:
      menu_ids: (N, K) int64
      sub_targets: (N,) int64 in 0..K (K means NULL)
      is_present: (N,) bool
    """
    N = y_flat.shape[0]
    device = y_flat.device
    half = N // 2

    # Draw K+1 strictly distinct candidates per row (half uniform, half empirical unigram)
    c_uni = torch.multinomial(p_uni.expand(half, V), k + 1, replacement=False, generator=gen)
    c_emp = torch.multinomial(p_emp.expand(N - half, V), k + 1, replacement=False, generator=gen)
    cand = torch.cat([c_uni, c_emp], dim=0)
    # Shuffle which positions get uniform vs empirical distractors
    row_perm = torch.randperm(N, device=device, generator=gen)
    cand = cand[row_perm]  # (N, K+1)

    # Exact exclusion of y: drop matching slot if y in cand, else drop slot K
    eq = cand == y_flat[:, None]
    has_y = eq.any(dim=1)
    drop_mask = eq.clone()
    drop_mask[~has_y, k] = True
    menu_ids = cand[~drop_mask].view(N, k)  # (N, K), strictly distinct and != y

    # 50% Present / 50% Absent
    is_present = torch.rand(N, device=device, generator=gen) < 0.5
    sub_targets = torch.full((N,), k, dtype=torch.long, device=device)  # default: NULL (slot K)

    if is_present.any():
        pres_idx = torch.nonzero(is_present, as_tuple=False).squeeze(1)
        ins_slots = torch.randint(0, k, (pres_idx.numel(),), device=device, generator=gen)
        menu_ids[pres_idx, ins_slots] = y_flat[pres_idx]
        sub_targets[pres_idx] = ins_slots

    if verify_assertions:
        # 1. Absent rows must NEVER contain y
        abs_idx = torch.nonzero(~is_present, as_tuple=False).squeeze(1)
        assert (menu_ids[abs_idx] == y_flat[abs_idx, None]).sum().item() == 0, "Leak: y in Absent menu!"
        # 2. Present rows must have y at exact sub_targets slot
        pres_idx = torch.nonzero(is_present, as_tuple=False).squeeze(1)
        gathered_y = menu_ids[pres_idx, sub_targets[pres_idx]]
        assert (gathered_y == y_flat[pres_idx]).all().item(), "Mismatch: y not at target slot in Present menu!"
        # 3. Every row must have K strictly distinct token IDs (check sorted adjacent diff > 0)
        sorted_m, _ = menu_ids.sort(dim=1)
        assert (sorted_m[:, 1:] > sorted_m[:, :-1]).all().item(), "Duplicate token in sub-menu!"

    return menu_ids, sub_targets, is_present


@torch.no_grad()
def quick_val_eval(
    model: NullScaleLM,
    vchunks: torch.Tensor,
    device: torch.device,
    batch: int = 64,
    max_batches: int = 20,
) -> dict:
    """Fast validation check during training (full 8,192-vocab NLL + calibration stats)."""
    model.eval()
    V = model.vocab
    n_chunks = min(len(vchunks), batch * max_batches)
    nll_sum, n_tok = 0.0, 0
    extra_sum, extra_sum2 = 0.0, 0.0
    fa_arg, fa_05 = 0, 0

    for i in range(0, n_chunks, batch):
        c = vchunks[i : i + batch].to(device)
        x, y = c[:, :-1], c[:, 1:]
        with autocast(device):
            q = model.hidden(x)
            v_lg = model.raw_vocab_logits(q)
        v_lg_f = v_lg.float()

        if model.arm in ("s0_softmax_naive", "s1_softmax_logk"):
            nll_sum += F.cross_entropy(v_lg_f.reshape(-1, V), y.reshape(-1), reduction="sum").item()
            null_lg = model.null_logit(q, V).unsqueeze(-1)  # (B, T, 1)
            full_lg = torch.cat([v_lg_f, null_lg], dim=-1)
            p_null = F.softmax(full_lg, dim=-1)[..., V]
            fa_05 += int((p_null > 0.5).sum().item())
            fa_arg += int((full_lg.argmax(dim=-1) == V).sum().item())
            extra_sum += p_null.sum().item()
        else:
            s_f = v_lg_f + model.bias.float()
            # Exact normalized probability NLL: -log(p_y / (sum_k p_k + 1e-12))
            log_py = F.logsigmoid(s_f.gather(-1, y.unsqueeze(-1)).squeeze(-1)).double()
            p_sum = torch.sigmoid(s_f).double().sum(dim=-1)
            log_Z = torch.log(p_sum + 1e-12)
            nll_sum += (log_Z - log_py).sum().item()
            extra_sum += p_sum.sum().item()
            extra_sum2 += (p_sum ** 2).sum().item()
        n_tok += y.numel()

    model.train()
    out = {"val_nll": nll_sum / n_tok}
    if model.arm in ("s0_softmax_naive", "s1_softmax_logk"):
        out["null_fa_argmax"] = fa_arg / n_tok
        out["null_fa_05"] = fa_05 / n_tok
        out["mean_p_null_8192"] = extra_sum / n_tok
        if model.arm == "s1_softmax_logk":
            out["alpha"] = float(model.alpha.item())
            out["beta"] = float(model.beta.item())
    else:
        mean_ps = extra_sum / n_tok
        std_ps = math.sqrt(max(0.0, extra_sum2 / n_tok - mean_ps ** 2))
        out["mean_prob_sum"] = mean_ps
        out["std_prob_sum"] = std_ps
        out["bias"] = float(model.bias.item())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["s0_softmax_naive", "s1_softmax_logk", "s2_sigmoid_noul"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default=str(DATA_DIR_DEFAULT))
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    data_dir = Path(args.data)
    meta = json.loads((data_dir / "meta.json").read_text())
    seq = int(meta["seq"])
    V = int(meta["vocab"])

    z = np.load(data_dir / "data.npz")
    chunks_np = z["chunks"].astype(np.int64)
    chunks = torch.from_numpy(chunks_np)
    vchunks = torch.from_numpy(z["val_chunks"].astype(np.int64))

    # Bitwise-identical 5.322M trunk init to 09 Arm A (lm_base)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = NullScaleLM(
        vocab=V,
        arm=args.arm,
        d=args.d,
        layers=args.layers,
        heads=args.heads,
        ctx=seq,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    decay_p = [p for p in model.parameters() if p.ndim >= 2]
    nodecay_p = [p for p in model.parameters() if p.ndim < 2]
    print(
        f"arm={args.arm}  name={args.name}  params={n_params / 1e6:.3f}M "
        f"(wd0.1={sum(p.numel() for p in decay_p)/1e6:.3f}M, wd0.0={sum(p.numel() for p in nodecay_p)/1e3:.2f}k)  "
        f"V={V}  seq={seq}  steps={args.steps}  batch={args.batch}  lr={args.lr}  device={device}"
    )

    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
    )
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / max(1, args.warmup))
        * 0.5
        * (1.0 + math.cos(math.pi * min(1.0, s / max(1, args.steps)))),
    )

    # Identical batch order to 09 Arm A (lm_base)
    data_rng = torch.Generator().manual_seed(args.seed)
    gpu_rng = torch.Generator(device=device).manual_seed(args.seed + 5000)
    py_rng = np.random.default_rng(args.seed + 6000)

    p_uni = torch.full((V,), 1.0 / V, dtype=torch.float32, device=device)
    p_emp = build_empirical_unigram_probs(chunks_np, V, device)

    run_dir = HERE / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)

    history = []
    step0_stats = {}
    t0 = time.time()

    for step in range(args.steps):
        idx = torch.randint(0, len(chunks), (args.batch,), generator=data_rng)
        c = chunks[idx].to(device, non_blocking=True)
        x, y = c[:, :-1], c[:, 1:]  # (B, T)
        B, T = y.shape
        N = B * T

        with autocast(device):
            q = model.hidden(x)
            v_lg = model.raw_vocab_logits(q)  # (B, T, V)

        if args.arm == "s2_sigmoid_noul":
            # Exact memory-free summed BCE in float32 (zero softmax, zero L_sub)
            logits_f32 = v_lg.float() + model.bias.float()
            target_logits = logits_f32.gather(-1, y.unsqueeze(-1)).squeeze(-1)
            loss = (F.softplus(logits_f32).sum(dim=-1) - target_logits).mean()

            if step == 0:
                with torch.no_grad():
                    p_sum0 = torch.sigmoid(logits_f32).sum(dim=-1).mean().item()
                loss0 = loss.item()
                step0_stats = {"step0_loss": loss0, "step0_mean_prob_sum": p_sum0, "init_bias": float(model.bias.item())}
                print(
                    f"[STEP-0 S2 CHECK] loss={loss0:.4f} (expected ~10.01 in [9.0, 11.5])  "
                    f"E[sum sigmoid]={p_sum0:.4f} (expected ~1.0 in [0.7, 1.4])"
                )
                assert 9.0 <= loss0 <= 11.5, f"S2 step-0 loss {loss0:.4f} outside [9.0, 11.5]!"
                assert 0.7 <= p_sum0 <= 1.4, f"S2 step-0 prob sum {p_sum0:.4f} outside [0.7, 1.4]!"
            l_full_val = loss.item()
            l_sub_val = 0.0
            k_step = V
        else:
            v_lg_f = v_lg.float()
            # 1) L_full: full 8,192 + NULL softmax; mask true token y on 5% of positions -> target = NULL
            mask_full = torch.rand((B, T), device=device, generator=gpu_rng) < 0.05
            v_lg_masked = v_lg_f.clone()
            if mask_full.any():
                b_idx, t_idx = torch.nonzero(mask_full, as_tuple=True)
                v_lg_masked[b_idx, t_idx, y[b_idx, t_idx]] = float("-inf")
            menu_len_full = torch.where(
                mask_full,
                torch.full((B, T), float(V - 1), device=device),
                torch.full((B, T), float(V), device=device),
            )
            null_full = model.null_logit(q, menu_len_full).unsqueeze(-1)  # (B, T, 1)
            full_lg = torch.cat([v_lg_masked, null_full], dim=-1)  # (B, T, V + 1)
            tgt_full = torch.where(mask_full, torch.full_like(y, V), y)
            l_full = F.cross_entropy(full_lg.reshape(-1, V + 1), tgt_full.reshape(-1))

            # 2) L_sub: one K_step per batch from {4, 16, 64, 256}, per-position 50/50 Present/Absent
            k_step = int(TRAIN_K_CHOICES[int(py_rng.integers(0, len(TRAIN_K_CHOICES)))])
            y_flat = y.reshape(N)
            menu_ids, sub_targets, is_pres = sample_sub_menus_gpu(
                y_flat, k_step, V, p_uni, p_emp, gpu_rng, verify_assertions=(step < 4)
            )
            sub_v_lg = v_lg_f.view(N, V).gather(1, menu_ids)  # (N, k_step)
            null_sub = model.null_logit(q.reshape(N, -1), k_step).unsqueeze(-1)  # (N, 1)
            sub_lg = torch.cat([sub_v_lg, null_sub], dim=-1)  # (N, k_step + 1)
            l_sub = F.cross_entropy(sub_lg, sub_targets)

            loss = 0.5 * l_full + 0.5 * l_sub
            l_full_val = l_full.item()
            l_sub_val = l_sub.item()

            if step == 0:
                if mask_full.any():
                    b_idx, t_idx = torch.nonzero(mask_full, as_tuple=True)
                    assert torch.isneginf(full_lg[b_idx, t_idx, y[b_idx, t_idx]]).all()
                    assert (tgt_full[b_idx, t_idx] == V).all()
                step0_stats = {
                    "step0_l_full": l_full_val,
                    "step0_l_sub": l_sub_val,
                    "step0_k": k_step,
                    "sub_menu_assertions": "PASS (0 leak, unique slots)",
                }
                print(
                    f"[STEP-0 {args.arm.upper()} CHECK] L_full={l_full_val:.4f}  L_sub(K={k_step})={l_sub_val:.4f}  "
                    f"mask_frac={mask_full.float().mean().item():.3f}  sub-menu zero-leak & uniqueness: PASS"
                )

        assert torch.isfinite(loss), f"Non-finite loss at step {step}: {loss.item()}"

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            el = time.time() - t0
            if args.arm == "s2_sigmoid_noul":
                print(
                    f"step {step:>6}/{args.steps}  bce {loss.item():.4f}  "
                    f"bias {model.bias.item():.3f}  lr {sched.get_last_lr()[0]:.2e}  ({el:.0f}s)"
                )
            else:
                extra = f"  a={model.alpha.item():.3f} b={model.beta.item():+.3f}" if args.arm == "s1_softmax_logk" else ""
                print(
                    f"step {step:>6}/{args.steps}  tot {loss.item():.4f}  full {l_full_val:.4f}  "
                    f"sub(K={k_step:3d}) {l_sub_val:.4f}{extra}  lr {sched.get_last_lr()[0]:.2e}  ({el:.0f}s)"
                )

        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            ev = quick_val_eval(model, vchunks, device)
            ev["step"] = step + 1
            ev["elapsed_s"] = round(time.time() - t0, 1)
            history.append(ev)
            if args.arm == "s2_sigmoid_noul":
                print(
                    f"  [VAL step {step + 1}] norm_nll={ev['val_nll']:.4f}  "
                    f"sum_p={ev['mean_prob_sum']:.4f}±{ev['std_prob_sum']:.4f}  bias={ev['bias']:.3f}"
                )
            else:
                ab = f"  a={ev['alpha']:.3f} b={ev['beta']:+.3f}" if "alpha" in ev else ""
                print(
                    f"  [VAL step {step + 1}] nll={ev['val_nll']:.4f}  "
                    f"fa_arg={ev['null_fa_argmax']:.3%}  fa_05={ev['null_fa_05']:.3%}  "
                    f"p_null={ev['mean_p_null_8192']:.4f}{ab}"
                )

    total_s = time.time() - t0
    peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    extra_params = {}
    if args.arm == "s1_softmax_logk":
        extra_params = {"alpha": float(model.alpha.item()), "beta": float(model.beta.item())}
    elif args.arm == "s2_sigmoid_noul":
        extra_params = {"bias": float(model.bias.item())}

    ckpt = {
        "model": model.state_dict(),
        "args": vars(args),
        "seq": seq,
        "vocab": V,
        "params": n_params,
        "step0_stats": step0_stats,
        "learned_scalars": extra_params,
        "history": history,
        "train_seconds": total_s,
        "peak_vram_mb": peak_mem_mb,
    }
    torch.save(ckpt, run_dir / "model.pt")
    summary = {k: v for k, v in ckpt.items() if k != "model"}
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Done {args.name} in {total_s:.1f}s (peak VRAM {peak_mem_mb:.0f} MiB). Saved {run_dir / 'model.pt'}")


if __name__ == "__main__":
    main()
