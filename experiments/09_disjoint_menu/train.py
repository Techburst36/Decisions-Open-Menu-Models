#!/usr/bin/env python3
"""Train Arm A (lm_base) or Arm B (disjoint_menu) for Experiment 09.

Usage:
  python train.py --arm lm_base       --name lm_base       --steps 20000
  python train.py --arm disjoint_menu --name disjoint_menu --steps 20000

Reuses experiments/01_unified_menu/data/tinystories/{data.npz,vocab.json,meta.json}
and experiments/09_disjoint_menu/glosses.json.

Arm A and Arm B use identical trunk initialization, batch sampling order, LR schedule,
optimizer hyperparameters, and training data (zero <unk> corruption).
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
from model import DisjointMenuLM, load_gloss_spec  # noqa: E402

print = functools.partial(print, flush=True)


def autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


def precompute_chunk_td_uniques(chunks_np: np.ndarray, vocab_to_td_np: np.ndarray):
    """Precompute unique train_dynamic indices (0..99) in each chunk's targets c[:, 1:]."""
    targets = chunks_np[:, 1:]
    td_mapped = vocab_to_td_np[targets]  # (N, T), -1 or 0..99
    uniques = []
    for row in td_mapped:
        u = np.unique(row[row >= 0])
        uniques.append(u.astype(np.int64))
    return uniques


def sample_window_menus(
    batch_indices: np.ndarray,
    chunk_uniques: list[np.ndarray],
    n_pool: int,
    k: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct shuffled per-window K-slot dynamic menus.

    Returns:
      menu_idx: (B, K) int64 indices into 0..n_pool-1
      slot_lut: (B, n_pool) int64 mapping pool idx -> slot in 0..K-1, or -1 if absent/overflow
    """
    B = len(batch_indices)
    menu_idx = np.empty((B, k), dtype=np.int64)
    slot_lut = np.full((B, n_pool), -1, dtype=np.int64)
    all_pool = np.arange(n_pool, dtype=np.int64)

    for b, ci in enumerate(batch_indices):
        present = chunk_uniques[int(ci)]
        n_p = len(present)
        if n_p >= k:
            chosen = rng.choice(present, size=k, replace=False) if n_p > k else present.copy()
        else:
            if n_p == 0:
                chosen = rng.choice(all_pool, size=k, replace=False)
            else:
                mask = np.ones(n_pool, dtype=bool)
                mask[present] = False
                avail = all_pool[mask]
                distractors = rng.choice(avail, size=k - n_p, replace=False)
                chosen = np.concatenate([present, distractors])
        rng.shuffle(chosen)
        menu_idx[b] = chosen
        slot_lut[b, chosen] = np.arange(k, dtype=np.int64)
    return menu_idx, slot_lut


@torch.no_grad()
def quick_val_eval(
    model: DisjointMenuLM,
    arm: str,
    vchunks: torch.Tensor,
    gspec: dict,
    device: torch.device,
    k: int = 16,
    batch: int = 64,
    max_batches: int = 20,
    eval_seed: int = 999,
) -> dict:
    """Fast validation check during training (never touches zero_shot_dynamic eval).

    For Arm A: overall val loss and V_base val loss.
    For Arm B: V_base val loss + false-fire rate under distractor-only K=16 menus,
               and seen train_dynamic strict per-position K=16 top-1 / dyn-fire / in-menu.
    """
    model.eval()
    rng = np.random.default_rng(eval_seed)
    n_chunks = min(len(vchunks), batch * max_batches)
    V = gspec["V"]
    v2as = gspec["vocab_to_active_seen"]
    v2td = gspec["vocab_to_td"]
    v2zs = gspec["vocab_to_zs"]
    active_seen = gspec["active_seen_ids"]
    n_active = len(active_seen)

    if arm == "lm_base":
        tot_all, n_all = 0.0, 0
        tot_base, n_base = 0.0, 0
        for i in range(0, n_chunks, batch):
            c = vchunks[i : i + batch].to(device)
            x, y = c[:, :-1], c[:, 1:]
            with autocast(device):
                lg = model.vocab_logits(model.hidden(x))
            nll = F.cross_entropy(lg.float().reshape(-1, V), y.reshape(-1), reduction="none").view_as(y)
            is_base = (v2td[y] < 0) & (v2zs[y] < 0)
            tot_all += nll.sum().item()
            n_all += y.numel()
            tot_base += nll[is_base].sum().item()
            n_base += int(is_base.sum().item())
        model.train()
        return {"val_all_loss": tot_all / n_all, "val_v_base_loss": tot_base / n_base}

    # Arm B: disjoint_menu
    with autocast(device):
        E_td = model.encode_options(gspec["td_gids"], gspec["td_gmask"], active_seen)  # (100, d)
    E_td_f = E_td.float()
    W_active_f = model.emb.weight.index_select(0, active_seen).float()  # (8092, d)

    base_nll_sum, base_n, base_ff = 0.0, 0, 0
    td_n, td_top1, td_fire, td_in_menu = 0, 0, 0, 0
    all_pool = np.arange(100, dtype=np.int64)

    for i in range(0, n_chunks, batch):
        c = vchunks[i : i + batch].to(device)
        x, y = c[:, :-1], c[:, 1:]
        with autocast(device):
            tok_emb = model.build_closed_loop_inputs(x, v2td, E_td)
            q = model.hidden_from_embeds(tok_emb)  # (B, T, d)
        qf = q.float()
        static_lg = qf @ W_active_f.T  # (B, T, 8092)

        td_idx_y = v2td[y]
        zs_idx_y = v2zs[y]
        is_base = (td_idx_y < 0) & (zs_idx_y < 0)
        is_td = td_idx_y >= 0

        # 1) Regular V_base positions with strict distractor-only K=16 menus
        if is_base.any():
            qb = qf[is_base]  # (Nb, d)
            sb = static_lg[is_base]  # (Nb, 8092)
            yb = v2as[y[is_base]]  # (Nb,)
            Nb = qb.shape[0]
            # Vectorized K-without-replacement distractor sampling
            rand_keys = rng.random((Nb, 100))
            menus_b = np.argpartition(rand_keys, k, axis=1)[:, :k]
            menus_bt = torch.from_numpy(menus_b).to(device)
            db = torch.einsum("nd,nkd->nk", qb, E_td_f[menus_bt])  # (Nb, K)
            ub = torch.cat([sb, db], dim=-1)  # (Nb, 8092 + K)
            base_nll_sum += F.cross_entropy(ub, yb, reduction="sum").item()
            base_ff += int((ub.argmax(dim=-1) >= n_active).sum().item())
            base_n += Nb

        # 2) Seen train_dynamic positions with strict per-position K=16 (1 true + 15 distractors)
        if is_td.any():
            qt = qf[is_td]  # (Nt, d)
            st = static_lg[is_td]  # (Nt, 8092)
            true_td = td_idx_y[is_td].cpu().numpy()  # (Nt,)
            Nt = len(true_td)
            menus_t = np.empty((Nt, k), dtype=np.int64)
            true_slots = np.empty(Nt, dtype=np.int64)
            for j, t_id in enumerate(true_td):
                mask = np.ones(100, dtype=bool)
                mask[t_id] = False
                dist = rng.choice(all_pool[mask], size=k - 1, replace=False)
                row = np.empty(k, dtype=np.int64)
                row[0] = t_id
                row[1:] = dist
                perm = rng.permutation(k)
                menus_t[j] = row[perm]
                true_slots[j] = int(np.nonzero(perm == 0)[0][0])
            menus_tt = torch.from_numpy(menus_t).to(device)
            true_slots_t = torch.from_numpy(true_slots).to(device)
            dt = torch.einsum("nd,nkd->nk", qt, E_td_f[menus_tt])  # (Nt, K)
            ut = torch.cat([st, dt], dim=-1)  # (Nt, 8092 + K)
            preds = ut.argmax(dim=-1)
            td_top1 += int((preds == (n_active + true_slots_t)).sum().item())
            td_fire += int((preds >= n_active).sum().item())
            td_in_menu += int((dt.argmax(dim=-1) == true_slots_t).sum().item())
            td_n += Nt

    model.train()
    return {
        "val_v_base_loss": base_nll_sum / max(1, base_n),
        "val_false_fire": base_ff / max(1, base_n),
        "val_seen_top1": td_top1 / max(1, td_n),
        "val_seen_fire": td_fire / max(1, td_n),
        "val_seen_in_menu": td_in_menu / max(1, td_n),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["lm_base", "disjoint_menu"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default=str(DATA_DIR_DEFAULT))
    ap.add_argument("--glosses", default=str(HERE / "glosses.json"))
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--opt-hidden-mult", type=int, default=2)
    ap.add_argument("--opt-dropout", type=float, default=0.1)
    ap.add_argument("--no-detach-gloss-emb", action="store_true")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    data_dir = Path(args.data)
    meta = json.loads((data_dir / "meta.json").read_text())
    seq = int(meta["seq"])

    gspec = load_gloss_spec(Path(args.glosses), device)
    V = gspec["V"]

    z = np.load(data_dir / "data.npz")
    chunks_np = z["chunks"].astype(np.int64)
    vchunks = torch.from_numpy(z["val_chunks"].astype(np.int64))
    chunks = torch.from_numpy(chunks_np)

    # Identical RNG seed for trunk init across Arm A and Arm B
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    use_menu = args.arm == "disjoint_menu"
    detach_gloss_emb = not args.no_detach_gloss_emb
    model = DisjointMenuLM(
        vocab=V,
        d=args.d,
        layers=args.layers,
        heads=args.heads,
        ctx=seq,
        use_menu=use_menu,
        opt_hidden_mult=args.opt_hidden_mult,
        opt_dropout=args.opt_dropout,
        detach_gloss_emb=detach_gloss_emb,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    n_opt = sum(p.numel() for n, p in model.named_parameters() if n.startswith("opt_enc"))
    print(
        f"arm={args.arm}  name={args.name}  params={n_params / 1e6:.3f}M "
        f"(trunk {(n_params - n_opt) / 1e6:.3f}M, E_opt {n_opt / 1e3:.1f}k)  "
        f"V={V}  seq={seq}  steps={args.steps}  batch={args.batch}  lr={args.lr}  "
        f"detach_gloss_emb={detach_gloss_emb}  device={device}"
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / max(1, args.warmup))
        * 0.5
        * (1.0 + math.cos(math.pi * min(1.0, s / max(1, args.steps)))),
    )

    # Dedicated batch generator so Arm A and Arm B see the exact same batch order
    data_rng = torch.Generator().manual_seed(args.seed)
    menu_rng = np.random.default_rng(args.seed + 1000)

    chunk_uniques = None
    if use_menu:
        t_pre = time.time()
        chunk_uniques = precompute_chunk_td_uniques(chunks_np, gspec["vocab_to_td"].cpu().numpy())
        print(f"precomputed window train_dynamic uniques for {len(chunk_uniques):,} chunks ({time.time() - t_pre:.2f}s)")

    run_dir = HERE / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)

    active_seen = gspec["active_seen_ids"]
    n_active = len(active_seen)
    v2as = gspec["vocab_to_active_seen"]
    v2td = gspec["vocab_to_td"]
    td_token_ids = gspec["td_token_ids"]

    history = []
    step0_stats = {}
    t0 = time.time()

    for step in range(args.steps):
        idx = torch.randint(0, len(chunks), (args.batch,), generator=data_rng)
        c = chunks[idx].to(device, non_blocking=True)
        x, y = c[:, :-1], c[:, 1:]  # (B, T)

        if not use_menu:
            with autocast(device):
                q = model.hidden(x)
                lg = model.vocab_logits(q)
            loss = F.cross_entropy(lg.float().reshape(-1, V), y.reshape(-1))
            base_loss_val = loss.item()
            dyn_loss_val = 0.0
        else:
            menu_idx_np, slot_lut_np = sample_window_menus(idx.numpy(), chunk_uniques, 100, args.k, menu_rng)
            menu_idx = torch.from_numpy(menu_idx_np).to(device, non_blocking=True)   # (B, K)
            slot_lut = torch.from_numpy(slot_lut_np).to(device, non_blocking=True)   # (B, 100)

            with autocast(device):
                E_all_td = model.encode_options(gspec["td_gids"], gspec["td_gmask"], active_seen)  # (100, d)
                tok_emb = model.build_closed_loop_inputs(x, v2td, E_all_td)
                q = model.hidden_from_embeds(tok_emb)  # (B, T, d)
                static_lg = model.vocab_logits(q, active_seen)  # (B, T, 8092)
                E_menu = E_all_td[menu_idx]  # (B, K, d)
                dyn_lg = torch.einsum("btd,bkd->btk", q, E_menu)  # (B, T, K)

            if step == 0:
                s_std = static_lg.float().std().item()
                d_std = dyn_lg.float().std().item()
                ratio = d_std / max(1e-12, s_std)
                step0_stats = {
                    "static_logit_std": s_std,
                    "dynamic_logit_std": d_std,
                    "dyn_to_static_std_ratio": ratio,
                }
                print(
                    f"[STEP-0 CHECK] static_logit_std={s_std:.4f}  dyn_logit_std={d_std:.4f}  "
                    f"ratio={ratio:.4f}x  (assertion: 0.5x <= ratio <= 2.0x)"
                )
                assert 0.5 <= ratio <= 2.0, (
                    f"Step-0 dynamic/static logit std ratio {ratio:.4f} outside [0.5, 2.0]!"
                )

            unified_lg = torch.cat([static_lg, dyn_lg], dim=-1).float()  # (B, T, 8092 + K)

            # Build unified targets:
            # - active static token -> 0..8091
            # - train_dynamic token in window menu -> 8092 + slot
            # - overflow train_dynamic token -> -100 (ignored)
            as_idx = v2as[y]  # (B, T), >=0 if static active else -1
            td_idx = v2td[y]  # (B, T), >=0 if train_dynamic else -1
            is_td = td_idx >= 0
            # Look up slot in per-window menu
            slot = slot_lut.gather(1, td_idx.clamp(min=0))  # (B, T), 0..K-1 or -1
            dyn_tgt = torch.where(slot >= 0, n_active + slot, torch.full_like(slot, -100))
            tgt = torch.where(is_td, dyn_tgt, as_idx)

            per_tok = F.cross_entropy(
                unified_lg.reshape(-1, n_active + args.k),
                tgt.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).view_as(y)
            valid = tgt != -100
            loss = per_tok[valid].mean()
            with torch.no_grad():
                base_loss_val = per_tok[~is_td].mean().item()
                td_valid = is_td & valid
                dyn_loss_val = per_tok[td_valid].mean().item() if td_valid.any() else 0.0

        assert torch.isfinite(loss), f"Non-finite loss at step {step}: {loss.item()}"

        opt.zero_grad(set_to_none=True)
        loss.backward()

        if use_menu and step == 0:
            # Verify deleted train_dynamic rows in self.emb.weight received ZERO gradient
            td_grad_max = model.emb.weight.grad[td_token_ids].abs().max().item()
            print(f"[STEP-0 CHECK] max |grad| on deleted 100 train_dynamic W_vocab rows = {td_grad_max:.2e}")
            assert td_grad_max == 0.0, f"Deleted train_dynamic W_vocab rows received grad {td_grad_max}!"
            # Verify E_opt received nonzero gradient
            opt_grad_norm = sum(p.grad.float().pow(2).sum().item() for p in model.opt_enc.parameters() if p.grad is not None) ** 0.5
            print(f"[STEP-0 CHECK] E_opt grad norm = {opt_grad_norm:.4f}")
            assert opt_grad_norm > 0.0, "E_opt received zero gradient!"

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            el = time.time() - t0
            if use_menu:
                print(
                    f"step {step:>6}/{args.steps}  loss {loss.item():.4f}  "
                    f"static {base_loss_val:.4f}  dyn {dyn_loss_val:.4f}  "
                    f"lr {sched.get_last_lr()[0]:.2e}  ({el:.0f}s)"
                )
            else:
                print(
                    f"step {step:>6}/{args.steps}  loss {loss.item():.4f}  "
                    f"lr {sched.get_last_lr()[0]:.2e}  ({el:.0f}s)"
                )

        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            ev = quick_val_eval(model, args.arm, vchunks, gspec, device, k=args.k)
            ev["step"] = step + 1
            ev["elapsed_s"] = round(time.time() - t0, 1)
            history.append(ev)
            if use_menu:
                print(
                    f"  [VAL step {step + 1}] v_base_loss={ev['val_v_base_loss']:.4f}  "
                    f"false_fire={ev['val_false_fire']:.3%}  "
                    f"seen_top1={ev['val_seen_top1']:.2%}  "
                    f"seen_fire={ev['val_seen_fire']:.2%}  "
                    f"seen_in_menu={ev['val_seen_in_menu']:.2%}"
                )
            else:
                print(
                    f"  [VAL step {step + 1}] all_loss={ev['val_all_loss']:.4f}  "
                    f"v_base_loss={ev['val_v_base_loss']:.4f}"
                )

    total_s = time.time() - t0
    peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    ckpt = {
        "model": model.state_dict(),
        "args": vars(args),
        "seq": seq,
        "vocab": V,
        "params": n_params,
        "opt_params": n_opt,
        "step0_stats": step0_stats,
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
