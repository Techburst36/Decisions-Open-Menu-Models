#!/usr/bin/env python3
"""Train Arms B1, B2, and B3 for Experiment 09b (2x2 Factorial).

Arms:
  --arm b1_order_enc    : Order-aware E_opt + free per-dim gain; 100 permanent train_dynamic only
  --arm b2_stoch_bridge : Exact 09 mean-pool E_opt; 100 permanent + 300 stochastic bridge
  --arm b3_combined     : Order-aware E_opt + free per-dim gain + 300 stochastic bridge

All arms match 09_disjoint_menu's trunk init (bitwise identical under seed=0), batch order,
optimizer, LR schedule, and step-0 assertions (dynamic/static logit std in 0.5x-2.0x;
max |grad| on deleted 100 train_dynamic W_vocab rows == 0.00e+00).
"""
import argparse
import functools
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
EXP09_DIR = HERE.parent / "09_disjoint_menu"
DATA_DIR_DEFAULT = HERE.parent / "01_unified_menu" / "data" / "tinystories"
sys.path.insert(0, str(HERE))
from model import DisjointMenuLMv2, load_stoch_spec  # noqa: E402


def _load_exp09(alias: str, path: Path):
    saved_model = sys.modules.get("model")
    spec_m = importlib.util.spec_from_file_location("exp09_model_tmp", EXP09_DIR / "model.py")
    mod_m = importlib.util.module_from_spec(spec_m)
    spec_m.loader.exec_module(mod_m)
    sys.modules["model"] = mod_m
    try:
        spec = importlib.util.spec_from_file_location(alias, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if saved_model is not None:
            sys.modules["model"] = saved_model
        else:
            sys.modules.pop("model", None)
    return mod


_exp09_train = _load_exp09("exp09_train", EXP09_DIR / "train.py")
precompute_chunk_td_uniques = _exp09_train.precompute_chunk_td_uniques
quick_val_eval = _exp09_train.quick_val_eval
sample_window_menus = _exp09_train.sample_window_menus

print = functools.partial(print, flush=True)


def autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


def precompute_chunk_pool400_uniques(chunks_np: np.ndarray, v2p400_np: np.ndarray):
    """For every chunk, precompute:
      - td_uniques: unique permanent train_dynamic indices (0..99) in targets c[:, 1:]
      - stoch_uniques: unique stoch_dynamic indices (100..399) anywhere in the chunk c[:, :]
        (so dropping a stoch word is 100% consistent across inputs & targets in that window).
    """
    mapped_all = v2p400_np[chunks_np]  # (N, T+1)
    mapped_tgt = mapped_all[:, 1:]     # (N, T)
    td_uniques = []
    stoch_uniques = []
    for row_all, row_tgt in zip(mapped_all, mapped_tgt):
        td_u = np.unique(row_tgt[(row_tgt >= 0) & (row_tgt < 100)]).astype(np.int64)
        st_u = np.unique(row_all[row_all >= 100]).astype(np.int64)
        td_uniques.append(td_u)
        stoch_uniques.append(st_u)
    return td_uniques, stoch_uniques


def sample_stoch_window_menus(
    batch_indices: np.ndarray,
    td_uniques: list[np.ndarray],
    stoch_uniques: list[np.ndarray],
    stoch_drop_probs: np.ndarray,
    k: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Build per-window K=16 menus with permanent td + POS-balanced stochastic deletion.

    Returns:
      menu_idx: (B, K) int64 indices into 0..399
      slot_lut: (B, 400) int64 mapping pool idx -> slot in 0..K-1, or -1 if absent
      drop_mask: (B, 400) bool, True for all 0..99 and for dropped stoch words in window b
      raw_overflow_wins: count of windows where raw (td + stoch_dropped) > K
      n_dropped_tot: total unique dynamic targets across batch
    """
    B = len(batch_indices)
    menu_idx = np.empty((B, k), dtype=np.int64)
    slot_lut = np.full((B, 400), -1, dtype=np.int64)
    drop_mask = np.zeros((B, 400), dtype=bool)
    drop_mask[:, :100] = True  # permanent 100 train_dynamic always dropped on inputs
    all_pool = np.arange(400, dtype=np.int64)

    raw_overflow_wins = 0
    n_dropped_tot = 0

    for b, ci in enumerate(batch_indices):
        td_p = td_uniques[int(ci)]      # values in 0..99
        st_p = stoch_uniques[int(ci)]   # values in 100..399

        if len(st_p) > 0:
            probs = stoch_drop_probs[st_p - 100]
            dropped_st = st_p[rng.random(len(st_p)) < probs]
        else:
            dropped_st = np.empty(0, dtype=np.int64)

        raw_total = len(td_p) + len(dropped_st)
        if raw_total > k:
            raw_overflow_wins += 1
            # Keep all permanent td (up to k), and cap stoch drops to remaining slots
            if len(td_p) >= k:
                td_kept = rng.choice(td_p, size=k, replace=False) if len(td_p) > k else td_p
                st_kept = np.empty(0, dtype=np.int64)
            else:
                td_kept = td_p
                st_kept = rng.choice(dropped_st, size=k - len(td_p), replace=False)
        else:
            td_kept = td_p
            st_kept = dropped_st

        if len(st_kept) > 0:
            drop_mask[b, st_kept] = True

        targets_kept = np.concatenate([td_kept, st_kept])
        n_dropped_tot += len(targets_kept)

        # Pad remaining slots with random distractors from pool400 EXCLUDING all words
        # present in this window (so non-dropped stoch words occurring in window b are
        # never accidentally masked to -inf as distractors!).
        n_need = k - len(targets_kept)
        if n_need > 0:
            avail_mask = np.ones(400, dtype=bool)
            if len(td_p) > 0:
                avail_mask[td_p] = False
            if len(st_p) > 0:
                avail_mask[st_p] = False
            avail = all_pool[avail_mask]
            distractors = rng.choice(avail, size=n_need, replace=False)
            chosen = np.concatenate([targets_kept, distractors])
        else:
            chosen = targets_kept.copy()

        rng.shuffle(chosen)
        menu_idx[b] = chosen
        slot_lut[b, chosen] = np.arange(k, dtype=np.int64)

    return menu_idx, slot_lut, drop_mask, raw_overflow_wins, n_dropped_tot


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["b1_order_enc", "b2_stoch_bridge", "b3_combined"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default=str(DATA_DIR_DEFAULT))
    ap.add_argument("--glosses", default=str(EXP09_DIR / "glosses.json"))
    ap.add_argument("--stoch-glosses", default=str(HERE / "stoch_glosses.json"))
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--opt-dropout", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    use_order = args.arm in ("b1_order_enc", "b3_combined")
    use_stoch = args.arm in ("b2_stoch_bridge", "b3_combined")
    encoder_type = "order" if use_order else "mean"

    device = torch.device(args.device)
    data_dir = Path(args.data)
    meta = json.loads((data_dir / "meta.json").read_text())
    seq = int(meta["seq"])

    gspec = load_stoch_spec(Path(args.glosses), Path(args.stoch_glosses), device)
    V = gspec["V"]
    active_seen = gspec["active_seen_ids"]
    n_active = len(active_seen)
    v2as = gspec["vocab_to_active_seen"]
    v2td = gspec["vocab_to_td"]
    v2p400 = gspec["vocab_to_p400"]
    p400_to_active = gspec["p400_to_active"]
    td_token_ids = gspec["td_token_ids"]

    z = np.load(data_dir / "data.npz")
    chunks_np = z["chunks"].astype(np.int64)
    vchunks = torch.from_numpy(z["val_chunks"].astype(np.int64))
    chunks = torch.from_numpy(chunks_np)

    # Bitwise-identical trunk init to 09_disjoint_menu Arm A / Arm B
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = DisjointMenuLMv2(
        vocab=V,
        d=args.d,
        layers=args.layers,
        heads=args.heads,
        ctx=seq,
        encoder_type=encoder_type,
        opt_dropout=args.opt_dropout,
        detach_gloss_emb=True,
    ).to(device)
    if use_order:
        model.sync_order_init_gain(active_seen)

    n_params = sum(p.numel() for p in model.parameters())
    n_opt = sum(p.numel() for n, p in model.named_parameters() if n.startswith("opt_enc"))
    print(
        f"arm={args.arm}  name={args.name}  encoder={encoder_type}  stoch={use_stoch}  "
        f"params={n_params / 1e6:.3f}M (trunk {(n_params - n_opt) / 1e6:.3f}M, E_opt {n_opt / 1e3:.1f}k)  "
        f"steps={args.steps}  batch={args.batch}  lr={args.lr}  device={device}"
    )

    # Optimizer: for order-aware encoder, exclude out_gain (and 1D norm/pos params in E_opt)
    # from weight decay so AdamW doesn't squash ||E_opt|| below ||W_vocab||!
    # For B2 (mean-pool), keep exact 09 AdamW param setup (zero confound).
    if use_order:
        no_decay_names = {"opt_enc.out_gain", "opt_enc.pool_q", "opt_enc.gloss_pos"}
        decay_p, nodecay_p = [], []
        for n, p in model.named_parameters():
            if n in no_decay_names or (n.startswith("opt_enc.") and p.ndim == 1):
                nodecay_p.append(p)
            else:
                decay_p.append(p)
        opt = torch.optim.AdamW(
            [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
            lr=args.lr,
            betas=(0.9, 0.95),
        )
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))

    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / max(1, args.warmup))
        * 0.5
        * (1.0 + math.cos(math.pi * min(1.0, s / max(1, args.steps)))),
    )

    # Identical batch sequence to 09 Arm A / Arm B
    data_rng = torch.Generator().manual_seed(args.seed)
    menu_rng = np.random.default_rng(args.seed + 1000)

    t_pre = time.time()
    if use_stoch:
        td_uniques, stoch_uniques = precompute_chunk_pool400_uniques(chunks_np, v2p400.cpu().numpy())
        print(
            f"precomputed pool400 uniques ({time.time() - t_pre:.2f}s) | "
            f"drop_rates={gspec['drop_rates']}"
        )
    else:
        chunk_td_uniques = precompute_chunk_td_uniques(chunks_np, v2td.cpu().numpy())
        print(f"precomputed 100-word train_dynamic uniques ({time.time() - t_pre:.2f}s)")

    run_dir = HERE / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)

    history = []
    step0_stats = {}
    tot_raw_ov = 0
    tot_wins = 0
    tot_dyn_targets = 0
    t0 = time.time()

    for step in range(args.steps):
        idx = torch.randint(0, len(chunks), (args.batch,), generator=data_rng)
        c = chunks[idx].to(device, non_blocking=True)
        x, y = c[:, :-1], c[:, 1:]  # (B, T)

        if not use_stoch:
            menu_idx_np, slot_lut_np = sample_window_menus(idx.numpy(), chunk_td_uniques, 100, args.k, menu_rng)
            menu_idx = torch.from_numpy(menu_idx_np).to(device, non_blocking=True)
            slot_lut = torch.from_numpy(slot_lut_np).to(device, non_blocking=True)

            with autocast(device):
                E_all = model.encode_options(gspec["td_gids"], gspec["td_gmask"], active_seen)  # (100, d)
                tok_emb = model.build_closed_loop_inputs(x, v2td, E_all)
                q = model.hidden_from_embeds(tok_emb)
                static_lg = model.vocab_logits(q, active_seen)  # (B, T, 8092)
                E_menu = E_all[menu_idx]  # (B, K, d)
                dyn_lg = torch.einsum("btd,bkd->btk", q, E_menu)

            if step == 0:
                s_std = static_lg.float().std().item()
                d_std = dyn_lg.float().std().item()
                ratio = d_std / max(1e-12, s_std)
                step0_stats = {"static_logit_std": s_std, "dynamic_logit_std": d_std, "dyn_to_static_std_ratio": ratio}
                print(f"[STEP-0 CHECK] static_logit_std={s_std:.4f}  dyn_logit_std={d_std:.4f}  ratio={ratio:.4f}x")
                assert 0.5 <= ratio <= 2.0, f"Step-0 ratio {ratio:.4f} outside [0.5, 2.0]!"

            unified_lg = torch.cat([static_lg, dyn_lg], dim=-1).float()
            as_idx = v2as[y]
            td_idx = v2td[y]
            is_dyn_tgt = td_idx >= 0
            slot = slot_lut.gather(1, td_idx.clamp(min=0))
            dyn_tgt = torch.where(slot >= 0, n_active + slot, torch.full_like(slot, -100))
            tgt = torch.where(is_dyn_tgt, dyn_tgt, as_idx)
        else:
            menu_idx_np, slot_lut_np, drop_mask_np, raw_ov, n_drop = sample_stoch_window_menus(
                idx.numpy(), td_uniques, stoch_uniques, gspec["stoch_drop_probs"], args.k, menu_rng
            )
            tot_raw_ov += raw_ov
            tot_wins += args.batch
            tot_dyn_targets += n_drop

            menu_idx = torch.from_numpy(menu_idx_np).to(device, non_blocking=True)    # (B, K) in 0..399
            slot_lut = torch.from_numpy(slot_lut_np).to(device, non_blocking=True)    # (B, 400)
            drop_mask = torch.from_numpy(drop_mask_np).to(device, non_blocking=True)  # (B, 400) bool

            with autocast(device):
                E_all = model.encode_options(gspec["p400_gids"], gspec["p400_gmask"], active_seen)  # (400, d)
                tok_emb = model.build_stoch_closed_loop_inputs(x, v2p400, drop_mask, E_all)
                q = model.hidden_from_embeds(tok_emb)
                static_lg = model.vocab_logits(q, active_seen)  # (B, T, 8092)
                E_menu = E_all[menu_idx]  # (B, K, d)
                dyn_lg = torch.einsum("btd,bkd->btk", q, E_menu)  # (B, T, K)

            if step == 0:
                s_std = static_lg.float().std().item()
                d_std = dyn_lg.float().std().item()
                ratio = d_std / max(1e-12, s_std)
                step0_stats = {"static_logit_std": s_std, "dynamic_logit_std": d_std, "dyn_to_static_std_ratio": ratio}
                print(f"[STEP-0 CHECK] static_logit_std={s_std:.4f}  dyn_logit_std={d_std:.4f}  ratio={ratio:.4f}x")
                assert 0.5 <= ratio <= 2.0, f"Step-0 ratio {ratio:.4f} outside [0.5, 2.0]!"

            # Strictly mask static rows for EVERY stoch_dynamic word present in M_dyn[b]
            # (both dropped targets AND random distractors -> 100% strict disjointness!).
            static_lg_f = static_lg.float()
            mask_active_idx = p400_to_active[menu_idx]  # (B, K), -1 for 0..99, 0..8091 for stoch
            has_static = mask_active_idx >= 0           # (B, K)
            # Build (B, 8092) boolean mask cleanly via scatter_ on a small tensor
            row_mask = torch.zeros((args.batch, n_active), dtype=torch.bool, device=device)
            row_mask.scatter_(1, mask_active_idx.clamp(min=0), has_static)
            static_lg_f = static_lg_f.masked_fill(row_mask[:, None, :], float("-inf"))

            unified_lg = torch.cat([static_lg_f, dyn_lg.float()], dim=-1)  # (B, T, 8092 + K)

            # Build targets:
            # - If y is in pool400 AND dropped in window b -> dynamic target (8092 + slot, or -100 if overflow)
            # - Otherwise -> static active target v2as[y] (guaranteed unmasked!)
            as_idx = v2as[y]
            p_idx = v2p400[y]
            in_pool = p_idx >= 0
            is_dyn_tgt = drop_mask.gather(1, p_idx.clamp(min=0)) & in_pool
            slot = slot_lut.gather(1, p_idx.clamp(min=0))
            dyn_tgt = torch.where(slot >= 0, n_active + slot, torch.full_like(slot, -100))
            tgt = torch.where(is_dyn_tgt, dyn_tgt, as_idx)

            if step == 0:
                # Sanity check: NO static target was masked to -inf!
                static_tgts_mask = (~is_dyn_tgt) & (tgt >= 0)
                gathered_s = unified_lg.gather(2, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
                assert torch.isfinite(gathered_s[static_tgts_mask]).all(), "A static target was masked to -inf!"
                print("[STEP-0 CHECK] Strict disjoint static masking verified: 0 masked static targets")

        per_tok = F.cross_entropy(
            unified_lg.reshape(-1, n_active + args.k),
            tgt.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view_as(y)
        valid = tgt != -100
        loss = per_tok[valid].mean()
        with torch.no_grad():
            base_loss_val = per_tok[~is_dyn_tgt].mean().item()
            dv = is_dyn_tgt & valid
            dyn_loss_val = per_tok[dv].mean().item() if dv.any() else 0.0

        assert torch.isfinite(loss), f"Non-finite loss at step {step}: {loss.item()}"

        opt.zero_grad(set_to_none=True)
        loss.backward()

        if step == 0:
            td_grad_max = model.emb.weight.grad[td_token_ids].abs().max().item()
            print(f"[STEP-0 CHECK] max |grad| on deleted 100 train_dynamic W_vocab rows = {td_grad_max:.2e}")
            assert td_grad_max == 0.0, f"Deleted train_dynamic W_vocab rows received grad {td_grad_max}!"
            opt_grad_norm = sum(
                p.grad.float().pow(2).sum().item() for p in model.opt_enc.parameters() if p.grad is not None
            ) ** 0.5
            print(f"[STEP-0 CHECK] E_opt grad norm = {opt_grad_norm:.4f}")
            assert opt_grad_norm > 0.0

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            el = time.time() - t0
            extra = ""
            if use_stoch:
                extra = f"  avg_dyn={tot_dyn_targets/max(1,tot_wins):.2f}  ov={tot_raw_ov/max(1,tot_wins):.2%}"
            if use_order:
                g_norm = model.opt_enc.out_gain.detach().float().norm().item()
                extra += f"  ||gain||={g_norm:.3f}"
            print(
                f"step {step:>6}/{args.steps}  loss {loss.item():.4f}  static {base_loss_val:.4f}  "
                f"dyn {dyn_loss_val:.4f}  lr {sched.get_last_lr()[0]:.2e}{extra}  ({el:.0f}s)"
            )

        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            ev = quick_val_eval(model, "disjoint_menu", vchunks, gspec, device, k=args.k)
            ev["step"] = step + 1
            ev["elapsed_s"] = round(time.time() - t0, 1)
            history.append(ev)
            print(
                f"  [VAL step {step + 1}] v_base_loss={ev['val_v_base_loss']:.4f}  "
                f"false_fire={ev['val_false_fire']:.3%}  "
                f"seen_top1={ev['val_seen_top1']:.2%}  "
                f"seen_fire={ev['val_seen_fire']:.2%}  "
                f"seen_in_menu={ev['val_seen_in_menu']:.2%}"
            )

    total_s = time.time() - t0
    peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    ckpt = {
        "model": model.state_dict(),
        "args": vars(args),
        "encoder_type": encoder_type,
        "use_stoch": use_stoch,
        "seq": seq,
        "vocab": V,
        "params": n_params,
        "opt_params": n_opt,
        "step0_stats": step0_stats,
        "stoch_stats": {
            "mean_dyn_per_window": tot_dyn_targets / max(1, tot_wins) if use_stoch else 0.0,
            "raw_overflow_rate": tot_raw_ov / max(1, tot_wins) if use_stoch else 0.0,
            "drop_rates": gspec["drop_rates"] if use_stoch else None,
        },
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
