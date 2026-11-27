#!/usr/bin/env python3
"""Train Arm B4 (09c_align): Order-Aware E_opt + Direct W_vocab Manifold Alignment.

Reuses:
  - 01_unified_menu/data/tinystories/{data.npz,meta.json,vocab.json}
  - 09_disjoint_menu/glosses.json (100 train_dynamic + 50 zero_shot_dynamic)
  - 09b_disjoint_fix/stoch_glosses.json (300 POS-balanced bridge glosses: 100N/100V/100A)
  - 09b_disjoint_fix/model.py (exact B1 trunk + OrderAwareOptionEncoder, dropout=0.1)

Key changes vs B1/B3:
  1. Zero prior inflation: exact 09 CE regime (ONLY the 100 train_dynamic deleted; 300 bridge
     words stay permanently in W_vocab_active).
  2. Direct manifold-alignment loss L_align = 0.5 * sq_l2(sum over d) + 0.5 * cos_loss
     from E_opt(gloss_w) -> stopgrad(W_vocab[w]) on stratified m=64 minibatches of the 300
     bridge words, ramped linearly 0.0 -> 0.5 over steps 0..2000 then held at 0.5.
  3. AdamW weight_decay=0.0 for ALL 1D parameters (norms, gains, biases), 0.1 on 2D matrices.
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
EXP09B_DIR = HERE.parent / "09b_disjoint_fix"
DATA_DIR_DEFAULT = HERE.parent / "01_unified_menu" / "data" / "tinystories"

print = functools.partial(print, flush=True)


def _load_mod(alias: str, path: Path, swap_model: Path | None = None):
    saved = sys.modules.get("model")
    if swap_model is not None:
        sm = importlib.util.spec_from_file_location(f"{alias}_m", swap_model)
        mm = importlib.util.module_from_spec(sm)
        sm.loader.exec_module(mm)
        sys.modules["model"] = mm
    try:
        spec = importlib.util.spec_from_file_location(alias, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if swap_model is not None:
            if saved is not None:
                sys.modules["model"] = saved
            else:
                sys.modules.pop("model", None)
    return mod


_m09b = _load_mod("exp09b_model", EXP09B_DIR / "model.py")
DisjointMenuLMv2 = _m09b.DisjointMenuLMv2
load_stoch_spec = _m09b.load_stoch_spec

_t09 = _load_mod("exp09_train", EXP09_DIR / "train.py", swap_model=EXP09_DIR / "model.py")
precompute_chunk_td_uniques = _t09.precompute_chunk_td_uniques
quick_val_eval = _t09.quick_val_eval
sample_window_menus = _t09.sample_window_menus


def autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


def sample_stratified_bridge_batch(m: int, step: int, rng: np.random.Generator) -> np.ndarray:
    """Sample m indices from the 300 bridge words (0..99 N, 100..199 V, 200..299 A),
    stratified equally across POS with rotating remainder."""
    base = m // 3
    rem = m % 3
    counts = [base, base, base]
    for r in range(rem):
        counts[(step + r) % 3] += 1
    idx_n = rng.choice(100, size=counts[0], replace=False)
    idx_v = 100 + rng.choice(100, size=counts[1], replace=False)
    idx_a = 200 + rng.choice(100, size=counts[2], replace=False)
    return np.concatenate([idx_n, idx_v, idx_a]).astype(np.int64)


def compute_align_loss(e: torch.Tensor, w_target: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    """Scale-matched manifold alignment loss (sum squared L2 over d=256 + cosine distance)."""
    ef = e.float()
    wf = w_target.float()
    sq_l2 = (ef - wf).pow(2).sum(dim=-1).mean()
    cos_loss = (1.0 - F.cosine_similarity(ef, wf, dim=-1)).mean()
    l_align = 0.5 * sq_l2 + 0.5 * cos_loss
    return l_align, float(sq_l2.item()), float(cos_loss.item())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="b4_align")
    ap.add_argument("--data", default=str(DATA_DIR_DEFAULT))
    ap.add_argument("--glosses", default=str(EXP09_DIR / "glosses.json"))
    ap.add_argument("--stoch-glosses", default=str(EXP09B_DIR / "stoch_glosses.json"))
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--opt-dropout", type=float, default=0.1)
    ap.add_argument("--align-batch", type=int, default=64)
    ap.add_argument("--align-weight", type=float, default=0.5)
    ap.add_argument("--align-ramp", type=int, default=2000)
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

    gspec = load_stoch_spec(Path(args.glosses), Path(args.stoch_glosses), device)
    V = gspec["V"]
    active_seen = gspec["active_seen_ids"]  # 8,092 (ONLY 100 train_dynamic deleted)
    n_active = len(active_seen)
    v2as = gspec["vocab_to_active_seen"]
    v2td = gspec["vocab_to_td"]
    td_token_ids = gspec["td_token_ids"]

    # 300 bridge words (100N [0..99], 100V [100..199], 100A [200..299])
    bridge_tids = gspec["stoch_token_ids"]           # (300,)
    bridge_gids = gspec["p400_gids"][100:]           # (300, L)
    bridge_gmask = gspec["p400_gmask"][100:]         # (300, L)
    # Verify exact POS ordering in bridge pool
    bridge_pos = [e["pos"] for e in gspec["stoch_entries"]]
    assert all(p == "noun" for p in bridge_pos[:100])
    assert all(p == "verb" for p in bridge_pos[100:200])
    assert all(p == "adj" for p in bridge_pos[200:300])

    z = np.load(data_dir / "data.npz")
    chunks_np = z["chunks"].astype(np.int64)
    vchunks = torch.from_numpy(z["val_chunks"].astype(np.int64))
    chunks = torch.from_numpy(chunks_np)

    # Bitwise-identical 5.322M trunk init to 09 Arm A / B0 and 09b B1-B3
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = DisjointMenuLMv2(
        vocab=V,
        d=args.d,
        layers=args.layers,
        heads=args.heads,
        ctx=seq,
        encoder_type="order",
        opt_dropout=args.opt_dropout,
        detach_gloss_emb=True,
    ).to(device)
    model.sync_order_init_gain(active_seen)

    n_params = sum(p.numel() for p in model.parameters())
    n_opt = sum(p.numel() for n, p in model.named_parameters() if n.startswith("opt_enc"))

    # AdamW: weight_decay=0.0 for ALL 1D parameters (norms, norm gains, biases),
    # weight_decay=0.1 on 2D matrices only.
    decay_p = [p for p in model.parameters() if p.ndim >= 2]
    nodecay_p = [p for p in model.parameters() if p.ndim < 2]
    n_decay = sum(p.numel() for p in decay_p)
    n_nodecay = sum(p.numel() for p in nodecay_p)
    print(
        f"arm=b4_align  name={args.name}  params={n_params / 1e6:.3f}M "
        f"(trunk {(n_params - n_opt) / 1e6:.3f}M, E_opt {n_opt / 1e3:.1f}k; "
        f"wd0.1={n_decay/1e6:.3f}M, wd0.0={n_nodecay/1e3:.1f}k)  "
        f"align_w={args.align_weight} ramp={args.align_ramp} m={args.align_batch}  "
        f"steps={args.steps}  device={device}"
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

    # Identical batch order & menu RNG to 09 Arm B0 / 09b Arm B1
    data_rng = torch.Generator().manual_seed(args.seed)
    menu_rng = np.random.default_rng(args.seed + 1000)
    align_rng = np.random.default_rng(args.seed + 2000)

    t_pre = time.time()
    chunk_td_uniques = precompute_chunk_td_uniques(chunks_np, v2td.cpu().numpy())
    print(f"precomputed 100-word train_dynamic uniques ({time.time() - t_pre:.2f}s)")

    # Standalone pre-training check: verify L_align produces EXACT ZERO gradient into W_vocab
    # and nonzero gradient into E_opt!
    opt.zero_grad(set_to_none=True)
    with autocast(device):
        e_chk = model.encode_options(bridge_gids[: args.align_batch], bridge_gmask[: args.align_batch], active_seen)
    w_chk = model.emb.weight.index_select(0, bridge_tids[: args.align_batch]).detach()
    la_chk, sq_chk, cos_chk = compute_align_loss(e_chk, w_chk)
    la_chk.backward()
    emb_g = 0.0 if model.emb.weight.grad is None else model.emb.weight.grad.abs().max().item()
    opt_g = sum(p.grad.float().pow(2).sum().item() for p in model.opt_enc.parameters() if p.grad is not None) ** 0.5
    print(
        f"[STEP-0 ALIGN CHECK] L_align={la_chk.item():.4f} (sq_l2={sq_chk:.4f}, cos_loss={cos_chk:.4f})  "
        f"max|grad W_vocab|={emb_g:.2e}  E_opt grad norm={opt_g:.4f}"
    )
    assert emb_g == 0.0, f"L_align leaked gradient {emb_g} into W_vocab!"
    assert opt_g > 0.0, "L_align produced zero gradient into E_opt!"
    opt.zero_grad(set_to_none=True)

    run_dir = HERE / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)

    history = []
    step0_stats = {}
    t0 = time.time()

    for step in range(args.steps):
        idx = torch.randint(0, len(chunks), (args.batch,), generator=data_rng)
        c = chunks[idx].to(device, non_blocking=True)
        x, y = c[:, :-1], c[:, 1:]

        menu_idx_np, slot_lut_np = sample_window_menus(idx.numpy(), chunk_td_uniques, 100, args.k, menu_rng)
        menu_idx = torch.from_numpy(menu_idx_np).to(device, non_blocking=True)
        slot_lut = torch.from_numpy(slot_lut_np).to(device, non_blocking=True)

        # Stratified bridge minibatch for direct W_vocab manifold alignment
        mb_np = sample_stratified_bridge_batch(args.align_batch, step, align_rng)
        mb = torch.from_numpy(mb_np).to(device, non_blocking=True)

        with autocast(device):
            E_td = model.encode_options(gspec["td_gids"], gspec["td_gmask"], active_seen)  # (100, d)
            tok_emb = model.build_closed_loop_inputs(x, v2td, E_td)
            q = model.hidden_from_embeds(tok_emb)
            static_lg = model.vocab_logits(q, active_seen)  # (B, T, 8092)
            E_menu = E_td[menu_idx]  # (B, K, d)
            dyn_lg = torch.einsum("btd,bkd->btk", q, E_menu)

            # Encode 64 stratified bridge glosses (detached W_vocab lookup)
            e_bridge = model.encode_options(bridge_gids[mb], bridge_gmask[mb], active_seen)

        if step == 0:
            s_std = static_lg.float().std().item()
            d_std = dyn_lg.float().std().item()
            ratio = d_std / max(1e-12, s_std)
            step0_stats = {
                "static_logit_std": s_std,
                "dynamic_logit_std": d_std,
                "dyn_to_static_std_ratio": ratio,
                "align_w_vocab_grad_max": emb_g,
            }
            print(f"[STEP-0 CHECK] static_logit_std={s_std:.4f}  dyn_logit_std={d_std:.4f}  ratio={ratio:.4f}x")
            assert 0.5 <= ratio <= 2.0, f"Step-0 ratio {ratio:.4f} outside [0.5, 2.0]!"

        unified_lg = torch.cat([static_lg, dyn_lg], dim=-1).float()
        as_idx = v2as[y]
        td_idx = v2td[y]
        is_td = td_idx >= 0
        slot = slot_lut.gather(1, td_idx.clamp(min=0))
        dyn_tgt = torch.where(slot >= 0, n_active + slot, torch.full_like(slot, -100))
        tgt = torch.where(is_td, dyn_tgt, as_idx)

        per_tok = F.cross_entropy(
            unified_lg.reshape(-1, n_active + args.k),
            tgt.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view_as(y)
        valid = tgt != -100
        l_ce = per_tok[valid].mean()

        # Direct manifold-alignment auxiliary loss onto stopgrad(W_vocab[w])
        w_bridge = model.emb.weight.index_select(0, bridge_tids[mb]).detach()
        l_align, sq_val, cos_val = compute_align_loss(e_bridge, w_bridge)
        lam = args.align_weight * min(1.0, step / max(1, args.align_ramp))
        loss = l_ce + lam * l_align

        with torch.no_grad():
            base_loss_val = per_tok[~is_td].mean().item()
            td_valid = is_td & valid
            dyn_loss_val = per_tok[td_valid].mean().item() if td_valid.any() else 0.0

        assert torch.isfinite(loss), f"Non-finite loss at step {step}: {loss.item()}"

        opt.zero_grad(set_to_none=True)
        loss.backward()

        if step == 0:
            td_grad_max = model.emb.weight.grad[td_token_ids].abs().max().item()
            print(f"[STEP-0 CHECK] max |grad| on deleted 100 train_dynamic W_vocab rows = {td_grad_max:.2e}")
            assert td_grad_max == 0.0, f"Deleted train_dynamic W_vocab rows received grad {td_grad_max}!"

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            el = time.time() - t0
            g_norm = model.opt_enc.out_gain.detach().float().norm().item()
            print(
                f"step {step:>6}/{args.steps}  ce {l_ce.item():.4f} (st {base_loss_val:.4f} dyn {dyn_loss_val:.4f})  "
                f"align {l_align.item():.4f} (l2 {sq_val:.3f} cos {1.0 - cos_val:+.3f} lam {lam:.2f})  "
                f"||gain||={g_norm:.3f}  lr {sched.get_last_lr()[0]:.2e}  ({el:.0f}s)"
            )

        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            ev = quick_val_eval(model, "disjoint_menu", vchunks, gspec, device, k=args.k)
            ev["step"] = step + 1
            ev["elapsed_s"] = round(time.time() - t0, 1)
            ev["train_align_loss"] = float(l_align.item())
            ev["train_align_cos"] = float(1.0 - cos_val)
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
        "encoder_type": "order",
        "use_stoch": False,
        "use_align": True,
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
