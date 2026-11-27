#!/usr/bin/env python3
"""Zero-training diagnostic on existing 09_disjoint_menu Arm B checkpoint.

Measures:
  1. Manifold alignment: cos(E_opt(gloss_w), W_vocab_B[w]) & L2 norms by POS for the
     50 zero_shot_dynamic words vs global W_vocab_active norm.
  2. Logit margin gap: mean/median (max(static_logits) - true_dyn_logit) on positions
     where the true dynamic option won in-menu top-1 yet lost to static vocab, by POS.
  3. Training exposure balance: actual train-set token share across the 100 train_dynamic
     words by POS (nouns / verbs / adjectives).
  4. Oracle scalar-bias probe (diagnostic only): sweep additive bias b in
     [0.0, 0.5, 1.0, 1.5, 2.0, 3.0] on dynamic logits and report
     (false_fire_rate, seen_top1, zs_top1, zs_verb_fire).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "01_unified_menu" / "data" / "tinystories"
sys.path.insert(0, str(HERE))
from eval import (  # noqa: E402
    autocast,
    load_model_from_ckpt,
    sample_distractor_menus,
    sample_target_menus,
)
from model import load_gloss_spec  # noqa: E402


@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_b_path = HERE / "runs" / "disjoint_menu" / "model.pt"
    model_b, _ = load_model_from_ckpt(ckpt_b_path, device)
    gspec = load_gloss_spec(HERE / "glosses.json", device)
    z = np.load(DATA_DIR / "data.npz")
    chunks = z["chunks"]
    vchunks = torch.from_numpy(z["val_chunks"].astype(np.int64))

    active_seen = gspec["active_seen_ids"]
    active_zs = gspec["active_zs_ids"]
    W_all = model_b.emb.weight.float()
    W_active_seen = W_all.index_select(0, active_seen)
    W_active_zs = W_all.index_select(0, active_zs)

    with autocast(device):
        E_td = model_b.encode_options(gspec["td_gids"], gspec["td_gmask"], active_seen)
        E_both = model_b.encode_options(gspec["both_gids"], gspec["both_gmask"], active_zs)
    E_td_f = E_td.float()
    E_zs_f = E_both[100:].float()

    # =========================================================================
    # 1. Manifold Alignment (50 zero_shot_dynamic words vs Arm B's own W_vocab)
    # =========================================================================
    zs_tids = gspec["zs_token_ids"]
    W_zs_static = W_all.index_select(0, zs_tids)  # (50, d)
    cos_all = F.cosine_similarity(E_zs_f, W_zs_static, dim=-1).cpu().numpy()
    w_norms = W_zs_static.norm(dim=-1).cpu().numpy()
    e_norms = E_zs_f.norm(dim=-1).cpu().numpy()
    e_td_norms = E_td_f.norm(dim=-1).cpu().numpy()

    glob_norms = W_active_seen.norm(dim=-1).cpu().numpy()
    glob_norm_mean = float(glob_norms.mean())
    glob_norm_rms = float(np.sqrt(np.mean(glob_norms ** 2)))
    # Also check norms of top-500 most frequent active tokens
    tr_counts = np.bincount(chunks[:, 1:].ravel(), minlength=gspec["V"])
    active_seen_cpu = active_seen.cpu().numpy()
    top500_idx = active_seen_cpu[np.argsort(tr_counts[active_seen_cpu])[-500:]]
    top500_norm_mean = float(W_all[top500_idx].norm(dim=-1).mean().item())

    zs_entries = gspec["zs_entries"]
    td_entries = gspec["td_entries"]
    zs_pos_list = [e["pos"] for e in zs_entries]
    td_pos_list = [e["pos"] for e in td_entries]

    print("=" * 78)
    print("1. MANIFOLD ALIGNMENT (Arm B W_vocab vs E_opt on 50 zero_shot_dynamic words)")
    print("=" * 78)
    print(f"Global W_vocab_active (8,092): mean ||w|| = {glob_norm_mean:.4f}, RMS ||w|| = {glob_norm_rms:.4f}")
    print(f"Top-500 freq W_vocab_active  : mean ||w|| = {top500_norm_mean:.4f}")
    print(f"Seen E_opt (100 words)       : mean ||e|| = {e_td_norms.mean():.4f} (std {e_td_norms.std():.4f})")
    align_stats = {}
    for p in ("all", "noun", "verb", "adj"):
        idx = [i for i, pos in enumerate(zs_pos_list) if p == "all" or pos == p]
        c_m = float(cos_all[idx].mean())
        wn_m = float(w_norms[idx].mean())
        en_m = float(e_norms[idx].mean())
        align_stats[p] = {
            "n": len(idx),
            "mean_cos": c_m,
            "mean_W_norm": wn_m,
            "mean_E_norm": en_m,
            "norm_ratio_E_over_W": en_m / wn_m,
        }
        print(
            f"  {p:4s} (n={len(idx):2d}): mean cos(E,W)={c_m:+.4f}  "
            f"mean ||W||={wn_m:.4f}  mean ||E||={en_m:.4f}  ||E||/||W||={en_m/wn_m:.3f}x"
        )
    # Also check how W_vocab norm correlates with train freq inside zero_shot
    print("  Per-POS min/max ||W_vocab_B[w]|| and lowest/highest cos examples:")
    for p in ("noun", "verb", "adj"):
        idx = [i for i, pos in enumerate(zs_pos_list) if pos == p]
        sorted_c = sorted(idx, key=lambda i: cos_all[i])
        lo = [(zs_entries[i]["word"], round(float(cos_all[i]), 3), round(float(w_norms[i]), 3)) for i in sorted_c[:3]]
        hi = [(zs_entries[i]["word"], round(float(cos_all[i]), 3), round(float(w_norms[i]), 3)) for i in sorted_c[-3:]]
        print(f"    {p:4s}: ||W|| range [{w_norms[idx].min():.3f}, {w_norms[idx].max():.3f}] | low cos={lo} | high cos={hi}")

    # =========================================================================
    # 3. Training Exposure Balance (100 train_dynamic words)
    # =========================================================================
    print("\n" + "=" * 78)
    print("3. TRAINING EXPOSURE BALANCE (100 train_dynamic words in chunks[:, 1:])")
    print("=" * 78)
    td_total_tr = sum(int(tr_counts[e["token_id"]]) for e in td_entries)
    exposure = {}
    for p in ("noun", "verb", "adj"):
        sub = [e for e in td_entries if e["pos"] == p]
        cnt = sum(int(tr_counts[e["token_id"]]) for e in sub)
        exposure[p] = {"n_words": len(sub), "train_tokens": cnt, "share": cnt / td_total_tr}
        print(
            f"  {p:4s}: {len(sub):2d} words ({len(sub)/100:.0%})  |  "
            f"{cnt:>7,} train occurrences ({cnt/td_total_tr:6.2%} of train_dynamic tokens, "
            f"mean {cnt/len(sub):,.0f}/word)"
        )
    print(f"  TOTAL: 100 words | {td_total_tr:,} train occurrences ({td_total_tr / chunks[:, 1:].size:.2%} of 20M tokens)")

    # =========================================================================
    # 2 & 4. Logit Margin Gap + Oracle Scalar-Bias Probe (on full val_chunks)
    # =========================================================================
    k = 16
    batch = 64
    v2td = gspec["vocab_to_td"]
    v2zs = gspec["vocab_to_zs"]
    v2both = gspec["vocab_to_both"]

    # Pass A: Seen mode (for V_base false-fire sweep & train_dynamic margin/sweep)
    rng_seen = np.random.default_rng(12345)
    base_max_static, base_max_dyn = [], []
    td_max_static, td_max_dyn, td_true_dyn, td_in_menu_ok, td_pos_arr = [], [], [], [], []

    for i in range(0, len(vchunks), batch):
        c = vchunks[i : i + batch].to(device)
        x, y = c[:, :-1], c[:, 1:]
        with autocast(device):
            tok_emb = model_b.build_closed_loop_inputs(x, v2td, E_td)
            q = model_b.hidden_from_embeds(tok_emb)
        qf = q.float()
        static_lg = qf @ W_active_seen.T  # (B, T, 8092)

        y_td_idx = v2td[y]
        y_zs_idx = v2zs[y]
        y_td = y_td_idx >= 0
        y_base = (~y_td) & (y_zs_idx < 0)

        if y_base.any():
            qb = qf[y_base]
            sb_max = static_lg[y_base].max(dim=-1).values
            menus = sample_distractor_menus(qb.shape[0], 100, k, rng_seen)
            menus_t = torch.from_numpy(menus).to(device)
            db_max = torch.einsum("nd,nkd->nk", qb, E_td_f[menus_t]).max(dim=-1).values
            base_max_static.append(sb_max.cpu().numpy())
            base_max_dyn.append(db_max.cpu().numpy())

        if y_td.any():
            qt = qf[y_td]
            st_max = static_lg[y_td].max(dim=-1).values
            true_td_np = y_td_idx[y_td].cpu().numpy()
            menus_np, true_slots_np = sample_target_menus(true_td_np, 100, k, rng_seen)
            menus_t = torch.from_numpy(menus_np).to(device)
            true_slots_t = torch.from_numpy(true_slots_np).to(device)
            dt = torch.einsum("nd,nkd->nk", qt, E_td_f[menus_t])
            dt_max = dt.max(dim=-1).values
            dt_true = dt.gather(1, true_slots_t[:, None]).squeeze(1)
            in_ok = dt.argmax(dim=-1) == true_slots_t

            td_max_static.append(st_max.cpu().numpy())
            td_max_dyn.append(dt_max.cpu().numpy())
            td_true_dyn.append(dt_true.cpu().numpy())
            td_in_menu_ok.append(in_ok.cpu().numpy())
            td_pos_arr.extend([td_pos_list[int(t)] for t in true_td_np])

    base_max_static = np.concatenate(base_max_static)
    base_max_dyn = np.concatenate(base_max_dyn)
    td_max_static = np.concatenate(td_max_static)
    td_max_dyn = np.concatenate(td_max_dyn)
    td_true_dyn = np.concatenate(td_true_dyn)
    td_in_menu_ok = np.concatenate(td_in_menu_ok)
    td_pos_arr = np.array(td_pos_arr)

    # Pass B: Zero-shot mode (for zero_shot_dynamic margin/sweep)
    rng_zs = np.random.default_rng(54321)
    zs_max_static, zs_max_dyn, zs_true_dyn, zs_in_menu_ok, zs_pos_arr = [], [], [], [], []
    for i in range(0, len(vchunks), batch):
        c = vchunks[i : i + batch].to(device)
        x, y = c[:, :-1], c[:, 1:]
        with autocast(device):
            tok_emb = model_b.build_closed_loop_inputs(x, v2both, E_both)
            q = model_b.hidden_from_embeds(tok_emb)
        qf = q.float()
        static_lg = qf @ W_active_zs.T  # (B, T, 8042)

        y_zs_idx = v2zs[y]
        y_zs = y_zs_idx >= 0
        if y_zs.any():
            qz = qf[y_zs]
            sz_max = static_lg[y_zs].max(dim=-1).values
            true_zs_np = y_zs_idx[y_zs].cpu().numpy()
            menus_np, true_slots_np = sample_target_menus(true_zs_np, 50, k, rng_zs)
            menus_t = torch.from_numpy(menus_np).to(device)
            true_slots_t = torch.from_numpy(true_slots_np).to(device)
            dz = torch.einsum("nd,nkd->nk", qz, E_zs_f[menus_t])
            dz_max = dz.max(dim=-1).values
            dz_true = dz.gather(1, true_slots_t[:, None]).squeeze(1)
            in_ok = dz.argmax(dim=-1) == true_slots_t

            zs_max_static.append(sz_max.cpu().numpy())
            zs_max_dyn.append(dz_max.cpu().numpy())
            zs_true_dyn.append(dz_true.cpu().numpy())
            zs_in_menu_ok.append(in_ok.cpu().numpy())
            zs_pos_arr.extend([zs_pos_list[int(zidx)] for zidx in true_zs_np])

    zs_max_static = np.concatenate(zs_max_static)
    zs_max_dyn = np.concatenate(zs_max_dyn)
    zs_true_dyn = np.concatenate(zs_true_dyn)
    zs_in_menu_ok = np.concatenate(zs_in_menu_ok)
    zs_pos_arr = np.array(zs_pos_arr)

    print("\n" + "=" * 78)
    print("2. LOGIT MARGIN GAP ON MISSED DYNAMIC FIRES (won in-menu top-1, lost to static)")
    print("=" * 78)
    margin_stats = {"train_dynamic": {}, "zero_shot_dynamic": {}}
    for label, key, s_max, d_true, in_ok, p_arr in [
        ("train_dynamic", "train_dynamic", td_max_static, td_true_dyn, td_in_menu_ok, td_pos_arr),
        ("zero_shot_dynamic", "zero_shot_dynamic", zs_max_static, zs_true_dyn, zs_in_menu_ok, zs_pos_arr),
    ]:
        print(f"  [{label}]")
        for p in ("all", "noun", "verb", "adj"):
            pmask = np.ones_like(in_ok, dtype=bool) if p == "all" else (p_arr == p)
            missed = pmask & in_ok & (s_max >= d_true)
            gaps = s_max[missed] - d_true[missed]
            n_m = int(missed.sum())
            n_tot = int(pmask.sum())
            mean_g = float(gaps.mean()) if n_m else float("nan")
            med_g = float(np.median(gaps)) if n_m else float("nan")
            p25 = float(np.percentile(gaps, 25)) if n_m else float("nan")
            p75 = float(np.percentile(gaps, 75)) if n_m else float("nan")
            margin_stats[key][p] = {
                "n_missed_in_menu_ok": n_m,
                "n_total": n_tot,
                "mean_gap": mean_g,
                "median_gap": med_g,
                "iqr": [p25, p75],
            }
            print(
                f"    {p:4s}: missed={n_m:4d}/{n_tot:4d} ({n_m/max(1,n_tot):5.1%})  |  "
                f"mean gap={mean_g:.3f}  median={med_g:.3f}  IQR=[{p25:.3f}, {p75:.3f}]"
            )

    print("\n" + "=" * 78)
    print("4. ORACLE SCALAR-BIAS PROBE (diagnostic only: add b to all dynamic logits)")
    print("=" * 78)
    print(f"  {'bias b':>6s} | {'false_fire':>10s} | {'seen_top1':>9s} | {'seen_v_fire':>11s} | {'zs_top1':>8s} | {'zs_v_fire':>9s} | {'zs_v_top1':>9s} | {'zs_a_fire':>9s}")
    bias_sweep = []
    td_v = td_pos_arr == "verb"
    zs_v = zs_pos_arr == "verb"
    zs_a = zs_pos_arr == "adj"
    for b in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]:
        ff = float(np.mean((base_max_dyn + b) > base_max_static))
        s_top1 = float(np.mean(td_in_menu_ok & ((td_true_dyn + b) > td_max_static)))
        s_vfire = float(np.mean((td_max_dyn[td_v] + b) > td_max_static[td_v]))
        z_top1 = float(np.mean(zs_in_menu_ok & ((zs_true_dyn + b) > zs_max_static)))
        z_vfire = float(np.mean((zs_max_dyn[zs_v] + b) > zs_max_static[zs_v]))
        z_vtop1 = float(np.mean(zs_in_menu_ok[zs_v] & ((zs_true_dyn[zs_v] + b) > zs_max_static[zs_v])))
        z_afire = float(np.mean((zs_max_dyn[zs_a] + b) > zs_max_static[zs_a]))
        bias_sweep.append({
            "bias": b,
            "false_fire_rate": ff,
            "seen_top1": s_top1,
            "seen_verb_fire": s_vfire,
            "zs_top1": z_top1,
            "zs_verb_fire": z_vfire,
            "zs_verb_top1": z_vtop1,
            "zs_adj_fire": z_afire,
        })
        print(
            f"  {b:6.1f} | {ff:10.3%} | {s_top1:9.2%} | {s_vfire:11.2%} | "
            f"{z_top1:8.2%} | {z_vfire:9.2%} | {z_vtop1:9.2%} | {z_afire:9.2%}"
        )

    out = {
        "global_w_norm_mean": glob_norm_mean,
        "global_w_norm_rms": glob_norm_rms,
        "top500_w_norm_mean": top500_norm_mean,
        "seen_e_norm_mean": float(e_td_norms.mean()),
        "manifold_alignment": align_stats,
        "training_exposure": exposure,
        "margin_gap": margin_stats,
        "oracle_bias_sweep": bias_sweep,
    }
    out_path = HERE / "runs" / "diag_09.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved diagnostic JSON to {out_path}")


if __name__ == "__main__":
    main()
