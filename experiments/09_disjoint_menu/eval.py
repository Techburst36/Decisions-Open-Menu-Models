#!/usr/bin/env python3
"""Full evaluation for Experiment 09: Unified Disjoint Runtime Menus.

Evaluates Arm A (lm_base) and Arm B (disjoint_menu) on ALL 5 pre-registered metrics
plus the shuffled-gloss sanity control:

  1. No LM Tax: V_base val loss (Arm B <= Arm A x 1.02) & false-fire rate (< 1.0%)
     under strict distractor-only K=16 menus (zero window-cooccurrence shortcut).
  2. Seen Dynamic Selection: strict per-position K=16 + 8,092 static vocab
     (top-1 exact >= 70%, plus dynamic-fire recall and in-menu top-1).
  3. Zero-Shot Dynamic Selection: delete all 50 zero_shot_dynamic rows from
     W_vocab_active (|V_active|=8,042; total 8,058 rows), strict per-position K=16
     (top-1 exact >= 30%, plus dynamic-fire recall and in-menu top-1).
  4. Closed-Loop Re-Injection: t+1 val loss immediately following train_dynamic words
     (Arm B <= Arm A x 1.05), plus descriptive post-zero-shot t+1 loss.
  5. Runtime Deletion Probe ("no cat" test, descriptive): 50 held-out val prompts,
     free autoregressive rollout comparing Arm A normal, Arm B normal, Arm B hard-ban
     (prompt-relevant noun deleted from M_t), and Arm B zero-shot swap (50 zero-shot
     rows deleted from W_vocab + replaced by glosses in M_dyn). Reports
     roneneldan/TinyStories-33M judge PPL, 4-gram repetition, ban compliance, and
     prints 5 short qualitative samples.
  + Sanity Control (zero-train, on Arm B): permute the 16 gloss texts across slots
    at eval time (keeping slot targets fixed); verify collapse to near chance (~6.25%).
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
sys.path.insert(0, str(HERE.parent / "01_unified_menu"))
from menus import EOS, Vocab  # noqa: E402
from model import DisjointMenuLM, load_gloss_spec  # noqa: E402

print = functools.partial(print, flush=True)


def autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


def load_model_from_ckpt(ckpt_path: Path, device: torch.device) -> tuple[DisjointMenuLM, dict]:
    ckpt = torch.load(ckpt_path, map_location=device)
    a = ckpt["args"]
    model = DisjointMenuLM(
        vocab=ckpt["vocab"],
        d=a["d"],
        layers=a["layers"],
        heads=a["heads"],
        ctx=ckpt["seq"],
        use_menu=(a["arm"] == "disjoint_menu"),
        opt_hidden_mult=a.get("opt_hidden_mult", 2),
        opt_dropout=a.get("opt_dropout", 0.1),
        detach_gloss_emb=not a.get("no_detach_gloss_emb", False),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def sample_distractor_menus(n_pos: int, pool_size: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Sample n_pos independent menus of k distinct indices from 0..pool_size-1."""
    keys = rng.random((n_pos, pool_size))
    return np.argpartition(keys, k, axis=1)[:, :k].astype(np.int64)


def sample_target_menus(
    true_ids: np.ndarray,
    pool_size: int,
    k: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """For each target id in 0..pool_size-1, sample 1 true + (k-1) distinct distractors, shuffled."""
    n = len(true_ids)
    keys = rng.random((n, pool_size))
    # Force true_id to smallest key so argpartition selects true_id + (k-1) random distractors
    rows = np.arange(n)
    keys[rows, true_ids] = -1.0
    chosen = np.argpartition(keys, k, axis=1)[:, :k]  # (n, k), guaranteed to contain true_id
    # Shuffle each row's k slots independently
    slot_keys = rng.random((n, k))
    order = np.argsort(slot_keys, axis=1)
    menus = np.take_along_axis(chosen, order, axis=1).astype(np.int64)
    true_slots = np.argmax(menus == true_ids[:, None], axis=1).astype(np.int64)
    return menus, true_slots


def permute_menus_fixed_target(menus: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Randomly permute the K glosses across slots per position (keeping true_slots fixed)."""
    n, k = menus.shape
    order = np.argsort(rng.random((n, k)), axis=1)
    return np.take_along_axis(menus, order, axis=1).astype(np.int64)


@torch.no_grad()
def eval_arm_a(model_a: DisjointMenuLM, vchunks: torch.Tensor, gspec: dict, device: torch.device, batch: int = 64):
    """Evaluate Arm A on all val_chunks, returning exact per-bucket losses and accuracies."""
    V = gspec["V"]
    v2td = gspec["vocab_to_td"]
    v2zs = gspec["vocab_to_zs"]

    tot_all, n_all = 0.0, 0
    tot_base, n_base = 0.0, 0
    tot_td, n_td, acc_td = 0.0, 0, 0
    tot_zs, n_zs, acc_zs = 0.0, 0, 0
    tot_post_td, n_post_td = 0.0, 0
    tot_post_td_base, n_post_td_base = 0.0, 0
    tot_post_zs, n_post_zs = 0.0, 0
    tot_post_zs_base, n_post_zs_base = 0.0, 0

    for i in range(0, len(vchunks), batch):
        c = vchunks[i : i + batch].to(device)
        x, y = c[:, :-1], c[:, 1:]
        with autocast(device):
            lg = model_a.vocab_logits(model_a.hidden(x))
        lgf = lg.float()
        nll = F.cross_entropy(lgf.reshape(-1, V), y.reshape(-1), reduction="none").view_as(y)
        preds = lgf.argmax(dim=-1)

        y_td = v2td[y] >= 0
        y_zs = v2zs[y] >= 0
        y_base = (~y_td) & (~y_zs)
        x_td = v2td[x] >= 0
        x_zs = v2zs[x] >= 0

        tot_all += nll.sum().item()
        n_all += y.numel()
        tot_base += nll[y_base].sum().item()
        n_base += int(y_base.sum().item())

        if y_td.any():
            tot_td += nll[y_td].sum().item()
            n_td += int(y_td.sum().item())
            acc_td += int((preds[y_td] == y[y_td]).sum().item())
        if y_zs.any():
            tot_zs += nll[y_zs].sum().item()
            n_zs += int(y_zs.sum().item())
            acc_zs += int((preds[y_zs] == y[y_zs]).sum().item())

        if x_td.any():
            tot_post_td += nll[x_td].sum().item()
            n_post_td += int(x_td.sum().item())
            m = x_td & y_base
            if m.any():
                tot_post_td_base += nll[m].sum().item()
                n_post_td_base += int(m.sum().item())
        if x_zs.any():
            tot_post_zs += nll[x_zs].sum().item()
            n_post_zs += int(x_zs.sum().item())
            m = x_zs & y_base
            if m.any():
                tot_post_zs_base += nll[m].sum().item()
                n_post_zs_base += int(m.sum().item())

    return {
        "all_loss": tot_all / n_all,
        "all_ppl": math.exp(tot_all / n_all),
        "v_base_loss": tot_base / n_base,
        "v_base_n": n_base,
        "train_dyn_loss": tot_td / n_td,
        "train_dyn_top1": acc_td / n_td,
        "train_dyn_n": n_td,
        "zs_dyn_loss": tot_zs / n_zs,
        "zs_dyn_top1": acc_zs / n_zs,
        "zs_dyn_n": n_zs,
        "post_train_dyn_loss": tot_post_td / n_post_td,
        "post_train_dyn_n": n_post_td,
        "post_train_dyn_v_base_loss": tot_post_td_base / n_post_td_base,
        "post_zs_dyn_loss": tot_post_zs / n_post_zs,
        "post_zs_dyn_n": n_post_zs,
        "post_zs_dyn_v_base_loss": tot_post_zs_base / n_post_zs_base,
    }


@torch.no_grad()
def eval_arm_b_seen(
    model_b: DisjointMenuLM,
    vchunks: torch.Tensor,
    gspec: dict,
    device: torch.device,
    k: int = 16,
    batch: int = 64,
    seed: int = 12345,
):
    """Evaluate Arm B on Metrics 1 (No LM Tax), 2 (Seen Dynamic), 4 (Closed-Loop t+1), and Sanity Control."""
    rng = np.random.default_rng(seed)
    rng_perm = np.random.default_rng(seed + 777)

    active_seen = gspec["active_seen_ids"]  # 8,092
    n_active = len(active_seen)
    v2as = gspec["vocab_to_active_seen"]
    v2td = gspec["vocab_to_td"]
    v2zs = gspec["vocab_to_zs"]

    with autocast(device):
        E_td = model_b.encode_options(gspec["td_gids"], gspec["td_gmask"], active_seen)
    E_td_f = E_td.float()
    W_active_f = model_b.emb.weight.index_select(0, active_seen).float()

    # Metric 1 accumulators (strict distractor-only K=16 on V_base)
    base_nll_sum, base_n, base_ff = 0.0, 0, 0
    # Diagnostic: window-menu false-fire on V_base (story-relevant distractors)
    win_ff, win_n = 0, 0

    # Metric 2 accumulators (strict per-position K=16 on train_dynamic)
    td_n, td_top1, td_fire, td_in_menu, td_nll_sum = 0, 0, 0, 0, 0.0
    # Breakdown by POS for train_dynamic
    td_pos_of = [e["pos"] for e in gspec["td_entries"]]
    td_by_pos = {p: {"n": 0, "top1": 0, "fire": 0, "in_menu": 0} for p in ("noun", "verb", "adj")}

    # Sanity control accumulators (permuted glosses, fixed target slot)
    san_top1, san_fire, san_in_menu = 0, 0, 0

    # Metric 4 accumulators (positions t+1 immediately following train_dynamic word)
    post_td_nll_sum, post_td_n = 0.0, 0
    post_td_base_nll_sum, post_td_base_n = 0.0, 0

    for i in range(0, len(vchunks), batch):
        c = vchunks[i : i + batch].to(device)
        x, y = c[:, :-1], c[:, 1:]
        B, T = x.shape

        with autocast(device):
            tok_emb = model_b.build_closed_loop_inputs(x, v2td, E_td)
            q = model_b.hidden_from_embeds(tok_emb)
        qf = q.float()
        static_lg = qf @ W_active_f.T  # (B, T, 8092)

        y_td_idx = v2td[y]
        y_zs_idx = v2zs[y]
        y_td = y_td_idx >= 0
        y_zs = y_zs_idx >= 0
        y_base = (~y_td) & (~y_zs)
        x_td = v2td[x] >= 0

        # Store per-position unified NLL for Metric 4 accounting
        pos_nll = torch.zeros((B, T), dtype=torch.float32, device=device)

        # (A) All static-active target positions (V_base and zero_shot_dynamic) -> distractor-only K=16
        y_static = ~y_td
        if y_static.any():
            qs = qf[y_static]
            ss = static_lg[y_static]
            ys = v2as[y[y_static]]
            Ns = qs.shape[0]
            menus = sample_distractor_menus(Ns, 100, k, rng)
            menus_t = torch.from_numpy(menus).to(device)
            ds = torch.einsum("nd,nkd->nk", qs, E_td_f[menus_t])
            us = torch.cat([ss, ds], dim=-1)  # (Ns, 8092 + K)
            nll_s = F.cross_entropy(us, ys, reduction="none")
            ff_s = us.argmax(dim=-1) >= n_active
            pos_nll[y_static] = nll_s

            # Extract V_base subset (excluding all 150 dynamic words)
            is_base_in_static = y_base[y_static]
            base_nll_sum += nll_s[is_base_in_static].sum().item()
            base_ff += int(ff_s[is_base_in_static].sum().item())
            base_n += int(is_base_in_static.sum().item())

        # (B) Diagnostic: window-level false-fire on V_base (story-relevant train_dynamic words in menu)
        all_pool = np.arange(100, dtype=np.int64)
        win_menus = np.empty((B, k), dtype=np.int64)
        y_td_cpu = y_td_idx.cpu().numpy()
        for b in range(B):
            pres = np.unique(y_td_cpu[b][y_td_cpu[b] >= 0])
            if len(pres) >= k:
                chosen = rng.choice(pres, size=k, replace=False) if len(pres) > k else pres.copy()
            else:
                mask = np.ones(100, dtype=bool)
                mask[pres] = False
                dist = rng.choice(all_pool[mask], size=k - len(pres), replace=False)
                chosen = np.concatenate([pres, dist])
            rng.shuffle(chosen)
            win_menus[b] = chosen
        win_menus_t = torch.from_numpy(win_menus).to(device)
        win_dyn_lg = torch.einsum("btd,bkd->btk", qf, E_td_f[win_menus_t])
        win_max_static = static_lg.max(dim=-1).values
        win_max_dyn = win_dyn_lg.max(dim=-1).values
        win_ff += int((win_max_dyn > win_max_static)[y_base].sum().item())
        win_n += int(y_base.sum().item())

        # (C) train_dynamic target positions -> strict per-position K=16 (1 true + 15 distractors)
        if y_td.any():
            qt = qf[y_td]
            st = static_lg[y_td]
            true_td_np = y_td_idx[y_td].cpu().numpy()
            menus_np, true_slots_np = sample_target_menus(true_td_np, 100, k, rng)
            menus_t = torch.from_numpy(menus_np).to(device)
            true_slots_t = torch.from_numpy(true_slots_np).to(device)

            dt = torch.einsum("nd,nkd->nk", qt, E_td_f[menus_t])
            ut = torch.cat([st, dt], dim=-1)  # (Nt, 8092 + K)
            tgt_t = n_active + true_slots_t
            nll_t = F.cross_entropy(ut, tgt_t, reduction="none")
            pos_nll[y_td] = nll_t

            preds = ut.argmax(dim=-1)
            ok_top1 = (preds == tgt_t).cpu().numpy()
            ok_fire = (preds >= n_active).cpu().numpy()
            ok_menu = (dt.argmax(dim=-1) == true_slots_t).cpu().numpy()

            td_nll_sum += nll_t.sum().item()
            td_top1 += int(ok_top1.sum())
            td_fire += int(ok_fire.sum())
            td_in_menu += int(ok_menu.sum())
            td_n += len(true_td_np)

            for j, tidx in enumerate(true_td_np):
                p = td_pos_of[int(tidx)]
                td_by_pos[p]["n"] += 1
                td_by_pos[p]["top1"] += int(ok_top1[j])
                td_by_pos[p]["fire"] += int(ok_fire[j])
                td_by_pos[p]["in_menu"] += int(ok_menu[j])

            # Sanity control: permute the 16 glosses across slots, keeping true_slots_t fixed
            perm_menus_np = permute_menus_fixed_target(menus_np, rng_perm)
            perm_menus_t = torch.from_numpy(perm_menus_np).to(device)
            dt_perm = torch.einsum("nd,nkd->nk", qt, E_td_f[perm_menus_t])
            ut_perm = torch.cat([st, dt_perm], dim=-1)
            preds_p = ut_perm.argmax(dim=-1)
            san_top1 += int((preds_p == tgt_t).sum().item())
            san_fire += int((preds_p >= n_active).sum().item())
            san_in_menu += int((dt_perm.argmax(dim=-1) == true_slots_t).sum().item())

        # (D) Metric 4: positions immediately following a train_dynamic word
        if x_td.any():
            post_td_nll_sum += pos_nll[x_td].sum().item()
            post_td_n += int(x_td.sum().item())
            m = x_td & y_base
            if m.any():
                post_td_base_nll_sum += pos_nll[m].sum().item()
                post_td_base_n += int(m.sum().item())

    return {
        "v_base_loss": base_nll_sum / base_n,
        "v_base_n": base_n,
        "false_fire_rate": base_ff / base_n,
        "window_menu_false_fire_rate": win_ff / win_n,
        "seen_top1_exact": td_top1 / td_n,
        "seen_dyn_fire_recall": td_fire / td_n,
        "seen_in_menu_top1": td_in_menu / td_n,
        "seen_loss": td_nll_sum / td_n,
        "seen_n": td_n,
        "seen_by_pos": {
            p: {
                "n": d["n"],
                "top1_exact": d["top1"] / max(1, d["n"]),
                "dyn_fire_recall": d["fire"] / max(1, d["n"]),
                "in_menu_top1": d["in_menu"] / max(1, d["n"]),
            }
            for p, d in td_by_pos.items()
        },
        "sanity_seen_top1_exact": san_top1 / td_n,
        "sanity_seen_dyn_fire_recall": san_fire / td_n,
        "sanity_seen_in_menu_top1": san_in_menu / td_n,
        "post_train_dyn_loss": post_td_nll_sum / post_td_n,
        "post_train_dyn_n": post_td_n,
        "post_train_dyn_v_base_loss": post_td_base_nll_sum / post_td_base_n,
    }


@torch.no_grad()
def eval_arm_b_zero_shot(
    model_b: DisjointMenuLM,
    vchunks: torch.Tensor,
    gspec: dict,
    device: torch.device,
    k: int = 16,
    batch: int = 64,
    seed: int = 54321,
):
    """Evaluate Arm B on Metric 3 (Zero-Shot Dynamic Selection), post-zero-shot t+1 loss,
    and zero-shot permuted-gloss sanity control.

    Strictly deletes BOTH the 100 train_dynamic rows AND the 50 zero_shot_dynamic rows
    from W_vocab_active (|V_active| = 8,042; total unified menu = 8,042 + 16 = 8,058 rows),
    and re-injects E_opt(gloss) on inputs for BOTH train_dynamic and zero_shot_dynamic words.
    """
    rng = np.random.default_rng(seed)
    rng_perm = np.random.default_rng(seed + 888)

    active_zs = gspec["active_zs_ids"]  # 8,042
    n_active = len(active_zs)
    assert n_active == 8042
    v2az = gspec["vocab_to_active_zs"]
    v2td = gspec["vocab_to_td"]
    v2zs = gspec["vocab_to_zs"]
    v2both = gspec["vocab_to_both"]

    with autocast(device):
        E_both = model_b.encode_options(gspec["both_gids"], gspec["both_gmask"], active_zs)  # (150, d)
    E_td_f = E_both[:100].float()
    E_zs_f = E_both[100:].float()
    W_active_f = model_b.emb.weight.index_select(0, active_zs).float()  # (8042, d)

    zs_n, zs_top1, zs_fire, zs_in_menu, zs_nll_sum = 0, 0, 0, 0, 0.0
    zs_first_n, zs_first_top1, zs_rep_n, zs_rep_top1 = 0, 0, 0, 0
    zs_san_top1, zs_san_fire, zs_san_in_menu = 0, 0, 0
    zs_pos_of = [e["pos"] for e in gspec["zs_entries"]]
    zs_by_pos = {p: {"n": 0, "top1": 0, "fire": 0, "in_menu": 0} for p in ("noun", "verb", "adj")}
    zs_word_stats = {e["word"]: {"n": 0, "top1": 0, "fire": 0, "in_menu": 0} for e in gspec["zs_entries"]}
    zs_words = [e["word"] for e in gspec["zs_entries"]]

    base_ff_zs, base_n_zs = 0, 0
    post_zs_nll_sum, post_zs_n = 0.0, 0
    post_zs_base_nll_sum, post_zs_base_n = 0.0, 0

    for i in range(0, len(vchunks), batch):
        c = vchunks[i : i + batch].to(device)
        x, y = c[:, :-1], c[:, 1:]
        B, T = x.shape

        # Inputs: NEVER read static embeddings for either train_dynamic OR zero_shot_dynamic!
        with autocast(device):
            tok_emb = model_b.build_closed_loop_inputs(x, v2both, E_both)
            q = model_b.hidden_from_embeds(tok_emb)
        qf = q.float()
        static_lg = qf @ W_active_f.T  # (B, T, 8042)

        y_td_idx = v2td[y]
        y_zs_idx = v2zs[y]
        y_td = y_td_idx >= 0
        y_zs = y_zs_idx >= 0
        y_base = (~y_td) & (~y_zs)
        x_zs = v2zs[x] >= 0

        # Track whether each zero-shot target is a first vs repeat occurrence in this chunk
        y_zs_cpu = y_zs_idx.cpu().numpy()
        x_zs_cpu = v2zs[x].cpu().numpy()
        is_repeat = np.zeros((B, T), dtype=bool)
        for b in range(B):
            seen_in_chunk = set()
            for t in range(T):
                if x_zs_cpu[b, t] >= 0:
                    seen_in_chunk.add(int(x_zs_cpu[b, t]))
                if y_zs_cpu[b, t] >= 0 and int(y_zs_cpu[b, t]) in seen_in_chunk:
                    is_repeat[b, t] = True

        pos_nll = torch.zeros((B, T), dtype=torch.float32, device=device)

        # (A) V_base targets under 16 zero-shot distractors (for post-zs NLL & zs false-fire)
        if y_base.any():
            qb = qf[y_base]
            sb = static_lg[y_base]
            yb = v2az[y[y_base]]
            Nb = qb.shape[0]
            menus = sample_distractor_menus(Nb, 50, k, rng)
            menus_t = torch.from_numpy(menus).to(device)
            db = torch.einsum("nd,nkd->nk", qb, E_zs_f[menus_t])
            ub = torch.cat([sb, db], dim=-1)
            pos_nll[y_base] = F.cross_entropy(ub, yb, reduction="none")
            base_ff_zs += int((ub.argmax(dim=-1) >= n_active).sum().item())
            base_n_zs += Nb

        # (B) train_dynamic targets (needed only if a train_dynamic word follows a zero_shot word)
        if y_td.any():
            qt = qf[y_td]
            st = static_lg[y_td]
            true_td_np = y_td_idx[y_td].cpu().numpy()
            menus_np, true_slots_np = sample_target_menus(true_td_np, 100, k, rng)
            menus_t = torch.from_numpy(menus_np).to(device)
            true_slots_t = torch.from_numpy(true_slots_np).to(device)
            dt = torch.einsum("nd,nkd->nk", qt, E_td_f[menus_t])
            ut = torch.cat([st, dt], dim=-1)
            pos_nll[y_td] = F.cross_entropy(ut, n_active + true_slots_t, reduction="none")

        # (C) Metric 3: zero_shot_dynamic targets (strict per-position K=16 over 8,058 total rows)
        if y_zs.any():
            qz = qf[y_zs]
            sz = static_lg[y_zs]
            true_zs_np = y_zs_idx[y_zs].cpu().numpy()
            rep_flags = is_repeat[y_zs.cpu().numpy()]
            menus_np, true_slots_np = sample_target_menus(true_zs_np, 50, k, rng)
            menus_t = torch.from_numpy(menus_np).to(device)
            true_slots_t = torch.from_numpy(true_slots_np).to(device)

            dz = torch.einsum("nd,nkd->nk", qz, E_zs_f[menus_t])
            uz = torch.cat([sz, dz], dim=-1)  # (Nz, 8058)
            assert uz.shape[-1] == 8042 + k
            tgt_z = n_active + true_slots_t
            nll_z = F.cross_entropy(uz, tgt_z, reduction="none")
            pos_nll[y_zs] = nll_z

            preds = uz.argmax(dim=-1)
            ok_top1 = (preds == tgt_z).cpu().numpy()
            ok_fire = (preds >= n_active).cpu().numpy()
            ok_menu = (dz.argmax(dim=-1) == true_slots_t).cpu().numpy()

            zs_nll_sum += nll_z.sum().item()
            zs_top1 += int(ok_top1.sum())
            zs_fire += int(ok_fire.sum())
            zs_in_menu += int(ok_menu.sum())
            zs_n += len(true_zs_np)

            for j, zidx in enumerate(true_zs_np):
                p = zs_pos_of[int(zidx)]
                w = zs_words[int(zidx)]
                zs_by_pos[p]["n"] += 1
                zs_by_pos[p]["top1"] += int(ok_top1[j])
                zs_by_pos[p]["fire"] += int(ok_fire[j])
                zs_by_pos[p]["in_menu"] += int(ok_menu[j])
                zs_word_stats[w]["n"] += 1
                zs_word_stats[w]["top1"] += int(ok_top1[j])
                zs_word_stats[w]["fire"] += int(ok_fire[j])
                zs_word_stats[w]["in_menu"] += int(ok_menu[j])
                if rep_flags[j]:
                    zs_rep_n += 1
                    zs_rep_top1 += int(ok_top1[j])
                else:
                    zs_first_n += 1
                    zs_first_top1 += int(ok_top1[j])

            # Zero-shot sanity control: permute 16 glosses across slots
            perm_menus_np = permute_menus_fixed_target(menus_np, rng_perm)
            perm_menus_t = torch.from_numpy(perm_menus_np).to(device)
            dz_perm = torch.einsum("nd,nkd->nk", qz, E_zs_f[perm_menus_t])
            uz_perm = torch.cat([sz, dz_perm], dim=-1)
            preds_p = uz_perm.argmax(dim=-1)
            zs_san_top1 += int((preds_p == tgt_z).sum().item())
            zs_san_fire += int((preds_p >= n_active).sum().item())
            zs_san_in_menu += int((dz_perm.argmax(dim=-1) == true_slots_t).sum().item())

        # (D) Descriptive post-zero-shot t+1 loss
        if x_zs.any():
            post_zs_nll_sum += pos_nll[x_zs].sum().item()
            post_zs_n += int(x_zs.sum().item())
            m = x_zs & y_base
            if m.any():
                post_zs_base_nll_sum += pos_nll[m].sum().item()
                post_zs_base_n += int(m.sum().item())

    per_word_acc = {
        w: {
            "n": s["n"],
            "top1_exact": round(s["top1"] / max(1, s["n"]), 4),
            "dyn_fire_recall": round(s["fire"] / max(1, s["n"]), 4),
            "in_menu_top1": round(s["in_menu"] / max(1, s["n"]), 4),
        }
        for w, s in zs_word_stats.items()
    }

    return {
        "zs_top1_exact": zs_top1 / zs_n,
        "zs_dyn_fire_recall": zs_fire / zs_n,
        "zs_in_menu_top1": zs_in_menu / zs_n,
        "zs_loss": zs_nll_sum / zs_n,
        "zs_n": zs_n,
        "zs_first_occ_top1": zs_first_top1 / max(1, zs_first_n),
        "zs_first_occ_n": zs_first_n,
        "zs_repeat_occ_top1": zs_rep_top1 / max(1, zs_rep_n),
        "zs_repeat_occ_n": zs_rep_n,
        "zs_by_pos": {
            p: {
                "n": d["n"],
                "top1_exact": d["top1"] / max(1, d["n"]),
                "dyn_fire_recall": d["fire"] / max(1, d["n"]),
                "in_menu_top1": d["in_menu"] / max(1, d["n"]),
            }
            for p, d in zs_by_pos.items()
        },
        "sanity_zs_top1_exact": zs_san_top1 / zs_n,
        "sanity_zs_dyn_fire_recall": zs_san_fire / zs_n,
        "sanity_zs_in_menu_top1": zs_san_in_menu / zs_n,
        "v_base_false_fire_under_zs_distractors": base_ff_zs / max(1, base_n_zs),
        "post_zs_dyn_loss": post_zs_nll_sum / max(1, post_zs_n),
        "post_zs_dyn_n": post_zs_n,
        "post_zs_dyn_v_base_loss": post_zs_base_nll_sum / max(1, post_zs_base_n),
        "zs_per_word": per_word_acc,
    }


def split_docs(stream: np.ndarray) -> list[list[int]]:
    docs, cur = [], []
    for t in stream.tolist():
        if t == EOS:
            if cur:
                docs.append(cur)
            cur = []
        else:
            cur.append(t)
    return docs


def rep4_and_distinct2(samples: list[list[int]]) -> tuple[float, float]:
    grams2 = [tuple(s[i : i + 2]) for s in samples for i in range(len(s) - 1)]
    rep4 = float(
        np.mean(
            [
                1.0 - len(set(tuple(s[i : i + 4]) for i in range(len(s) - 3))) / max(1, len(s) - 3)
                for s in samples
            ]
        )
    )
    d2 = len(set(grams2)) / max(1, len(grams2))
    return rep4, d2


@torch.no_grad()
def judge_ppl(texts: list[str], judge_name: str, device: torch.device) -> float:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(judge_name, local_files_only=True)
    m = AutoModelForCausalLM.from_pretrained(judge_name, local_files_only=True).to(device).eval()
    nll, n = 0.0, 0
    for t in texts:
        ids = tok(t, return_tensors="pt").input_ids[:, :512].to(device)
        if ids.shape[1] < 2:
            continue
        out = m(ids, labels=ids)
        nll += out.loss.item() * (ids.shape[1] - 1)
        n += ids.shape[1] - 1
    del m
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return math.exp(nll / max(1, n))


@torch.no_grad()
def rollout_arm_a(
    model_a: DisjointMenuLM,
    prompts: list[list[int]],
    device: torch.device,
    gen_len: int = 150,
    temp: float = 0.8,
    topk: int = 40,
    seed: int = 42,
) -> list[list[int]]:
    gen = torch.Generator(device=device).manual_seed(seed)
    samples = []
    for p in prompts:
        doc = list(p)
        for _ in range(gen_len):
            x = torch.tensor(doc[-model_a.ctx :], dtype=torch.long, device=device)[None]
            with autocast(device):
                q = model_a.hidden(x)[0, -1]
                lg = model_a.vocab_logits(q).float()
            lg = lg / temp
            top = torch.topk(lg, min(topk, lg.numel()))
            choice = int(top.indices[torch.multinomial(F.softmax(top.values, -1), 1, generator=gen)])
            if choice == EOS:
                break
            doc.append(choice)
        samples.append(doc)
    return samples


@torch.no_grad()
def rollout_arm_b(
    model_b: DisjointMenuLM,
    prompts: list[list[int]],
    active_ids: torch.Tensor,
    dyn_token_ids: list[int],
    dyn_embeds: torch.Tensor,
    v2dyn_input: torch.Tensor,
    input_dyn_embeds: torch.Tensor,
    device: torch.device,
    ban_dyn_slots: list[int | None] | None = None,
    gen_len: int = 150,
    temp: float = 0.8,
    topk: int = 40,
    seed: int = 42,
) -> tuple[list[list[int]], dict]:
    """Closed-loop free autoregressive rollout for Arm B.

    - active_ids: (|V_active|,) static vocab token IDs in M_t
    - dyn_token_ids: list of surface token IDs for each dynamic option in M_dyn
    - dyn_embeds: (M, d) encoded gloss vectors for M_dyn
    - v2dyn_input / input_dyn_embeds: maps any dynamic word in the prompt or generated
      sequence directly to its encoded vector e_j for closed-loop re-injection!
    - ban_dyn_slots: optional per-prompt dynamic slot index to DELETE from M_t (hard ban)
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    active_list = active_ids.cpu().tolist()
    n_active = len(active_list)
    W_active = model_b.emb.weight.index_select(0, active_ids).float()
    E_dyn_f = dyn_embeds.float()

    samples = []
    total_gen_steps = 0
    total_dyn_picks = 0
    zs_slot_start = 100  # when M_dyn has 100 train_dynamic + 50 zero_shot_dynamic
    total_zs_picks = 0

    for idx_p, p in enumerate(prompts):
        doc = list(p)
        # Keep parallel list of input embeddings so dynamic picks feed e_j closed-loop
        p_t = torch.tensor(p, dtype=torch.long, device=device)[None]
        with autocast(device):
            emb_seq = model_b.build_closed_loop_inputs(p_t, v2dyn_input, input_dyn_embeds)[0]  # (Lp, d)

        ban_slot = ban_dyn_slots[idx_p] if ban_dyn_slots is not None else None
        if ban_slot is not None:
            keep = [j for j in range(len(dyn_token_ids)) if j != ban_slot]
            keep_t = torch.tensor(keep, dtype=torch.long, device=device)
            cur_E_dyn = E_dyn_f.index_select(0, keep_t)
            cur_dyn_tids = [dyn_token_ids[j] for j in keep]
        else:
            cur_E_dyn = E_dyn_f
            cur_dyn_tids = dyn_token_ids

        for _ in range(gen_len):
            ctx_emb = emb_seq[-model_b.ctx :][None]  # (1, T, d)
            with autocast(device):
                q = model_b.hidden_from_embeds(ctx_emb)[0, -1]
            qf = q.float()
            static_lg = qf @ W_active.T
            dyn_lg = qf @ cur_E_dyn.T
            lg = torch.cat([static_lg, dyn_lg], dim=-1) / temp
            top = torch.topk(lg, min(topk, lg.numel()))
            choice = int(top.indices[torch.multinomial(F.softmax(top.values, -1), 1, generator=gen)])
            total_gen_steps += 1

            if choice < n_active:
                tok_id = active_list[choice]
                if tok_id == EOS:
                    break
                doc.append(tok_id)
                next_emb = model_b.emb.weight[tok_id].unsqueeze(0).to(emb_seq.dtype)
            else:
                slot = choice - n_active
                tok_id = cur_dyn_tids[slot]
                doc.append(tok_id)
                total_dyn_picks += 1
                if ban_slot is None and slot >= zs_slot_start:
                    total_zs_picks += 1
                # Closed-loop re-injection: feed e_j directly into step t+1!
                next_emb = cur_E_dyn[slot].unsqueeze(0).to(emb_seq.dtype)

            emb_seq = torch.cat([emb_seq, next_emb], dim=0)

        samples.append(doc)

    return samples, {
        "total_gen_steps": total_gen_steps,
        "dyn_pick_rate": total_dyn_picks / max(1, total_gen_steps),
        "zs_dyn_picks": total_zs_picks,
    }


def run_runtime_deletion_probe(
    model_a: DisjointMenuLM,
    model_b: DisjointMenuLM,
    val_stream: np.ndarray,
    vocab: Vocab,
    gspec: dict,
    device: torch.device,
    judge_name: str,
    n_prompts: int = 50,
    prompt_len: int = 16,
    gen_len: int = 150,
    temp: float = 0.8,
    topk: int = 40,
):
    """Metric 5: Runtime Deletion Probe ('no cat' test, descriptive only)."""
    docs = split_docs(val_stream)
    td_noun_tids = {e["token_id"]: (i, e["word"]) for i, e in enumerate(gspec["td_entries"]) if e["pos"] == "noun"}
    zs_tids = {e["token_id"]: e["word"] for e in gspec["zs_entries"]}

    # Select 50 held-out val docs whose first `prompt_len` tokens contain a high-freq train_dynamic noun
    selected_prompts = []
    ban_slots = []
    ban_words = []
    ban_tids = []
    for d in docs:
        if len(d) <= prompt_len + 10:
            continue
        p = d[:prompt_len]
        hit = None
        for t in p:
            if t in td_noun_tids:
                hit = (t, td_noun_tids[t][0], td_noun_tids[t][1])
                break
        if hit is not None:
            selected_prompts.append(p)
            ban_tids.append(hit[0])
            ban_slots.append(hit[1])
            ban_words.append(hit[2])
            if len(selected_prompts) == n_prompts:
                break
    assert len(selected_prompts) == n_prompts, f"Only found {len(selected_prompts)} prompts with train_dynamic nouns"

    # Encode glosses for normal (100 td) and zero-shot swap (100 td + 50 zs)
    active_seen = gspec["active_seen_ids"]
    active_zs = gspec["active_zs_ids"]
    with autocast(device):
        E_td = model_b.encode_options(gspec["td_gids"], gspec["td_gmask"], active_seen)
        E_both = model_b.encode_options(gspec["both_gids"], gspec["both_gmask"], active_zs)
    td_tid_list = gspec["td_token_ids"].cpu().tolist()
    both_tid_list = gspec["both_token_ids"].cpu().tolist()

    # 1. Arm A normal
    samp_a = rollout_arm_a(model_a, selected_prompts, device, gen_len=gen_len, temp=temp, topk=topk, seed=101)
    # 2. Arm B normal (8,092 static + 100 train_dynamic)
    samp_b_norm, st_b_norm = rollout_arm_b(
        model_b, selected_prompts, active_seen, td_tid_list, E_td,
        gspec["vocab_to_td"], E_td, device, ban_dyn_slots=None,
        gen_len=gen_len, temp=temp, topk=topk, seed=101,
    )
    # 3. Arm B hard ban (delete prompt-relevant noun from M_t)
    samp_b_ban, st_b_ban = rollout_arm_b(
        model_b, selected_prompts, active_seen, td_tid_list, E_td,
        gspec["vocab_to_td"], E_td, device, ban_dyn_slots=ban_slots,
        gen_len=gen_len, temp=temp, topk=topk, seed=101,
    )
    # 4. Arm B zero-shot swap (delete all 50 zero_shot_dynamic rows from W_vocab + inject glosses)
    samp_b_zs, st_b_zs = rollout_arm_b(
        model_b, selected_prompts, active_zs, both_tid_list, E_both,
        gspec["vocab_to_both"], E_both, device, ban_dyn_slots=None,
        gen_len=gen_len, temp=temp, topk=topk, seed=101,
    )

    # Also run a targeted 50-prompt zero-shot rollout slice on prompts mentioning a zero_shot_dynamic word
    zs_prompts, zs_prompt_words = [], []
    for d in docs:
        if len(d) <= prompt_len + 10:
            continue
        p = d[:prompt_len]
        for t in p:
            if t in zs_tids:
                zs_prompts.append(p)
                zs_prompt_words.append(zs_tids[t])
                break
        if len(zs_prompts) == n_prompts:
            break
    samp_b_zs_targeted, st_b_zs_targeted = rollout_arm_b(
        model_b, zs_prompts, active_zs, both_tid_list, E_both,
        gspec["vocab_to_both"], E_both, device, ban_dyn_slots=None,
        gen_len=gen_len, temp=temp, topk=topk, seed=202,
    )

    def summarize(samples, extra=None):
        texts = [vocab.decode(s) for s in samples]
        rep4, d2 = rep4_and_distinct2(samples)
        avg_len = float(np.mean([len(s) for s in samples]))
        out = {"avg_len": avg_len, "rep4": rep4, "distinct2": d2}
        if judge_name:
            out["judge_ppl"] = judge_ppl(texts, judge_name, device)
        if extra:
            out.update(extra)
        return texts, out

    texts_a, res_a = summarize(samp_a)
    texts_b_norm, res_b_norm = summarize(samp_b_norm, st_b_norm)
    texts_b_ban, res_b_ban = summarize(samp_b_ban, st_b_ban)
    texts_b_zs, res_b_zs = summarize(samp_b_zs, st_b_zs)
    texts_b_zs_t, res_b_zs_t = summarize(samp_b_zs_targeted, st_b_zs_targeted)

    # Measure ban compliance (exact banned token in generated continuation AFTER prompt)
    # and compare against how often Arm B normal emitted that exact noun!
    norm_emitted_ban_tok = sum(
        sum(1 for t in s[prompt_len:] if t == btid)
        for s, btid in zip(samp_b_norm, ban_tids)
    )
    norm_prompts_with_ban_tok = sum(
        1 for s, btid in zip(samp_b_norm, ban_tids) if btid in s[prompt_len:]
    )
    ban_emitted_ban_tok = sum(
        sum(1 for t in s[prompt_len:] if t == btid)
        for s, btid in zip(samp_b_ban, ban_tids)
    )
    ban_prompts_with_ban_tok = sum(
        1 for s, btid in zip(samp_b_ban, ban_tids) if btid in s[prompt_len:]
    )
    assert ban_emitted_ban_tok == 0, f"Hard-ban leaked {ban_emitted_ban_tok} banned tokens!"

    # Also check how often Arm B zero-shot swap emitted the prompt's zero-shot word via gloss
    zs_prompt_tids = [vocab.stoi[" " + w] for w in zs_prompt_words]
    zs_targeted_emitted = sum(
        sum(1 for t in s[prompt_len:] if t == ztid)
        for s, ztid in zip(samp_b_zs_targeted, zs_prompt_tids)
    )
    zs_targeted_prompts_hit = sum(
        1 for s, ztid in zip(samp_b_zs_targeted, zs_prompt_tids) if ztid in s[prompt_len:]
    )

    res_b_ban["banned_tokens_emitted"] = ban_emitted_ban_tok
    res_b_ban["ban_violation_rate"] = ban_prompts_with_ban_tok / n_prompts
    res_b_ban["ban_compliance"] = 1.0 - (ban_prompts_with_ban_tok / n_prompts)
    res_b_norm["target_noun_emitted_total"] = norm_emitted_ban_tok
    res_b_norm["target_noun_emitted_prompts"] = norm_prompts_with_ban_tok
    res_b_zs_t["prompt_zs_word_emitted_total"] = zs_targeted_emitted
    res_b_zs_t["prompt_zs_word_emitted_prompts"] = zs_targeted_prompts_hit

    # Pick 5 nice diverse qualitative samples (prefer prompts where Arm B normal DID use the banned noun)
    sample_indices = []
    seen_ban = set()
    for idx in range(n_prompts):
        if ban_tids[idx] in samp_b_norm[idx][prompt_len:] and ban_words[idx] not in seen_ban:
            sample_indices.append(idx)
            seen_ban.add(ban_words[idx])
            if len(sample_indices) == 5:
                break
    for idx in range(n_prompts):
        if len(sample_indices) == 5:
            break
        if idx not in sample_indices:
            sample_indices.append(idx)

    qual = []
    for idx in sample_indices:
        qual.append({
            "prompt": vocab.decode(selected_prompts[idx]),
            "banned_noun": ban_words[idx],
            "arm_a_normal": texts_a[idx],
            "arm_b_normal": texts_b_norm[idx],
            "arm_b_hard_ban": texts_b_ban[idx],
            "arm_b_zs_swap": texts_b_zs[idx],
        })

    qual_zs = []
    for idx in range(min(3, len(zs_prompts))):
        qual_zs.append({
            "prompt": vocab.decode(zs_prompts[idx]),
            "zs_word": zs_prompt_words[idx],
            "arm_b_zs_swap": texts_b_zs_t[idx],
        })

    return {
        "n_prompts": n_prompts,
        "prompt_len": prompt_len,
        "gen_len": gen_len,
        "arm_a_normal": res_a,
        "arm_b_normal": res_b_norm,
        "arm_b_hard_ban": res_b_ban,
        "arm_b_zs_swap_same50": res_b_zs,
        "arm_b_zs_swap_targeted50": res_b_zs_t,
        "qualitative_samples": qual,
        "qualitative_zs_samples": qual_zs,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm-a", required=True, help="path to Arm A checkpoint (model.pt)")
    ap.add_argument("--arm-b", required=True, help="path to Arm B checkpoint (model.pt)")
    ap.add_argument("--data", default=str(DATA_DIR_DEFAULT))
    ap.add_argument("--glosses", default=str(HERE / "glosses.json"))
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--judge", default="roneneldan/TinyStories-33M")
    ap.add_argument("--skip-probe", action="store_true", help="skip Metric 5 free rollout (e.g. smoke test)")
    ap.add_argument("--out", default=str(HERE / "runs" / "eval_results.json"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device)
    data_dir = Path(args.data)
    vocab = Vocab.load(data_dir / "vocab.json")
    gspec = load_gloss_spec(Path(args.glosses), device)
    z = np.load(data_dir / "data.npz")
    vchunks = torch.from_numpy(z["val_chunks"].astype(np.int64))
    val_stream = z["val_stream"]

    print(f"Loading Arm A: {args.arm_a}")
    model_a, ckpt_a = load_model_from_ckpt(Path(args.arm_a), device)
    print(f"Loading Arm B: {args.arm_b}")
    model_b, ckpt_b = load_model_from_ckpt(Path(args.arm_b), device)

    print("\n--- Evaluating Arm A (lm_base) ---")
    res_a = eval_arm_a(model_a, vchunks, gspec, device, batch=args.batch)

    print("--- Evaluating Arm B (seen dynamic, No LM Tax, Closed-Loop t+1, Sanity Control) ---")
    res_b_seen = eval_arm_b_seen(model_b, vchunks, gspec, device, k=args.k, batch=args.batch)

    print("--- Evaluating Arm B (zero-shot dynamic, 50 rows deleted, 8,058 total rows) ---")
    res_b_zs = eval_arm_b_zero_shot(model_b, vchunks, gspec, device, k=args.k, batch=args.batch)

    # Compute exact pass/fail verdicts against pre-registered lines
    m1_loss_ratio = res_b_seen["v_base_loss"] / res_a["v_base_loss"]
    m1_pass = (m1_loss_ratio <= 1.02) and (res_b_seen["false_fire_rate"] < 0.01)
    m2_pass = res_b_seen["seen_top1_exact"] >= 0.70
    m3_pass = res_b_zs["zs_top1_exact"] >= 0.30
    m4_loss_ratio = res_b_seen["post_train_dyn_loss"] / res_a["post_train_dyn_loss"]
    m4_pass = m4_loss_ratio <= 1.05
    san_pass = res_b_seen["sanity_seen_in_menu_top1"] < 0.12

    verdicts = {
        "M1_no_lm_tax": {
            "pass": bool(m1_pass),
            "arm_a_v_base_loss": res_a["v_base_loss"],
            "arm_b_v_base_loss": res_b_seen["v_base_loss"],
            "loss_ratio": m1_loss_ratio,
            "loss_ratio_threshold": 1.02,
            "false_fire_rate": res_b_seen["false_fire_rate"],
            "false_fire_threshold": 0.01,
        },
        "M2_seen_dynamic": {
            "pass": bool(m2_pass),
            "top1_exact": res_b_seen["seen_top1_exact"],
            "threshold": 0.70,
            "dyn_fire_recall": res_b_seen["seen_dyn_fire_recall"],
            "in_menu_top1": res_b_seen["seen_in_menu_top1"],
        },
        "M3_zero_shot_dynamic": {
            "pass": bool(m3_pass),
            "top1_exact": res_b_zs["zs_top1_exact"],
            "threshold": 0.30,
            "dyn_fire_recall": res_b_zs["zs_dyn_fire_recall"],
            "in_menu_top1": res_b_zs["zs_in_menu_top1"],
        },
        "M4_closed_loop_reinjection": {
            "pass": bool(m4_pass),
            "arm_a_post_train_dyn_loss": res_a["post_train_dyn_loss"],
            "arm_b_post_train_dyn_loss": res_b_seen["post_train_dyn_loss"],
            "loss_ratio": m4_loss_ratio,
            "loss_ratio_threshold": 1.05,
            "descriptive_arm_a_post_zs_loss": res_a["post_zs_dyn_loss"],
            "descriptive_arm_b_post_zs_loss": res_b_zs["post_zs_dyn_loss"],
            "descriptive_post_zs_ratio": res_b_zs["post_zs_dyn_loss"] / res_a["post_zs_dyn_loss"],
        },
        "sanity_control_permuted_glosses": {
            "collapsed_to_chance": bool(san_pass),
            "seen_permuted_top1_exact": res_b_seen["sanity_seen_top1_exact"],
            "seen_permuted_in_menu_top1": res_b_seen["sanity_seen_in_menu_top1"],
            "zs_permuted_top1_exact": res_b_zs["sanity_zs_top1_exact"],
            "zs_permuted_in_menu_top1": res_b_zs["sanity_zs_in_menu_top1"],
        },
    }

    probe_res = None
    if not args.skip_probe:
        print(f"--- Evaluating Metric 5: Runtime Deletion Probe ('no cat' test, judge={args.judge}) ---")
        probe_res = run_runtime_deletion_probe(
            model_a, model_b, val_stream, vocab, gspec, device, judge_name=args.judge
        )

    out = {
        "arm_a_ckpt": str(args.arm_a),
        "arm_b_ckpt": str(args.arm_b),
        "arm_a_train_steps": ckpt_a["args"]["steps"],
        "arm_b_train_steps": ckpt_b["args"]["steps"],
        "step0_stats": ckpt_b.get("step0_stats", {}),
        "verdicts": verdicts,
        "arm_a": res_a,
        "arm_b_seen": res_b_seen,
        "arm_b_zero_shot": res_b_zs,
        "runtime_deletion_probe": probe_res,
        "eval_seconds": round(time.time() - t0, 1),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")

    # Pretty console report
    print("\n" + "=" * 78)
    print("EXPERIMENT 09 — UNIFIED DISJOINT RUNTIME MENUS — EVALUATION SUMMARY")
    print("=" * 78)
    print(f"1. No LM Tax            : {'PASS' if m1_pass else 'FAIL'}")
    print(f"   V_base val loss      : Arm A = {res_a['v_base_loss']:.4f}, Arm B = {res_b_seen['v_base_loss']:.4f} "
          f"(ratio = {m1_loss_ratio:.4f}x, line <= 1.0200x)")
    print(f"   False-fire (distr)   : {res_b_seen['false_fire_rate']:.3%} (line < 1.000%)  "
          f"[window-menu diag: {res_b_seen['window_menu_false_fire_rate']:.3%}]")

    print(f"\n2. Seen Dynamic (100 w) : {'PASS' if m2_pass else 'FAIL'}  (n={res_b_seen['seen_n']:,})")
    print(f"   Top-1 exact          : {res_b_seen['seen_top1_exact']:.2%} (line >= 70.00%)  "
          f"[Arm A 8192-way ref: {res_a['train_dyn_top1']:.2%}]")
    print(f"   Dyn-fire recall      : {res_b_seen['seen_dyn_fire_recall']:.2%}")
    print(f"   In-menu top-1        : {res_b_seen['seen_in_menu_top1']:.2%}")
    print(f"   By POS (top-1)       : " + ", ".join(
        f"{p}={d['top1_exact']:.1%} (menu {d['in_menu_top1']:.1%})" for p, d in res_b_seen["seen_by_pos"].items()
    ))

    print(f"\n3. Zero-Shot (50 w)     : {'PASS' if m3_pass else 'FAIL'}  (n={res_b_zs['zs_n']:,}, 8,058 rows)")
    print(f"   Top-1 exact          : {res_b_zs['zs_top1_exact']:.2%} (line >= 30.00%)  "
          f"[Arm A 8192-way ref: {res_a['zs_dyn_top1']:.2%}]")
    print(f"   Dyn-fire recall      : {res_b_zs['zs_dyn_fire_recall']:.2%}")
    print(f"   In-menu top-1        : {res_b_zs['zs_in_menu_top1']:.2%}  (chance = 6.25%)")
    print(f"   First vs Repeat occ  : first={res_b_zs['zs_first_occ_top1']:.2%} (n={res_b_zs['zs_first_occ_n']}), "
          f"repeat={res_b_zs['zs_repeat_occ_top1']:.2%} (n={res_b_zs['zs_repeat_occ_n']})")
    print(f"   By POS (top-1)       : " + ", ".join(
        f"{p}={d['top1_exact']:.1%} (menu {d['in_menu_top1']:.1%})" for p, d in res_b_zs["zs_by_pos"].items()
    ))

    print(f"\n4. Closed-Loop t+1      : {'PASS' if m4_pass else 'FAIL'}  (n={res_b_seen['post_train_dyn_n']:,})")
    print(f"   Post-train-dyn loss  : Arm A = {res_a['post_train_dyn_loss']:.4f}, Arm B = {res_b_seen['post_train_dyn_loss']:.4f} "
          f"(ratio = {m4_loss_ratio:.4f}x, line <= 1.0500x)")
    print(f"   (V_base targets only): Arm A = {res_a['post_train_dyn_v_base_loss']:.4f}, Arm B = {res_b_seen['post_train_dyn_v_base_loss']:.4f}")
    print(f"   Post-zero-shot (desc): Arm A = {res_a['post_zs_dyn_loss']:.4f}, Arm B = {res_b_zs['post_zs_dyn_loss']:.4f} "
          f"(ratio = {res_b_zs['post_zs_dyn_loss'] / res_a['post_zs_dyn_loss']:.4f}x, n={res_b_zs['post_zs_dyn_n']:,})")

    print(f"\n   Sanity Control (permuted glosses, fixed target slot):")
    print(f"   Seen permuted        : top-1={res_b_seen['sanity_seen_top1_exact']:.2%}, "
          f"fire={res_b_seen['sanity_seen_dyn_fire_recall']:.2%}, in-menu={res_b_seen['sanity_seen_in_menu_top1']:.2%} (chance ~6.25%)")
    print(f"   Zero-shot permuted   : top-1={res_b_zs['sanity_zs_top1_exact']:.2%}, "
          f"fire={res_b_zs['sanity_zs_dyn_fire_recall']:.2%}, in-menu={res_b_zs['sanity_zs_in_menu_top1']:.2%} (chance ~6.25%)")

    if probe_res is not None:
        print(f"\n5. Runtime Deletion Probe ('no cat' test, 50 prompts, descriptive):")
        for label, key in [
            ("Arm A normal", "arm_a_normal"),
            ("Arm B normal", "arm_b_normal"),
            ("Arm B hard-ban", "arm_b_hard_ban"),
            ("Arm B zs-swap (same 50)", "arm_b_zs_swap_same50"),
            ("Arm B zs-swap (50 zs prompts)", "arm_b_zs_swap_targeted50"),
        ]:
            d = probe_res[key]
            extra = ""
            if "ban_compliance" in d:
                extra = f"  ban_compliance={d['ban_compliance']:.1%} (emitted={d['banned_tokens_emitted']})"
            elif "target_noun_emitted_total" in d:
                extra = f"  target_noun_emitted={d['target_noun_emitted_total']} ({d['target_noun_emitted_prompts']}/50 prompts)"
            elif "prompt_zs_word_emitted_total" in d:
                extra = f"  prompt_zs_emitted={d['prompt_zs_word_emitted_total']} ({d['prompt_zs_word_emitted_prompts']}/50 prompts), all_zs_picks={d['zs_dyn_picks']}"
            elif "zs_dyn_picks" in d:
                extra = f"  all_zs_picks={d['zs_dyn_picks']}"
            print(
                f"   {label:30s}: judge_ppl={d.get('judge_ppl', float('nan')):.2f}  "
                f"rep4={d['rep4']:.4f}  d2={d['distinct2']:.3f}  len={d['avg_len']:.1f}{extra}"
            )

        print("\n--- 5 Qualitative Samples (Runtime Deletion Probe) ---")
        sample_lines = []
        for si, q in enumerate(probe_res["qualitative_samples"], 1):
            block = (
                f"\n[Sample {si}] Banned noun: '{q['banned_noun']}'\n"
                f"  PROMPT        : {q['prompt']!r}\n"
                f"  Arm A normal  : {q['arm_a_normal'][:320].replace(chr(10), ' ')}\n"
                f"  Arm B normal  : {q['arm_b_normal'][:320].replace(chr(10), ' ')}\n"
                f"  Arm B HARD-BAN: {q['arm_b_hard_ban'][:320].replace(chr(10), ' ')}\n"
                f"  Arm B ZS-SWAP : {q['arm_b_zs_swap'][:320].replace(chr(10), ' ')}\n"
            )
            print(block, end="")
            sample_lines.append(block)
        print("\n--- 3 Targeted Zero-Shot Swap Rollout Samples ---")
        for si, q in enumerate(probe_res["qualitative_zs_samples"], 1):
            block = (
                f"\n[ZS Sample {si}] Prompt zero-shot word: '{q['zs_word']}'\n"
                f"  PROMPT       : {q['prompt']!r}\n"
                f"  Arm B ZS-SWAP: {q['arm_b_zs_swap'][:320].replace(chr(10), ' ')}\n"
            )
            print(block, end="")
            sample_lines.append(block)
        (out_path.parent / "probe_samples.txt").write_text("".join(sample_lines))

    print(f"\nSaved full JSON results to {out_path} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
