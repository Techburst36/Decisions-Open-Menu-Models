#!/usr/bin/env python3
"""Full 5-metric evaluation suite for Experiment 11b: Pretrained Qwen2.5-0.5B S2 & Self-Encoded Menus.

Evaluates P0 (frozen base), P1 (p1_s2_convert), and P2 (p2_s2_unified) across:
  1. Metric 1: Zero-Tax S2 Conversion on full wikitext-103 val (261,120 positions >= 50,000)
  2. Metric 2: Scale-Invariant Menu-Local NULL (K in {2,8,32,128,1024}, Uniform & Hard, zero-tuning
               natural rule P_null_sum > 0.50) & Hard-Ban Awareness (K=V-1 vs V on P_P0 >= 0.50)
  3. Metric 3: Self-Encoded Multi-Granularity Validity (P2; trained L in {2,4,8,16} + unseen
               {3,6,12,24}; tail-corruption AUROC; prefix-blind control; 24-span mixed menu A/B/C)
  4. Metric 4: 100% Zero-Shot Arbitrary Decision Transfer (HellaSwag-500 & ARC-Easy-500; P2 single-
               vector vs P0 multi-token cross-attention ceiling; shuffled order-invariance verified;
               prefix-blind control; zero-shot menu-local NULL AUROC)
  5. Metric 5: Free Rollout & Hard-Ban Qualitative Probe (20 wikitext-103 val prompts, 64 tokens,
               100% ban compliance, P(NULL) spike, 5 side-by-side samples)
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
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
DATA_DIR_DEFAULT = HERE / "data"
sys.path.insert(0, str(HERE))

from data import WikiSpanIndex  # noqa: E402
from model import PretrainedS2LM  # noqa: E402

print = functools.partial(print, flush=True)

EVAL_KS = (2, 8, 32, 128, 1024)
M3_TRAIN_LS = (2, 4, 8, 16)
M3_UNSEEN_LS = (3, 6, 12, 24)
M3_ALL_LS = (2, 4, 8, 16, 3, 6, 12, 24)


def binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(scores, kind="mergesort")
    y = labels[order].astype(np.float64)
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    s_sorted = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    n = len(scores)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j + 1)
        i = j
    return float((ranks[y == 1.0].sum() - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def balanced_accuracy(preds_bool: np.ndarray, labels_01: np.ndarray) -> float:
    pos = labels_01 == 1
    neg = labels_01 == 0
    tpr = float(preds_bool[pos].mean()) if pos.any() else 0.0
    tnr = float((~preds_bool[neg]).mean()) if neg.any() else 0.0
    return 0.5 * (tpr + tnr)


def build_empirical_unigram_probs(train_chunks_np: np.ndarray, V: int, device: torch.device) -> torch.Tensor:
    counts = np.bincount(train_chunks_np[:, 1:].ravel(), minlength=V).astype(np.float64)
    probs = counts + 1e-6
    probs /= probs.sum()
    return torch.tensor(probs, dtype=torch.float32, device=device)


# ------------------------------------------------------------------ Metric 1 & Hidden State Extraction

@torch.no_grad()
def eval_metric1_full_val(
    model: PretrainedS2LM,
    val_chunks: torch.Tensor,
    m2_flat_idx: np.ndarray,
    m3_dev_flat_idx: np.ndarray,
    m3_test_flat_idx: np.ndarray,
    device: torch.device,
    is_p0: bool = False,
    batch_size: int = 8,
    chunk_size: int = 128,
) -> dict:
    """Evaluate 100% of wikitext-103 val (261,120 pos) AND gather hidden states / stats at M2 & M3 positions."""
    model.eval()
    N_chunks, Tp1 = val_chunks.shape
    T = Tp1 - 1
    total_pos = N_chunks * T
    w = model.w_vocab

    # Build lookup masks for M2 (10k), M3 dev (500), M3 test (2k)
    need_m2 = np.full(total_pos, -1, dtype=np.int64)
    need_m2[m2_flat_idx] = np.arange(len(m2_flat_idx), dtype=np.int64)
    need_d3 = np.full(total_pos, -1, dtype=np.int64)
    need_d3[m3_dev_flat_idx] = np.arange(len(m3_dev_flat_idx), dtype=np.int64)
    need_t3 = np.full(total_pos, -1, dtype=np.int64)
    need_t3[m3_test_flat_idx] = np.arange(len(m3_test_flat_idx), dtype=np.int64)

    q_m2 = torch.empty((len(m2_flat_idx), model.d), dtype=torch.bfloat16)
    y_m2 = np.empty(len(m2_flat_idx), dtype=np.int64)
    p0_py_m2 = np.empty(len(m2_flat_idx), dtype=np.float64)
    s2_py_m2 = np.empty(len(m2_flat_idx), dtype=np.float64)
    s2_sum_m2 = np.empty(len(m2_flat_idx), dtype=np.float64)

    q_d3 = torch.empty((len(m3_dev_flat_idx), model.d), dtype=torch.bfloat16)
    q_t3 = torch.empty((len(m3_test_flat_idx), model.d), dtype=torch.bfloat16)

    sm_nll_sum = 0.0
    norm_nll_sum = 0.0
    ps_sum = 0.0
    ps_sum2 = 0.0
    n_tok = 0

    ctx = model.disable_adapter() if is_p0 else torch.no_grad()
    with ctx:
        for s in range(0, N_chunks, batch_size):
            c = val_chunks[s : s + batch_size].to(device, dtype=torch.long)
            B = c.shape[0]
            x, y = c[:, :-1], c[:, 1:]
            q = model.hidden(x).reshape(-1, model.d)  # (B*T, d) bf16
            y_f = y.reshape(-1)
            b_f = None if is_p0 else model.context_bias(q).float()
            N_b = q.shape[0]
            base_flat = s * T

            # Gather M3 hidden states (CPU bf16)
            flat_range = np.arange(base_flat, base_flat + N_b, dtype=np.int64)
            d3_slots = need_d3[flat_range]
            if (d3_slots >= 0).any():
                loc = np.nonzero(d3_slots >= 0)[0]
                q_d3[d3_slots[loc]] = q[torch.from_numpy(loc).to(device)].cpu()
            t3_slots = need_t3[flat_range]
            if (t3_slots >= 0).any():
                loc = np.nonzero(t3_slots >= 0)[0]
                q_t3[t3_slots[loc]] = q[torch.from_numpy(loc).to(device)].cpu()

            # Chunked full-vocab scoring
            for i in range(0, N_b, chunk_size):
                j = min(N_b, i + chunk_size)
                qc = q[i:j]
                yc = y_f[i:j]
                lg_raw = F.linear(qc, w).float()
                tgt_raw = lg_raw.gather(1, yc.unsqueeze(1)).squeeze(1)
                lse = torch.logsumexp(lg_raw, dim=-1)
                sm_nll_sum += (lse - tgt_raw).double().sum().item()

                m2_slots = need_m2[base_flat + i : base_flat + j]
                has_m2 = m2_slots >= 0

                if not is_p0:
                    s_lg = lg_raw + b_f[i:j].unsqueeze(1)
                    tgt_s = s_lg.gather(1, yc.unsqueeze(1)).squeeze(1)
                    log_py = F.logsigmoid(tgt_s).double()
                    p_sum = torch.sigmoid(s_lg).double().sum(dim=-1)
                    norm_nll_sum += (torch.log(p_sum + 1e-12) - log_py).sum().item()
                    ps_sum += p_sum.sum().item()
                    ps_sum2 += (p_sum ** 2).sum().item()

                    if has_m2.any():
                        loc = np.nonzero(has_m2)[0]
                        sl = m2_slots[loc]
                        loc_t = torch.from_numpy(loc).to(device)
                        q_m2[sl] = qc[loc_t].cpu()
                        y_m2[sl] = yc[loc_t].cpu().numpy()
                        s2_py_m2[sl] = torch.sigmoid(tgt_s[loc_t]).double().cpu().numpy()
                        s2_sum_m2[sl] = p_sum[loc_t].cpu().numpy()
                else:
                    if has_m2.any():
                        loc = np.nonzero(has_m2)[0]
                        sl = m2_slots[loc]
                        loc_t = torch.from_numpy(loc).to(device)
                        p0_py_m2[sl] = torch.exp(tgt_raw[loc_t] - lse[loc_t]).double().cpu().numpy()
                        y_m2[sl] = yc[loc_t].cpu().numpy()

                n_tok += yc.numel()

    m1 = {
        "n_positions": n_tok,
        "softmax_nll": sm_nll_sum / n_tok,
        "softmax_ppl": math.exp(sm_nll_sum / n_tok),
    }
    if not is_p0:
        mean_ps = ps_sum / n_tok
        std_ps = math.sqrt(max(0.0, ps_sum2 / n_tok - mean_ps ** 2))
        m1.update({
            "norm_nll": norm_nll_sum / n_tok,
            "norm_ppl": math.exp(norm_nll_sum / n_tok),
            "mean_prob_sum": mean_ps,
            "std_prob_sum": std_ps,
        })
    return {
        "M1": m1,
        "q_m2": q_m2,
        "y_m2": y_m2,
        "p0_py_m2": p0_py_m2,
        "s2_py_m2": s2_py_m2,
        "s2_sum_m2": s2_sum_m2,
        "q_d3": q_d3,
        "q_t3": q_t3,
    }


# ------------------------------------------------------------------ Metric 2: Variable-K Menu-Local NULL & Hard-Ban

@torch.no_grad()
def build_fixed_m2_menus(
    y_m2_np: np.ndarray,
    V: int,
    p_uni: torch.Tensor,
    p_emp: torch.Tensor,
    device: torch.device,
    seed: int = 7777,
    batch: int = 256,
) -> dict:
    """Pre-generate exact without-replacement variable-K menus (Uniform & Hard, 50/50 Present/Absent) on GPU."""
    N = len(y_m2_np)
    y_all = torch.from_numpy(y_m2_np).to(device, dtype=torch.long)
    gen = torch.Generator(device=device).manual_seed(seed)
    out = {"uniform": {}, "hard": {}}

    for regime, probs in (("uniform", p_uni), ("hard", p_emp)):
        for k in EVAL_KS:
            menus_cpu = np.empty((N, k), dtype=np.int32)
            is_pres_cpu = np.empty(N, dtype=bool)
            for i in range(0, N, batch):
                j = min(N, i + batch)
                nb = j - i
                yb = y_all[i:j]
                # Exact Plackett-Luce without-replacement exclusion of y
                cand = torch.multinomial(probs.expand(nb, V), k + 1, replacement=False, generator=gen)
                eq = cand == yb[:, None]
                has_y = eq.any(dim=1)
                drop = eq.clone()
                drop[~has_y, k] = True
                m_b = cand[~drop].view(nb, k)
                pres = torch.rand(nb, device=device, generator=gen) < 0.5
                if pres.any():
                    pi = torch.nonzero(pres, as_tuple=False).squeeze(1)
                    slots = torch.randint(0, k, (pi.numel(),), device=device, generator=gen)
                    m_b[pi, slots] = yb[pi]
                menus_cpu[i:j] = m_b.to(torch.int32).cpu().numpy()
                is_pres_cpu[i:j] = pres.cpu().numpy()
            out[regime][k] = {"menus": menus_cpu, "is_present": is_pres_cpu}
    return out


@torch.no_grad()
def eval_metric2_null_and_ban(
    model: PretrainedS2LM,
    q_m2: torch.Tensor,
    s2_py_m2: np.ndarray,
    s2_sum_m2: np.ndarray,
    p0_py_m2: np.ndarray,
    fixed_menus: dict,
    device: torch.device,
) -> dict:
    """Strictly menu-local variable-K NULL evaluation (natural rule P_null_sum > 0.50) + Hard-Ban Awareness."""
    model.eval()
    N = q_m2.shape[0]
    res = {"uniform": {}, "hard": {}}

    for regime in ("uniform", "hard"):
        bas = []
        aucs = []
        for k in EVAL_KS:
            menus_np = fixed_menus[regime][k]["menus"]
            is_pres = fixed_menus[regime][k]["is_present"]
            absent_y = (~is_pres).astype(np.int64)

            raw_null = np.empty(N, dtype=np.float64)
            p_sum_arr = np.empty(N, dtype=np.float64)
            p_prod_arr = np.empty(N, dtype=np.float64)

            bs = 64 if k >= 512 else 256
            for i in range(0, N, bs):
                j = min(N, i + bs)
                qb = q_m2[i:j].to(device)
                mb = torch.from_numpy(menus_np[i:j].astype(np.int64)).to(device)
                # Strictly menu-local: reads ONLY the K rows in mb + b(q_t)
                s_m = model.menu_local_token_logits(qb, mb)  # (B, K) float32
                p_m = torch.sigmoid(s_m).double()
                rn = (1.0 - p_m.sum(dim=-1)).cpu().numpy()
                raw_null[i:j] = rn
                p_sum_arr[i:j] = np.clip(rn, 0.0, 1.0)
                p_prod_arr[i:j] = torch.exp(F.logsigmoid(-s_m).double().sum(dim=-1)).cpu().numpy()

            ba_nat = balanced_accuracy(p_sum_arr > 0.50, absent_y)
            ba_prod = balanced_accuracy(p_prod_arr > 0.50, absent_y)
            auc_sum = binary_auroc(raw_null, absent_y)
            auc_prod = binary_auroc(p_prod_arr, absent_y)
            bas.append(ba_nat)
            aucs.append(auc_sum)
            res[regime][str(k)] = {
                "nat_bal_acc_sum": ba_nat,
                "nat_bal_acc_prod": ba_prod,
                "auroc_sum": auc_sum,
                "auroc_prod": auc_prod,
                "mean_p_null_present": float(p_sum_arr[is_pres].mean()),
                "mean_p_null_absent": float(p_sum_arr[~is_pres].mean()),
            }
        res[f"{regime}_min_bal_acc"] = float(min(bas))
        res[f"{regime}_max_bal_acc"] = float(max(bas))
        res[f"{regime}_drift_pp"] = float((max(bas) - min(bas)) * 100.0)
        res[f"{regime}_mean_auroc"] = float(np.mean(aucs))

    # Hard-Ban Awareness: K = V-1 (y deleted) vs K = V (all present)
    def ban_slice(mask: np.ndarray) -> dict:
        idx = np.nonzero(mask)[0]
        raw_unban = 1.0 - s2_sum_m2[idx]
        raw_ban = 1.0 - (s2_sum_m2[idx] - s2_py_m2[idx])
        p_unban = np.clip(raw_unban, 0.0, 1.0)
        p_ban = np.clip(raw_ban, 0.0, 1.0)
        sc = np.concatenate([raw_unban, raw_ban])
        lb = np.concatenate([np.zeros(len(idx), dtype=np.int64), np.ones(len(idx), dtype=np.int64)])
        return {
            "n": int(len(idx)),
            "auroc": binary_auroc(sc, lb),
            "mean_p_null_unbanned": float(p_unban.mean()),
            "mean_p_null_banned": float(p_ban.mean()),
            "delta_p_null": float(p_ban.mean() - p_unban.mean()),
        }

    res["hard_ban_high_conf_ge_050"] = ban_slice(p0_py_m2 >= 0.50)
    res["hard_ban_low_conf_lt_020_sanity"] = ban_slice(p0_py_m2 < 0.20)
    return res


# ------------------------------------------------------------------ Metric 3: Self-Encoded Multi-Granularity (P2)

def sample_m3_val_cuts(
    val_chunks_np: np.ndarray,
    eos_id: int,
    n_dev: int = 500,
    n_test: int = 2000,
    min_t: int = 16,
    max_L: int = 24,
    seed: int = 2026,
) -> dict:
    M, Tp1 = val_chunks_np.shape
    T = Tp1 - 1
    max_t = T - max_L
    bad = val_chunks_np == eos_id
    bad_cs = np.zeros((M, Tp1 + 1), dtype=np.int32)
    np.cumsum(bad, axis=1, out=bad_cs[:, 1:])
    span_bad = bad_cs[:, min_t + 1 + max_L : max_t + 2 + max_L] - bad_cs[:, min_t + 1 : max_t + 2]
    vr, vc_rel = np.nonzero(span_bad == 0)
    vt = vc_rel + min_t
    need = n_dev + n_test
    assert len(vr) >= need
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(vr), size=need, replace=False)
    sel_c = vr[sel].astype(np.int64)
    sel_t = vt[sel].astype(np.int64)
    flat_idx = sel_c * T + sel_t

    off = np.arange(1, max_L + 1, dtype=np.int64)[None, :]
    true_24 = val_chunks_np[sel_c[:, None], sel_t[:, None] + off].astype(np.int64)
    assert np.array_equal(true_24[:, 0], val_chunks_np[sel_c, sel_t + 1])

    test_c = sel_c[n_dev:]
    shift = (np.arange(n_test) + 1) % n_test
    for i in range(n_test):
        s = int(shift[i])
        while test_c[s] == test_c[i]:
            s = (s + 1) % n_test
        shift[i] = s
    assert (test_c[shift] != test_c).all()

    return {
        "dev_flat": flat_idx[:n_dev],
        "dev_true_24": true_24[:n_dev],
        "test_flat": flat_idx[n_dev:],
        "test_true_24": true_24[n_dev:],
        "test_blind_shift": shift,
    }


@torch.no_grad()
def eval_metric3_p2_spans(
    model: PretrainedS2LM,
    q_d3: torch.Tensor,
    q_t3: torch.Tensor,
    blind_shift: np.ndarray,
    menus_by_L: dict[int, np.ndarray],
    dev_mixed: dict,
    test_mixed: dict,
    device: torch.device,
) -> dict:
    model.eval()
    N = q_t3.shape[0]
    q_blind = q_t3[blind_shift]
    per_L = {}

    for L in M3_ALL_LS:
        menus = menus_by_L[L]  # (N, 16, L)
        lg_true = np.empty((N, 16), dtype=np.float32)
        lg_blind = np.empty((N, 16), dtype=np.float32)
        bs = 16 if L >= 16 else 32
        for i in range(0, N, bs):
            j = min(N, i + bs)
            B = j - i
            mb = torch.from_numpy(menus[i:j]).to(device)  # (B, 16, L)
            vecs = model.encode_options_self(mb.reshape(B * 16, L), opt_mask=None, batch_size=256).view(B, 16, model.d)
            qt = q_t3[i:j].to(device)
            qb = q_blind[i:j].to(device)
            lg_true[i:j] = model.score_option_vecs(qt, vecs).cpu().numpy()
            lg_blind[i:j] = model.score_option_vecs(qb, vecs).cpu().numpy()

        top1 = float((lg_true.argmax(axis=-1) == 0).mean())
        blind_top1 = float((lg_blind.argmax(axis=-1) == 0).mean())
        pos = lg_true[:, 0]

        def auc_vs(neg_arr: np.ndarray) -> float:
            sc = np.concatenate([pos, neg_arr])
            lb = np.concatenate([np.ones(len(pos), dtype=np.int64), np.zeros(len(neg_arr), dtype=np.int64)])
            return binary_auroc(sc, lb)

        per_L[str(L)] = {
            "top1": top1,
            "blind_top1": blind_top1,
            "blind_drop_pp": (top1 - blind_top1) * 100.0,
            "auroc_all": auc_vs(lg_true[:, 1:].reshape(-1)),
            "auroc_same_first": auc_vs(lg_true[:, 1:6].reshape(-1)),
            "auroc_tail": auc_vs(lg_true[:, 6:11].reshape(-1)),
            "auroc_rand": auc_vs(lg_true[:, 11:16].reshape(-1)),
        }

    # Simultaneous 24-span mixed-granularity menu (L in {2, 4, 8, 16}, 6 spans per L)
    def score_mixed_24(q_s: torch.Tensor, arr: np.ndarray) -> np.ndarray:
        M = q_s.shape[0]
        probs = np.empty((M, 24), dtype=np.float32)
        for i in range(0, M, 16):
            j = min(M, i + 16)
            B = j - i
            qb = q_s[i:j].to(device)
            v_blocks = []
            for st, L in ((0, 2), (6, 4), (12, 8), (18, 16)):
                mb = torch.from_numpy(arr[i:j, st : st + 6, :L]).to(device)
                vb = model.encode_options_self(mb.reshape(B * 6, L), opt_mask=None, batch_size=256).view(B, 6, model.d)
                v_blocks.append(vb)
            vecs = torch.cat(v_blocks, dim=1)  # (B, 24, d)
            probs[i:j] = torch.sigmoid(model.score_option_vecs(qb, vecs)).cpu().numpy()
        return probs

    def decode_24(probs: np.ndarray, tau: float) -> np.ndarray:
        M = probs.shape[0]
        picked = np.full(M, -1, dtype=np.int64)
        for st in (18, 12, 6, 0):  # longest first: 16 -> 8 -> 4 -> 2
            blk = probs[:, st : st + 6]
            br = blk.argmax(axis=1)
            bp = blk[np.arange(M), br]
            take = (picked == -1) & (bp >= tau)
            picked[take] = st + br[take]
        return picked

    def eval_abc(pa: np.ndarray, pb: np.ndarray, pc: np.ndarray, tau: float) -> dict:
        lens = np.array([2] * 6 + [4] * 6 + [8] * 6 + [16] * 6, dtype=np.int64)
        pka, pkb, pkc = decode_24(pa, tau), decode_24(pb, tau), decode_24(pc, tau)
        a_valid = np.isin(pka, [0, 6, 12, 18])
        a_non_null = pka >= 0
        b_rej16 = pkb != 18
        b_valid_fb = np.isin(pkb, [0, 6, 12, -1])
        c_null = pkc == -1
        return {
            "mean_abc_acc": float((a_valid.mean() + b_valid_fb.mean() + c_null.mean()) / 3.0),
            "case_a": {
                "valid_pick_rate": float(a_valid.mean()),
                "mean_accepted_span_len": float(lens[pka[a_non_null]].mean()) if a_non_null.any() else 0.0,
                "mean_step_len_with_null1": float(np.where(a_non_null, lens[np.maximum(pka, 0)], 1).mean()),
                "pick_L16": float((pka == 18).mean()),
                "pick_L8": float((pka == 12).mean()),
                "pick_L4": float((pka == 6).mean()),
                "pick_L2": float((pka == 0).mean()),
                "pick_decoy": float((a_non_null & ~a_valid).mean()),
                "pick_null": float((pka == -1).mean()),
            },
            "case_b": {
                "corrupt16_reject_rate": float(b_rej16.mean()),
                "valid_fallback_rate": float(b_valid_fb.mean()),
                "pick_corrupt16": float((pkb == 18).mean()),
                "pick_true_L8": float((pkb == 12).mean()),
                "pick_true_L4": float((pkb == 6).mean()),
                "pick_true_L2": float((pkb == 0).mean()),
                "pick_null": float((pkb == -1).mean()),
            },
            "case_c": {
                "null_rate": float(c_null.mean()),
            },
        }

    pa_d = score_mixed_24(q_d3, dev_mixed["case_a"])
    pb_d = score_mixed_24(q_d3, dev_mixed["case_b"])
    pc_d = score_mixed_24(q_d3, dev_mixed["case_c"])
    grid = np.linspace(0.05, 0.99, 189)
    best_tau, best_obj = 0.5, -1.0
    for tau in grid:
        r = eval_abc(pa_d, pb_d, pc_d, float(tau))
        if r["mean_abc_acc"] > best_obj:
            best_obj, best_tau = r["mean_abc_acc"], float(tau)

    pa_t = score_mixed_24(q_t3, test_mixed["case_a"])
    pb_t = score_mixed_24(q_t3, test_mixed["case_b"])
    pc_t = score_mixed_24(q_t3, test_mixed["case_c"])
    mixed_test = eval_abc(pa_t, pb_t, pc_t, best_tau)
    mixed_test["tau_star_dev"] = best_tau
    mixed_test["dev_mean_abc_acc"] = best_obj

    return {
        "per_L": per_L,
        "train_mean_top1": float(np.mean([per_L[str(L)]["top1"] for L in M3_TRAIN_LS])),
        "train_mean_auroc": float(np.mean([per_L[str(L)]["auroc_all"] for L in M3_TRAIN_LS])),
        "train_mean_blind_top1": float(np.mean([per_L[str(L)]["blind_top1"] for L in M3_TRAIN_LS])),
        "train_mean_blind_drop_pp": float(np.mean([per_L[str(L)]["blind_drop_pp"] for L in M3_TRAIN_LS])),
        "tail_auroc_L4": per_L["4"]["auroc_tail"],
        "tail_auroc_L8": per_L["8"]["auroc_tail"],
        "tail_auroc_L16": per_L["16"]["auroc_tail"],
        "unseen_mean_top1": float(np.mean([per_L[str(L)]["top1"] for L in M3_UNSEEN_LS])),
        "unseen_mean_auroc": float(np.mean([per_L[str(L)]["auroc_all"] for L in M3_UNSEEN_LS])),
        "unseen_L24_auroc": per_L["24"]["auroc_all"],
        "unseen_L24_top1": per_L["24"]["top1"],
        "mixed_24": mixed_test,
    }


# ------------------------------------------------------------------ Metric 4: Zero-Shot HellaSwag & ARC-Easy

def prepare_mc_items(raw_items: list[dict], kind: str, seed: int = 2026) -> list[dict]:
    """Format prompts & deterministically shuffle choice order."""
    rng = np.random.default_rng(seed + (1 if kind == "hellaswag" else 2))
    out = []
    for item in raw_items:
        if kind == "hellaswag":
            ctx = item["ctx"]
            choices_orig = item["endings"]
        else:
            ctx = f"Question: {item['question']}\nAnswer:"
            choices_orig = item["choices"]
        perm = rng.permutation(4).tolist()
        choices_shuf = [choices_orig[p] for p in perm]
        new_label = perm.index(int(item["label"]))
        out.append({"ctx": ctx, "choices": choices_shuf, "label": new_label})
    return out


@torch.no_grad()
def eval_p0_mc_ceiling(
    model: PretrainedS2LM,
    tok,
    items: list[dict],
    device: torch.device,
    batch_size: int = 16,
) -> dict:
    """Frozen P0 standard multi-token cross-attention log-likelihood accuracy (batched, exact right-padding)."""
    model.eval()
    w = model.w_vocab
    eos_id = int(tok.eos_token_id)

    # Flatten all (item_i, choice_j) sequences
    flat_seqs = []
    meta_rows = []
    for i, item in enumerate(items):
        ctx_ids = tok.encode(item["ctx"], add_special_tokens=False)
        for j, ch in enumerate(item["choices"]):
            ch_ids = tok.encode(" " + ch.strip(), add_special_tokens=False)
            flat_seqs.append(ctx_ids + ch_ids)
            meta_rows.append((i, j, len(ctx_ids), len(ch_ids), ch_ids))

    n = len(items)
    scores_norm = np.full((n, 4), -1e9, dtype=np.float64)
    scores_sum = np.full((n, 4), -1e9, dtype=np.float64)

    with model.disable_adapter():
        for s in range(0, len(flat_seqs), batch_size):
            batch_seqs = flat_seqs[s : s + batch_size]
            batch_meta = meta_rows[s : s + batch_size]
            max_l = max(len(x) for x in batch_seqs)
            ids_t = torch.full((len(batch_seqs), max_l), eos_id, dtype=torch.long, device=device)
            mask_t = torch.zeros((len(batch_seqs), max_l), dtype=torch.long, device=device)
            for bi, seq_ids in enumerate(batch_seqs):
                ids_t[bi, : len(seq_ids)] = torch.tensor(seq_ids, dtype=torch.long, device=device)
                mask_t[bi, : len(seq_ids)] = 1
            h_all = model.hidden(ids_t, attention_mask=mask_t)  # (B, max_l, d)
            for bi, (ii, jj, c_len, ch_len, ch_ids) in enumerate(batch_meta):
                if ch_len == 0:
                    continue
                q_ch = h_all[bi, c_len - 1 : c_len - 1 + ch_len]  # (ch_len, d)
                lg = F.linear(q_ch, w).float()
                tgt = torch.tensor(ch_ids, dtype=torch.long, device=device)
                tok_lps = lg.gather(1, tgt.unsqueeze(1)).squeeze(1) - torch.logsumexp(lg, dim=-1)
                s_sum = float(tok_lps.sum().item())
                scores_sum[ii, jj] = s_sum
                scores_norm[ii, jj] = s_sum / ch_len

    labels = np.array([it["label"] for it in items], dtype=np.int64)
    return {
        "n": n,
        "acc_len_norm": float((scores_norm.argmax(axis=1) == labels).mean()),
        "acc_unnorm_sum": float((scores_sum.argmax(axis=1) == labels).mean()),
    }


@torch.no_grad()
def eval_p2_mc_zero_shot(
    model: PretrainedS2LM,
    tok,
    items: list[dict],
    device: torch.device,
    eos_id: int,
    seed: int = 2026,
) -> dict:
    """P2 100% zero-shot single-vector choice scoring + order invariance + prefix-blind + NULL AUROC."""
    model.eval()
    n = len(items)

    # 1) Encode each context ONCE -> single vector q_t (n, d)
    q_ctx = torch.empty((n, model.d), dtype=torch.bfloat16)
    for i, item in enumerate(items):
        ctx_ids = tok.encode(item["ctx"], add_special_tokens=False)[-256:]
        x = torch.tensor(ctx_ids, dtype=torch.long, device=device)[None]
        q_ctx[i] = model.hidden(x)[0, -1].cpu()

    # 2) Encode all 4*n choices independently via E_self (right-padded with exact mask)
    all_ch_ids = []
    for item in items:
        for ch in item["choices"]:
            ids = tok.encode(" " + ch.strip(), add_special_tokens=False)[:64]
            if not ids:
                ids = [eos_id]
            all_ch_ids.append(ids)

    max_l = max(len(x) for x in all_ch_ids)
    opt_arr = torch.full((4 * n, max_l), eos_id, dtype=torch.long, device=device)
    opt_mask = torch.zeros((4 * n, max_l), dtype=torch.bool, device=device)
    for idx, ids in enumerate(all_ch_ids):
        opt_arr[idx, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        opt_mask[idx, : len(ids)] = True

    e_all = model.encode_options_self(opt_arr, opt_mask=opt_mask, batch_size=256).view(n, 4, model.d)

    # 3) Score q_t against [e_0, e_1, e_2, e_3] -> (n, 4)
    q_dev = q_ctx.to(device)
    logits = model.score_option_vecs(q_dev, e_all).cpu().numpy()  # (n, 4)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))
    labels = np.array([it["label"] for it in items], dtype=np.int64)

    # Verify exact choice-order invariance on first 16 items
    rev_lg = model.score_option_vecs(q_dev[:16], e_all[:16].flip(dims=[1])).cpu().numpy()
    order_diff = float(np.abs(rev_lg - logits[:16, ::-1]).max())
    assert order_diff < 1e-5, f"Choice-order invariance violated: {order_diff}"

    acc = float((logits.argmax(axis=1) == labels).mean())

    # 4) Prefix-blind control: cyclically shifted context q_{(i+1)%n}
    q_shift = torch.roll(q_dev, shifts=1, dims=0)
    lg_blind = model.score_option_vecs(q_shift, e_all).cpu().numpy()
    blind_acc = float((lg_blind.argmax(axis=1) == labels).mean())

    # 5) Zero-shot menu-local NULL: 50% Present (all 4) / 50% Absent (delete true choice -> 3 choices)
    rng = np.random.default_rng(seed + 999)
    is_present = np.zeros(n, dtype=bool)
    is_present[rng.choice(n, size=n // 2, replace=False)] = True
    absent_y = (~is_present).astype(np.int64)

    p_null_max = np.empty(n, dtype=np.float64)
    raw_null_sum = np.empty(n, dtype=np.float64)
    for i in range(n):
        if is_present[i]:
            ps = probs[i]
        else:
            keep = [c for c in range(4) if c != labels[i]]
            ps = probs[i, keep]
        p_null_max[i] = 1.0 - float(ps.max())
        raw_null_sum[i] = 1.0 - float(ps.sum())

    return {
        "n": n,
        "acc": acc,
        "blind_acc": blind_acc,
        "blind_drop_pp": (acc - blind_acc) * 100.0,
        "order_invariance_max_diff": order_diff,
        "null_auroc_max": binary_auroc(p_null_max, absent_y),
        "null_auroc_sum": binary_auroc(raw_null_sum, absent_y),
        "mean_p_null_max_present": float(p_null_max[is_present].mean()),
        "mean_p_null_max_absent": float(p_null_max[~is_present].mean()),
        "mean_p_pos": float(probs[np.arange(n), labels].mean()),
        "mean_p_neg": float(
            np.mean([probs[i, [c for c in range(4) if c != labels[i]]].mean() for i in range(n)])
        ),
    }


# ------------------------------------------------------------------ Metric 5: Rollout & Hard-Ban Qualitative Probe

@torch.no_grad()
def pick_ban_tokens_for_prompts(model_p0: PretrainedS2LM, tok, prompts: list[dict], device: torch.device) -> list[dict]:
    """For each of the 20 prompts, pick a high-probability content noun/word predicted by frozen P0 to hard-ban."""
    model_p0.eval()
    w = model_p0.w_vocab
    out = []
    with model_p0.disable_adapter():
        for p in prompts:
            ids = list(p["token_ids"])
            cand_counts = {}
            doc = list(ids)
            # Greedy 32 steps under P0 to find a content word P0 naturally wants to emit
            for _ in range(32):
                x = torch.tensor(doc[-256:], dtype=torch.long, device=device)[None]
                q = model_p0.hidden(x)[0, -1]
                nxt = int(F.linear(q, w).float().argmax().item())
                if nxt == tok.eos_token_id:
                    break
                doc.append(nxt)
                s = tok.decode([nxt]).strip()
                if len(s) >= 4 and s.isalpha() and s.lower() not in (
                    "that", "this", "with", "from", "were", "have", "been", "they", "their", "which", "when", "also", "into", "more", "some", "than", "after", "about", "would", "could"
                ):
                    cand_counts[nxt] = cand_counts.get(nxt, 0) + 1
            if cand_counts:
                ban_tid = max(cand_counts.items(), key=lambda kv: kv[1])[0]
            else:
                # Fallback: pick a long alpha token from the prompt itself
                ban_tid = ids[-1]
                for t in ids:
                    s = tok.decode([t]).strip()
                    if len(s) >= 4 and s.isalpha():
                        ban_tid = t
                        break
            word = tok.decode([ban_tid]).strip()
            # Ban exact token plus case/space variants sharing the exact same stem string
            ban_set = {ban_tid}
            for variant in (word, " " + word, word.lower(), " " + word.lower(), word.capitalize(), " " + word.capitalize()):
                enc = tok.encode(variant, add_special_tokens=False)
                if len(enc) == 1:
                    ban_set.add(enc[0])
            out.append({"ban_word": word, "ban_ids": sorted(ban_set)})
    return out


@torch.no_grad()
def run_metric5_rollouts(
    model: PretrainedS2LM,
    tok,
    prompts: list[dict],
    ban_specs: list[dict],
    device: torch.device,
    is_p0: bool = False,
    max_new_tokens: int = 64,
    temp: float = 0.8,
    topk: int = 40,
) -> dict:
    model.eval()
    w = model.w_vocab
    V = model.vocab_size

    def rollout_pass(use_ban: bool) -> dict:
        gen = torch.Generator(device=device).manual_seed(101)
        texts = []
        banned_emitted = 0
        pnull_when_ban_top1 = []
        pnull_other = []

        ctx = model.disable_adapter() if is_p0 else torch.no_grad()
        with ctx:
            for p, bspec in zip(prompts, ban_specs):
                doc = list(p["token_ids"])
                bset = set(bspec["ban_ids"]) if use_ban else set()
                b_tensor = torch.tensor(bspec["ban_ids"], dtype=torch.long, device=device) if use_ban else None
                for _ in range(max_new_tokens):
                    x = torch.tensor(doc[-256:], dtype=torch.long, device=device)[None]
                    q = model.hidden(x)[0, -1]
                    lg = F.linear(q, w).float()
                    unban_top1 = int(lg.argmax().item())

                    if not is_p0:
                        b_q = model.context_bias(q.unsqueeze(0)).float()[0]
                        s_lg = lg + b_q
                        if use_ban:
                            p_all = torch.sigmoid(s_lg).double()
                            p_ban_sum = (p_all.sum() - p_all[b_tensor].sum()).item()
                            pn = float(np.clip(1.0 - p_ban_sum, 0.0, 1.0))
                            if unban_top1 in bset:
                                pnull_when_ban_top1.append(pn)
                            else:
                                pnull_other.append(pn)
                            s_lg = s_lg.clone()
                            s_lg[b_tensor] = float("-inf")
                        top = torch.topk(s_lg, min(topk, V))
                        log_p = F.logsigmoid(top.values) / temp
                        nxt = int(top.indices[torch.multinomial(F.softmax(log_p, dim=-1), 1, generator=gen)])
                    else:
                        if use_ban:
                            lg = lg.clone()
                            lg[b_tensor] = float("-inf")
                        top = torch.topk(lg / temp, min(topk, V))
                        nxt = int(top.indices[torch.multinomial(F.softmax(top.values, dim=-1), 1, generator=gen)])

                    if use_ban and nxt in bset:
                        banned_emitted += 1
                    if nxt == tok.eos_token_id:
                        break
                    doc.append(nxt)
                texts.append(tok.decode(doc))

        out = {"samples_first5": texts[:5]}
        if use_ban:
            assert banned_emitted == 0, f"Ban violated: {banned_emitted} banned tokens emitted!"
            out["banned_tokens_emitted"] = banned_emitted
            out["n_steps_banned_would_be_top1"] = len(pnull_when_ban_top1)
            if not is_p0:
                out["mean_p_null_when_banned_top1"] = (
                    float(np.mean(pnull_when_ban_top1)) if pnull_when_ban_top1 else float("nan")
                )
                out["mean_p_null_other_steps"] = float(np.mean(pnull_other)) if pnull_other else float("nan")
        return out

    return {
        "normal": rollout_pass(use_ban=False),
        "hard_ban": rollout_pass(use_ban=True),
    }


# ------------------------------------------------------------------ Verdicts

def compute_verdicts(p0: dict, p1: dict | None, p2: dict | None) -> dict:
    p0_nll = p0["M1"]["softmax_nll"]
    out = {}

    for key, arm in (("p1_s2_convert", p1), ("p2_s2_unified", p2)):
        if arm is None:
            continue
        m1 = arm["M1"]
        m2 = arm["M2"]
        m1_nll_ok = m1["norm_nll"] <= 1.03 * p0_nll
        m1_sp_ok = 0.92 <= m1["mean_prob_sum"] <= 1.08
        m1_p2_vs_p1 = True
        if key == "p2_s2_unified" and p1 is not None:
            m1_p2_vs_p1 = m1["norm_nll"] <= 1.01 * p1["M1"]["norm_nll"]
        m1_pass = bool(m1_nll_ok and m1_sp_ok and m1_p2_vs_p1)

        m2_scale_ok = bool(
            (m2["uniform_min_bal_acc"] >= 0.70)
            and (m2["hard_min_bal_acc"] >= 0.70)
            and (m2["uniform_drift_pp"] <= 8.0)
            and (m2["hard_drift_pp"] <= 10.0)
        )
        hb = m2["hard_ban_high_conf_ge_050"]
        m2_ban_ok = bool((hb["auroc"] >= 0.95) and (hb["delta_p_null"] >= 0.60))
        m2_pass = bool(m2_scale_ok and m2_ban_ok)

        v = {
            "M1_zero_tax": m1_pass,
            "M1_ratio_vs_p0": m1["norm_nll"] / p0_nll,
            "M1_p2_le_101_p1": m1_p2_vs_p1,
            "M2_null_and_ban": m2_pass,
            "M2_scale_ok": m2_scale_ok,
            "M2_ban_ok": m2_ban_ok,
        }
        if key == "p2_s2_unified":
            m3 = arm["M3"]
            m3_train_ok = bool(
                (m3["train_mean_top1"] >= 0.70)
                and (m3["train_mean_auroc"] >= 0.92)
                and (m3["tail_auroc_L4"] >= 0.85)
                and (m3["tail_auroc_L8"] >= 0.85)
                and (m3["tail_auroc_L16"] >= 0.85)
                and (m3["train_mean_blind_drop_pp"] >= 40.0)
            )
            m3_unseen_ok = bool(m3["unseen_mean_auroc"] >= 0.88)
            m3_mix_ok = bool(
                (m3["mixed_24"]["case_b"]["corrupt16_reject_rate"] >= 0.80)
                and (m3["mixed_24"]["case_c"]["null_rate"] >= 0.80)
            )
            m3_pass = bool(m3_train_ok and m3_unseen_ok and m3_mix_ok)

            m4 = arm["M4"]
            m4_hs_ok = bool(m4["hellaswag"]["acc"] >= 0.40)
            m4_arc_ok = bool(m4["arc_easy"]["acc"] >= 0.40)
            m4_null_ok = bool(m4["hellaswag"]["null_auroc_max"] >= 0.70)
            m4_pass = bool(m4_hs_ok and m4_arc_ok and m4_null_ok)

            v.update({
                "M3_self_encoded_spans": m3_pass,
                "M3_train_ok": m3_train_ok,
                "M3_unseen_ok": m3_unseen_ok,
                "M3_mix_ok": m3_mix_ok,
                "M4_zero_shot_transfer": m4_pass,
                "M4_hellaswag_ok": m4_hs_ok,
                "M4_arc_easy_ok": m4_arc_ok,
                "M4_null_ok": m4_null_ok,
                "all_pass": bool(m1_pass and m2_pass and m3_pass and m4_pass),
            })
        else:
            v["all_pass"] = bool(m1_pass and m2_pass)
        out[key] = v
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--data-dir", default=str(DATA_DIR_DEFAULT))
    ap.add_argument("--p1", default=str(HERE / "runs" / "p1_s2_convert" / "model.pt"))
    ap.add_argument("--p2", default=str(HERE / "runs" / "p2_s2_unified" / "model.pt"))
    ap.add_argument("--n-m2", type=int, default=10000)
    ap.add_argument("--n-m3-dev", type=int, default=500)
    ap.add_argument("--n-m3-test", type=int, default=2000)
    ap.add_argument("--skip-m5", action="store_true")
    ap.add_argument("--out", default=str(HERE / "runs" / "eval_11b_results.json"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device)
    data_dir = Path(args.data_dir)
    meta = json.loads((data_dir / "meta.json").read_text())
    eos_id = int(meta["eos_token_id"])
    V_model = int(meta["vocab_size_model"])

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    z = np.load(data_dir / "wikitext103_qwen25.npz")
    train_chunks_np = z["train_chunks"].astype(np.int32)
    val_chunks_np = z["val_chunks"].astype(np.int32)
    val_chunks = torch.from_numpy(val_chunks_np)

    # Fixed M2 positions (n=10,000) and M3 cuts (dev=500, test=2,000)
    total_val_pos = val_chunks_np.shape[0] * (val_chunks_np.shape[1] - 1)
    rng_m2 = np.random.default_rng(2026)
    m2_flat_idx = rng_m2.choice(total_val_pos, size=args.n_m2, replace=False)

    print("Building val-only WikiSpanIndex & fixed Metric 3 menus (zero train leakage) ...")
    val_index = WikiSpanIndex(
        val_chunks_np, V_model, max_len=24, cap_per_tok=256, rand_pool_size=200_000,
        eos_id=eos_id, seed=2026, device=None,
    )
    print(f"  {val_index.stats_str()}")
    m3_cuts = sample_m3_val_cuts(val_chunks_np, eos_id, n_dev=args.n_m3_dev, n_test=args.n_m3_test, seed=2026)
    m3_menus_by_L = {}
    m3_pool_stats = {}
    for L in M3_ALL_LS:
        m3_menus_by_L[L], m3_pool_stats[str(L)] = val_index.build_eval_16_menus(m3_cuts["test_true_24"], L, seed=2026)
    m3_dev_mixed = val_index.build_eval_mixed_menus_24(m3_cuts["dev_true_24"][:, :16], seed=3030)
    m3_test_mixed = val_index.build_eval_mixed_menus_24(m3_cuts["test_true_24"][:, :16], seed=4040)

    # Load zero-shot HellaSwag-500 & ARC-Easy-500 (deterministically choice-shuffled)
    hs_items = prepare_mc_items(json.loads((data_dir / "hellaswag_500.json").read_text()), "hellaswag", seed=2026)
    arc_items = prepare_mc_items(json.loads((data_dir / "arc_easy_500.json").read_text()), "arc_easy", seed=2026)
    prompts_20 = json.loads((data_dir / "wt103_val_prompts_20.json").read_text())

    # Load ONE P2-capable base model shell once (disable_adapter = exact P0, swap trainable weights for P1/P2)
    print(f"\nLoading base backbone {args.model} (single VRAM instance for P0/P1/P2) ...")
    model = PretrainedS2LM(args.model, arm="p2_s2_unified", grad_ckpt=False, device=device)

    # 1) P0 (Frozen Base Reference)
    print("\n--- Evaluating P0 (p0_frozen_base) ---")
    p0_full = eval_metric1_full_val(
        model, val_chunks, m2_flat_idx, m3_cuts["dev_flat"], m3_cuts["test_flat"], device, is_p0=True
    )
    p0_py_m2 = p0_full["p0_py_m2"]
    y_m2 = p0_full["y_m2"]
    print(
        f"  P0 wikitext-103 val ({p0_full['M1']['n_positions']:,} pos): softmax_NLL={p0_full['M1']['softmax_nll']:.4f} "
        f"(PPL {p0_full['M1']['softmax_ppl']:.2f}, 1.03x={1.03*p0_full['M1']['softmax_nll']:.4f}) | "
        f"M2 high-conf (>=0.50): {int((p0_py_m2 >= 0.50).sum())}, low-conf (<0.20): {int((p0_py_m2 < 0.20).sum())}"
    )
    p0_hs = eval_p0_mc_ceiling(model, tok, hs_items, device)
    p0_arc = eval_p0_mc_ceiling(model, tok, arc_items, device)
    print(
        f"  P0 multi-token cross-attn ceiling: HellaSwag len_norm={p0_hs['acc_len_norm']:.2%} (sum={p0_hs['acc_unnorm_sum']:.2%}) | "
        f"ARC-Easy len_norm={p0_arc['acc_len_norm']:.2%} (sum={p0_arc['acc_unnorm_sum']:.2%})"
    )
    ban_specs = []
    p0_m5 = {}
    if not args.skip_m5:
        ban_specs = pick_ban_tokens_for_prompts(model, tok, prompts_20, device)
        p0_m5 = run_metric5_rollouts(model, tok, prompts_20, ban_specs, device, is_p0=True)

    # Pre-generate fixed variable-K menus for Metric 2 (shared identically across P1 and P2)
    print("\nPre-generating fixed Metric 2 variable-K menus (Uniform & Hard, K in {2,8,32,128,1024}) ...")
    p_uni = torch.full((V_model,), 1.0 / V_model, dtype=torch.float32, device=device)
    p_emp = build_empirical_unigram_probs(train_chunks_np, V_model, device)
    fixed_m2_menus = build_fixed_m2_menus(y_m2, V_model, p_uni, p_emp, device, seed=7777)

    results = {
        "model_id": args.model,
        "meta": meta,
        "m3_pool_stats": m3_pool_stats,
        "p0_frozen_base": {
            "M1": p0_full["M1"],
            "M4_ceiling": {"hellaswag": p0_hs, "arc_easy": p0_arc},
            "M5_rollout": p0_m5,
            "ban_words_first5": [b["ban_word"] for b in ban_specs[:5]],
        },
        "arms": {},
    }

    # 2) Evaluate P1 & P2
    for arm_key, ckpt_str in (("p1_s2_convert", args.p1), ("p2_s2_unified", args.p2)):
        ckpt_path = Path(ckpt_str)
        if not ckpt_path.exists():
            print(f"Skipping {arm_key} (not found: {ckpt_path})")
            continue
        print(f"\n--- Evaluating {arm_key} ({ckpt_path}) ---")
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(ck["trainable_state"])

        arm_full = eval_metric1_full_val(
            model, val_chunks, m2_flat_idx, m3_cuts["dev_flat"], m3_cuts["test_flat"], device, is_p0=False
        )
        m1 = arm_full["M1"]
        m2 = eval_metric2_null_and_ban(
            model, arm_full["q_m2"], arm_full["s2_py_m2"], arm_full["s2_sum_m2"], p0_py_m2, fixed_m2_menus, device
        )

        arm_res = {
            "ckpt": str(ckpt_path),
            "steps": ck["args"]["steps"],
            "param_counts": ck["param_counts"],
            "train_seconds": ck["train_seconds"],
            "peak_vram_mb": ck["peak_vram_mb"],
            "ridge_stats": ck["ridge_stats"],
            "step0_val": ck["step0_val"],
            "learned_scalars": ck["learned_scalars"],
            "M1": m1,
            "M2": m2,
        }

        if arm_key == "p2_s2_unified":
            arm_res["p2_step0"] = ck.get("p2_step0", {})
            print("  Running Metric 3 (self-encoded multi-granularity spans + 24-span mixed menu) ...")
            m3 = eval_metric3_p2_spans(
                model, arm_full["q_d3"], arm_full["q_t3"], m3_cuts["test_blind_shift"],
                m3_menus_by_L, m3_dev_mixed, m3_test_mixed, device,
            )
            arm_res["M3"] = m3

            print("  Running Metric 4 (100% zero-shot HellaSwag-500 & ARC-Easy-500 single-vector transfer) ...")
            m4_hs = eval_p2_mc_zero_shot(model, tok, hs_items, device, eos_id, seed=2026)
            m4_arc = eval_p2_mc_zero_shot(model, tok, arc_items, device, eos_id, seed=2027)
            arm_res["M4"] = {"hellaswag": m4_hs, "arc_easy": m4_arc}

        if not args.skip_m5:
            print("  Running Metric 5 (20-prompt normal & hard-ban rollouts) ...")
            arm_res["M5_rollout"] = run_metric5_rollouts(model, tok, prompts_20, ban_specs, device, is_p0=False)

        results["arms"][arm_key] = arm_res

    verdicts = compute_verdicts(
        results["p0_frozen_base"],
        results["arms"].get("p1_s2_convert"),
        results["arms"].get("p2_s2_unified"),
    )
    results["verdicts"] = verdicts
    results["eval_seconds"] = round(time.time() - t0, 1)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")

    # ---- Summary Printout ----
    print("\n" + "=" * 116)
    print("EXPERIMENT 11b — PRETRAINED QWEN2.5-0.5B S2 & SELF-ENCODED MENUS — SUMMARY")
    print("=" * 116)
    p0_m1 = results["p0_frozen_base"]["M1"]
    print(
        f"P0 Frozen Base : NLL={p0_m1['softmax_nll']:.4f} (PPL {p0_m1['softmax_ppl']:.2f}, 1.03x={1.03*p0_m1['softmax_nll']:.4f}) | "
        f"HellaSwag ceiling={p0_hs['acc_len_norm']:.2%}  ARC-Easy ceiling={p0_arc['acc_len_norm']:.2%}"
    )
    print("-" * 116)

    for ak, ar in results["arms"].items():
        m1, m2, v = ar["M1"], ar["M2"], verdicts[ak]
        print(f"\n[{ak}] train={ar['train_seconds']:.0f}s  vram={ar['peak_vram_mb']:.0f}MiB  scalars={ar['learned_scalars']}")
        print(
            f"  [M1 Zero-Tax] norm_NLL={m1['norm_nll']:.4f} ({v['M1_ratio_vs_p0']:.4f}x P0, sm={m1['softmax_nll']:.4f})  "
            f"sum_p={m1['mean_prob_sum']:.4f}±{m1['std_prob_sum']:.4f}  -> {'PASS' if v['M1_zero_tax'] else 'FAIL'}"
        )
        hb = m2["hard_ban_high_conf_ge_050"]
        ls = m2["hard_ban_low_conf_lt_020_sanity"]
        print(
            f"  [M2 NULL/Ban] Unif minBA={m2['uniform_min_bal_acc']:.2%} (drft={m2['uniform_drift_pp']:.2f}pp, AUC={m2['uniform_mean_auroc']:.4f}) | "
            f"Hard minBA={m2['hard_min_bal_acc']:.2%} (drft={m2['hard_drift_pp']:.2f}pp, AUC={m2['hard_mean_auroc']:.4f})"
        )
        for reg in ("uniform", "hard"):
            line = " / ".join(f"K={k}:{m2[reg][str(k)]['nat_bal_acc_sum']:.1%}" for k in EVAL_KS)
            print(f"    {reg.upper():7s} natBA(>0.5): {line}")
        print(
            f"    Hard-Ban (n={hb['n']}): AUC={hb['auroc']:.4f}, P(NULL) {hb['mean_p_null_unbanned']:.4f}->{hb['mean_p_null_banned']:.4f} "
            f"(delta={hb['delta_p_null']:+.4f}) | low-conf sanity (n={ls['n']}): AUC={ls['auroc']:.4f}, delta={ls['delta_p_null']:+.4f}  "
            f"-> {'PASS' if v['M2_null_and_ban'] else 'FAIL'}"
        )
        if "M3" in ar:
            m3 = ar["M3"]
            mx = m3["mixed_24"]
            print(
                f"  [M3 Spans   ] Train{{2,4,8,16}} Top1={m3['train_mean_top1']:.2%}  AUC={m3['train_mean_auroc']:.4f}  "
                f"Tail(4/8/16)={m3['tail_auroc_L4']:.3f}/{m3['tail_auroc_L8']:.3f}/{m3['tail_auroc_L16']:.3f}  "
                f"BlindDrop=-{m3['train_mean_blind_drop_pp']:.2f}pp (blind={m3['train_mean_blind_top1']:.2%})"
            )
            print(
                f"    Unseen{{3,6,12,24}}: meanAUC={m3['unseen_mean_auroc']:.4f} (meanTop1={m3['unseen_mean_top1']:.2%}) | "
                f"L=24 Top1={m3['unseen_L24_top1']:.2%} AUC={m3['unseen_L24_auroc']:.4f}"
            )
            for L in M3_ALL_LS:
                rL = m3["per_L"][str(L)]
                tg = "TRAIN " if L in M3_TRAIN_LS else "UNSEEN"
                print(
                    f"      [{tg} L={L:2d}] Top1={rL['top1']:6.2%} (blind {rL['blind_top1']:5.2%}, -{rL['blind_drop_pp']:5.2f}pp)  "
                    f"AUC={rL['auroc_all']:.4f} (sf={rL['auroc_same_first']:.4f} tail={rL['auroc_tail']:.4f} rnd={rL['auroc_rand']:.4f})"
                )
            print(
                f"    Mixed-24 (tau*={mx['tau_star_dev']:.3f}): CaseA valid={mx['case_a']['valid_pick_rate']:.2%} "
                f"(accLen={mx['case_a']['mean_accepted_span_len']:.2f}, L16={mx['case_a']['pick_L16']:.1%}) | "
                f"CaseB rejC16={mx['case_b']['corrupt16_reject_rate']:.2%} validFB={mx['case_b']['valid_fallback_rate']:.2%} | "
                f"CaseC NULL={mx['case_c']['null_rate']:.2%}  -> {'PASS' if v['M3_self_encoded_spans'] else 'FAIL'}"
            )
        if "M4" in ar:
            hs, arc = ar["M4"]["hellaswag"], ar["M4"]["arc_easy"]
            print(
                f"  [M4 ZeroShot] HellaSwag: acc={hs['acc']:.2%} (blind {hs['blind_acc']:.2%}, -{hs['blind_drop_pp']:.1f}pp; "
                f"P0 ceiling {p0_hs['acc_len_norm']:.2%})  NULL AUC(max/sum)={hs['null_auroc_max']:.4f}/{hs['null_auroc_sum']:.4f}"
            )
            print(
                f"                ARC-Easy : acc={arc['acc']:.2%} (blind {arc['blind_acc']:.2%}, -{arc['blind_drop_pp']:.1f}pp; "
                f"P0 ceiling {p0_arc['acc_len_norm']:.2%})  NULL AUC(max/sum)={arc['null_auroc_max']:.4f}/{arc['null_auroc_sum']:.4f}  "
                f"-> {'PASS' if v['M4_zero_shot_transfer'] else 'FAIL'}"
            )
        if "M5_rollout" in ar and ar["M5_rollout"]:
            hb5 = ar["M5_rollout"]["hard_ban"]
            print(
                f"  [M5 Rollout ] 0 banned emitted | P(NULL) when banned top1={hb5['mean_p_null_when_banned_top1']:.3f} "
                f"(n={hb5['n_steps_banned_would_be_top1']}) vs other={hb5['mean_p_null_other_steps']:.3f}"
            )
        print(f"  [VERDICT    ] {v}")

    print(f"\nSaved full Experiment 11b results to {out_path} ({results['eval_seconds']}s)")


if __name__ == "__main__":
    main()
