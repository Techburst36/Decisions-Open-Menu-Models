#!/usr/bin/env python3
"""Full 5-metric evaluation suite for Experiment 11a: Overlapping Mixed-Granularity Menus on S2.

Evaluates M0 (m0_iso_s2) and M1 (m1_unified_s2) alongside 10 Arm S2 (s2_sigmoid_noul) reference,
zero-parameter m4 rule, and oracle ceiling on the exact same TinyStories val splits and 01 store.

Metrics:
  1. Zero LM Tax (all 201,984 val positions: normalized NLL <= 1.02x Arm S2, sum_p in [0.90, 1.10])
  2. Hard-Decoy Coarse Validity (n=5,000 val cuts, val-only decoys, L in {2,4,8} + unseen {3,6,12},
     tail-corruption AUROC, and Prefix-Blind Control with shifted prefix from a different story)
  3. Simultaneous 18-Span Mixed-Granularity Menu & NULL Abstention (1k dev -> frozen tau* -> 5k test;
     Case A All-Valid, Case B Short-Valid/Long-Corrupted "warm rug", Case C All-Invalid/NULL)
  4. Real 01 Store-Backed Writing Walk (20k tokens, tau in {0.5, 0.7, 0.85, 0.92}, primary tau=0.7;
     plus S2 token-only, zero-param m4 rule, oracle ceiling, 5 qualitative walk traces) AND
     50-Prompt Free Store-Backed Rollout (01's exact docs[-50:] prompts, TinyStories-33M judge)
  5. M1 vs M0 Decision Summary & Pre-Registered Pass/Fail Verdicts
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
EXP01_DIR = HERE.parent / "01_unified_menu"
EXP09_DIR = HERE.parent / "09_disjoint_menu"
EXP10_DIR = HERE.parent / "10_null_and_scale"
DATA_DIR_DEFAULT = EXP01_DIR / "data" / "tinystories"

# Keep HERE at index 0 so local modules are never shadowed
sys.path.insert(0, str(EXP01_DIR))
sys.path.insert(0, str(HERE))

from menus import EOS, Vocab, build_menu, build_store, self_candidates  # noqa: E402
from model import MixedGranularityS2LM  # noqa: E402
from spans import PAD, SpanIndex  # noqa: E402
from train import autocast, binary_auroc  # noqa: E402

print = functools.partial(print, flush=True)

TRAIN_LS = (2, 4, 8)
UNSEEN_LS = (3, 6, 12)
ALL_EVAL_LS = (2, 4, 8, 3, 6, 12)
WALK_TAUS = (0.5, 0.7, 0.85, 0.92)


def _load_module(alias: str, path: Path):
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_m10 = _load_module("exp10_model_for_11a_eval", EXP10_DIR / "model.py")
NullScaleLM = _m10.NullScaleLM


def load_s2_ref(ckpt_path: Path, device: torch.device) -> tuple[NullScaleLM, dict]:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ck["args"]
    model = NullScaleLM(
        vocab=int(ck["vocab"]),
        arm="s2_sigmoid_noul",
        d=int(a["d"]),
        layers=int(a["layers"]),
        heads=int(a["heads"]),
        ctx=int(ck["seq"]),
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def load_11a_arm(ckpt_path: Path, device: torch.device) -> tuple[MixedGranularityS2LM, dict]:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ck["args"]
    model = MixedGranularityS2LM(
        vocab=int(ck["vocab"]),
        arm=a["arm"],
        d=int(a["d"]),
        layers=int(a["layers"]),
        heads=int(a["heads"]),
        ctx=int(ck["seq"]),
        max_span_len=16,
        span_dropout=0.1,
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


# ------------------------------------------------------------------ Metric 1: Full-Vocab LM Quality

@torch.no_grad()
def eval_metric1_and_extract_q(
    model,
    vchunks: torch.Tensor,
    v_base_mask_vocab: torch.Tensor,
    device: torch.device,
    batch: int = 64,
) -> tuple[dict, torch.Tensor]:
    """Compute exact full-vocab S2 normalized NLL, V_base NLL, softmax NLL, sum_p,
    and return all val hidden states q_all (N_chunks, T, d) on CPU (float16)."""
    model.eval()
    b_tok = model.b_tok.float() if hasattr(model, "b_tok") else model.bias.float()
    V = model.vocab
    N_chunks, Tp1 = vchunks.shape
    T = Tp1 - 1
    q_all = torch.empty((N_chunks, T, model.d), dtype=torch.float16)

    norm_nll_all = 0.0
    norm_nll_vb = 0.0
    sm_nll_all = 0.0
    ps_sum = 0.0
    ps_sum2 = 0.0
    n_all = 0
    n_vb = 0

    for i in range(0, N_chunks, batch):
        c = vchunks[i : i + batch].to(device)
        x, y = c[:, :-1], c[:, 1:]
        with autocast(device):
            q = model.hidden(x)
            v_lg = model.raw_vocab_logits(q)
        q_all[i : i + c.shape[0]] = q.detach().to(torch.float16).cpu()

        s_f = v_lg.float() + b_tok
        log_py = F.logsigmoid(s_f.gather(-1, y.unsqueeze(-1)).squeeze(-1)).double()
        p_sum = torch.sigmoid(s_f).double().sum(dim=-1)
        pos_norm_nll = torch.log(p_sum + 1e-12) - log_py

        pos_sm_nll = F.cross_entropy(s_f.reshape(-1, V), y.reshape(-1), reduction="none").view_as(y).double()

        norm_nll_all += pos_norm_nll.sum().item()
        sm_nll_all += pos_sm_nll.sum().item()
        ps_sum += p_sum.sum().item()
        ps_sum2 += (p_sum ** 2).sum().item()
        n_all += y.numel()

        vb = v_base_mask_vocab[y]
        if vb.any():
            norm_nll_vb += pos_norm_nll[vb].sum().item()
            n_vb += int(vb.sum().item())

    mean_ps = ps_sum / n_all
    std_ps = math.sqrt(max(0.0, ps_sum2 / n_all - mean_ps ** 2))
    m1 = {
        "all_norm_nll": norm_nll_all / n_all,
        "all_ppl": math.exp(norm_nll_all / n_all),
        "all_n": n_all,
        "v_base_norm_nll": norm_nll_vb / n_vb,
        "v_base_n": n_vb,
        "softmax_all_nll": sm_nll_all / n_all,
        "mean_prob_sum": mean_ps,
        "std_prob_sum": std_ps,
    }
    return m1, q_all


# ------------------------------------------------------------------ Fixed Val Cuts (Dev + Test)

def sample_eval_cuts(
    vchunks_np: np.ndarray,
    n_dev: int = 1000,
    n_test: int = 5000,
    min_t: int = 8,
    max_L: int = 12,
    seed: int = 2026,
) -> dict:
    """Sample disjoint (n_dev + n_test) clean val cuts (chunk_idx, t) with no PAD/EOS in true L=12 span."""
    M, Tp1 = vchunks_np.shape
    T = Tp1 - 1
    max_t = T - max_L  # inclusive query index t
    bad = (vchunks_np == PAD) | (vchunks_np == EOS)
    bad_cs = np.zeros((M, Tp1 + 1), dtype=np.int32)
    np.cumsum(bad, axis=1, out=bad_cs[:, 1:])

    # Query t predicts true span vchunks_np[c, t+1 : t+1+max_L]
    ts = np.arange(min_t, max_t + 1)
    span_bad = bad_cs[:, min_t + 1 + max_L : max_t + 2 + max_L] - bad_cs[:, min_t + 1 : max_t + 2]
    vr, vc_rel = np.nonzero(span_bad == 0)
    vt = vc_rel + min_t
    total_valid = len(vr)
    need = n_dev + n_test
    assert total_valid >= need, f"Only {total_valid} valid val cuts, need {need}"

    rng = np.random.default_rng(seed)
    sel = rng.choice(total_valid, size=need, replace=False)
    sel_chunks = vr[sel].astype(np.int64)
    sel_t = vt[sel].astype(np.int64)

    offsets = np.arange(1, max_L + 1, dtype=np.int64)[None, :]
    true_12 = vchunks_np[sel_chunks[:, None], sel_t[:, None] + offsets].astype(np.int64)
    # Verify exact first-token alignment with y = vchunks_np[c, t+1]
    assert np.array_equal(true_12[:, 0], vchunks_np[sel_chunks, sel_t + 1])

    # Build guaranteed different-chunk cyclic shift for Prefix-Blind Control on test slice
    test_chunks = sel_chunks[n_dev:]
    shift = (np.arange(n_test) + 1) % n_test
    # Advance any collision where shifted cut happened to come from the same val chunk
    for i in range(n_test):
        s = int(shift[i])
        while test_chunks[s] == test_chunks[i]:
            s = (s + 1) % n_test
        shift[i] = s
    assert (test_chunks[shift] != test_chunks).all()

    return {
        "dev_chunks": sel_chunks[:n_dev],
        "dev_t": sel_t[:n_dev],
        "dev_true_12": true_12[:n_dev],
        "test_chunks": test_chunks,
        "test_t": sel_t[n_dev:],
        "test_true_12": true_12[n_dev:],
        "test_blind_shift": shift,
    }


# ------------------------------------------------------------------ Metric 2: Hard-Decoy Coarse Validity

@torch.no_grad()
def eval_metric2_hard_decoys(
    model: MixedGranularityS2LM,
    q_test: torch.Tensor,
    blind_shift: np.ndarray,
    menus_by_L: dict[int, np.ndarray],
    device: torch.device,
    batch: int = 256,
) -> dict:
    """Evaluate 16-option hard-decoy validity + tail-only AUROC + Prefix-Blind Control."""
    model.eval()
    N = q_test.shape[0]
    q_blind = q_test[blind_shift]
    per_L = {}

    for L in ALL_EVAL_LS:
        menus = menus_by_L[L]  # (N, 16, L)
        lg_true = np.empty((N, 16), dtype=np.float32)
        lg_blind = np.empty((N, 16), dtype=np.float32)

        for i in range(0, N, batch):
            j = min(N, i + batch)
            mb = torch.from_numpy(menus[i:j]).to(device)
            qt = q_test[i:j].to(device)
            qb = q_blind[i:j].to(device)
            with autocast(device):
                vecs = model.encode_spans(mb)  # (B, 16, d)
            lg_true[i:j] = model.score_span_vecs(qt, vecs, respect_arm_detach=False).cpu().numpy()
            lg_blind[i:j] = model.score_span_vecs(qb, vecs, respect_arm_detach=False).cpu().numpy()

        top1 = float((lg_true.argmax(axis=-1) == 0).mean())
        blind_top1 = float((lg_blind.argmax(axis=-1) == 0).mean())
        drop_pp = (top1 - blind_top1) * 100.0

        pos = lg_true[:, 0]
        neg_all = lg_true[:, 1:].reshape(-1)
        neg_sf = lg_true[:, 1:6].reshape(-1)
        neg_tail = lg_true[:, 6:11].reshape(-1)
        neg_rand = lg_true[:, 11:16].reshape(-1)

        def auc_vs(neg_arr: np.ndarray) -> float:
            sc = np.concatenate([pos, neg_arr])
            lb = np.concatenate([np.ones(len(pos), dtype=np.int64), np.zeros(len(neg_arr), dtype=np.int64)])
            return binary_auroc(sc, lb)

        p_true = 1.0 / (1.0 + np.exp(-np.clip(lg_true, -40, 40)))
        per_L[str(L)] = {
            "top1": top1,
            "blind_top1": blind_top1,
            "blind_drop_pp": drop_pp,
            "auroc_all": auc_vs(neg_all),
            "auroc_same_first": auc_vs(neg_sf),
            "auroc_tail": auc_vs(neg_tail),
            "auroc_rand": auc_vs(neg_rand),
            "mean_p_pos": float(p_true[:, 0].mean()),
            "mean_p_same_first": float(p_true[:, 1:6].mean()),
            "mean_p_tail": float(p_true[:, 6:11].mean()),
            "mean_p_rand": float(p_true[:, 11:16].mean()),
        }

    train_top1 = float(np.mean([per_L[str(L)]["top1"] for L in TRAIN_LS]))
    train_blind = float(np.mean([per_L[str(L)]["blind_top1"] for L in TRAIN_LS]))
    train_drop_pp = (train_top1 - train_blind) * 100.0
    train_auroc = float(np.mean([per_L[str(L)]["auroc_all"] for L in TRAIN_LS]))
    unseen_top1 = float(np.mean([per_L[str(L)]["top1"] for L in UNSEEN_LS]))
    unseen_auroc = float(np.mean([per_L[str(L)]["auroc_all"] for L in UNSEEN_LS]))

    return {
        "per_L": per_L,
        "train_mean_top1": train_top1,
        "train_mean_blind_top1": train_blind,
        "train_mean_blind_drop_pp": train_drop_pp,
        "train_mean_auroc": train_auroc,
        "tail_auroc_L4": per_L["4"]["auroc_tail"],
        "tail_auroc_L8": per_L["8"]["auroc_tail"],
        "unseen_mean_top1": unseen_top1,
        "unseen_mean_auroc": unseen_auroc,
    }


# ------------------------------------------------------------------ Metric 3: Mixed-Granularity & NULL

@torch.no_grad()
def _score_mixed_18(
    model: MixedGranularityS2LM,
    q_slice: torch.Tensor,
    arr_18_8: np.ndarray,
    device: torch.device,
    batch: int = 256,
) -> np.ndarray:
    """Score (N, 18, 8) mixed menu where 0..5 are L=2, 6..11 are L=4, 12..17 are L=8 -> (N, 18) probs."""
    N = q_slice.shape[0]
    probs = np.empty((N, 18), dtype=np.float32)
    for i in range(0, N, batch):
        j = min(N, i + batch)
        qb = q_slice[i:j].to(device)
        m2 = torch.from_numpy(arr_18_8[i:j, 0:6, :2]).to(device)
        m4 = torch.from_numpy(arr_18_8[i:j, 6:12, :4]).to(device)
        m8 = torch.from_numpy(arr_18_8[i:j, 12:18, :8]).to(device)
        with autocast(device):
            v2 = model.encode_spans(m2)
            v4 = model.encode_spans(m4)
            v8 = model.encode_spans(m8)
        vecs = torch.cat([v2, v4, v8], dim=1)  # (B, 18, d)
        lg = model.score_span_vecs(qb, vecs, respect_arm_detach=False)
        probs[i:j] = torch.sigmoid(lg).cpu().numpy()
    return probs


def _decode_mixed_18(probs: np.ndarray, tau: float) -> np.ndarray:
    """Validity-vs-progress decoding on (N, 18) probs [L2 x 6, L4 x 6, L8 x 6].
    Returns picked slot in 0..17, or -1 for NULL."""
    N = probs.shape[0]
    picked = np.full(N, -1, dtype=np.int64)
    # Check longest first: L=8 (12..17), then L=4 (6..11), then L=2 (0..5)
    for start in (12, 6, 0):
        block = probs[:, start : start + 6]
        best_rel = block.argmax(axis=1)
        best_p = block[np.arange(N), best_rel]
        take = (picked == -1) & (best_p >= tau)
        picked[take] = start + best_rel[take]
    return picked


def _eval_mixed_cases(pa: np.ndarray, pb: np.ndarray, pc: np.ndarray, tau: float) -> dict:
    lens = np.array([2] * 6 + [4] * 6 + [8] * 6, dtype=np.int64)
    pick_a = _decode_mixed_18(pa, tau)
    pick_b = _decode_mixed_18(pb, tau)
    pick_c = _decode_mixed_18(pc, tau)

    # Case A: valid slots are {0 (L=2), 6 (L=4), 12 (L=8)}
    a_valid = (pick_a == 0) | (pick_a == 6) | (pick_a == 12)
    a_non_null = pick_a >= 0
    a_step_len = np.where(a_non_null, lens[np.maximum(pick_a, 0)], 1)
    a_mean_accepted_len = float(lens[pick_a[a_non_null]].mean()) if a_non_null.any() else 0.0
    a_mean_valid_len = float(lens[pick_a[a_valid]].mean()) if a_valid.any() else 0.0

    # Case B: valid slots are {0 (L=2), 6 (L=4), -1 (NULL)}; slot 12 is corrupted L=8!
    b_reject_c8 = pick_b != 12
    b_valid_fb = (pick_b == 0) | (pick_b == 6) | (pick_b == -1)

    # Case C: NULL (-1) is the only valid answer
    c_null = pick_c == -1

    mean_acc = float((a_valid.mean() + b_valid_fb.mean() + c_null.mean()) / 3.0)
    return {
        "mean_abc_acc": mean_acc,
        "case_a": {
            "valid_pick_rate": float(a_valid.mean()),
            "mean_accepted_span_len": a_mean_accepted_len,
            "mean_valid_span_len": a_mean_valid_len,
            "mean_step_len_with_null1": float(a_step_len.mean()),
            "pick_true_L8": float((pick_a == 12).mean()),
            "pick_true_L4": float((pick_a == 6).mean()),
            "pick_true_L2": float((pick_a == 0).mean()),
            "pick_decoy": float((a_non_null & ~a_valid).mean()),
            "pick_null": float((pick_a == -1).mean()),
        },
        "case_b": {
            "corrupt8_reject_rate": float(b_reject_c8.mean()),
            "valid_fallback_rate": float(b_valid_fb.mean()),
            "pick_true_L4": float((pick_b == 6).mean()),
            "pick_true_L2": float((pick_b == 0).mean()),
            "pick_null": float((pick_b == -1).mean()),
            "pick_corrupt_L8": float((pick_b == 12).mean()),
            "pick_other_decoy": float((~b_valid_fb & (pick_b != 12)).mean()),
        },
        "case_c": {
            "null_rate": float(c_null.mean()),
            "false_pick_L8": float((pick_c >= 12).mean()),
            "false_pick_L4": float(((pick_c >= 6) & (pick_c < 12)).mean()),
            "false_pick_L2": float(((pick_c >= 0) & (pick_c < 6)).mean()),
        },
    }


@torch.no_grad()
def eval_metric3_mixed_menu(
    model: MixedGranularityS2LM,
    q_dev: torch.Tensor,
    q_test: torch.Tensor,
    dev_mixed: dict,
    test_mixed: dict,
    device: torch.device,
) -> dict:
    model.eval()
    pa_d = _score_mixed_18(model, q_dev, dev_mixed["case_a"], device)
    pb_d = _score_mixed_18(model, q_dev, dev_mixed["case_b"], device)
    pc_d = _score_mixed_18(model, q_dev, dev_mixed["case_c"], device)

    # Grid search single global tau* on 1,000 dev cuts ONLY
    grid = np.unique(np.concatenate([
        np.linspace(0.05, 0.99, 189),
        np.quantile(np.concatenate([pa_d.ravel(), pb_d.ravel(), pc_d.ravel()]), np.linspace(0.5, 0.999, 100)),
    ]))
    best_tau, best_obj = 0.5, -1.0
    for tau in grid:
        res_d = _eval_mixed_cases(pa_d, pb_d, pc_d, float(tau))
        if res_d["mean_abc_acc"] > best_obj:
            best_obj = res_d["mean_abc_acc"]
            best_tau = float(tau)

    pa_t = _score_mixed_18(model, q_test, test_mixed["case_a"], device)
    pb_t = _score_mixed_18(model, q_test, test_mixed["case_b"], device)
    pc_t = _score_mixed_18(model, q_test, test_mixed["case_c"], device)
    test_res = _eval_mixed_cases(pa_t, pb_t, pc_t, best_tau)
    test_res["tau_star_dev"] = best_tau
    test_res["dev_mean_abc_acc"] = best_obj
    # Also log diagnostic performance at uncalibrated tau=0.70 (Metric 4 primary threshold)
    test_res["diag_at_tau_070"] = _eval_mixed_cases(pa_t, pb_t, pc_t, 0.70)
    return test_res


# ------------------------------------------------------------------ Metric 4: 01 Store Walk & Rollout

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


def _lcp_len(a: list[int] | tuple[int, ...], b: list[int] | tuple[int, ...]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def build_menu_with_match_len(
    store,
    doc: list[int],
    k: int = 8,
    span: int = 8,
    context: int = 16,
    samples: int = 64,
    use_self: bool = True,
) -> tuple[list[tuple[int, ...]], int]:
    """Exact replica of 01_unified_menu/menus.py build_menu, also returning top candidate's match length m."""
    ctx = np.asarray(doc[-context:], dtype=">u4").tobytes() if len(doc) else b""
    st, ms = store.menu(ctx, k, span, samples) if ctx else ([], 0)
    st = [tuple(int(t) for t in np.frombuffer(c, dtype=">u4")) for c in st]
    st = [c for c in st if len(c) >= 2]
    dy, md = self_candidates(doc, k, span) if use_self else ([], 0)
    use_dy_first = bool(md and md >= ms)
    first, second = (dy, st) if use_dy_first else (st, dy)
    out, seen = [], set()
    for c in first + second:
        if c not in seen:
            seen.add(c)
            out.append(c)
            if len(out) == k:
                break
    top_m = (md if (use_dy_first and dy) else (ms if st else md)) if out else 0
    return out, int(top_m)


def unique_menu_prefixes(menu: list[tuple[int, ...]], max_span: int = 8) -> list[tuple[int, ...]]:
    """Expand every prefix of length 2..len(c) across all candidates in `menu`, deduplicated."""
    seen = set()
    out = []
    for c in menu:
        L = min(len(c), max_span)
        for l in range(2, L + 1):
            p = c[:l]
            if p not in seen:
                seen.add(p)
                out.append(p)
    return out


@torch.no_grad()
def score_unique_spans_single(
    model: MixedGranularityS2LM,
    q_vec: torch.Tensor,
    spans_list: list[tuple[int, ...]],
    device: torch.device,
) -> np.ndarray:
    """Score a list of U variable-length spans against one query vector q_vec (d,) -> (U,) probs."""
    U = len(spans_list)
    if U == 0:
        return np.empty(0, dtype=np.float32)
    max_l = max(len(s) for s in spans_list)
    arr = np.zeros((U, max_l), dtype=np.int64)
    mask = np.zeros((U, max_l), dtype=bool)
    for idx, s in enumerate(spans_list):
        arr[idx, : len(s)] = s
        mask[idx, : len(s)] = True
    s_t = torch.from_numpy(arr).to(device)
    m_t = torch.from_numpy(mask).to(device)
    with autocast(device):
        vecs = model.encode_spans(s_t, span_mask=m_t)  # (U, d)
    lg = (q_vec.float() @ vecs.float().T) + model.b_span.float()
    return torch.sigmoid(lg).cpu().numpy()


@torch.no_grad()
def verify_padded_vs_unpadded_exactness(model: MixedGranularityS2LM, device: torch.device):
    """Sanity check: masked padded forward in E_span matches unpadded forward to < 1e-4."""
    model.eval()
    s4 = torch.tensor([[10, 20, 30, 40], [5, 15, 25, 35]], dtype=torch.long, device=device)
    s8 = torch.zeros((2, 8), dtype=torch.long, device=device)
    s8[:, :4] = s4
    m8 = torch.zeros((2, 8), dtype=torch.bool, device=device)
    m8[:, :4] = True
    v_unpad = model.encode_spans(s4, span_mask=None)
    v_pad = model.encode_spans(s8, span_mask=m8)
    diff = float((v_unpad - v_pad).abs().max().item())
    assert diff < 1e-4, f"Padded vs unpadded E_span mismatch: {diff}"


@torch.no_grad()
def run_store_walk(
    model,
    store,
    docs: list[list[int]],
    vocab: Vocab,
    device: torch.device,
    mode: str,
    tau: float = 0.7,
    m0_rule: int = 4,
    walk_tokens: int = 20000,
    seq: int = 256,
    k: int = 8,
    span: int = 8,
    context: int = 16,
    menu_cache: dict | None = None,
    prob_cache: dict | None = None,
    record_traces: int = 0,
) -> tuple[dict, list[str]]:
    """Exact 01_unified_menu walk protocol on val_stream.

    modes:
      - 'token_only' : S2/model greedy L=1 token only (never accepts spans)
      - 'm4_rule'    : zero-param rule: emit menu[0] whole if top_m >= m0_rule, else model greedy L=1
      - 's2_span'    : validity-vs-progress: longest unique store prefix with p_span >= tau, else greedy L=1
    """
    model.eval()
    steps = correct = tokens = oracle_tokens = 0
    c_tokens = c_errors = 0
    span_picks = 0
    span_pick_correct = 0
    traces = []

    for doc_i, doc in enumerate(docs):
        pos = 1
        trace_parts = []
        capturing = doc_i < record_traces
        if capturing:
            trace_parts.append(vocab.decode([doc[0]]))

        # Exact causal prefix cache for pos <= seq (identical to step-by-step hidden(doc[:pos])[0, -1])
        pref_len = min(len(doc), seq)
        x_pref = torch.tensor(doc[:pref_len], dtype=torch.long, device=device)[None]
        with autocast(device):
            q_pref = model.hidden(x_pref)[0]  # (pref_len, d)
            a0_pref = model.raw_vocab_logits(q_pref).float().argmax(dim=-1).tolist()

        while pos < len(doc) and tokens < walk_tokens:
            key = (doc_i, pos)
            if menu_cache is not None and key in menu_cache:
                menu, top_m = menu_cache[key]
            else:
                menu, top_m = build_menu_with_match_len(store, doc[:pos], k=k, span=span, context=context)
                if menu_cache is not None:
                    menu_cache[key] = (menu, top_m)

            if pos <= pref_len:
                q = q_pref[pos - 1]
                a0 = int(a0_pref[pos - 1])
            else:
                x = torch.tensor(doc[pos - seq : pos], dtype=torch.long, device=device)[None]
                with autocast(device):
                    q = model.hidden(x)[0, -1]
                    v_lg = model.raw_vocab_logits(q)
                a0 = int(v_lg.float().argmax().item())

            pick = [a0]
            if mode == "m4_rule" and menu and top_m >= m0_rule:
                pick = list(menu[0])
            elif mode == "s2_span" and menu:
                if prob_cache is not None and key in prob_cache:
                    prefixes, probs = prob_cache[key]
                else:
                    prefixes = unique_menu_prefixes(menu, max_span=span)
                    probs = score_unique_spans_single(model, q, prefixes, device)
                    if prob_cache is not None:
                        prob_cache[key] = (prefixes, probs)
                best_idx = -1
                best_key = (0, -1.0)
                for idx, (sp, pr) in enumerate(zip(prefixes, probs.tolist())):
                    if pr >= tau:
                        cand_key = (len(sp), pr)
                        if cand_key > best_key:
                            best_key = cand_key
                            best_idx = idx
                if best_idx >= 0:
                    pick = list(prefixes[best_idx])

            truth = doc[pos : pos + span]
            ok = pick == truth[: len(pick)]
            best_oracle = max([1] + [_lcp_len(m, truth) for m in menu])
            oracle_tokens += best_oracle
            steps += 1
            if len(pick) > 1:
                span_picks += 1
                if ok:
                    span_pick_correct += 1

            good = _lcp_len(pick, truth)
            c_tokens += good if good == len(pick) else good + 1
            c_errors += int(good != len(pick))

            if capturing and pos < 75:
                if len(pick) > 1:
                    tag = "✓" if ok else "✗"
                    trace_parts.append(f"[{vocab.decode(pick)}|{len(pick)}{tag}]")
                else:
                    trace_parts.append(vocab.decode(pick) if ok else f"({vocab.decode(pick)}≠{vocab.decode([truth[0]])})")

            if ok:
                correct += 1
                tokens += len(pick)
                pos += len(pick)
            else:
                tokens += 1
                pos += 1

        if capturing:
            traces.append("".join(trace_parts))
        if tokens >= walk_tokens:
            break

    stats = {
        "walk_steps": steps,
        "walk_tokens": tokens,
        "step_accuracy": correct / steps,
        "tokens_per_step": tokens / steps,
        "errors_per_1k_tokens": 1000.0 * (steps - correct) / tokens,
        "oracle_tokens_per_step_same_menus": oracle_tokens / steps,
        "credit_tokens_per_pick": c_tokens / steps,
        "credit_errors_per_1k_tokens": 1000.0 * c_errors / c_tokens,
        "span_pick_rate": span_picks / steps,
        "span_pick_precision": (span_pick_correct / span_picks) if span_picks else 0.0,
    }
    return stats, traces


@torch.no_grad()
def free_rollout_01(
    model,
    store,
    prompts: list[list[int]],
    vocab: Vocab,
    device: torch.device,
    use_spans: bool,
    tau: float = 0.7,
    gen_len: int = 200,
    temp: float = 0.8,
    topk: int = 40,
    seq: int = 256,
    k: int = 8,
    span: int = 8,
    context: int = 16,
    seed: int = 101,
) -> tuple[list[str], dict]:
    """Free generation from 01's exact 50 held-out prompts using S2 sampling + validity-vs-progress spans."""
    model.eval()
    V = model.vocab
    b_tok = model.b_tok.float() if hasattr(model, "b_tok") else model.bias.float()
    gen = torch.Generator(device=device).manual_seed(seed)

    samples = []
    steps = 0
    toks = 0
    span_steps = 0

    for p in prompts:
        doc = list(p)
        while len(doc) < len(p) + gen_len:
            x = torch.tensor(doc[-seq:], dtype=torch.long, device=device)[None]
            with autocast(device):
                q = model.hidden(x)[0, -1]
                v_lg = model.raw_vocab_logits(q)

            emitted = None
            if use_spans:
                menu = build_menu(store, doc, k, span, context)
                if menu:
                    prefixes = unique_menu_prefixes(menu, max_span=span)
                    probs = score_unique_spans_single(model, q, prefixes, device)
                    best_idx = -1
                    best_key = (0, -1.0)
                    for idx, (sp, pr) in enumerate(zip(prefixes, probs.tolist())):
                        if pr >= tau:
                            cand_key = (len(sp), pr)
                            if cand_key > best_key:
                                best_key = cand_key
                                best_idx = idx
                    if best_idx >= 0:
                        emitted = list(prefixes[best_idx])
                        span_steps += 1

            if emitted is None:
                s_f = v_lg.float() + b_tok
                top = torch.topk(s_f, min(topk, V))
                log_p = F.logsigmoid(top.values) / temp
                choice = int(top.indices[torch.multinomial(F.softmax(log_p, dim=-1), 1, generator=gen)])
                emitted = [choice]

            steps += 1
            if EOS in emitted:
                emitted = emitted[: emitted.index(EOS)]
                doc.extend(emitted)
                toks += len(emitted) + 1
                break
            doc.extend(emitted)
            toks += len(emitted)
        samples.append(doc)

    texts = [vocab.decode(s) for s in samples]
    grams2 = [tuple(s[i : i + 2]) for s in samples for i in range(len(s) - 1)]
    rep4 = float(
        np.mean(
            [
                1.0 - len(set(tuple(s[i : i + 4]) for i in range(len(s) - 3))) / max(1, len(s) - 3)
                for s in samples
            ]
        )
    )
    stats = {
        "gen_tokens_per_step": toks / max(1, steps),
        "gen_span_step_share": span_steps / max(1, steps),
        "gen_distinct2": len(set(grams2)) / max(1, len(grams2)),
        "gen_repeated_4gram_share": rep4,
        "gen_avg_len": float(np.mean([len(s) for s in samples])),
    }
    return texts, stats


def load_hf_judge(name: str, device: torch.device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    m = AutoModelForCausalLM.from_pretrained(name, local_files_only=True).to(device).eval()
    return tok, m


@torch.no_grad()
def score_judge_ppl(texts: list[str], tok, judge_model, device: torch.device) -> float:
    nll, n = 0.0, 0
    for t in texts:
        ids = tok(t, return_tensors="pt").input_ids[:, :512].to(device)
        if ids.shape[1] < 2:
            continue
        out = judge_model(ids, labels=ids)
        nll += out.loss.item() * (ids.shape[1] - 1)
        n += ids.shape[1] - 1
    return math.exp(nll / max(1, n))


# ------------------------------------------------------------------ Pass/Fail Verdicts

def judge_11a(
    m1: dict,
    m2: dict,
    m3: dict,
    m4_walk: dict,
    m4_gen: dict,
    s2_ref: dict,
) -> dict:
    s2_nll = s2_ref["M1"]["all_norm_nll"]
    m1_pass = bool(
        (m1["all_norm_nll"] <= 1.02 * s2_nll)
        and (0.90 <= m1["mean_prob_sum"] <= 1.10)
    )
    m2_pass = bool(
        (m2["train_mean_top1"] >= 0.65)
        and (m2["train_mean_auroc"] >= 0.88)
        and (m2["tail_auroc_L4"] >= 0.80)
        and (m2["tail_auroc_L8"] >= 0.80)
        and (m2["train_mean_blind_drop_pp"] >= 35.0)
    )
    m3_pass = bool(
        (m3["case_a"]["valid_pick_rate"] >= 0.75)
        and (m3["case_a"]["mean_accepted_span_len"] > 4.0)
        and (m3["case_b"]["corrupt8_reject_rate"] >= 0.75)
        and (m3["case_b"]["valid_fallback_rate"] >= 0.70)
        and (m3["case_c"]["null_rate"] >= 0.80)
    )
    w07 = m4_walk["0.7"]
    s2_err = s2_ref["M4_walk"]["errors_per_1k_tokens"]
    walk_ok = bool((w07["tokens_per_step"] >= 1.10) and (w07["errors_per_1k_tokens"] <= 1.05 * s2_err))
    if "judge_ppl" in m4_gen and "judge_ppl" in s2_ref["M4_gen"]:
        gen_ok = bool(
            (m4_gen["judge_ppl"] <= 1.05 * s2_ref["M4_gen"]["judge_ppl"])
            and (m4_gen["gen_repeated_4gram_share"] <= 2.0 * s2_ref["M4_gen"]["gen_repeated_4gram_share"])
        )
    else:
        gen_ok = True
    m4_pass = bool(walk_ok and gen_ok)
    return {
        "M1_zero_lm_tax": m1_pass,
        "M1_nll_ratio_vs_s2": m1["all_norm_nll"] / s2_nll,
        "M2_hard_decoy_validity": m2_pass,
        "M3_mixed_menu_and_null": m3_pass,
        "M4_store_walk_and_rollout": m4_pass,
        "M4_walk_ok": walk_ok,
        "M4_gen_ok": gen_ok,
        "all_pass": bool(m1_pass and m2_pass and m3_pass and m4_pass),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s2", default=str(EXP10_DIR / "runs" / "s2_sigmoid_noul" / "model.pt"))
    ap.add_argument("--m0", default=str(HERE / "runs" / "m0_iso_s2" / "model.pt"))
    ap.add_argument("--m1", default=str(HERE / "runs" / "m1_unified_s2" / "model.pt"))
    ap.add_argument("--data", default=str(DATA_DIR_DEFAULT))
    ap.add_argument("--glosses", default=str(EXP09_DIR / "glosses.json"))
    ap.add_argument("--n-dev", type=int, default=1000)
    ap.add_argument("--n-test", type=int, default=5000)
    ap.add_argument("--walk-tokens", type=int, default=20000)
    ap.add_argument("--gen", type=int, default=50)
    ap.add_argument("--judge", default="roneneldan/TinyStories-33M")
    ap.add_argument("--skip-judge", action="store_true")
    ap.add_argument("--skip-walk", action="store_true")
    ap.add_argument("--out", default=str(HERE / "runs" / "eval_11a_results.json"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device)
    data_dir = Path(args.data)
    meta = json.loads((data_dir / "meta.json").read_text())
    vocab = Vocab.load(data_dir / "vocab.json")
    V = len(vocab)
    seq, k, span, context = int(meta["seq"]), int(meta["k"]), int(meta["span"]), int(meta["context"])

    z = np.load(data_dir / "data.npz")
    vchunks_np = z["val_chunks"].astype(np.int16)
    vchunks = torch.from_numpy(vchunks_np.astype(np.int64))

    # Build 09 V_base mask for continuity diagnostics
    gspec = json.loads(Path(args.glosses).read_text())
    excl_ids = {e["token_id"] for e in gspec["entries"]}
    v_base_mask = torch.tensor([i not in excl_ids for i in range(V)], dtype=torch.bool, device=device)

    # Build val-only SpanIndex & fixed eval cuts (dev=1k, test=5k)
    print("Building val-only SpanIndex & fixed hard-decoy / mixed menus (zero train leakage) ...")
    val_index = SpanIndex(vchunks_np, V, max_len=12, cap_per_tok=512, rand_pool_size=200_000, seed=2026, device=None)
    print(f"  {val_index.stats_str()}")
    cuts = sample_eval_cuts(vchunks_np, n_dev=args.n_dev, n_test=args.n_test, min_t=8, max_L=12, seed=2026)

    menus_by_L = {}
    menu_pool_stats = {}
    for L in ALL_EVAL_LS:
        menus_by_L[L], menu_pool_stats[str(L)] = val_index.build_eval_16_menus(cuts["test_true_12"], L, seed=2026)
    dev_mixed = val_index.build_eval_mixed_menus(cuts["dev_true_12"][:, :8], seed=3030)
    test_mixed = val_index.build_eval_mixed_menus(cuts["test_true_12"][:, :8], seed=4040)
    print(f"  Menu prep done in {time.time() - t0:.1f}s.")

    # Build 01 exact store & val docs (unless --skip-walk)
    store = None
    docs = None
    prompts = None
    menu_cache = {}
    if not args.skip_walk:
        t_st = time.time()
        print("Building 01 exact TinyStories suffix-array store (5M tokens) ...")
        store = build_store(z["store_ids"].astype(np.int64), context, span)
        docs = split_docs(z["val_stream"].astype(np.int64))
        prompts = [d[:8] for d in docs[-args.gen :] if len(d) > 8]
        # Verify build_menu_with_match_len matches 01's build_menu identically
        for di in range(3):
            for p_chk in (5, 15, 30):
                if p_chk < len(docs[di]):
                    m_orig = build_menu(store, docs[di][:p_chk], k, span, context)
                    m_new, _ = build_menu_with_match_len(store, docs[di][:p_chk], k, span, context)
                    assert m_orig == m_new, "build_menu_with_match_len diverged from 01 build_menu!"
        print(f"  Store built in {time.time() - t_st:.1f}s ({len(docs)} val docs, {len(prompts)} rollout prompts).")

    # Load HF judge once
    judge_tok, judge_model = (None, None)
    if not args.skip_judge and not args.skip_walk and args.judge:
        print(f"Loading offline HF judge {args.judge} ...")
        judge_tok, judge_model = load_hf_judge(args.judge, device)

    # 1) Reference: 10 Arm S2 (s2_sigmoid_noul) + zero-param m4 rule
    print(f"\n--- Evaluating Reference: 10 Arm S2 ({args.s2}) ---")
    s2_model, s2_ck = load_s2_ref(Path(args.s2), device)
    s2_m1, _ = eval_metric1_and_extract_q(s2_model, vchunks, v_base_mask, device)
    s2_ref = {"M1": s2_m1}
    if not args.skip_walk:
        s2_walk, _ = run_store_walk(
            s2_model, store, docs, vocab, device,
            mode="token_only", walk_tokens=args.walk_tokens, seq=seq, k=k, span=span, context=context,
            menu_cache=menu_cache,
        )
        m4_walk, _ = run_store_walk(
            s2_model, store, docs, vocab, device,
            mode="m4_rule", m0_rule=4, walk_tokens=args.walk_tokens, seq=seq, k=k, span=span, context=context,
            menu_cache=menu_cache,
        )
        s2_texts, s2_gen = free_rollout_01(
            s2_model, store, prompts, vocab, device, use_spans=False, seq=seq, k=k, span=span, context=context
        )
        if judge_model is not None:
            s2_gen["judge_ppl"] = score_judge_ppl(s2_texts, judge_tok, judge_model, device)
        s2_ref["M4_walk"] = s2_walk
        s2_ref["M4_m4_rule_walk"] = m4_walk
        s2_ref["M4_gen"] = s2_gen
        print(
            f"  S2 ref: NLL={s2_m1['all_norm_nll']:.4f} sum_p={s2_m1['mean_prob_sum']:.4f} | "
            f"walk tok/step={s2_walk['tokens_per_step']:.3f} err/1k={s2_walk['errors_per_1k_tokens']:.1f} "
            f"(oracle={s2_walk['oracle_tokens_per_step_same_menus']:.3f}) | "
            f"m4 rule tok/step={m4_walk['tokens_per_step']:.3f} err/1k={m4_walk['errors_per_1k_tokens']:.1f} | "
            f"gen PPL={s2_gen.get('judge_ppl', float('nan')):.2f} rep4={s2_gen['gen_repeated_4gram_share']:.4f}"
        )
    del s2_model
    torch.cuda.empty_cache()

    # 2) Evaluate M0 and M1
    results = {
        "s2_ref": s2_ref,
        "menu_pool_stats": menu_pool_stats,
        "arms": {},
    }

    for arm_key, ckpt_str in (("m0_iso_s2", args.m0), ("m1_unified_s2", args.m1)):
        ckpt_path = Path(ckpt_str)
        if not ckpt_path.exists():
            print(f"Skipping {arm_key} (checkpoint not found: {ckpt_path})")
            continue
        print(f"\n--- Evaluating {arm_key} ({ckpt_path}) ---")
        model, ck = load_11a_arm(ckpt_path, device)
        verify_padded_vs_unpadded_exactness(model, device)

        m1, q_all = eval_metric1_and_extract_q(model, vchunks, v_base_mask, device)
        q_dev = q_all[cuts["dev_chunks"], cuts["dev_t"]].float()
        q_test = q_all[cuts["test_chunks"], cuts["test_t"]].float()
        del q_all

        m2 = eval_metric2_hard_decoys(model, q_test, cuts["test_blind_shift"], menus_by_L, device)
        m3 = eval_metric3_mixed_menu(model, q_dev, q_test, dev_mixed, test_mixed, device)

        m4_walk = {}
        m4_gen = {}
        traces = []
        sample_stories = []
        if not args.skip_walk:
            arm_prob_cache = {}
            for tau in WALK_TAUS:
                rec = 5 if abs(tau - 0.7) < 1e-6 else 0
                w, tr = run_store_walk(
                    model, store, docs, vocab, device,
                    mode="s2_span", tau=tau, walk_tokens=args.walk_tokens, seq=seq, k=k, span=span, context=context,
                    menu_cache=menu_cache, prob_cache=arm_prob_cache, record_traces=rec,
                )
                m4_walk[str(tau)] = w
                if tr:
                    traces = tr
            texts, gstats = free_rollout_01(
                model, store, prompts, vocab, device, use_spans=True, tau=0.7, seq=seq, k=k, span=span, context=context
            )
            if judge_model is not None:
                gstats["judge_ppl"] = score_judge_ppl(texts, judge_tok, judge_model, device)
            m4_gen = gstats
            sample_stories = texts[:3]

        verdict = judge_11a(m1, m2, m3, m4_walk, m4_gen, s2_ref) if not args.skip_walk else None
        results["arms"][arm_key] = {
            "ckpt": str(ckpt_path),
            "steps": ck["args"]["steps"],
            "params": ck["params"],
            "span_params": ck["span_params"],
            "train_seconds": ck["train_seconds"],
            "peak_vram_mb": ck["peak_vram_mb"],
            "learned_scalars": ck["learned_scalars"],
            "step0_stats": ck["step0_stats"],
            "M1_lm_quality": m1,
            "M2_hard_decoys": m2,
            "M3_mixed_menu": m3,
            "M4_store_walk": m4_walk,
            "M4_free_rollout": m4_gen,
            "qualitative_walk_traces_tau07": traces,
            "sample_rollouts_tau07": sample_stories,
            "verdict": verdict,
        }
        del model
        torch.cuda.empty_cache()

    results["eval_seconds"] = round(time.time() - t0, 1)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")

    # ---- Compact Summary Printout ----
    print("\n" + "=" * 116)
    print("EXPERIMENT 11a — OVERLAPPING MIXED-GRANULARITY MENUS ON ZERO-SOFTMAX S2 — SUMMARY")
    print("=" * 116)
    s2n = s2_ref["M1"]["all_norm_nll"]
    print(f"Ref S2 (10): NLL={s2n:.4f} (1.02x={1.02*s2n:.4f}), sum_p={s2_ref['M1']['mean_prob_sum']:.4f}")
    if "M4_walk" in s2_ref:
        sw, mw, sg = s2_ref["M4_walk"], s2_ref["M4_m4_rule_walk"], s2_ref["M4_gen"]
        print(
            f"Ref Walk   : S2_tok 1.000 tok/st, {sw['errors_per_1k_tokens']:.1f} err/1k (1.05x={1.05*sw['errors_per_1k_tokens']:.1f}) | "
            f"m4_rule {mw['tokens_per_step']:.3f} tok/st, {mw['errors_per_1k_tokens']:.1f} err/1k | "
            f"oracle {sw['oracle_tokens_per_step_same_menus']:.3f} | "
            f"S2 gen PPL={sg.get('judge_ppl', float('nan')):.2f} (1.05x={1.05*sg.get('judge_ppl', float('nan')):.2f}) rep4={sg['gen_repeated_4gram_share']:.4f}"
        )
    print("-" * 116)
    for ak, ar in results["arms"].items():
        m1, m2, m3 = ar["M1_lm_quality"], ar["M2_hard_decoys"], ar["M3_mixed_menu"]
        v = ar["verdict"]
        print(f"\n[{ak}] scalars={ar['learned_scalars']}")
        print(
            f"  [M1 LM Tax ] NLL={m1['all_norm_nll']:.4f} ({m1['all_norm_nll']/s2n:.4f}x S2, V_base={m1['v_base_norm_nll']:.4f})  "
            f"sum_p={m1['mean_prob_sum']:.4f}±{m1['std_prob_sum']:.4f}"
        )
        print(
            f"  [M2 Decoys ] Train{{2,4,8}} mean Top1={m2['train_mean_top1']:.2%}  AUC={m2['train_mean_auroc']:.4f}  "
            f"TailAUC(L4/L8)={m2['tail_auroc_L4']:.4f}/{m2['tail_auroc_L8']:.4f}  "
            f"BlindDrop={m2['train_mean_blind_drop_pp']:.2f}pp (blind={m2['train_mean_blind_top1']:.2%})"
        )
        for L in ALL_EVAL_LS:
            rL = m2["per_L"][str(L)]
            tag = "TRAIN " if L in TRAIN_LS else "UNSEEN"
            print(
                f"    [{tag} L={L:2d}] Top1={rL['top1']:6.2%} (blind {rL['blind_top1']:5.2%}, -{rL['blind_drop_pp']:5.2f}pp)  "
                f"AUC={rL['auroc_all']:.4f} (sf={rL['auroc_same_first']:.4f} tail={rL['auroc_tail']:.4f} rnd={rL['auroc_rand']:.4f})  "
                f"p+={rL['mean_p_pos']:.3f} p_sf={rL['mean_p_same_first']:.3f} p_tl={rL['mean_p_tail']:.3f}"
            )
        ca, cb, cc = m3["case_a"], m3["case_b"], m3["case_c"]
        print(
            f"  [M3 Mixed  ] tau*(dev)={m3['tau_star_dev']:.4f} (devABC={m3['dev_mean_abc_acc']:.2%})  testABC={m3['mean_abc_acc']:.2%}"
        )
        print(
            f"    Case A (all valid): valid={ca['valid_pick_rate']:.2%}  accLen={ca['mean_accepted_span_len']:.2f} "
            f"(validLen={ca['mean_valid_span_len']:.2f}, stepLen={ca['mean_step_len_with_null1']:.2f})  "
            f"[L8={ca['pick_true_L8']:.1%} L4={ca['pick_true_L4']:.1%} L2={ca['pick_true_L2']:.1%} dec={ca['pick_decoy']:.1%} null={ca['pick_null']:.1%}]"
        )
        print(
            f"    Case B (corrupt 8): rejC8={cb['corrupt8_reject_rate']:.2%}  validFB={cb['valid_fallback_rate']:.2%}  "
            f"[L4={cb['pick_true_L4']:.1%} L2={cb['pick_true_L2']:.1%} null={cb['pick_null']:.1%} C8={cb['pick_corrupt_L8']:.1%} oth={cb['pick_other_decoy']:.1%}]"
        )
        print(
            f"    Case C (all decoy): NULL={cc['null_rate']:.2%}  "
            f"[fpL8={cc['false_pick_L8']:.1%} fpL4={cc['false_pick_L4']:.1%} fpL2={cc['false_pick_L2']:.1%}]"
        )
        if ar["M4_store_walk"]:
            print("  [M4 Walk   ]")
            for tau in WALK_TAUS:
                w = ar["M4_store_walk"][str(tau)]
                star = " *PRIMARY*" if abs(tau - 0.7) < 1e-6 else ""
                print(
                    f"    tau={tau:4.2f}: tok/st={w['tokens_per_step']:.3f}  err/1k={w['errors_per_1k_tokens']:5.1f}  "
                    f"stepAcc={w['step_accuracy']:.3f}  spanRate={w['span_pick_rate']:.2%} (prec={w['span_pick_precision']:.2%})  "
                    f"credit={w['credit_tokens_per_pick']:.3f}/{w['credit_errors_per_1k_tokens']:.1f}  "
                    f"oracle={w['oracle_tokens_per_step_same_menus']:.3f}{star}"
                )
            g = ar["M4_free_rollout"]
            print(
                f"  [M4 Gen@0.7] PPL={g.get('judge_ppl', float('nan')):.2f}  rep4={g['gen_repeated_4gram_share']:.4f}  "
                f"dist2={g['gen_distinct2']:.4f}  genTok/st={g['gen_tokens_per_step']:.3f} "
                f"(spanShare={g['gen_span_step_share']:.2%})  avgLen={g['gen_avg_len']:.1f}"
            )
            if v is not None:
                flags = (
                    ("1" if v["M1_zero_lm_tax"] else ".")
                    + ("2" if v["M2_hard_decoy_validity"] else ".")
                    + ("3" if v["M3_mixed_menu_and_null"] else ".")
                    + ("4" if v["M4_store_walk_and_rollout"] else ".")
                )
                print(f"  [VERDICT   ] M1/2/3/4 = {flags}  (walk_ok={v['M4_walk_ok']}, gen_ok={v['M4_gen_ok']}, all_pass={v['all_pass']})")
            if ar["qualitative_walk_traces_tau07"]:
                print(f"  [5 Qualitative Walk Traces ({ak} @ tau=0.7)]")
                for ti, tr in enumerate(ar["qualitative_walk_traces_tau07"]):
                    print(f"    Story {ti + 1}: {tr[:220]}")

    print(f"\nSaved full Experiment 11a results to {out_path} ({results['eval_seconds']}s)")


if __name__ == "__main__":
    main()
