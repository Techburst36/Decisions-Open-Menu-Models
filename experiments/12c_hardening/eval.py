#!/usr/bin/env python3
"""Full 4-metric hardening & audit evaluation for Experiment 12c on Qwen/Qwen2.5-0.5B.

Evaluates:
  - P0    : frozen base Qwen/Qwen2.5-0.5B
  - C0    : matched Softmax LoRA control (seed 0)
  - P1_s1 : 11b P1 (seed 0, ridge_seed 42)
  - P1_s2 : 12c P1 (seed 101, ridge_seed 143)
  - P1_s3 : 12c P1 (seed 202, ridge_seed 244)
  - P2    : 11b P2 S2 unified (seed 0)
  - C1    : 12c DVAGEN-style joint-softmax baseline (seed 0)

Metrics:
  1. True Zero-Tax Parity vs. Matched Softmax LoRA (C0) on wikitext-103 full val (261,120 pos)
  2. Multi-Seed S2 Reliability (n=3 P1 seeds, 11b exact M2 protocol, 10,000 cuts)
  3. Out-of-Domain (OOD) Calibration & Forgetting Audit on OOD-1 (TinyStories, 50,176 pos) &
     OOD-2 (HellaSwag+ARC, 50,176 pos) + C0 multi-token HellaSwag/ARC-Easy ceiling check
  4. Fair DVAGEN-Style Softmax (C1) vs. S2 Unified (P2) Head-to-Head (LM tax, 11b exact M3 & M4,
     joint-softmax span-fire rate & Case A/B/C + NULL, and OOD static NLL)
"""
import argparse
import functools
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
EXP11B_DIR = HERE.parent / "11b_pretrained_s2"
DATA_11B = EXP11B_DIR / "data"
DATA_12C = HERE / "data"


def _load_mod(alias: str, path: Path):
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_m11 = _load_mod("exp11b_model_12c_eval", EXP11B_DIR / "model.py")
_d11 = _load_mod("exp11b_data_12c_eval", EXP11B_DIR / "data.py")
_e11 = _load_mod("exp11b_eval_12c_eval", EXP11B_DIR / "eval.py")

PretrainedS2LM = _m11.PretrainedS2LM
WikiSpanIndex = _d11.WikiSpanIndex
binary_auroc = _e11.binary_auroc
build_empirical_unigram_probs = _e11.build_empirical_unigram_probs
build_fixed_m2_menus = _e11.build_fixed_m2_menus
eval_metric1_full_val = _e11.eval_metric1_full_val
eval_metric2_null_and_ban = _e11.eval_metric2_null_and_ban
eval_metric3_p2_spans = _e11.eval_metric3_p2_spans
eval_p0_mc_ceiling = _e11.eval_p0_mc_ceiling
eval_p2_mc_zero_shot = _e11.eval_p2_mc_zero_shot
prepare_mc_items = _e11.prepare_mc_items
sample_m3_val_cuts = _e11.sample_m3_val_cuts
M3_ALL_LS = _e11.M3_ALL_LS
M3_TRAIN_LS = _e11.M3_TRAIN_LS
M3_UNSEEN_LS = _e11.M3_UNSEEN_LS
EVAL_KS = _e11.EVAL_KS

print = functools.partial(print, flush=True)


def reset_lora_and_heads(model: PretrainedS2LM):
    """Reset trainable weights before loading another checkpoint into the shared base shell."""
    with torch.no_grad():
        for m in model.lora_modules:
            m.lora_A.zero_()
            m.lora_B.zero_()
        model.b_head.weight.zero_()
        model.b_head.bias.zero_()
        if model.opt_proj is not None:
            model.opt_proj.h_mean.zero_()
            model.opt_proj.h_std.fill_(1.0)
            model.b_opt.zero_()


def load_arm_weights(model: PretrainedS2LM, ckpt_path: Path) -> dict:
    reset_lora_and_heads(model)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_trainable_state_dict(ck["trainable_state"])
    return ck


# ------------------------------------------------------------------ OOD Evaluation Helper

@torch.no_grad()
def eval_ood_corpus(
    model: PretrainedS2LM,
    ood_chunks: torch.Tensor,
    ban_flat_idx: np.ndarray,
    device: torch.device,
    is_p0: bool = False,
    is_s2: bool = False,
    p0_py_ban: np.ndarray | None = None,
    batch_size: int = 8,
    chunk_size: int = 128,
) -> dict:
    """Evaluate full OOD corpus NLL, E[sum p] (for S2), and Hard-Ban awareness on 5,000 fixed cuts."""
    model.eval()
    N_chunks, Tp1 = ood_chunks.shape
    T = Tp1 - 1
    total_pos = N_chunks * T
    w = model.w_vocab

    need_ban = np.full(total_pos, -1, dtype=np.int64)
    need_ban[ban_flat_idx] = np.arange(len(ban_flat_idx), dtype=np.int64)

    p0_py_out = np.empty(len(ban_flat_idx), dtype=np.float64)
    s2_py_out = np.empty(len(ban_flat_idx), dtype=np.float64)
    s2_sum_out = np.empty(len(ban_flat_idx), dtype=np.float64)

    sm_nll_sum = 0.0
    norm_nll_sum = 0.0
    ps_sum = 0.0
    ps_sum2 = 0.0
    n_tok = 0

    ctx = model.disable_adapter() if is_p0 else torch.no_grad()
    with ctx:
        for s in range(0, N_chunks, batch_size):
            c = ood_chunks[s : s + batch_size].to(device, dtype=torch.long)
            x, y = c[:, :-1], c[:, 1:]
            q = model.hidden(x).reshape(-1, model.d)
            y_f = y.reshape(-1)
            b_f = model.context_bias(q).float() if is_s2 else None
            N_b = q.shape[0]
            base_flat = s * T
            for i in range(0, N_b, chunk_size):
                j = min(N_b, i + chunk_size)
                qc = q[i:j]
                yc = y_f[i:j]
                lg_raw = F.linear(qc, w).float()
                tgt_raw = lg_raw.gather(1, yc.unsqueeze(1)).squeeze(1)
                lse = torch.logsumexp(lg_raw, dim=-1)
                sm_nll_sum += (lse - tgt_raw).double().sum().item()

                slots = need_ban[base_flat + i : base_flat + j]
                has_b = slots >= 0

                if is_s2:
                    s_lg = lg_raw + b_f[i:j].unsqueeze(1)
                    tgt_s = s_lg.gather(1, yc.unsqueeze(1)).squeeze(1)
                    log_py = F.logsigmoid(tgt_s).double()
                    p_sum = torch.sigmoid(s_lg).double().sum(dim=-1)
                    norm_nll_sum += (torch.log(p_sum + 1e-12) - log_py).sum().item()
                    ps_sum += p_sum.sum().item()
                    ps_sum2 += (p_sum ** 2).sum().item()
                    if has_b.any():
                        loc = np.nonzero(has_b)[0]
                        sl = slots[loc]
                        loc_t = torch.from_numpy(loc).to(device)
                        s2_py_out[sl] = torch.sigmoid(tgt_s[loc_t]).double().cpu().numpy()
                        s2_sum_out[sl] = p_sum[loc_t].cpu().numpy()
                elif is_p0 and has_b.any():
                    loc = np.nonzero(has_b)[0]
                    sl = slots[loc]
                    loc_t = torch.from_numpy(loc).to(device)
                    p0_py_out[sl] = torch.exp(tgt_raw[loc_t] - lse[loc_t]).double().cpu().numpy()

                n_tok += yc.numel()

    out = {
        "n_positions": n_tok,
        "softmax_nll": sm_nll_sum / n_tok,
        "softmax_ppl": math.exp(sm_nll_sum / n_tok),
    }
    if is_p0:
        out["_p0_py_ban"] = p0_py_out
    if is_s2:
        mean_ps = ps_sum / n_tok
        std_ps = math.sqrt(max(0.0, ps_sum2 / n_tok - mean_ps ** 2))
        out.update({
            "norm_nll": norm_nll_sum / n_tok,
            "norm_ppl": math.exp(norm_nll_sum / n_tok),
            "mean_prob_sum": mean_ps,
            "std_prob_sum": std_ps,
        })
        assert p0_py_ban is not None

        def ban_slice(mask: np.ndarray) -> dict:
            idx = np.nonzero(mask)[0]
            raw_unban = 1.0 - s2_sum_out[idx]
            raw_ban = 1.0 - (s2_sum_out[idx] - s2_py_out[idx])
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

        out["hard_ban_high_conf_ge_050"] = ban_slice(p0_py_ban >= 0.50)
        out["hard_ban_low_conf_lt_020_sanity"] = ban_slice(p0_py_ban < 0.20)
    return out


@torch.no_grad()
def eval_c0_mc_ceiling(model: PretrainedS2LM, tok, items: list[dict], device: torch.device, batch_size: int = 16) -> dict:
    """Standard multi-token cross-attention accuracy WITH C0's LoRA adapter enabled."""
    model.eval()
    w = model.w_vocab
    eos_id = int(tok.eos_token_id)

    flat_seqs, meta_rows = [], []
    for i, item in enumerate(items):
        ctx_ids = tok.encode(item["ctx"], add_special_tokens=False)
        for j, ch in enumerate(item["choices"]):
            ch_ids = tok.encode(" " + ch.strip(), add_special_tokens=False)
            flat_seqs.append(ctx_ids + ch_ids)
            meta_rows.append((i, j, len(ctx_ids), len(ch_ids), ch_ids))

    n = len(items)
    scores_norm = np.full((n, 4), -1e9, dtype=np.float64)
    scores_sum = np.full((n, 4), -1e9, dtype=np.float64)

    for s in range(0, len(flat_seqs), batch_size):
        batch_seqs = flat_seqs[s : s + batch_size]
        batch_meta = meta_rows[s : s + batch_size]
        max_l = max(len(x) for x in batch_seqs)
        ids_t = torch.full((len(batch_seqs), max_l), eos_id, dtype=torch.long, device=device)
        mask_t = torch.zeros((len(batch_seqs), max_l), dtype=torch.long, device=device)
        for bi, seq_ids in enumerate(batch_seqs):
            ids_t[bi, : len(seq_ids)] = torch.tensor(seq_ids, dtype=torch.long, device=device)
            mask_t[bi, : len(seq_ids)] = 1
        h_all = model.hidden(ids_t, attention_mask=mask_t)
        for bi, (ii, jj, c_len, ch_len, ch_ids) in enumerate(batch_meta):
            if ch_len == 0:
                continue
            q_ch = h_all[bi, c_len - 1 : c_len - 1 + ch_len]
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


# ------------------------------------------------------------------ C1 (DVAGEN Joint-Softmax) M3 & M4 Evals

@torch.no_grad()
def _compute_vocab_lse_and_max(model: PretrainedS2LM, q_slice: torch.Tensor, device: torch.device, batch: int = 128):
    """Exact logsumexp(q @ W_vocab.T) and max(q @ W_vocab.T) for each query in q_slice."""
    N = q_slice.shape[0]
    w = model.w_vocab
    lse_v = np.empty(N, dtype=np.float32)
    max_v = np.empty(N, dtype=np.float32)
    for i in range(0, N, batch):
        j = min(N, i + batch)
        lg = F.linear(q_slice[i:j].to(device, dtype=w.dtype), w).float()
        lse_v[i:j] = torch.logsumexp(lg, dim=-1).cpu().numpy()
        max_v[i:j] = lg.max(dim=-1).values.cpu().numpy()
    return lse_v, max_v


@torch.no_grad()
def eval_c1_m3_spans(
    model: PretrainedS2LM,
    q_d3: torch.Tensor,
    q_t3: torch.Tensor,
    blind_shift: np.ndarray,
    menus_by_L: dict[int, np.ndarray],
    dev_mixed: dict,
    test_mixed: dict,
    device: torch.device,
) -> dict:
    """Evaluate C1 on exact 11b M3 suite + DVAGEN joint-softmax span-fire rate & Case A/B/C."""
    model.eval()
    N = q_t3.shape[0]
    q_blind = q_t3[blind_shift]
    lse_v_test, max_v_test = _compute_vocab_lse_and_max(model, q_t3, device)
    lse_v_dev, _ = _compute_vocab_lse_and_max(model, q_d3, device)

    per_L = {}
    for L in M3_ALL_LS:
        menus = menus_by_L[L]  # (N, 16, L)
        lg_true = np.empty((N, 16), dtype=np.float32)
        lg_blind = np.empty((N, 16), dtype=np.float32)
        bs = 16 if L >= 16 else 32
        for i in range(0, N, bs):
            j = min(N, i + bs)
            B = j - i
            mb = torch.from_numpy(menus[i:j]).to(device)
            vecs = model.encode_options_self(mb.reshape(B * 16, L), opt_mask=None, batch_size=256).view(B, 16, model.d)
            qt = q_t3[i:j].to(device).float()
            qb = q_blind[i:j].to(device).float()
            lg_true[i:j] = (qt.unsqueeze(1) * vecs).sum(dim=-1).cpu().numpy()
            lg_blind[i:j] = (qb.unsqueeze(1) * vecs).sum(dim=-1).cpu().numpy()

        top1 = float((lg_true.argmax(axis=-1) == 0).mean())
        blind_top1 = float((lg_blind.argmax(axis=-1) == 0).mean())

        # Joint V U M_16 span-fire diagnostics
        max_dyn = lg_true.max(axis=-1)
        joint_span_fire = float((max_dyn > max_v_test).mean())
        joint_true_span_wins = float(((lg_true[:, 0] > max_v_test) & (lg_true.argmax(axis=-1) == 0)).mean())

        # Compute menu-only softmax & joint-softmax AUROC + raw-logit AUROC
        pos = lg_true[:, 0]

        def auc_vs(neg_arr: np.ndarray) -> float:
            sc = np.concatenate([pos, neg_arr])
            lb = np.concatenate([np.ones(len(pos), dtype=np.int64), np.zeros(len(neg_arr), dtype=np.int64)])
            return binary_auroc(sc, lb)

        # Joint softmax probabilities P_{V U M}(m) for AUROC (fair to DVAGEN's normalized joint softmax!)
        lse_dyn = np.logaddexp.reduce(lg_true, axis=-1)
        lse_joint = np.logaddexp(lse_v_test, lse_dyn)
        p_joint = np.exp(lg_true - lse_joint[:, None])
        pos_pj = p_joint[:, 0]

        def auc_pj(neg_arr: np.ndarray) -> float:
            sc = np.concatenate([pos_pj, neg_arr])
            lb = np.concatenate([np.ones(len(pos_pj), dtype=np.int64), np.zeros(len(neg_arr), dtype=np.int64)])
            return binary_auroc(sc, lb)

        per_L[str(L)] = {
            "top1": top1,
            "blind_top1": blind_top1,
            "blind_drop_pp": (top1 - blind_top1) * 100.0,
            "auroc_all_joint": auc_pj(p_joint[:, 1:].reshape(-1)),
            "auroc_all_logit": auc_vs(lg_true[:, 1:].reshape(-1)),
            "auroc_same_first": auc_pj(p_joint[:, 1:6].reshape(-1)),
            "auroc_tail": auc_pj(p_joint[:, 6:11].reshape(-1)),
            "auroc_rand": auc_pj(p_joint[:, 11:16].reshape(-1)),
            "joint_v_u_m16_span_fire_rate": joint_span_fire,
            "joint_v_u_m16_true_span_top1": joint_true_span_wins,
            "mean_joint_dyn_mass": float(p_joint.sum(axis=-1).mean()),
        }

    # Simultaneous 24-span Mixed Menu (Case A/B/C) under BOTH Joint Softmax P_{V U M} (primary) & Menu-only Softmax
    def score_mixed_24_logits(q_s: torch.Tensor, arr: np.ndarray) -> np.ndarray:
        M = q_s.shape[0]
        lgs = np.empty((M, 24), dtype=np.float32)
        for i in range(0, M, 16):
            j = min(M, i + 16)
            B = j - i
            qb = q_s[i:j].to(device).float()
            v_blocks = []
            for st, L in ((0, 2), (6, 4), (12, 8), (18, 16)):
                mb = torch.from_numpy(arr[i:j, st : st + 6, :L]).to(device)
                vb = model.encode_options_self(mb.reshape(B * 6, L), opt_mask=None, batch_size=256).view(B, 6, model.d)
                v_blocks.append(vb)
            vecs = torch.cat(v_blocks, dim=1)
            lgs[i:j] = (qb.unsqueeze(1) * vecs).sum(dim=-1).cpu().numpy()
        return lgs

    def to_joint_probs(lgs: np.ndarray, lse_v: np.ndarray) -> np.ndarray:
        lse_d = np.logaddexp.reduce(lgs, axis=-1)
        lse_j = np.logaddexp(lse_v, lse_d)
        return np.exp(lgs - lse_j[:, None])

    def to_menu_only_probs(lgs: np.ndarray) -> np.ndarray:
        lse_d = np.logaddexp.reduce(lgs, axis=-1)
        return np.exp(lgs - lse_d[:, None])

    def decode_24(probs: np.ndarray, tau: float) -> np.ndarray:
        M = probs.shape[0]
        picked = np.full(M, -1, dtype=np.int64)
        for st in (18, 12, 6, 0):
            blk = probs[:, st : st + 6]
            br = blk.argmax(axis=1)
            bp = blk[np.arange(M), br]
            take = (picked == -1) & (bp >= tau)
            picked[take] = st + br[take]
        return picked

    def eval_abc_from_probs(pa_d, pb_d, pc_d, pa_t, pb_t, pc_t) -> dict:
        lens = np.array([2] * 6 + [4] * 6 + [8] * 6 + [16] * 6, dtype=np.int64)

        def eval_at(pa, pb, pc, tau):
            pka, pkb, pkc = decode_24(pa, tau), decode_24(pb, tau), decode_24(pc, tau)
            a_valid = np.isin(pka, [0, 6, 12, 18])
            a_nn = pka >= 0
            b_rej16 = pkb != 18
            b_vfb = np.isin(pkb, [0, 6, 12, -1])
            c_null = pkc == -1
            return {
                "mean_abc_acc": float((a_valid.mean() + b_vfb.mean() + c_null.mean()) / 3.0),
                "case_a": {
                    "valid_pick_rate": float(a_valid.mean()),
                    "mean_accepted_span_len": float(lens[pka[a_nn]].mean()) if a_nn.any() else 0.0,
                    "pick_null": float((pka == -1).mean()),
                },
                "case_b": {
                    "corrupt16_reject_rate": float(b_rej16.mean()),
                    "valid_fallback_rate": float(b_vfb.mean()),
                },
                "case_c": {"null_rate": float(c_null.mean())},
            }

        vals = np.concatenate([pa_d.ravel(), pb_d.ravel(), pc_d.ravel()])
        grid = np.unique(np.concatenate([np.linspace(0.01, 0.99, 197), np.quantile(vals, np.linspace(0.5, 0.999, 100))]))
        best_tau, best_obj = 0.5, -1.0
        for tau in grid:
            r = eval_at(pa_d, pb_d, pc_d, float(tau))
            if r["mean_abc_acc"] > best_obj:
                best_obj, best_tau = r["mean_abc_acc"], float(tau)
        out = eval_at(pa_t, pb_t, pc_t, best_tau)
        out["tau_star_dev"] = best_tau
        out["dev_mean_abc_acc"] = best_obj
        # Also record dynamic probability mass separation (Case A vs Case C AUROC)
        sc_ac = np.concatenate([pa_t.sum(axis=-1), pc_t.sum(axis=-1)])
        lb_ac = np.concatenate([np.ones(len(pa_t), dtype=np.int64), np.zeros(len(pc_t), dtype=np.int64)])
        out["case_a_vs_c_dyn_mass_auroc"] = binary_auroc(sc_ac, lb_ac)
        return out

    la_d = score_mixed_24_logits(q_d3, dev_mixed["case_a"])
    lb_d = score_mixed_24_logits(q_d3, dev_mixed["case_b"])
    lc_d = score_mixed_24_logits(q_d3, dev_mixed["case_c"])
    la_t = score_mixed_24_logits(q_t3, test_mixed["case_a"])
    lb_t = score_mixed_24_logits(q_t3, test_mixed["case_b"])
    lc_t = score_mixed_24_logits(q_t3, test_mixed["case_c"])

    mixed_joint = eval_abc_from_probs(
        to_joint_probs(la_d, lse_v_dev), to_joint_probs(lb_d, lse_v_dev), to_joint_probs(lc_d, lse_v_dev),
        to_joint_probs(la_t, lse_v_test), to_joint_probs(lb_t, lse_v_test), to_joint_probs(lc_t, lse_v_test),
    )
    mixed_menu_only = eval_abc_from_probs(
        to_menu_only_probs(la_d), to_menu_only_probs(lb_d), to_menu_only_probs(lc_d),
        to_menu_only_probs(la_t), to_menu_only_probs(lb_t), to_menu_only_probs(lc_t),
    )

    return {
        "per_L": per_L,
        "train_mean_top1": float(np.mean([per_L[str(L)]["top1"] for L in M3_TRAIN_LS])),
        "train_mean_auroc_joint": float(np.mean([per_L[str(L)]["auroc_all_joint"] for L in M3_TRAIN_LS])),
        "train_mean_auroc_logit": float(np.mean([per_L[str(L)]["auroc_all_logit"] for L in M3_TRAIN_LS])),
        "train_mean_blind_drop_pp": float(np.mean([per_L[str(L)]["blind_drop_pp"] for L in M3_TRAIN_LS])),
        "tail_auroc_L4": per_L["4"]["auroc_tail"],
        "tail_auroc_L8": per_L["8"]["auroc_tail"],
        "tail_auroc_L16": per_L["16"]["auroc_tail"],
        "unseen_mean_top1": float(np.mean([per_L[str(L)]["top1"] for L in M3_UNSEEN_LS])),
        "unseen_mean_auroc_joint": float(np.mean([per_L[str(L)]["auroc_all_joint"] for L in M3_UNSEEN_LS])),
        "unseen_L24_top1": per_L["24"]["top1"],
        "unseen_L24_auroc_joint": per_L["24"]["auroc_all_joint"],
        "mean_joint_span_fire_rate": float(np.mean([per_L[str(L)]["joint_v_u_m16_span_fire_rate"] for L in M3_TRAIN_LS])),
        "mean_joint_true_span_top1": float(np.mean([per_L[str(L)]["joint_v_u_m16_true_span_top1"] for L in M3_TRAIN_LS])),
        "mixed_24_joint_softmax": mixed_joint,
        "mixed_24_menu_only": mixed_menu_only,
    }


@torch.no_grad()
def eval_c1_mc_zero_shot(
    model: PretrainedS2LM,
    tok,
    items: list[dict],
    device: torch.device,
    eos_id: int,
    seed: int = 2026,
) -> dict:
    """C1 single-vector zero-shot scoring on HellaSwag/ARC-Easy + DVAGEN joint-softmax NULL AUROC."""
    model.eval()
    n = len(items)
    q_ctx = torch.empty((n, model.d), dtype=torch.bfloat16)
    for i, item in enumerate(items):
        ctx_ids = tok.encode(item["ctx"], add_special_tokens=False)[-256:]
        x = torch.tensor(ctx_ids, dtype=torch.long, device=device)[None]
        q_ctx[i] = model.hidden(x)[0, -1].cpu()

    lse_v, _ = _compute_vocab_lse_and_max(model, q_ctx, device)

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
    q_dev = q_ctx.to(device).float()
    logits = (q_dev.unsqueeze(1) * e_all).sum(dim=-1).cpu().numpy()  # (n, 4)
    labels = np.array([it["label"] for it in items], dtype=np.int64)

    acc = float((logits.argmax(axis=1) == labels).mean())
    q_shift = torch.roll(q_dev, shifts=1, dims=0)
    lg_blind = (q_shift.unsqueeze(1) * e_all).sum(dim=-1).cpu().numpy()
    blind_acc = float((lg_blind.argmax(axis=1) == labels).mean())

    # Exact same 50/50 Present/Absent split as 11b M4
    rng = np.random.default_rng(seed + 999)
    is_present = np.zeros(n, dtype=bool)
    is_present[rng.choice(n, size=n // 2, replace=False)] = True
    absent_y = (~is_present).astype(np.int64)

    p_null_joint_sum = np.empty(n, dtype=np.float64)
    p_null_joint_max = np.empty(n, dtype=np.float64)
    p_null_menu_max = np.empty(n, dtype=np.float64)
    for i in range(n):
        sub_lg = logits[i] if is_present[i] else logits[i, [c for c in range(4) if c != labels[i]]]
        lse_d = float(np.logaddexp.reduce(sub_lg))
        lse_j = float(np.logaddexp(lse_v[i], lse_d))
        p_j = np.exp(sub_lg - lse_j)
        p_m = np.exp(sub_lg - lse_d)
        p_null_joint_sum[i] = 1.0 - float(p_j.sum())
        p_null_joint_max[i] = 1.0 - float(p_j.max())
        p_null_menu_max[i] = 1.0 - float(p_m.max())

    return {
        "n": n,
        "acc": acc,
        "blind_acc": blind_acc,
        "blind_drop_pp": (acc - blind_acc) * 100.0,
        "null_auroc_joint_sum": binary_auroc(p_null_joint_sum, absent_y),
        "null_auroc_joint_max": binary_auroc(p_null_joint_max, absent_y),
        "null_auroc_menu_only_max": binary_auroc(p_null_menu_max, absent_y),
    }


def agg_mean_std(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "min": float(a.min()),
        "max": float(a.max()),
        "per_seed": [float(x) for x in vals],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--c0", default=str(HERE / "runs" / "c0_softmax_lora" / "model.pt"))
    ap.add_argument("--p1-s1", default=str(EXP11B_DIR / "runs" / "p1_s2_convert" / "model.pt"))
    ap.add_argument("--p1-s2", default=str(HERE / "runs" / "p1_s2_seed101" / "model.pt"))
    ap.add_argument("--p1-s3", default=str(HERE / "runs" / "p1_s2_seed202" / "model.pt"))
    ap.add_argument("--p2", default=str(EXP11B_DIR / "runs" / "p2_s2_unified" / "model.pt"))
    ap.add_argument("--c1", default=str(HERE / "runs" / "c1_dva_softmax" / "model.pt"))
    ap.add_argument("--out", default=str(HERE / "runs" / "eval_12c_results.json"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device)
    meta = json.loads((DATA_11B / "meta.json").read_text())
    ood_meta = json.loads((DATA_12C / "ood_meta.json").read_text())
    eos_id = int(meta["eos_token_id"])
    V_model = int(meta["vocab_size_model"])

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    z = np.load(DATA_11B / "wikitext103_qwen25.npz")
    train_chunks_np = z["train_chunks"].astype(np.int32)
    val_chunks_np = z["val_chunks"].astype(np.int32)
    val_chunks = torch.from_numpy(val_chunks_np)

    z_ood = np.load(DATA_12C / "ood_qwen25.npz")
    ood1_chunks = torch.from_numpy(z_ood["ood1_tinystories"].astype(np.int32))
    ood2_chunks = torch.from_numpy(z_ood["ood2_hs_arc"].astype(np.int32))

    # Fixed index splits (exact 11b seeds!)
    total_val_pos = val_chunks_np.shape[0] * (val_chunks_np.shape[1] - 1)
    m2_flat_idx = np.random.default_rng(2026).choice(total_val_pos, size=10000, replace=False)
    ood1_ban_idx = np.random.default_rng(2026).choice(ood_meta["ood1_eval_positions"], size=5000, replace=False)
    ood2_ban_idx = np.random.default_rng(2027).choice(ood_meta["ood2_eval_positions"], size=5000, replace=False)

    print("Building val-only WikiSpanIndex & exact 11b M3/M4 eval menus ...")
    val_index = WikiSpanIndex(
        val_chunks_np, V_model, max_len=24, cap_per_tok=256, rand_pool_size=200_000,
        eos_id=eos_id, seed=2026, device=None,
    )
    m3_cuts = sample_m3_val_cuts(val_chunks_np, eos_id, n_dev=500, n_test=2000, seed=2026)
    m3_menus_by_L = {L: val_index.build_eval_16_menus(m3_cuts["test_true_24"], L, seed=2026)[0] for L in M3_ALL_LS}
    m3_dev_mixed = val_index.build_eval_mixed_menus_24(m3_cuts["dev_true_24"][:, :16], seed=3030)
    m3_test_mixed = val_index.build_eval_mixed_menus_24(m3_cuts["test_true_24"][:, :16], seed=4040)

    hs_items = prepare_mc_items(json.loads((DATA_11B / "hellaswag_500.json").read_text()), "hellaswag", seed=2026)
    arc_items = prepare_mc_items(json.loads((DATA_11B / "arc_easy_500.json").read_text()), "arc_easy", seed=2026)

    # Load ONE shared Qwen2.5-0.5B base shell
    print(f"Loading shared base shell {args.model} ...")
    model = PretrainedS2LM(args.model, arm="p2_s2_unified", grad_ckpt=False, device=device)

    # ---- 1) P0 (Frozen Base) on ID + OOD-1 + OOD-2 ----
    print("\n--- [1/7] Evaluating P0 (frozen base) on ID, OOD-1 TinyStories, OOD-2 HS+ARC ---")
    p0_id = eval_metric1_full_val(
        model, val_chunks, m2_flat_idx, m3_cuts["dev_flat"], m3_cuts["test_flat"], device, is_p0=True
    )
    p0_py_m2 = p0_id["p0_py_m2"]
    y_m2 = p0_id["y_m2"]
    p0_ood1 = eval_ood_corpus(model, ood1_chunks, ood1_ban_idx, device, is_p0=True)
    p0_ood2 = eval_ood_corpus(model, ood2_chunks, ood2_ban_idx, device, is_p0=True)
    p0_py_ood1 = p0_ood1.pop("_p0_py_ban")
    p0_py_ood2 = p0_ood2.pop("_p0_py_ban")
    print(
        f"  P0 NLL: WT103={p0_id['M1']['softmax_nll']:.4f} | "
        f"OOD1_TS={p0_ood1['softmax_nll']:.4f} (hc={int((p0_py_ood1>=0.5).sum())}) | "
        f"OOD2_HSARC={p0_ood2['softmax_nll']:.4f} (hc={int((p0_py_ood2>=0.5).sum())})"
    )

    # Pre-generate fixed M2 variable-K menus (shared identically across all 3 P1 seeds!)
    p_uni = torch.full((V_model,), 1.0 / V_model, dtype=torch.float32, device=device)
    p_emp = build_empirical_unigram_probs(train_chunks_np, V_model, device)
    fixed_m2_menus = build_fixed_m2_menus(y_m2, V_model, p_uni, p_emp, device, seed=7777)

    # ---- 2) C0 (Matched Softmax LoRA Control) ----
    print(f"\n--- [2/7] Evaluating C0 ({args.c0}) ---")
    ck_c0 = load_arm_weights(model, Path(args.c0))
    c0_id = eval_metric1_full_val(
        model, val_chunks, m2_flat_idx, m3_cuts["dev_flat"], m3_cuts["test_flat"], device, is_p0=False
    )
    c0_ood1 = eval_ood_corpus(model, ood1_chunks, ood1_ban_idx, device, is_p0=False, is_s2=False)
    c0_ood2 = eval_ood_corpus(model, ood2_chunks, ood2_ban_idx, device, is_p0=False, is_s2=False)
    c0_hs = eval_c0_mc_ceiling(model, tok, hs_items, device)
    c0_arc = eval_c0_mc_ceiling(model, tok, arc_items, device)
    c0_res = {
        "ckpt": args.c0,
        "train_seconds": ck_c0["train_seconds"],
        "peak_vram_mb": ck_c0["peak_vram_mb"],
        "M1_wt103": {"n_positions": c0_id["M1"]["n_positions"], "softmax_nll": c0_id["M1"]["softmax_nll"], "softmax_ppl": c0_id["M1"]["softmax_ppl"]},
        "M3_ood1_tinystories": c0_ood1,
        "M3_ood2_hs_arc": c0_ood2,
        "M3_mc_ceiling_after_wt103_lora": {"hellaswag": c0_hs, "arc_easy": c0_arc},
    }
    print(
        f"  C0 NLL: WT103={c0_id['M1']['softmax_nll']:.4f} | OOD1_TS={c0_ood1['softmax_nll']:.4f} | "
        f"OOD2_HSARC={c0_ood2['softmax_nll']:.4f} | HS={c0_hs['acc_len_norm']:.2%} ARC={c0_arc['acc_len_norm']:.2%}"
    )

    # ---- 3-5) P1 Multi-Seed Ensemble (s1=0, s2=101, s3=202) ----
    p1_seeds = {}
    for idx_i, (sname, cpath) in enumerate(
        (("p1_s1_seed0", args.p1_s1), ("p1_s2_seed101", args.p1_s2), ("p1_s3_seed202", args.p1_s3)), start=3
    ):
        print(f"\n--- [{idx_i}/7] Evaluating {sname} ({cpath}) ---")
        ck = load_arm_weights(model, Path(cpath))
        r_id = eval_metric1_full_val(
            model, val_chunks, m2_flat_idx, m3_cuts["dev_flat"], m3_cuts["test_flat"], device, is_p0=False
        )
        m2 = eval_metric2_null_and_ban(
            model, r_id["q_m2"], r_id["s2_py_m2"], r_id["s2_sum_m2"], p0_py_m2, fixed_m2_menus, device
        )
        ood1 = eval_ood_corpus(model, ood1_chunks, ood1_ban_idx, device, is_s2=True, p0_py_ban=p0_py_ood1)
        ood2 = eval_ood_corpus(model, ood2_chunks, ood2_ban_idx, device, is_s2=True, p0_py_ban=p0_py_ood2)
        p1_seeds[sname] = {
            "ckpt": cpath,
            "seed": ck["args"]["seed"],
            "ridge_seed": ck.get("ridge_seed", 42),
            "train_seconds": ck["train_seconds"],
            "peak_vram_mb": ck["peak_vram_mb"],
            "ridge_stats": ck["ridge_stats"],
            "learned_scalars": ck["learned_scalars"],
            "M1_wt103": r_id["M1"],
            "M2_null_and_ban": m2,
            "M3_ood1_tinystories": ood1,
            "M3_ood2_hs_arc": ood2,
        }
        print(
            f"  {sname}: WT103 norm={r_id['M1']['norm_nll']:.4f} (sm={r_id['M1']['softmax_nll']:.4f}, Sp={r_id['M1']['mean_prob_sum']:.4f}) | "
            f"M2 drft U/H={m2['uniform_drift_pp']:.2f}/{m2['hard_drift_pp']:.2f}pp Ban={m2['hard_ban_high_conf_ge_050']['auroc']:.4f}/{m2['hard_ban_high_conf_ge_050']['delta_p_null']:+.3f} | "
            f"OOD1={ood1['norm_nll']:.4f} (Sp={ood1['mean_prob_sum']:.3f}) | OOD2={ood2['norm_nll']:.4f} (Sp={ood2['mean_prob_sum']:.3f})"
        )

    # ---- 6) P2 (11b S2 Unified) — refresh OOD + exact M1/M3/M4 for head-to-head ----
    print(f"\n--- [6/7] Evaluating P2 ({args.p2}) on ID, OOD-1/2, M3 & M4 ---")
    ck_p2 = load_arm_weights(model, Path(args.p2))
    p2_id = eval_metric1_full_val(
        model, val_chunks, m2_flat_idx, m3_cuts["dev_flat"], m3_cuts["test_flat"], device, is_p0=False
    )
    p2_ood1 = eval_ood_corpus(model, ood1_chunks, ood1_ban_idx, device, is_s2=True, p0_py_ban=p0_py_ood1)
    p2_ood2 = eval_ood_corpus(model, ood2_chunks, ood2_ban_idx, device, is_s2=True, p0_py_ban=p0_py_ood2)
    p2_m3 = eval_metric3_p2_spans(
        model, p2_id["q_d3"], p2_id["q_t3"], m3_cuts["test_blind_shift"], m3_menus_by_L, m3_dev_mixed, m3_test_mixed, device
    )
    p2_m4_hs = eval_p2_mc_zero_shot(model, tok, hs_items, device, eos_id, seed=2026)
    p2_m4_arc = eval_p2_mc_zero_shot(model, tok, arc_items, device, eos_id, seed=2027)
    p2_res = {
        "ckpt": args.p2,
        "M1_wt103": p2_id["M1"],
        "M3_ood1_tinystories": p2_ood1,
        "M3_ood2_hs_arc": p2_ood2,
        "M4_spans": p2_m3,
        "M4_mc": {"hellaswag": p2_m4_hs, "arc_easy": p2_m4_arc},
    }

    # ---- 7) C1 (DVAGEN-Style Joint Softmax Baseline) ----
    print(f"\n--- [7/7] Evaluating C1 ({args.c1}) on ID, OOD-1/2, M3 & M4 ---")
    ck_c1 = load_arm_weights(model, Path(args.c1))
    c1_id = eval_metric1_full_val(
        model, val_chunks, m2_flat_idx, m3_cuts["dev_flat"], m3_cuts["test_flat"], device, is_p0=False
    )
    c1_ood1 = eval_ood_corpus(model, ood1_chunks, ood1_ban_idx, device, is_p0=False, is_s2=False)
    c1_ood2 = eval_ood_corpus(model, ood2_chunks, ood2_ban_idx, device, is_p0=False, is_s2=False)
    c1_m3 = eval_c1_m3_spans(
        model, c1_id["q_d3"], c1_id["q_t3"], m3_cuts["test_blind_shift"], m3_menus_by_L, m3_dev_mixed, m3_test_mixed, device
    )
    c1_m4_hs = eval_c1_mc_zero_shot(model, tok, hs_items, device, eos_id, seed=2026)
    c1_m4_arc = eval_c1_mc_zero_shot(model, tok, arc_items, device, eos_id, seed=2027)
    c1_res = {
        "ckpt": args.c1,
        "train_seconds": ck_c1["train_seconds"],
        "peak_vram_mb": ck_c1["peak_vram_mb"],
        "learned_scalars": ck_c1["learned_scalars"],
        "M1_wt103": {"n_positions": c1_id["M1"]["n_positions"], "softmax_nll": c1_id["M1"]["softmax_nll"], "softmax_ppl": c1_id["M1"]["softmax_ppl"]},
        "M3_ood1_tinystories": c1_ood1,
        "M3_ood2_hs_arc": c1_ood2,
        "M4_spans": c1_m3,
        "M4_mc": {"hellaswag": c1_m4_hs, "arc_easy": c1_m4_arc},
    }

    # ---- Multi-Seed Aggregation & Pre-Registered Pass/Fail Verdicts ----
    s_list = list(p1_seeds.values())
    c0_nll = c0_res["M1_wt103"]["softmax_nll"]
    p1_nlls = [s["M1_wt103"]["norm_nll"] for s in s_list]
    p1_sm_nlls = [s["M1_wt103"]["softmax_nll"] for s in s_list]
    p1_sps = [s["M1_wt103"]["mean_prob_sum"] for s in s_list]

    m1_agg = {
        "p1_norm_nll": agg_mean_std(p1_nlls),
        "p1_softmax_nll": agg_mean_std(p1_sm_nlls),
        "p1_mean_prob_sum": agg_mean_std(p1_sps),
        "ratio_mean_p1_vs_c0": float(np.mean(p1_nlls) / c0_nll),
        "delta_mean_p1_minus_c0": float(np.mean(p1_nlls) - c0_nll),
    }
    m1_pass = bool(
        (m1_agg["p1_norm_nll"]["mean"] <= 1.01 * c0_nll)
        and (m1_agg["p1_norm_nll"]["std"] <= 0.015)
        and all(0.95 <= sp <= 1.05 for sp in p1_sps)
    )

    m2_u_drft = [s["M2_null_and_ban"]["uniform_drift_pp"] for s in s_list]
    m2_h_drft = [s["M2_null_and_ban"]["hard_drift_pp"] for s in s_list]
    m2_u_min = [s["M2_null_and_ban"]["uniform_min_bal_acc"] for s in s_list]
    m2_h_min = [s["M2_null_and_ban"]["hard_min_bal_acc"] for s in s_list]
    m2_b_auc = [s["M2_null_and_ban"]["hard_ban_high_conf_ge_050"]["auroc"] for s in s_list]
    m2_b_dp = [s["M2_null_and_ban"]["hard_ban_high_conf_ge_050"]["delta_p_null"] for s in s_list]
    m2_agg = {
        "uniform_drift_pp": agg_mean_std(m2_u_drft),
        "hard_drift_pp": agg_mean_std(m2_h_drft),
        "uniform_min_bal_acc": agg_mean_std(m2_u_min),
        "hard_min_bal_acc": agg_mean_std(m2_h_min),
        "hard_ban_auroc": agg_mean_std(m2_b_auc),
        "hard_ban_delta_p_null": agg_mean_std(m2_b_dp),
    }
    m2_per_seed_pass = [
        bool((u <= 3.0) and (h <= 6.0) and (a >= 0.97) and (d >= 0.65))
        for u, h, a, d in zip(m2_u_drft, m2_h_drft, m2_b_auc, m2_b_dp)
    ]
    m2_pass = all(m2_per_seed_pass)

    # Metric 3 OOD
    ood_summary = {}
    ood_passes = {}
    for okey, c0_ood_d in (("M3_ood1_tinystories", c0_ood1), ("M3_ood2_hs_arc", c0_ood2)):
        nlls = [s[okey]["norm_nll"] for s in s_list]
        sps = [s[okey]["mean_prob_sum"] for s in s_list]
        aucs = [s[okey]["hard_ban_high_conf_ge_050"]["auroc"] for s in s_list]
        dps = [s[okey]["hard_ban_high_conf_ge_050"]["delta_p_null"] for s in s_list]
        c0_o = c0_ood_d["softmax_nll"]
        ood_summary[okey] = {
            "c0_nll": c0_o,
            "p1_norm_nll": agg_mean_std(nlls),
            "ratio_vs_c0": float(np.mean(nlls) / c0_o),
            "p1_mean_prob_sum": agg_mean_std(sps),
            "hard_ban_auroc": agg_mean_std(aucs),
            "hard_ban_delta_p_null": agg_mean_std(dps),
        }
        ood_passes[okey] = bool(
            (np.mean(nlls) <= 1.03 * c0_o)
            and (0.85 <= np.mean(sps) <= 1.15)
            and (np.mean(aucs) >= 0.95)
            and (np.mean(dps) >= 0.60)
        )
    m3_pass = bool(ood_passes["M3_ood1_tinystories"] and ood_passes["M3_ood2_hs_arc"])

    # Metric 4: S2 Unified (P2) vs DVAGEN Softmax (C1) LM Tax
    p1_s1_nll = p1_seeds["p1_s1_seed0"]["M1_wt103"]["norm_nll"]
    p2_nll = p2_res["M1_wt103"]["norm_nll"]
    c1_nll = c1_res["M1_wt103"]["softmax_nll"]
    s2_tax = p2_nll - p1_s1_nll
    dva_tax = c1_nll - c0_nll
    m4_pass = bool((s2_tax < dva_tax) and (abs(s2_tax) <= 0.01))

    verdicts = {
        "M1_zero_tax_vs_c0": m1_pass,
        "M2_multiseed_3of3": m2_pass,
        "M2_per_seed_pass": m2_per_seed_pass,
        "M3_ood_both_pass": m3_pass,
        "M3_ood1_pass": ood_passes["M3_ood1_tinystories"],
        "M3_ood2_pass": ood_passes["M3_ood2_hs_arc"],
        "M4_lm_tax_pass": m4_pass,
        "M4_s2_tax_nats": s2_tax,
        "M4_dva_tax_nats": dva_tax,
        "all_pass": bool(m1_pass and m2_pass and m3_pass and m4_pass),
    }

    results = {
        "p0_frozen": {"M1_wt103": p0_id["M1"], "M3_ood1_tinystories": p0_ood1, "M3_ood2_hs_arc": p0_ood2},
        "c0_softmax_lora": c0_res,
        "p1_seeds": p1_seeds,
        "p1_agg_M1": m1_agg,
        "p1_agg_M2": m2_agg,
        "p1_agg_M3_ood": ood_summary,
        "p2_s2_unified": p2_res,
        "c1_dva_softmax": c1_res,
        "verdicts": verdicts,
        "eval_seconds": round(time.time() - t0, 1),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")

    # ---- Clean Summary Printout ----
    print("\n" + "=" * 116)
    print("EXPERIMENT 12c_hardening — REPRODUCIBILITY, OOD CALIBRATION & MATCHED SOFTMAX/DVAGEN AUDIT")
    print("=" * 116)
    print(f"[M1 Parity vs C0]  C0 Softmax LoRA = {c0_nll:.4f} (1.01x = {1.01*c0_nll:.4f}) | P0 = {p0_id['M1']['softmax_nll']:.4f}")
    print(
        f"  P1 (n=3 seeds): norm_NLL = {m1_agg['p1_norm_nll']['mean']:.4f} ± {m1_agg['p1_norm_nll']['std']:.4f} "
        f"({m1_agg['ratio_mean_p1_vs_c0']:.4f}x C0, delta={m1_agg['delta_mean_p1_minus_c0']:+.4f}) | "
        f"sm_NLL = {m1_agg['p1_softmax_nll']['mean']:.4f} ± {m1_agg['p1_softmax_nll']['std']:.4f} | "
        f"sum_p = {m1_agg['p1_mean_prob_sum']['mean']:.4f} ± {m1_agg['p1_mean_prob_sum']['std']:.4f}  -> {'PASS' if m1_pass else 'FAIL'}"
    )
    print(f"  Per-seed P1 NLL / sum_p: " + " | ".join(f"{n:.4f}/{sp:.4f}" for n, sp in zip(p1_nlls, p1_sps)))

    print(f"\n[M2 Multi-Seed Reliability (n=3 P1 seeds)]  per-seed={m2_per_seed_pass} -> {'PASS' if m2_pass else 'FAIL'}")
    print(
        f"  Unif drift={m2_agg['uniform_drift_pp']['mean']:.2f}±{m2_agg['uniform_drift_pp']['std']:.2f}pp (<=3.0) | "
        f"Hard drift={m2_agg['hard_drift_pp']['mean']:.2f}±{m2_agg['hard_drift_pp']['std']:.2f}pp (<=6.0) | "
        f"Ban AUC={m2_agg['hard_ban_auroc']['mean']:.4f}±{m2_agg['hard_ban_auroc']['std']:.4f} (>=.97) | "
        f"Ban dP={m2_agg['hard_ban_delta_p_null']['mean']:+.4f}±{m2_agg['hard_ban_delta_p_null']['std']:.4f} (>=+.65)"
    )

    print(f"\n[M3 OOD Calibration & Forgetting (Zero Retraining)] -> {'PASS' if m3_pass else 'FAIL'}")
    for label, okey, p0_od in (
        ("OOD-1 TinyStories", "M3_ood1_tinystories", p0_ood1),
        ("OOD-2 HS+ARC     ", "M3_ood2_hs_arc", p0_ood2),
    ):
        os_ = ood_summary[okey]
        print(
            f"  {label}: P0={p0_od['softmax_nll']:.4f}  C0={os_['c0_nll']:.4f}  "
            f"P1={os_['p1_norm_nll']['mean']:.4f}±{os_['p1_norm_nll']['std']:.4f} ({os_['ratio_vs_c0']:.4f}x C0)  "
            f"sum_p={os_['p1_mean_prob_sum']['mean']:.4f}±{os_['p1_mean_prob_sum']['std']:.4f}  "
            f"Ban AUC={os_['hard_ban_auroc']['mean']:.4f} dP={os_['hard_ban_delta_p_null']['mean']:+.4f}  "
            f"-> {'PASS' if ood_passes[okey] else 'FAIL'}"
        )
    print(
        f"  C0 MC ceiling after WT103 LoRA: HellaSwag={c0_hs['acc_len_norm']:.2%} (P0 47.40%) | "
        f"ARC-Easy={c0_arc['acc_len_norm']:.2%} (P0 56.80%)"
    )

    print(f"\n[M4 Fair DVAGEN Softmax (C1) vs S2 Unified (P2)] -> LM Tax {'PASS' if m4_pass else 'FAIL'}")
    print(
        f"  Static WT103 Tax: S2 (P2-P1) = {p2_nll:.4f}-{p1_s1_nll:.4f} = {s2_tax:+.5f} nats | "
        f"DVAGEN (C1-C0) = {c1_nll:.4f}-{c0_nll:.4f} = {dva_tax:+.5f} nats"
    )
    print(
        f"  OOD Static NLL : OOD1 P2={p2_ood1['norm_nll']:.4f} vs C1={c1_ood1['softmax_nll']:.4f} | "
        f"OOD2 P2={p2_ood2['norm_nll']:.4f} vs C1={c1_ood2['softmax_nll']:.4f}"
    )
    print(
        f"  M3 Train{{2,4,8,16}}: P2 Top1={p2_m3['train_mean_top1']:.2%} AUC={p2_m3['train_mean_auroc']:.4f} Tail(4/8/16)={p2_m3['tail_auroc_L4']:.3f}/{p2_m3['tail_auroc_L8']:.3f}/{p2_m3['tail_auroc_L16']:.3f} Blind=-{p2_m3['train_mean_blind_drop_pp']:.1f}pp"
    )
    print(
        f"                      C1 Top1={c1_m3['train_mean_top1']:.2%} AUC(jnt/lg)={c1_m3['train_mean_auroc_joint']:.4f}/{c1_m3['train_mean_auroc_logit']:.4f} Tail={c1_m3['tail_auroc_L4']:.3f}/{c1_m3['tail_auroc_L8']:.3f}/{c1_m3['tail_auroc_L16']:.3f} Blind=-{c1_m3['train_mean_blind_drop_pp']:.1f}pp | VUM16 fire={c1_m3['mean_joint_span_fire_rate']:.2%} trueT1={c1_m3['mean_joint_true_span_top1']:.2%}"
    )
    print(
        f"  M3 Unseen{{3,6,12,24}}: P2 Top1={p2_m3['unseen_mean_top1']:.2%} AUC={p2_m3['unseen_mean_auroc']:.4f} (L24 {p2_m3['unseen_L24_top1']:.2%}/{p2_m3['unseen_L24_auroc']:.4f}) | "
        f"C1 Top1={c1_m3['unseen_mean_top1']:.2%} AUC={c1_m3['unseen_mean_auroc_joint']:.4f} (L24 {c1_m3['unseen_L24_top1']:.2%}/{c1_m3['unseen_L24_auroc_joint']:.4f})"
    )
    mx_p2 = p2_m3["mixed_24"]
    mx_c1 = c1_m3["mixed_24_joint_softmax"]
    print(
        f"  M3 Mixed-24        : P2 A={mx_p2['case_a']['valid_pick_rate']:.1%} B_rej={mx_p2['case_b']['corrupt16_reject_rate']:.1%} C_null={mx_p2['case_c']['null_rate']:.1%} | "
        f"C1(joint) A={mx_c1['case_a']['valid_pick_rate']:.1%} B_rej={mx_c1['case_b']['corrupt16_reject_rate']:.1%} C_null={mx_c1['case_c']['null_rate']:.1%}"
    )
    print(
        f"  M4 Zero-Shot HS    : P2 acc={p2_m4_hs['acc']:.2%} (bl {p2_m4_hs['blind_acc']:.2%}) NULL max/sum={p2_m4_hs['null_auroc_max']:.4f}/{p2_m4_hs['null_auroc_sum']:.4f} | "
        f"C1 acc={c1_m4_hs['acc']:.2%} (bl {c1_m4_hs['blind_acc']:.2%}) NULL jSum/jMax/mMax={c1_m4_hs['null_auroc_joint_sum']:.4f}/{c1_m4_hs['null_auroc_joint_max']:.4f}/{c1_m4_hs['null_auroc_menu_only_max']:.4f}"
    )
    print(
        f"  M4 Zero-Shot ARC   : P2 acc={p2_m4_arc['acc']:.2%} (bl {p2_m4_arc['blind_acc']:.2%}) NULL max/sum={p2_m4_arc['null_auroc_max']:.4f}/{p2_m4_arc['null_auroc_sum']:.4f} | "
        f"C1 acc={c1_m4_arc['acc']:.2%} (bl {c1_m4_arc['blind_acc']:.2%}) NULL jSum/jMax/mMax={c1_m4_arc['null_auroc_joint_sum']:.4f}/{c1_m4_arc['null_auroc_joint_max']:.4f}/{c1_m4_arc['null_auroc_menu_only_max']:.4f}"
    )
    print(f"\n[OVERALL VERDICTS] {verdicts}")
    print(f"Saved full Experiment 12c results to {out_path} ({results['eval_seconds']}s)")


if __name__ == "__main__":
    main()
