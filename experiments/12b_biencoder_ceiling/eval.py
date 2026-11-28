#!/usr/bin/env python3
"""Full 4-metric evaluation suite for Experiment 12b: Frozen-Encoder Capacity (B1) vs. Late-Interaction S2 (B2).

Reuses exact Experiment 11b wikitext-103 val splits, M2 variable-K cuts/menus (n=10,000), M3 val-only
hard-decoy cuts/menus (n=2,000 test, 500 dev), and HellaSwag-500 & ARC-Easy-500 (choice-shuffled).
Stamps git_sha and all RNG seeds into eval_12b_results.json (Rule 1b).
"""
import argparse
import functools
import importlib.util
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EXP11B_DIR = REPO_ROOT / "experiments" / "11b_pretrained_s2"
DATA_DIR_DEFAULT = EXP11B_DIR / "data"

def _load_module(mod_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sys.path.insert(0, str(EXP11B_DIR))
from data import WikiSpanIndex  # noqa: E402

_e11b = _load_module("_exp11b_eval", EXP11B_DIR / "eval.py")
_m12b = _load_module("_exp12b_model", HERE / "model.py")
BiEncoderCeilingS2LM = _m12b.BiEncoderCeilingS2LM
EVAL_KS = _e11b.EVAL_KS
M3_ALL_LS = _e11b.M3_ALL_LS
M3_TRAIN_LS = _e11b.M3_TRAIN_LS
M3_UNSEEN_LS = _e11b.M3_UNSEEN_LS
binary_auroc = _e11b.binary_auroc
build_empirical_unigram_probs = _e11b.build_empirical_unigram_probs
build_fixed_m2_menus = _e11b.build_fixed_m2_menus
eval_metric1_full_val = _e11b.eval_metric1_full_val
eval_metric2_null_and_ban = _e11b.eval_metric2_null_and_ban
prepare_mc_items = _e11b.prepare_mc_items
sample_m3_val_cuts = _e11b.sample_m3_val_cuts

print = functools.partial(print, flush=True)


def get_git_info() -> dict:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip())
    except Exception:
        sha, dirty = "unknown", True
    return {"git_sha": sha, "git_dirty": dirty}


@torch.no_grad()
def eval_metric2_spans_12b(
    model: BiEncoderCeilingS2LM,
    q_d3: torch.Tensor,
    q_t3: torch.Tensor,
    blind_shift: np.ndarray,
    menus_by_L: dict[int, np.ndarray],
    dev_mixed: dict,
    test_mixed: dict,
    device: torch.device,
) -> dict:
    """Exact 11b M3 evaluation (trained {2,4,8,16} + unseen {3,6,12,24} + 24-span mixed A/B/C)."""
    model.eval()
    N = q_t3.shape[0]
    q_blind = q_t3[blind_shift]
    per_L = {}

    for L in M3_ALL_LS:
        menus = menus_by_L[L]  # (N, 16, L)
        lg_true = np.empty((N, 16), dtype=np.float32)
        lg_blind = np.empty((N, 16), dtype=np.float32)
        bs = 16 if L >= 12 else 32
        for i in range(0, N, bs):
            j = min(N, i + bs)
            B = j - i
            mb = torch.from_numpy(menus[i:j]).to(device)  # (B, 16, L)
            rep_flat = model.encode_options(mb.reshape(B * 16, L), opt_mask=None, eval_batch_size=256)
            if model.arm == "b1_single_vec_optlora":
                rep = rep_flat.view(B, 16, model.d)
            else:
                rep = rep_flat.view(B, 16, L, model.opt_head.d_k)
            qt = q_t3[i:j].to(device)
            qb = q_blind[i:j].to(device)
            lg_true[i:j] = model.score_options(qt, rep, opt_mask=None).cpu().numpy()
            lg_blind[i:j] = model.score_options(qb, rep, opt_mask=None).cpu().numpy()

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
            lg_blocks = []
            for st, L in ((0, 2), (6, 4), (12, 8), (18, 16)):
                mb = torch.from_numpy(arr[i:j, st : st + 6, :L]).to(device)
                rep_flat = model.encode_options(mb.reshape(B * 6, L), opt_mask=None, eval_batch_size=256)
                if model.arm == "b1_single_vec_optlora":
                    rep = rep_flat.view(B, 6, model.d)
                else:
                    rep = rep_flat.view(B, 6, L, model.opt_head.d_k)
                lg_blocks.append(model.score_options(qb, rep, opt_mask=None))
            lg24 = torch.cat(lg_blocks, dim=1)  # (B, 24)
            probs[i:j] = torch.sigmoid(lg24).cpu().numpy()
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
        "tail_auroc_L24": per_L["24"]["auroc_tail"],
        "tail_mean_L4_8_16_24": float(np.mean([per_L[str(L)]["auroc_tail"] for L in (4, 8, 16, 24)])),
        "unseen_mean_top1": float(np.mean([per_L[str(L)]["top1"] for L in M3_UNSEEN_LS])),
        "unseen_mean_auroc": float(np.mean([per_L[str(L)]["auroc_all"] for L in M3_UNSEEN_LS])),
        "unseen_mean_tail_auroc": float(np.mean([per_L[str(L)]["auroc_tail"] for L in M3_UNSEEN_LS])),
        "unseen_L24_auroc": per_L["24"]["auroc_all"],
        "unseen_L24_top1": per_L["24"]["top1"],
        "mixed_24": mixed_test,
    }


@torch.no_grad()
def eval_metric3_mc_zero_shot(
    model: BiEncoderCeilingS2LM,
    tok,
    items: list[dict],
    device: torch.device,
    eos_id: int,
    seed: int = 2026,
) -> dict:
    """100% zero-shot HellaSwag / ARC-Easy evaluation + exact choice-order invariance + blind + NULL."""
    model.eval()
    n = len(items)

    # 1) Encode each context ONCE under context LoRA -> q_ctx (n, d)
    q_ctx = torch.empty((n, model.d), dtype=torch.bfloat16)
    with model.use_adapter_mode("ctx"):
        for i, item in enumerate(items):
            ctx_ids = tok.encode(item["ctx"], add_special_tokens=False)[-256:]
            x = torch.tensor(ctx_ids, dtype=torch.long, device=device)[None]
            q_ctx[i] = model.hidden(x)[0, -1].cpu()

    # 2) Encode all 4*n choices independently via E_opt_shared (100% precomputable, zero context access)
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

    rep_flat = model.encode_options(opt_arr, opt_mask=opt_mask, eval_batch_size=128)
    mask_4 = opt_mask.view(n, 4, max_l)
    if model.arm == "b1_single_vec_optlora":
        rep_4 = rep_flat.view(n, 4, model.d)
    else:
        rep_4 = rep_flat.view(n, 4, max_l, model.opt_head.d_k)

    # 3) Score q_ctx against 4 choices -> (n, 4)
    q_dev = q_ctx.to(device)
    logits = model.score_options(q_dev, rep_4, opt_mask=mask_4).cpu().numpy()
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))
    labels = np.array([it["label"] for it in items], dtype=np.int64)

    # Verify exact choice-order invariance on first 16 items (assert order_diff == 0 up to fp precision)
    rev_lg = model.score_options(q_dev[:16], rep_4[:16].flip(dims=[1]), opt_mask=mask_4[:16].flip(dims=[1])).cpu().numpy()
    order_diff = float(np.abs(rev_lg - logits[:16, ::-1]).max())
    assert order_diff < 1e-5, f"Choice-order invariance violated: {order_diff}"

    acc = float((logits.argmax(axis=1) == labels).mean())

    # 4) Prefix-blind control: cyclically shifted context q_{(i+1)%n}
    q_shift = torch.roll(q_dev, shifts=1, dims=0)
    lg_blind = model.score_options(q_shift, rep_4, opt_mask=mask_4).cpu().numpy()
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
        "null_auroc_sum": binary_auroc(raw_null_sum, absent_y),
        "null_auroc_max": binary_auroc(p_null_max, absent_y),
        "mean_p_null_max_present": float(p_null_max[is_present].mean()),
        "mean_p_null_max_absent": float(p_null_max[~is_present].mean()),
        "mean_p_pos": float(probs[np.arange(n), labels].mean()),
        "mean_p_neg": float(
            np.mean([probs[i, [c for c in range(4) if c != labels[i]]].mean() for i in range(n)])
        ),
    }


def compute_verdicts_12b(p1_nll_ref: float, arms: dict) -> dict:
    out = {}
    for arm_name, ar in arms.items():
        m1 = ar["M1_lm"]
        m1_null = ar["M1_null_ban"]
        m2 = ar["M2_spans"]
        m3 = ar["M3_mc"]

        # Metric 1: norm NLL <= 1.01 * P1 (2.7530), E[sum p] in [0.95, 1.05], Unif drift <= 2.0 pp, Hard-Ban AUC >= 0.98
        m1_nll_ok = m1["norm_nll"] <= 1.01 * p1_nll_ref
        m1_sp_ok = 0.95 <= m1["mean_prob_sum"] <= 1.05
        m1_drift_ok = m1_null["uniform_drift_pp"] <= 2.0
        m1_ban_ok = m1_null["hard_ban_high_conf_ge_050"]["auroc"] >= 0.98
        m1_pass = bool(m1_nll_ok and m1_sp_ok and m1_drift_ok and m1_ban_ok)

        # Metric 2: Trained + Unseen + Mixed-24
        m2_train_ok = bool(
            (m2["train_mean_top1"] >= 0.60)
            and (m2["train_mean_auroc"] >= 0.92)
            and (m2["tail_auroc_L4"] >= 0.85)
            and (m2["tail_auroc_L8"] >= 0.85)
            and (m2["tail_auroc_L16"] >= 0.85)
            and (m2["train_mean_blind_drop_pp"] >= 45.0)
        )
        m2_unseen_ok = bool(
            (m2["unseen_mean_auroc"] >= 0.90)
            and (m2["unseen_mean_tail_auroc"] >= 0.82)
        )
        mx = m2["mixed_24"]
        m2_mix_ok = bool(
            (mx["case_a"]["valid_pick_rate"] >= 0.50)
            and (mx["case_b"]["corrupt16_reject_rate"] >= 0.90)
            and (mx["case_c"]["null_rate"] >= 0.85)
        )
        m2_pass = bool(m2_train_ok and m2_unseen_ok and m2_mix_ok)

        # Metric 3: HellaSwag-500 & ARC-Easy-500
        hs, arc = m3["hellaswag"], m3["arc_easy"]
        m3_hs_ok = bool(
            (hs["acc"] >= 0.36)
            and (hs["blind_drop_pp"] >= 7.0)
            and (hs["null_auroc_sum"] >= 0.72)
        )
        m3_arc_ok = bool(
            (arc["acc"] >= 0.42)
            and (arc["blind_drop_pp"] >= 12.0)
        )
        m3_pass = bool(m3_hs_ok and m3_arc_ok)

        out[arm_name] = {
            "M1_zero_tax_guardrail": m1_pass,
            "M1_details": {
                "nll_le_101_p1": m1_nll_ok,
                "ratio_vs_p1": m1["norm_nll"] / p1_nll_ref,
                "sum_p_ok": m1_sp_ok,
                "unif_drift_le_2pp": m1_drift_ok,
                "hard_ban_auc_ge_098": m1_ban_ok,
            },
            "M2_tail_and_mixed_wall": m2_pass,
            "M2_details": {
                "train_ok": m2_train_ok,
                "unseen_ok": m2_unseen_ok,
                "mixed_ok": m2_mix_ok,
            },
            "M3_zero_shot_transfer": m3_pass,
            "M3_details": {
                "hellaswag_ok": m3_hs_ok,
                "arc_easy_ok": m3_arc_ok,
            },
            "all_m1_m2_m3_pass": bool(m1_pass and m2_pass and m3_pass),
        }

    # Metric 4: Capacity vs. Representation Decision Gate (B2 vs. B1 for 12a)
    if "b1_single_vec_optlora" in arms and "b2_late_inter_s2" in arms:
        b1, b2 = arms["b1_single_vec_optlora"], arms["b2_late_inter_s2"]
        tail_b1 = b1["M2_spans"]["tail_mean_L4_8_16_24"]
        tail_b2 = b2["M2_spans"]["tail_mean_L4_8_16_24"]
        delta_tail_pp = (tail_b2 - tail_b1) * 100.0
        hs_b1 = b1["M3_mc"]["hellaswag"]["acc"]
        hs_b2 = b2["M3_mc"]["hellaswag"]["acc"]
        delta_hs_pp = (hs_b2 - hs_b1) * 100.0
        b2_m1_pass = out["b2_late_inter_s2"]["M1_zero_tax_guardrail"]
        b2_wins = bool(b2_m1_pass and (delta_tail_pp >= 3.0 or delta_hs_pp >= 3.0))
        out["M4_decision_gate"] = {
            "b1_tail_mean_L4_8_16_24": tail_b1,
            "b2_tail_mean_L4_8_16_24": tail_b2,
            "delta_tail_pp_b2_minus_b1": delta_tail_pp,
            "b1_hellaswag_top1": hs_b1,
            "b2_hellaswag_top1": hs_b2,
            "delta_hellaswag_pp_b2_minus_b1": delta_hs_pp,
            "b2_passes_m1": b2_m1_pass,
            "winner_for_12a": "B2 (b2_late_inter_s2)" if b2_wins else "B1 (b1_single_vec_optlora)",
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--data-dir", default=str(DATA_DIR_DEFAULT))
    ap.add_argument("--b1", default=str(HERE / "runs" / "b1_single_vec_optlora" / "model.pt"))
    ap.add_argument("--b2", default=str(HERE / "runs" / "b2_late_inter_s2" / "model.pt"))
    ap.add_argument("--p1-nll-ref", type=float, default=2.725699738345542)
    ap.add_argument("--n-m2", type=int, default=10000)
    ap.add_argument("--n-m3-dev", type=int, default=500)
    ap.add_argument("--n-m3-test", type=int, default=2000)
    ap.add_argument("--out", default=str(HERE / "runs" / "eval_12b_results.json"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device)
    git_info = get_git_info()
    data_dir = Path(args.data_dir)
    meta = json.loads((data_dir / "meta.json").read_text())
    eos_id = int(meta["eos_token_id"])
    V_model = int(meta["vocab_size_model"])

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    z = np.load(data_dir / "wikitext103_qwen25.npz")
    train_chunks_np = z["train_chunks"].astype(np.int32)
    val_chunks_np = z["val_chunks"].astype(np.int32)
    val_chunks = torch.from_numpy(val_chunks_np)

    # Exact 11b M2 positions (n=10,000) and M3 cuts (dev=500, test=2,000)
    total_val_pos = val_chunks_np.shape[0] * (val_chunks_np.shape[1] - 1)
    rng_m2 = np.random.default_rng(2026)
    m2_flat_idx = rng_m2.choice(total_val_pos, size=args.n_m2, replace=False)

    print("Building val-only WikiSpanIndex & exact 11b Metric 2 span menus ...")
    val_index = WikiSpanIndex(
        val_chunks_np, V_model, max_len=24, cap_per_tok=256, rand_pool_size=200_000,
        eos_id=eos_id, seed=2026, device=None,
    )
    print(f"  {val_index.stats_str()}")
    m3_cuts = sample_m3_val_cuts(val_chunks_np, eos_id, n_dev=args.n_m3_dev, n_test=args.n_m3_test, seed=2026)
    m3_menus_by_L = {}
    for L in M3_ALL_LS:
        m3_menus_by_L[L], _ = val_index.build_eval_16_menus(m3_cuts["test_true_24"], L, seed=2026)
    m3_dev_mixed = val_index.build_eval_mixed_menus_24(m3_cuts["dev_true_24"][:, :16], seed=3030)
    m3_test_mixed = val_index.build_eval_mixed_menus_24(m3_cuts["test_true_24"][:, :16], seed=4040)

    hs_items = prepare_mc_items(json.loads((data_dir / "hellaswag_500.json").read_text()), "hellaswag", seed=2026)
    arc_items = prepare_mc_items(json.loads((data_dir / "arc_easy_500.json").read_text()), "arc_easy", seed=2026)

    # Shared fixed M2 menus & frozen P0 probabilities for Hard-Ban slicing
    p_uni = torch.full((V_model,), 1.0 / V_model, dtype=torch.float32, device=device)
    p_emp = build_empirical_unigram_probs(train_chunks_np, V_model, device)

    results = {
        "git_sha": git_info["git_sha"],
        "git_dirty": git_info["git_dirty"],
        "model_id": args.model,
        "p1_nll_ref": args.p1_nll_ref,
        "seeds": {
            "eval_m2_pos": 2026,
            "eval_m2_menus": 7777,
            "eval_m3_val_index": 2026,
            "eval_m3_cuts": 2026,
            "eval_m3_mixed_dev": 3030,
            "eval_m3_mixed_test": 4040,
            "eval_mc_shuffle": 2026,
            "eval_mc_null_hs": 2026,
            "eval_mc_null_arc": 2027,
        },
        "arms": {},
    }

    p0_py_m2 = None
    fixed_m2_menus = None

    for arm_key, ckpt_str in (("b1_single_vec_optlora", args.b1), ("b2_late_inter_s2", args.b2)):
        ckpt_path = Path(ckpt_str)
        if not ckpt_path.exists():
            print(f"Skipping {arm_key} (not found: {ckpt_path})")
            continue

        print(f"\n=== Evaluating {arm_key} ({ckpt_path}) ===")
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = BiEncoderCeilingS2LM(
            model_id=args.model,
            arm=arm_key,
            opt_split_layer=18,
            opt_grad_ckpt=False,
            device=device,
        )
        model.load_trainable_state_dict(ck["trainable_state"])

        if p0_py_m2 is None:
            print("  Computing frozen P0 reference probabilities for M1 Hard-Ban slicing ...")
            p0_full = eval_metric1_full_val(
                model, val_chunks, m2_flat_idx, m3_cuts["dev_flat"], m3_cuts["test_flat"], device, is_p0=True
            )
            p0_py_m2 = p0_full["p0_py_m2"]
            fixed_m2_menus = build_fixed_m2_menus(p0_full["y_m2"], V_model, p_uni, p_emp, device, seed=7777)
            results["p0_m1_ref"] = p0_full["M1"]

        with model.use_adapter_mode("ctx"):
            arm_full = eval_metric1_full_val(
                model, val_chunks, m2_flat_idx, m3_cuts["dev_flat"], m3_cuts["test_flat"], device, is_p0=False
            )
            m1_null = eval_metric2_null_and_ban(
                model, arm_full["q_m2"], arm_full["s2_py_m2"], arm_full["s2_sum_m2"], p0_py_m2, fixed_m2_menus, device
            )

        print("  Running Metric 2 (trained {2,4,8,16} + unseen {3,6,12,24} + 24-span mixed A/B/C) ...")
        m2_spans = eval_metric2_spans_12b(
            model, arm_full["q_d3"], arm_full["q_t3"], m3_cuts["test_blind_shift"],
            m3_menus_by_L, m3_dev_mixed, m3_test_mixed, device,
        )

        print("  Running Metric 3 (100% zero-shot HellaSwag-500 & ARC-Easy-500) ...")
        m3_hs = eval_metric3_mc_zero_shot(model, tok, hs_items, device, eos_id, seed=2026)
        m3_arc = eval_metric3_mc_zero_shot(model, tok, arc_items, device, eos_id, seed=2027)

        results["seeds"][f"train_{arm_key}"] = ck["args"]["seed"]
        results["arms"][arm_key] = {
            "ckpt": str(ckpt_path),
            "train_git_sha": ck.get("git_info", {}).get("git_sha", "unknown"),
            "steps": ck["args"]["steps"],
            "param_counts": ck["param_counts"],
            "train_seconds": ck["train_seconds"],
            "peak_vram_mb": ck["peak_vram_mb"],
            "learned_scalars": ck["learned_scalars"],
            "M1_lm": arm_full["M1"],
            "M1_null_ban": m1_null,
            "M2_spans": m2_spans,
            "M3_mc": {"hellaswag": m3_hs, "arc_easy": m3_arc},
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    verdicts = compute_verdicts_12b(args.p1_nll_ref, results["arms"])
    results["verdicts"] = verdicts
    results["eval_seconds"] = round(time.time() - t0, 1)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")

    # ---- Summary Printout ----
    print("\n" + "=" * 118)
    print(f"EXPERIMENT 12b — BI-ENCODER CEILING (B1 vs B2) — SUMMARY  [git_sha={git_info['git_sha'][:10]}]")
    print("=" * 118)
    for ak, ar in results["arms"].items():
        m1, mn, m2, m3, v = ar["M1_lm"], ar["M1_null_ban"], ar["M2_spans"], ar["M3_mc"], verdicts[ak]
        hb = mn["hard_ban_high_conf_ge_050"]
        mx = m2["mixed_24"]
        hs, arc = m3["hellaswag"], m3["arc_easy"]
        print(f"\n[{ak}] train={ar['train_seconds']:.0f}s  vram={ar['peak_vram_mb']:.0f}MiB  scalars={ar['learned_scalars']}")
        print(
            f"  [M1 Guardrail] norm_NLL={m1['norm_nll']:.4f} ({v['M1_details']['ratio_vs_p1']:.4f}x P1, <=2.7530)  "
            f"sum_p={m1['mean_prob_sum']:.4f}±{m1['std_prob_sum']:.4f}  UnifDrift={mn['uniform_drift_pp']:.2f}pp  "
            f"HardBanAUC={hb['auroc']:.4f} (dP={hb['delta_p_null']:+.4f})  -> {'PASS' if v['M1_zero_tax_guardrail'] else 'FAIL'}"
        )
        print(
            f"  [M2 Spans    ] Train{{2,4,8,16}}: Top1={m2['train_mean_top1']:.2%} (>=60%)  AUC={m2['train_mean_auroc']:.4f} (>=0.92)  "
            f"Tail(4/8/16)={m2['tail_auroc_L4']:.3f}/{m2['tail_auroc_L8']:.3f}/{m2['tail_auroc_L16']:.3f} (>=0.85)  "
            f"BlindDrop=-{m2['train_mean_blind_drop_pp']:.2f}pp (>=45pp)"
        )
        print(
            f"    Unseen{{3,6,12,24}}: meanAUC={m2['unseen_mean_auroc']:.4f} (>=0.90)  meanTail={m2['unseen_mean_tail_auroc']:.4f} (>=0.82)  "
            f"L=24 Top1={m2['unseen_L24_top1']:.2%} AUC={m2['unseen_L24_auroc']:.4f} Tail={m2['tail_auroc_L24']:.4f}"
        )
        for L in M3_ALL_LS:
            rL = m2["per_L"][str(L)]
            tg = "TRAIN " if L in M3_TRAIN_LS else "UNSEEN"
            print(
                f"      [{tg} L={L:2d}] Top1={rL['top1']:6.2%} (blind {rL['blind_top1']:5.2%}, -{rL['blind_drop_pp']:5.2f}pp)  "
                f"AUC={rL['auroc_all']:.4f} (sf={rL['auroc_same_first']:.4f} tail={rL['auroc_tail']:.4f} rnd={rL['auroc_rand']:.4f})"
            )
        print(
            f"    Mixed-24 (tau*={mx['tau_star_dev']:.3f}): CaseA valid={mx['case_a']['valid_pick_rate']:.2%} (>=50%, accLen={mx['case_a']['mean_accepted_span_len']:.2f}) | "
            f"CaseB rejC16={mx['case_b']['corrupt16_reject_rate']:.2%} (>=90%, validFB={mx['case_b']['valid_fallback_rate']:.2%}) | "
            f"CaseC NULL={mx['case_c']['null_rate']:.2%} (>=85%)  -> {'PASS' if v['M2_tail_and_mixed_wall'] else 'FAIL'}"
        )
        print(
            f"  [M3 ZeroShot ] HellaSwag: acc={hs['acc']:.2%} (>=36%, blind {hs['blind_acc']:.2%}, -{hs['blind_drop_pp']:.1f}pp >=7pp)  "
            f"NULL AUC(sum/max)={hs['null_auroc_sum']:.4f}/{hs['null_auroc_max']:.4f} (>=0.72)  order_diff={hs['order_invariance_max_diff']:.1e}"
        )
        print(
            f"                 ARC-Easy : acc={arc['acc']:.2%} (>=42%, blind {arc['blind_acc']:.2%}, -{arc['blind_drop_pp']:.1f}pp >=12pp)  "
            f"NULL AUC(sum/max)={arc['null_auroc_sum']:.4f}/{arc['null_auroc_max']:.4f}  order_diff={arc['order_invariance_max_diff']:.1e}  "
            f"-> {'PASS' if v['M3_zero_shot_transfer'] else 'FAIL'}"
        )

    if "M4_decision_gate" in verdicts:
        g = verdicts["M4_decision_gate"]
        print("\n" + "-" * 118)
        print(
            f"[M4 DECISION GATE] Tail(4,8,16,24): B1={g['b1_tail_mean_L4_8_16_24']:.4f} vs B2={g['b2_tail_mean_L4_8_16_24']:.4f} "
            f"(delta={g['delta_tail_pp_b2_minus_b1']:+.2f} pp) | "
            f"HellaSwag: B1={g['b1_hellaswag_top1']:.2%} vs B2={g['b2_hellaswag_top1']:.2%} "
            f"(delta={g['delta_hellaswag_pp_b2_minus_b1']:+.2f} pp) | B2 M1={g['b2_passes_m1']} "
            f"==> WINNER FOR 12a: {g['winner_for_12a']}"
        )
    print(f"\nSaved full Experiment 12b results to {out_path} ({results['eval_seconds']}s)")


if __name__ == "__main__":
    main()
