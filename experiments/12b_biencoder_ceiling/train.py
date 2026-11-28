#!/usr/bin/env python3
"""Train Arm B1 (b1_single_vec_optlora) or Arm B2 (b2_late_inter_s2) for Experiment 12b.

Warm-starts context trunk LoRA (r=16) + b(q_t) from hardened 11b P1 (seed 0), keeps exact
ChunkedS2BCELoss L_tok active throughout (total_loss = L_tok + 1.0 * L_opt), and trains the
upgraded Option-LoRA (layers 18..23) + bidirectional option block + B1/B2 scoring head on
3x denser unpadded wikitext-103 span menus (P=8 cuts/seq, 7 explicit + 9 free in-batch negs).

Usage:
  .venv/bin/python experiments/12b_biencoder_ceiling/train.py --arm b1_single_vec_optlora --name b1_single_vec_optlora --steps 3000
  .venv/bin/python experiments/12b_biencoder_ceiling/train.py --arm b2_late_inter_s2 --name b2_late_inter_s2 --steps 3000
"""
import argparse
import functools
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EXP11B_DIR = REPO_ROOT / "experiments" / "11b_pretrained_s2"
DATA_DIR_DEFAULT = EXP11B_DIR / "data"
P1_CKPT_DEFAULT = EXP11B_DIR / "runs" / "p1_s2_convert" / "model.pt"

sys.path.insert(0, str(HERE))
sys.path.insert(1, str(EXP11B_DIR))

from data import WikiSpanIndex, sample_valid_cuts_gpu  # noqa: E402
from model import BiEncoderCeilingS2LM, chunked_s2_bce_loss  # noqa: E402

print = functools.partial(print, flush=True)

TRAIN_SPAN_LS = (2, 4, 8, 16)
N_EXPLICIT_SAME = 3
N_EXPLICIT_TAIL = 3
N_INBATCH_RAND = 9


def get_git_info() -> dict:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip())
    except Exception:
        sha, dirty = "unknown", True
    return {"git_sha": sha, "git_dirty": dirty}


@torch.no_grad()
def eval_val_lm(
    model: BiEncoderCeilingS2LM,
    vchunks: torch.Tensor,
    device: torch.device,
    max_chunks: int | None = None,
    batch_size: int = 8,
    chunk_size: int = 128,
) -> dict:
    """Chunked wikitext-103 val eval returning S2 normalized NLL, softmax NLL, and E[sum p]."""
    model.eval()
    n_c = len(vchunks) if max_chunks is None else min(len(vchunks), max_chunks)
    w = model.w_vocab
    sm_nll_sum = 0.0
    norm_nll_sum = 0.0
    ps_sum = 0.0
    ps_sum2 = 0.0
    n_tok = 0

    with model.use_adapter_mode("ctx"):
        for s in range(0, n_c, batch_size):
            c = vchunks[s : s + batch_size].to(device, dtype=torch.long)
            x, y = c[:, :-1], c[:, 1:]
            q = model.hidden(x).reshape(-1, model.d)
            y_f = y.reshape(-1)
            b_f = model.context_bias(q).float()
            N_b = q.shape[0]
            for i in range(0, N_b, chunk_size):
                j = min(N_b, i + chunk_size)
                lg_raw = F.linear(q[i:j], w).float()
                yc = y_f[i:j]
                tgt_raw = lg_raw.gather(1, yc.unsqueeze(1)).squeeze(1)
                sm_nll_sum += (torch.logsumexp(lg_raw, dim=-1) - tgt_raw).double().sum().item()

                s_lg = lg_raw + b_f[i:j].unsqueeze(1)
                log_py = F.logsigmoid(s_lg.gather(1, yc.unsqueeze(1)).squeeze(1)).double()
                p_sum = torch.sigmoid(s_lg).double().sum(dim=-1)
                norm_nll_sum += (torch.log(p_sum + 1e-12) - log_py).sum().item()
                ps_sum += p_sum.sum().item()
                ps_sum2 += (p_sum ** 2).sum().item()
                n_tok += yc.numel()

    model.train()
    mean_ps = ps_sum / n_tok
    std_ps = math.sqrt(max(0.0, ps_sum2 / n_tok - mean_ps ** 2))
    return {
        "n_tok": n_tok,
        "softmax_nll": sm_nll_sum / n_tok,
        "norm_nll": norm_nll_sum / n_tok,
        "mean_prob_sum": mean_ps,
        "std_prob_sum": std_ps,
    }


def sample_inbatch_neg_indices(N: int, n_rand: int, device: torch.device, gen: torch.Generator) -> torch.Tensor:
    """For each cut i in 0..N-1, sample n_rand distinct cut indices j != i without replacement."""
    assert N > n_rand, f"Need N ({N}) > n_rand ({n_rand}) for in-batch negatives"
    # Draw N independent permutations of offsets 1..N-1 via argsort of uniform noise
    scores = torch.rand((N, N - 1), device=device, generator=gen)
    offsets = torch.argsort(scores, dim=-1)[:, :n_rand] + 1  # values in [1, N-1], distinct per row
    base = torch.arange(N, device=device).unsqueeze(1)
    return (base + offsets) % N  # (N, n_rand), guaranteed != i and distinct per row


def compute_12b_span_loss(
    model: BiEncoderCeilingS2LM,
    c: torch.Tensor,
    y: torch.Tensor,
    q: torch.Tensor,
    train_index: WikiSpanIndex,
    n_cuts: int,
    eos_id: int,
    gpu_rng: torch.Generator,
    check_alignment: bool = False,
    detach_q: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Compute 3x denser unpadded span BCE across L in {2, 4, 8, 16}:
      - 7 explicit spans/cut-length (1 true + 3 same-first + 3 right-prefix/wrong-tail)
      - 9 free in-batch random real negatives from distinct cuts of the same L
      - Exact-string deduplication against truth -> exact 1:15 prior.
    """
    B = c.shape[0]
    device = c.device
    t_pos = sample_valid_cuts_gpu(c, n_cuts, max(TRAIN_SPAN_LS), eos_id, gpu_rng)  # (B, P)
    N = B * n_cuts
    q_cut = q.gather(1, t_pos.unsqueeze(-1).expand(B, n_cuts, model.d)).reshape(N, model.d)
    if detach_q:
        q_cut = q_cut.detach()
    b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, n_cuts).reshape(N)
    t_flat = t_pos.reshape(N)
    y_cut = y[b_idx, t_flat]

    losses = []
    lg_stats = []
    valid_fracs = []
    total_opt_tokens = 0

    for L in TRAIN_SPAN_LS:
        off = torch.arange(1, L + 1, device=device).unsqueeze(0)
        true_L = c[b_idx.unsqueeze(1), t_flat.unsqueeze(1) + off]  # (N, L)
        if check_alignment:
            assert (true_L[:, 0] == y_cut).all().item(), f"First-token misalignment at L={L}!"

        # 7 explicit spans: [1 true, 3 same-first, 3 rp_wt] (n_rand=0 here!)
        exp_cands, _, _ = train_index.sample_train_menus_gpu(
            true_L, L, n_same=N_EXPLICIT_SAME, n_tail=N_EXPLICIT_TAIL, n_rand=0, gen=gpu_rng
        )  # (N, 7, L)
        K_exp = exp_cands.shape[1]
        assert K_exp == 7
        total_opt_tokens += N * K_exp * L

        # Encode all unique explicit spans unpadded (exact length L -> zero padding waste, bitwise identical math)
        flat_exp = exp_cands.reshape(N * K_exp, L)
        uniq_exp, inv_exp = torch.unique(flat_exp, dim=0, return_inverse=True)
        uniq_rep = model.encode_options(uniq_exp, opt_mask=None)
        exp_rep_flat = uniq_rep[inv_exp]
        if model.arm == "b1_single_vec_optlora":
            exp_rep = exp_rep_flat.view(N, K_exp, model.d)
            # 9 free in-batch random real negatives from other cuts' true spans (slot 0)
            neg_idx = sample_inbatch_neg_indices(N, N_INBATCH_RAND, device, gpu_rng)  # (N, 9)
            inbatch_rep = exp_rep[neg_idx, 0]  # (N, 9, d)
            all_rep = torch.cat([exp_rep, inbatch_rep], dim=1)  # (N, 16, d)
        else:
            d_k = model.opt_head.d_k
            exp_rep = exp_rep_flat.view(N, K_exp, L, d_k)
            neg_idx = sample_inbatch_neg_indices(N, N_INBATCH_RAND, device, gpu_rng)  # (N, 9)
            inbatch_rep = exp_rep[neg_idx, 0]  # (N, 9, L, d_k)
            all_rep = torch.cat([exp_rep, inbatch_rep], dim=1)  # (N, 16, L, d_k)

        inbatch_toks = true_L[neg_idx]  # (N, 9, L)
        all_toks = torch.cat([exp_cands, inbatch_toks], dim=1)  # (N, 16, L)
        K_tot = all_toks.shape[1]
        assert K_tot == 16

        labels = torch.zeros((N, K_tot), dtype=torch.float32, device=device)
        labels[:, 0] = 1.0
        same_as_truth = (all_toks[:, 1:, :] == true_L.unsqueeze(1)).all(dim=-1)
        vmask = torch.ones((N, K_tot), dtype=torch.bool, device=device)
        vmask[:, 1:] = ~same_as_truth

        lg = model.score_options(q_cut, all_rep, opt_mask=None)  # (N, 16) float32
        bce = F.binary_cross_entropy_with_logits(lg, labels, reduction="none")
        v_f = vmask.float()
        losses.append((bce * v_f).sum() / v_f.sum().clamp(min=1.0))

        if check_alignment:
            lg_stats.append(lg.detach())
            valid_fracs.append(v_f.mean().item())

    l_opt = sum(losses) / len(losses)
    info = {"total_opt_tokens_per_micro": total_opt_tokens}
    if check_alignment:
        info["opt_logit_std"] = float(torch.cat(lg_stats, dim=0).std().item())
        info["opt_logit_mean"] = float(torch.cat(lg_stats, dim=0).mean().item())
        info["valid_opt_frac"] = float(np.mean(valid_fracs))
    return l_opt, info


def run_step0_assertions(
    model: BiEncoderCeilingS2LM,
    train_chunks: torch.Tensor,
    val_chunks: torch.Tensor,
    train_index: WikiSpanIndex,
    args,
    eos_id: int,
    device: torch.device,
) -> dict:
    """Run all mandatory step-0 assertions BEFORE step 1:
      1. Exact P1 warm-start parity on full wikitext-103 val (~2.726 NLL, ~0.998 sum_p).
      2. Exact gradient isolation:
         - L_tok.backward(): max |grad W_vocab| == 0, max |grad opt_lora| == 0, max |grad opt_head| == 0.
         - L_opt(q_cut.detach()).backward(): max |grad W_vocab| == 0, max |grad layers 0..17| == 0,
           max |grad ctx_lora| == 0, max |grad opt_lora| > 0.
      3. Padded vs unpadded exactness (and B2 length-invariant c_veto < 1e-4 under padding).
      4. Step-0 logit std balanced within [0.5x, 2.0x] of static token logits.
    """
    info = {}

    # 1) Full val parity check against hardened P1 (2.7257 NLL, 0.9976 sum_p)
    t_v = time.time()
    step0_val = eval_val_lm(model, val_chunks, device, max_chunks=None, batch_size=8, chunk_size=args.chunk_size)
    print(
        f"[STEP-0 P1 WARM-START FULL VAL] ({step0_val['n_tok']:,} pos in {time.time() - t_v:.1f}s) "
        f"norm_NLL={step0_val['norm_nll']:.4f} (P1 ref 2.7257)  softmax_NLL={step0_val['softmax_nll']:.4f}  "
        f"E[sum p]={step0_val['mean_prob_sum']:.4f}±{step0_val['std_prob_sum']:.4f} (P1 ref 0.9976)"
    )
    assert abs(step0_val["norm_nll"] - 2.7257) < 0.005, f"P1 warm-start NLL mismatch: {step0_val['norm_nll']:.4f}"
    assert abs(step0_val["mean_prob_sum"] - 0.9976) < 0.005, f"P1 warm-start sum_p mismatch: {step0_val['mean_prob_sum']:.4f}"
    info["step0_val"] = step0_val

    # 2) Padding exactness & B2 length-invariant c_veto exactness
    model.eval()
    with torch.no_grad():
        s4 = torch.tensor([[100, 200, 300, 400], [50, 150, 250, 350]], dtype=torch.long, device=device)
        s8 = torch.full((2, 8), eos_id, dtype=torch.long, device=device)
        s8[:, :4] = s4
        m8 = torch.zeros((2, 8), dtype=torch.bool, device=device)
        m8[:, :4] = True

        # Pure float32 BidirectionalOptionHead + scoring head padding invariance (< 1e-5!)
        g_pad = torch.Generator(device=device).manual_seed(123)
        h_unp = torch.randn((2, 4, model.d), device=device, dtype=torch.float32, generator=g_pad)
        h_pad = torch.randn((2, 8, model.d), device=device, dtype=torch.float32, generator=g_pad) * 50.0  # garbage in pad!
        h_pad[:, :4] = h_unp
        bi_unp = model.opt_bi(h_unp, mask=None)
        bi_pad = model.opt_bi(h_pad, mask=m8)
        bi_pad_diff = float((bi_unp - bi_pad[:, :4]).abs().max().item())
        bi_pad_zero = float(bi_pad[:, 4:].abs().max().item())
        assert bi_pad_diff < 1e-4, f"BidirectionalOptionHead padding mismatch: {bi_pad_diff:.2e}"
        assert bi_pad_zero == 0.0, f"BidirectionalOptionHead pad slots non-zero: {bi_pad_zero:.2e}"

        rep_unp = model.opt_head.encode_option_rep(bi_unp, mask=None)
        rep_pad = model.opt_head.encode_option_rep(bi_pad, mask=m8)
        q_dummy = torch.randn((2, model.d), device=device, dtype=torch.float32, generator=g_pad)

        if model.arm == "b2_late_inter_s2":
            q_multi = model.opt_head.encode_context_queries(q_dummy, model.opt_bi.h_mean, model.opt_bi.h_std)
            s_unp, cov_u, end_u, veto_u = model.opt_head.score_components(q_multi, rep_unp.unsqueeze(1), opt_mask=None)
            s_pad, cov_p, end_p, veto_p = model.opt_head.score_components(q_multi, rep_pad.unsqueeze(1), opt_mask=m8.unsqueeze(1))
            veto_pad_diff = float((veto_u - veto_p).abs().max().item())
            score_pad_diff = float((s_unp - s_pad).abs().max().item())

            # Verify exact length-invariance of c_veto on constant-endorsement tensors across L in {2,4,8,16,24}
            const_diffs = []
            for L_test in (2, 4, 8, 16, 24):
                k_const = q_multi[:, :1].expand(2, L_test, 128).unsqueeze(1)  # identical token keys -> constant u_i
                _, _, c_end_c, c_veto_c = model.opt_head.score_components(q_multi, k_const, opt_mask=None)
                const_diffs.append(float((c_end_c - c_veto_c).abs().max().item()))
            len_inv_diff = max(const_diffs)
            assert veto_pad_diff < 1e-4, f"B2 c_veto padding diff >= 1e-4: {veto_pad_diff:.2e}"
            assert score_pad_diff < 1e-4, f"B2 score padding diff >= 1e-4: {score_pad_diff:.2e}"
            assert len_inv_diff < 1e-5, f"B2 c_veto not length-invariant: {len_inv_diff:.2e}"
            info["b2_veto_pad_diff"] = veto_pad_diff
            info["b2_score_pad_diff"] = score_pad_diff
            info["b2_c_veto_len_inv_diff"] = len_inv_diff
        else:
            s_unp = model.score_options(q_dummy, rep_unp.unsqueeze(1), opt_mask=None)
            s_pad = model.score_options(q_dummy, rep_pad.unsqueeze(1), opt_mask=m8.unsqueeze(1))
            score_pad_diff = float((s_unp - s_pad).abs().max().item())
            assert score_pad_diff < 1e-4, f"B1 score padding diff >= 1e-4: {score_pad_diff:.2e}"
            info["b1_score_pad_diff"] = score_pad_diff

        # End-to-end (BF16 backbone + fp32 head) padded vs unpadded check
        e_unp = model.encode_options(s4, opt_mask=None)
        e_pad = model.encode_options(s8, opt_mask=m8)
        e2e_score_u = model.score_options(q_dummy, e_unp.unsqueeze(1), opt_mask=None)
        e2e_score_p = model.score_options(q_dummy, e_pad.unsqueeze(1), opt_mask=m8.unsqueeze(1))
        e2e_pad_diff = float((e2e_score_u - e2e_score_p).abs().max().item())
        info["bi_pad_diff"] = bi_pad_diff
        info["e2e_bf16_pad_diff"] = e2e_pad_diff
        print(
            f"[STEP-0 PAD CHECK] fp32_bi_diff={bi_pad_diff:.2e}  fp32_score_diff={score_pad_diff:.2e}  "
            f"e2e_bf16_score_diff={e2e_pad_diff:.2e}"
            + (f"  b2_veto_pad_diff={veto_pad_diff:.2e}  b2_len_inv_diff={len_inv_diff:.2e}" if model.arm == "b2_late_inter_s2" else "")
        )
        assert e2e_pad_diff < 2e-2, f"End-to-end BF16 pad diff unexpectedly high: {e2e_pad_diff:.2e}"

        # 3) Step-0 logit std check (tok vs opt)
        c_chk = train_chunks[: args.micro_batch].to(device, dtype=torch.long)
        with model.use_adapter_mode("ctx"):
            q_chk = model.hidden(c_chk[:, :-1])
        tok_lg_std = float(F.linear(q_chk.reshape(-1, model.d)[:128], model.w_vocab).float().std().item())
        probe_rng = torch.Generator(device=device).manual_seed(args.seed + 7000)
        l_opt0, oinfo = compute_12b_span_loss(
            model, c_chk, c_chk[:, 1:], q_chk, train_index, args.cuts, eos_id, probe_rng, check_alignment=True
        )
        opt_lg_std = oinfo["opt_logit_std"]
        std_ratio = opt_lg_std / max(tok_lg_std, 1e-8)
        info.update({
            "step0_l_opt": float(l_opt0.item()),
            "step0_tok_logit_std": tok_lg_std,
            "step0_opt_logit_std": opt_lg_std,
            "step0_opt_logit_mean": oinfo["opt_logit_mean"],
            "step0_std_ratio": std_ratio,
            "step0_valid_opt_frac": oinfo["valid_opt_frac"],
            "opt_tokens_per_micro": oinfo["total_opt_tokens_per_micro"],
        })
        print(
            f"[STEP-0 LOGIT CHECK] L_opt={l_opt0.item():.4f}  valid_frac={oinfo['valid_opt_frac']:.4f}  "
            f"opt_tok/micro={oinfo['total_opt_tokens_per_micro']}  "
            f"std(opt/tok)={opt_lg_std:.4f}/{tok_lg_std:.4f}={std_ratio:.3f}x (in [0.5, 2.0])"
        )
        assert 0.5 <= std_ratio <= 2.0, f"Step-0 opt/tok logit std ratio {std_ratio:.3f} outside [0.5, 2.0]!"

    # 4) Exact Gradient Isolation Verification (training mode, with Option-LoRA grad checkpointing active!)
    model.train()
    model.zero_grad(set_to_none=True)
    c_g = train_chunks[: args.micro_batch].to(device, dtype=torch.long)
    x_g, y_g = c_g[:, :-1], c_g[:, 1:]

    def max_grad_by_pred(pred) -> float:
        mx = 0.0
        for n, p in model.named_parameters():
            if pred(n) and p.grad is not None:
                mx = max(mx, float(p.grad.detach().abs().max().item()))
        return mx

    # 4a) Context pass L_tok ONLY -> Option-LoRA & opt_head & W_vocab must get EXACT 0.0 gradient
    with model.use_adapter_mode("ctx"):
        q_g = model.hidden(x_g)
        b_g = model.context_bias(q_g)
        l_tok_g = chunked_s2_bce_loss(q_g, b_g, y_g, model.w_vocab, chunk_size=args.chunk_size)
    l_tok_g.backward()

    g_wvocab_tok = max_grad_by_pred(lambda n: "lm_head" in n or "embed_tokens" in n)
    g_optlora_tok = max_grad_by_pred(lambda n: "opt_lora_" in n)
    g_opthead_tok = max_grad_by_pred(lambda n: n.startswith("opt_bi.") or n.startswith("opt_head."))
    g_ctxlora_tok = max_grad_by_pred(lambda n: n.endswith(".lora_A") or n.endswith(".lora_B"))
    assert g_wvocab_tok == 0.0, f"W_vocab received grad in L_tok: {g_wvocab_tok}"
    assert g_optlora_tok == 0.0, f"Option-LoRA received grad in L_tok: {g_optlora_tok}"
    assert g_opthead_tok == 0.0, f"Option head received grad in L_tok: {g_opthead_tok}"
    assert g_ctxlora_tok > 0.0, "Context-LoRA received 0 grad in L_tok!"

    # 4b) Option pass L_opt with q_cut detached -> layers 0..17 & ctx-LoRA & W_vocab must get EXACT 0.0 gradient
    model.zero_grad(set_to_none=True)
    g_rng = torch.Generator(device=device).manual_seed(args.seed + 7001)
    l_opt_g, _ = compute_12b_span_loss(
        model, c_g, y_g, q_g.detach(), train_index, args.cuts, eos_id, g_rng, check_alignment=True, detach_q=True
    )
    l_opt_g.backward()

    g_wvocab_opt = max_grad_by_pred(lambda n: "lm_head" in n or "embed_tokens" in n)
    g_low18_opt = max_grad_by_pred(lambda n: any(f".layers.{k}." in n for k in range(model.opt_split_layer)))
    g_ctxlora_opt = max_grad_by_pred(lambda n: n.endswith(".lora_A") or n.endswith(".lora_B"))
    g_optlora_opt = max_grad_by_pred(lambda n: "opt_lora_" in n)
    g_opthead_opt = max_grad_by_pred(lambda n: n.startswith("opt_bi.") or n.startswith("opt_head."))
    assert g_wvocab_opt == 0.0, f"W_vocab received grad in L_opt: {g_wvocab_opt}"
    assert g_low18_opt == 0.0, f"Layers 0..17 received grad in L_opt: {g_low18_opt}"
    assert g_ctxlora_opt == 0.0, f"Context-LoRA received grad in detached-q L_opt: {g_ctxlora_opt}"
    assert g_optlora_opt > 0.0, "Option-LoRA received 0 grad in L_opt!"
    assert g_opthead_opt > 0.0, "Option head received 0 grad in L_opt!"
    model.zero_grad(set_to_none=True)

    info["grad_isolation"] = {
        "tok_pass_max_grad_wvocab": g_wvocab_tok,
        "tok_pass_max_grad_opt_lora": g_optlora_tok,
        "tok_pass_max_grad_ctx_lora": g_ctxlora_tok,
        "opt_pass_max_grad_wvocab": g_wvocab_opt,
        "opt_pass_max_grad_layers_0_17": g_low18_opt,
        "opt_pass_max_grad_ctx_lora": g_ctxlora_opt,
        "opt_pass_max_grad_opt_lora": g_optlora_opt,
        "opt_pass_max_grad_opt_head": g_opthead_opt,
    }
    print(
        f"[STEP-0 GRAD ISOLATION] PASS | L_tok: W_vocab={g_wvocab_tok:.1e} opt_lora={g_optlora_tok:.1e} ctx_lora={g_ctxlora_tok:.2e} | "
        f"L_opt(det q): W_vocab={g_wvocab_opt:.1e} L0..17={g_low18_opt:.1e} ctx_lora={g_ctxlora_opt:.1e} opt_lora={g_optlora_opt:.2e}"
    )
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["b1_single_vec_optlora", "b2_late_inter_s2"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--data-dir", default=str(DATA_DIR_DEFAULT))
    ap.add_argument("--p1-ckpt", default=str(P1_CKPT_DEFAULT))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--cuts", type=int, default=8)
    ap.add_argument("--opt-weight", type=float, default=1.0)
    ap.add_argument("--trunk-lr", type=float, default=5e-5)
    ap.add_argument("--opt-lr", type=float, default=1.5e-4)
    ap.add_argument("--scalar-lr", type=float, default=5e-3)
    ap.add_argument("--b2-init-alpha", type=float, default=1.5)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--chunk-size", type=int, default=128)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--resume", action="store_true", help="Resume from runs/<name>/ckpt_resume.pt if present")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    git_info = get_git_info()
    data_dir = Path(args.data_dir)
    meta = json.loads((data_dir / "meta.json").read_text())
    eos_id = int(meta["eos_token_id"])
    V_model = int(meta["vocab_size_model"])

    z = np.load(data_dir / "wikitext103_qwen25.npz")
    train_chunks_np = z["train_chunks"].astype(np.int32)
    val_chunks_np = z["val_chunks"].astype(np.int32)
    train_chunks = torch.from_numpy(train_chunks_np)
    val_chunks = torch.from_numpy(val_chunks_np)

    t_idx = time.time()
    train_index = WikiSpanIndex(
        train_chunks_np, V_model, max_len=16, cap_per_tok=256, rand_pool_size=400_000,
        eos_id=eos_id, seed=1234, device=device,
    )
    print(f"Built wikitext-103 train span index in {time.time() - t_idx:.2f}s: {train_index.stats_str()}")

    # Deterministic init (identical Option-LoRA & E_opt bidir init across B1 and B2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = BiEncoderCeilingS2LM(
        model_id=args.model,
        arm=args.arm,
        opt_split_layer=18,
        ctx_lora_r=16,
        ctx_lora_alpha=32.0,
        opt_lora_r=8,
        opt_lora_alpha=16.0,
        lora_dropout=0.05,
        head_dropout=0.1,
        b2_init_alpha=args.b2_init_alpha,
        opt_grad_ckpt=True,
        device=device,
    )

    n_loaded = model.load_p1_warmstart(args.p1_ckpt)
    h_stats = model.calibrate_frozen_h_stats(train_chunks, device, n_batches=128, batch_size=4, seed=42)
    opt_groups, pcounts = model.optimizer_param_groups(
        trunk_lr=args.trunk_lr, opt_lr=args.opt_lr, scalar_lr=args.scalar_lr
    )
    all_trainable = [p for g in opt_groups for p in g["params"]]
    print(
        f"arm={args.arm}  name={args.name}  git={git_info['git_sha'][:7]}  "
        f"warmstart={n_loaded} P1 keys  h_std(min/med/max)={h_stats['h_std_min']:.3f}/{h_stats['h_std_median']:.3f}/{h_stats['h_std_max']:.1f}"
    )
    print(
        f"  base={pcounts['total_base']/1e6:.2f}M (frozen)  trainable={pcounts['total_trainable']/1e6:.3f}M "
        f"(ctx_lora={pcounts['ctx_lora']/1e6:.3f}M + b_head={pcounts['b_head']} @ {args.trunk_lr:.1e} | "
        f"opt_lora={pcounts['opt_lora']/1e6:.3f}M + opt_bi={pcounts['opt_bi']/1e6:.3f}M + "
        f"opt_head={pcounts['opt_head']/1e6:.3f}M @ {args.opt_lr:.1e}; "
        f"wd0.01={pcounts['decay_params']/1e6:.3f}M, wd0.0={pcounts['nodecay_params']/1e3:.2f}k)"
    )

    step0_info = run_step0_assertions(model, train_chunks, val_chunks, train_index, args, eos_id, device)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    warmup_steps = max(1, int(round(args.steps * args.warmup_frac)))
    opt = torch.optim.AdamW(opt_groups, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warmup_steps)
        * 0.5
        * (1.0 + math.cos(math.pi * min(1.0, s / max(1, args.steps)))),
    )

    data_rng = torch.Generator().manual_seed(args.seed + 100)
    gpu_rng = torch.Generator(device=device).manual_seed(args.seed + 7000)

    run_dir = HERE / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    resume_path = run_dir / "ckpt_resume.pt"
    history = [{"step": 0, **step0_info["step0_val"]}]
    start_step = 0
    elapsed_prior = 0.0

    if args.resume and resume_path.exists():
        rck = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(rck["trainable_state"])
        opt.load_state_dict(rck["opt_state"])
        sched.load_state_dict(rck["sched_state"])
        data_rng.set_state(rck["data_rng_state"])
        gpu_rng.set_state(rck["gpu_rng_state"].to(device) if device.type == "cuda" else rck["gpu_rng_state"])
        history = rck["history"]
        start_step = int(rck["next_step"])
        elapsed_prior = float(rck["elapsed_s"])
        print(f"[RESUME] Loaded {resume_path} at step {start_step}/{args.steps} (prior {elapsed_prior:.1f}s)")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()

    for step in range(start_step, args.steps):
        opt.zero_grad(set_to_none=True)
        tok_loss_acc = 0.0
        opt_loss_acc = 0.0

        for micro in range(args.grad_accum):
            idx = torch.randint(0, len(train_chunks), (args.micro_batch,), generator=data_rng)
            c = train_chunks[idx].to(device, dtype=torch.long, non_blocking=True)
            x, y = c[:, :-1], c[:, 1:]

            with model.use_adapter_mode("ctx"):
                q = model.hidden(x)
                b_q = model.context_bias(q)
                l_tok = chunked_s2_bce_loss(q, b_q, y, model.w_vocab, chunk_size=args.chunk_size)

            l_opt, _ = compute_12b_span_loss(
                model, c, y, q, train_index, args.cuts, eos_id, gpu_rng,
                check_alignment=(step < 3 and micro == 0),
            )
            loss = l_tok + args.opt_weight * l_opt
            tok_loss_acc += float(l_tok.item()) / args.grad_accum
            opt_loss_acc += float(l_opt.item()) / args.grad_accum
            assert torch.isfinite(loss), f"Non-finite loss at step {step} micro {micro}: {loss.item()}"
            (loss / args.grad_accum).backward()

        assert model.w_vocab.grad is None, "Frozen W_vocab received a gradient!"
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt.step()
        sched.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            el = time.time() - t0
            vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
            if args.arm == "b2_late_inter_s2":
                sc_s = (
                    f"  a=({model.opt_head.alpha_q.item():.2f},{model.opt_head.alpha_k.item():.2f},"
                    f"{model.opt_head.alpha_min.item():.2f})  b_opt {model.opt_head.b_opt.item():.3f}"
                )
            else:
                sc_s = f"  b_opt {model.opt_head.b_opt.item():.3f}"
            print(
                f"step {step:>5}/{args.steps}  tok {tok_loss_acc:.4f}  opt {opt_loss_acc:.4f}{sc_s}  "
                f"lr({sched.get_last_lr()[0]:.1e}/{sched.get_last_lr()[-1]:.1e})  vram {vram_mb:.0f}MiB  ({el:.0f}s)"
            )

        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            ev = eval_val_lm(model, val_chunks, device, max_chunks=256, batch_size=8, chunk_size=args.chunk_size)
            ev["step"] = step + 1
            ev["elapsed_s"] = round(elapsed_prior + (time.time() - t0), 1)
            history.append(ev)
            print(
                f"  [VAL256 step {step + 1}] norm_nll={ev['norm_nll']:.4f} (sm={ev['softmax_nll']:.4f})  "
                f"sum_p={ev['mean_prob_sum']:.4f}±{ev['std_prob_sum']:.4f}"
            )
            if step + 1 < args.steps:
                torch.save(
                    {
                        "next_step": step + 1,
                        "elapsed_s": elapsed_prior + (time.time() - t0),
                        "trainable_state": model.trainable_state_dict(),
                        "opt_state": opt.state_dict(),
                        "sched_state": sched.state_dict(),
                        "data_rng_state": data_rng.get_state(),
                        "gpu_rng_state": gpu_rng.get_state().cpu(),
                        "history": history,
                    },
                    resume_path,
                )
            if device.type == "cuda":
                torch.cuda.empty_cache()

    total_s = elapsed_prior + (time.time() - t0)
    peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    assert peak_mem_mb <= 7680.0, f"Peak VRAM {peak_mem_mb:.0f} MiB exceeded 7.5 GiB ceiling!"
    if resume_path.exists():
        resume_path.unlink()

    learned_scalars = {
        "b0": float(model.b_head.bias.item()),
        "wb_l2_norm": float(model.b_head.weight.detach().float().norm().item()),
        "b_opt": float(model.opt_head.b_opt.item()),
    }
    if args.arm == "b1_single_vec_optlora":
        learned_scalars["out_gain_rms"] = float(model.opt_head.out_gain.detach().float().pow(2).mean().sqrt().item())
    else:
        learned_scalars["alpha_q"] = float(model.opt_head.alpha_q.item())
        learned_scalars["alpha_k"] = float(model.opt_head.alpha_k.item())
        learned_scalars["alpha_min"] = float(model.opt_head.alpha_min.item())

    ckpt = {
        "trainable_state": model.trainable_state_dict(),
        "arm": args.arm,
        "git_info": git_info,
        "args": vars(args),
        "param_counts": pcounts,
        "h_stats": h_stats,
        "step0_info": step0_info,
        "learned_scalars": learned_scalars,
        "history": history,
        "train_seconds": total_s,
        "peak_vram_mb": peak_mem_mb,
    }
    torch.save(ckpt, run_dir / "model.pt")
    summary = {k: v for k, v in ckpt.items() if k != "trainable_state"}
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"Done {args.name} in {total_s:.1f}s (peak VRAM {peak_mem_mb:.0f} MiB, scalars={learned_scalars}). "
        f"Saved {run_dir / 'model.pt'}"
    )


if __name__ == "__main__":
    main()
