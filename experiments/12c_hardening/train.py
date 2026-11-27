#!/usr/bin/env python3
"""Train C0 (matched Softmax LoRA), multi-seed P1 (S2), or C1 (DVAGEN-style joint Softmax) for Experiment 12c.

Usage:
  .venv/bin/python experiments/12c_hardening/train.py --arm c0_softmax_lora --name c0_softmax_lora --seed 0 --steps 2000
  .venv/bin/python experiments/12c_hardening/train.py --arm p1_s2_convert   --name p1_s2_seed101   --seed 101 --steps 2000
  .venv/bin/python experiments/12c_hardening/train.py --arm p1_s2_convert   --name p1_s2_seed202   --seed 202 --steps 2000
  .venv/bin/python experiments/12c_hardening/train.py --arm c1_dva_softmax  --name c1_dva_softmax  --seed 0 --steps 2000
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
EXP11B_DIR = HERE.parent / "11b_pretrained_s2"
DATA_DIR_11B = EXP11B_DIR / "data"


def _load_mod(alias: str, path: Path):
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_m11 = _load_mod("exp11b_model_for_12c", EXP11B_DIR / "model.py")
_d11 = _load_mod("exp11b_data_for_12c", EXP11B_DIR / "data.py")
_t11 = _load_mod("exp11b_train_for_12c", EXP11B_DIR / "train.py")

PretrainedS2LM = _m11.PretrainedS2LM
chunked_s2_bce_loss = _m11.chunked_s2_bce_loss
WikiSpanIndex = _d11.WikiSpanIndex
verify_chunked_bce_exactness = _t11.verify_chunked_bce_exactness

print = functools.partial(print, flush=True)

TRAIN_SPAN_LS = (2, 4, 8, 16)


class ChunkedSoftmaxCELoss(torch.autograd.Function):
    """Exact chunked float32 standard Softmax Cross-Entropy for large V (151,936) with frozen W_vocab."""

    @staticmethod
    def forward(ctx, q: torch.Tensor, y: torch.Tensor, w_vocab: torch.Tensor, chunk_size: int, reduction: str):
        N = q.shape[0]
        w_dtype = w_vocab.dtype
        loss_sum = torch.zeros((), dtype=torch.float64, device=q.device)
        for i in range(0, N, chunk_size):
            j = min(N, i + chunk_size)
            qc = q[i:j].to(w_dtype)
            yc = y[i:j]
            lg = F.linear(qc, w_vocab).float()  # (C, V) float32
            tgt = lg.gather(1, yc.unsqueeze(1)).squeeze(1)
            loss_sum = loss_sum + (torch.logsumexp(lg, dim=-1) - tgt).double().sum()
        ctx.save_for_backward(q, y, w_vocab)
        ctx.chunk_size = chunk_size
        ctx.reduction = reduction
        if reduction == "mean":
            return (loss_sum / max(1, N)).float()
        return loss_sum.float()

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, y, w_vocab = ctx.saved_tensors
        N = q.shape[0]
        w_dtype = w_vocab.dtype
        scale = float(grad_out.item()) / (float(N) if ctx.reduction == "mean" else 1.0)
        grad_q = torch.empty_like(q)
        for i in range(0, N, ctx.chunk_size):
            j = min(N, i + ctx.chunk_size)
            C = j - i
            qc = q[i:j].to(w_dtype)
            yc = y[i:j]
            lg = F.linear(qc, w_vocab).float()
            p = F.softmax(lg, dim=-1)
            p.scatter_add_(1, yc.unsqueeze(1), torch.full((C, 1), -1.0, device=p.device, dtype=p.dtype))
            gq_c = torch.matmul(p.to(w_dtype), w_vocab).float() * scale
            grad_q[i:j] = gq_c.to(q.dtype)
        return grad_q, None, None, None, None


def chunked_softmax_ce_loss(
    q: torch.Tensor,
    y: torch.Tensor,
    w_vocab: torch.Tensor,
    chunk_size: int = 128,
    reduction: str = "mean",
) -> torch.Tensor:
    d = q.shape[-1]
    return ChunkedSoftmaxCELoss.apply(q.reshape(-1, d), y.reshape(-1), w_vocab, chunk_size, reduction)


def verify_chunked_softmax_ce_exactness(model: PretrainedS2LM, device: torch.device):
    """Assert ChunkedSoftmaxCELoss forward (<1e-5) and grad_q match unchunked F.cross_entropy."""
    N = 12
    g = torch.Generator(device=device).manual_seed(11)
    q0 = torch.randn((N, model.d), device=device, dtype=torch.bfloat16, generator=g)
    y0 = torch.randint(0, model.vocab_size, (N,), device=device, generator=g)
    w = model.w_vocab

    q_ref = q0.clone().detach().requires_grad_(True)
    lg_ref = F.linear(q_ref, w).float()
    loss_ref = F.cross_entropy(lg_ref, y0, reduction="mean")
    loss_ref.backward()

    q_chk = q0.clone().detach().requires_grad_(True)
    loss_chk = chunked_softmax_ce_loss(q_chk, y0, w, chunk_size=4, reduction="mean")
    loss_chk.backward()

    diff_loss = abs(float(loss_ref.item()) - float(loss_chk.item()))
    diff_gq = float((q_ref.grad.float() - q_chk.grad.float()).abs().max().item())
    print(f"[CHECK ChunkedSoftmaxCE] loss_diff={diff_loss:.2e} (<1e-5)  grad_q_diff={diff_gq:.2e}")
    assert diff_loss < 1e-5, f"Chunked Softmax CE loss diff too large: {diff_loss}"
    assert diff_gq < 5e-3, f"Chunked Softmax CE grad_q diff too large: {diff_gq}"


def verify_chunked_joint_softmax_exactness(model: PretrainedS2LM, device: torch.device):
    """Assert chunked V U M_16 logsumexp joint CE matches full unchunked F.cross_entropy to <1e-5."""
    N_cut = 8
    V = model.vocab_size
    g = torch.Generator(device=device).manual_seed(13)
    q_c = torch.randn((N_cut, model.d), device=device, dtype=torch.bfloat16, generator=g)
    dyn_lg = torch.randn((N_cut, 16), device=device, dtype=torch.float32, generator=g)
    dyn_lg[:, 5] = float("-inf")  # test masked collision slot
    w = model.w_vocab

    # Full unchunked reference
    v_lg_full = F.linear(q_c, w).float()
    joint_full = torch.cat([v_lg_full, dyn_lg], dim=-1)
    tgt = torch.full((N_cut,), V, dtype=torch.long, device=device)
    loss_full = F.cross_entropy(joint_full, tgt, reduction="mean").item()

    # Chunked vocab logsumexp combined with dynamic logsumexp
    lse_v = torch.empty((N_cut,), dtype=torch.float32, device=device)
    for i in range(0, N_cut, 4):
        j = min(N_cut, i + 4)
        lse_v[i:j] = torch.logsumexp(F.linear(q_c[i:j], w).float(), dim=-1)
    lse_d = torch.logsumexp(dyn_lg, dim=-1)
    loss_chunked = (torch.logaddexp(lse_v, lse_d) - dyn_lg[:, 0]).mean().item()

    diff = abs(loss_full - loss_chunked)
    print(f"[CHECK JointSoftmax V U M_16] loss_diff={diff:.2e} (<1e-5)")
    assert diff < 1e-5, f"Joint softmax logsumexp diff too large: {diff}"


def sample_nonoverlapping_cuts_gpu(
    c_batch: torch.Tensor,
    eos_id: int,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample P=4 strictly non-overlapping cuts spaced >= 16 tokens apart per sequence (T=256),
    and assign a random permutation of L in {2, 4, 8, 16} to the 4 cuts per sequence.

    Windows: [1, 45], [61, 105], [121, 165], [181, 225] -> adjacent cuts are guaranteed >= 16 apart
    and max cut + 16 <= 241 < 256.
    """
    B, Tp1 = c_batch.shape
    T = Tp1 - 1
    assert T >= 256
    device = c_batch.device
    toks = c_batch[:, 1:]  # (B, T)
    bad = toks == eos_id
    bad_cs = torch.zeros((B, T + 1), dtype=torch.int32, device=device)
    torch.cumsum(bad, dim=1, out=bad_cs[:, 1:])

    windows = ((1, 45), (61, 105), (121, 165), (181, 225))
    cuts = torch.empty((B, 4), dtype=torch.long, device=device)
    for wi, (lo, hi) in enumerate(windows):
        # Query t in [lo, hi] predicts span toks[:, t : t + 16]
        span_bad = bad_cs[:, lo + 16 : hi + 17] - bad_cs[:, lo : hi + 1]  # (B, hi - lo + 1)
        valid = span_bad == 0
        has_valid = valid.any(dim=1, keepdim=True)
        weights = torch.where(has_valid, valid.float(), torch.ones_like(valid, dtype=torch.float32))
        rel = torch.multinomial(weights, 1, generator=gen).squeeze(1)
        cuts[:, wi] = lo + rel

    # Verify strict >= 16 spacing
    assert (cuts[:, 1:] - cuts[:, :-1] >= 16).all().item(), "Non-overlapping spacing violated!"

    # Random permutation of (2, 4, 8, 16) per sequence
    ls_base = torch.tensor(TRAIN_SPAN_LS, dtype=torch.long, device=device)
    scores = torch.rand((B, 4), device=device, generator=gen)
    perm = scores.argsort(dim=1)
    cut_lens = ls_base[perm]  # (B, 4), each row has exactly one 2, 4, 8, 16
    return cuts, cut_lens


def compute_c1_joint_loss(
    model: PretrainedS2LM,
    c: torch.Tensor,
    y: torch.Tensor,
    q: torch.Tensor,
    train_index: WikiSpanIndex,
    eos_id: int,
    chunk_size: int,
    gpu_rng: torch.Generator,
    check_alignment: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Exact DVAGEN-style joint Softmax CE:
      - Non-cut positions (1,008 / 1,024 = 98.4%): full W_vocab Softmax CE.
      - 16 non-overlapping cut positions (1.56%): exact joint Softmax CE over [W_vocab; E_cand]
        (151,936 + 16 logits) with the single true span as atomic target.
    """
    B, T, d = q.shape
    V = model.vocab_size
    device = c.device

    cuts, cut_lens = sample_nonoverlapping_cuts_gpu(c, eos_id, gpu_rng)  # (B, 4), (B, 4)

    # 1) Non-cut mask over (B, T)
    is_cut = torch.zeros((B, T), dtype=torch.bool, device=device)
    is_cut.scatter_(1, cuts, True)
    noncut_mask = ~is_cut
    q_noncut = q[noncut_mask]  # (B*T - 4*B, d)
    y_noncut = y[noncut_mask]
    l_noncut_sum = chunked_softmax_ce_loss(q_noncut, y_noncut, model.w_vocab, chunk_size=chunk_size, reduction="sum")

    # 2) Cut positions grouped by L in {2, 4, 8, 16}
    b_flat = torch.arange(B, device=device).unsqueeze(1).expand(B, 4).reshape(-1)
    t_flat = cuts.reshape(-1)
    l_flat = cut_lens.reshape(-1)
    q_cuts_all = q[b_flat, t_flat]  # (4*B, d)
    y_cuts_all = y[b_flat, t_flat]  # (4*B,)

    l_cut_sum = torch.zeros((), dtype=torch.float32, device=device)
    dyn_lg_stats = []
    valid_fracs = []

    for L in TRAIN_SPAN_LS:
        sel = torch.nonzero(l_flat == L, as_tuple=False).squeeze(1)
        if sel.numel() == 0:
            continue
        N_l = sel.numel()
        b_s = b_flat[sel]
        t_s = t_flat[sel]
        q_s = q_cuts_all[sel]  # (N_l, d)
        off = torch.arange(1, L + 1, device=device).unsqueeze(0)
        true_L = c[b_s.unsqueeze(1), t_s.unsqueeze(1) + off]  # (N_l, L)
        if check_alignment:
            assert (true_L[:, 0] == y_cuts_all[sel]).all().item(), f"C1 alignment mismatch at L={L}!"

        cands, _, vmask = train_index.sample_train_menus_gpu(true_L, L, gen=gpu_rng)  # (N_l, 16, L)
        K = cands.shape[1]
        flat_c = cands.reshape(N_l * K, L)
        uniq_c, inv = torch.unique(flat_c, dim=0, return_inverse=True)
        uniq_vecs = model.encode_options_self(uniq_c, opt_mask=None, batch_size=256)
        vecs = uniq_vecs[inv].view(N_l, K, d)

        # Raw dot-product span logits (same scale & geometry as q · W_vocab, no b_opt shift)
        dyn_lg = (q_s.float().unsqueeze(1) * vecs.float()).sum(dim=-1)  # (N_l, 16)
        if check_alignment:
            dyn_lg_stats.append(dyn_lg.detach())
            valid_fracs.append(vmask.float().mean().item())
        dyn_lg_masked = dyn_lg.masked_fill(~vmask, float("-inf"))

        # Exact joint [W_vocab; E_cand] Softmax CE (N_l=4 rows x 151,952 = only 2.4 MB!)
        v_lg = F.linear(q_s.to(model.w_vocab.dtype), model.w_vocab).float()
        joint_lg = torch.cat([v_lg, dyn_lg_masked], dim=-1)  # (N_l, V + 16)
        tgt_joint = torch.full((N_l,), V, dtype=torch.long, device=device)
        l_cut_sum = l_cut_sum + F.cross_entropy(joint_lg, tgt_joint, reduction="sum")

    total_pos = B * T
    total_loss = (l_noncut_sum + l_cut_sum) / float(total_pos)
    info = {
        "l_noncut_mean": float((l_noncut_sum / max(1, y_noncut.numel())).item()),
        "l_cut_mean": float((l_cut_sum / float(4 * B)).item()),
    }
    if check_alignment:
        info["dyn_logit_std"] = float(torch.cat(dyn_lg_stats, dim=0).std().item())
        info["valid_opt_frac"] = float(np.mean(valid_fracs))
    return total_loss, info


@torch.no_grad()
def eval_val_quick(
    model: PretrainedS2LM,
    vchunks: torch.Tensor,
    device: torch.device,
    is_s2: bool,
    max_chunks: int = 128,
    batch_size: int = 8,
    chunk_size: int = 128,
) -> dict:
    model.eval()
    n_c = min(len(vchunks), max_chunks)
    w = model.w_vocab
    sm_nll_sum = 0.0
    norm_nll_sum = 0.0
    ps_sum = 0.0
    ps_sum2 = 0.0
    n_tok = 0

    for s in range(0, n_c, batch_size):
        c = vchunks[s : s + batch_size].to(device, dtype=torch.long)
        x, y = c[:, :-1], c[:, 1:]
        q = model.hidden(x).reshape(-1, model.d)
        y_f = y.reshape(-1)
        b_f = model.context_bias(q).float() if is_s2 else None
        N_b = q.shape[0]
        for i in range(0, N_b, chunk_size):
            j = min(N_b, i + chunk_size)
            lg_raw = F.linear(q[i:j], w).float()
            yc = y_f[i:j]
            tgt_raw = lg_raw.gather(1, yc.unsqueeze(1)).squeeze(1)
            sm_nll_sum += (torch.logsumexp(lg_raw, dim=-1) - tgt_raw).double().sum().item()
            if is_s2:
                s_lg = lg_raw + b_f[i:j].unsqueeze(1)
                log_py = F.logsigmoid(s_lg.gather(1, yc.unsqueeze(1)).squeeze(1)).double()
                p_sum = torch.sigmoid(s_lg).double().sum(dim=-1)
                norm_nll_sum += (torch.log(p_sum + 1e-12) - log_py).sum().item()
                ps_sum += p_sum.sum().item()
                ps_sum2 += (p_sum ** 2).sum().item()
            n_tok += yc.numel()
    model.train()
    out = {"n_tok": n_tok, "softmax_nll": sm_nll_sum / n_tok}
    if is_s2:
        mean_ps = ps_sum / n_tok
        out["norm_nll"] = norm_nll_sum / n_tok
        out["mean_prob_sum"] = mean_ps
        out["std_prob_sum"] = math.sqrt(max(0.0, ps_sum2 / n_tok - mean_ps ** 2))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["c0_softmax_lora", "p1_s2_convert", "c1_dva_softmax"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--data-dir", default=str(DATA_DIR_11B))
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--chunk-size", type=int, default=128)
    ap.add_argument("--ridge-batches", type=int, default=128)
    ap.add_argument("--ridge-lambda", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ridge-seed", type=int, default=-1, help="defaults to seed + 42")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    ridge_seed = args.seed + 42 if args.ridge_seed < 0 else args.ridge_seed
    device = torch.device(args.device)
    data_dir = Path(args.data_dir)
    meta = json.loads((data_dir / "meta.json").read_text())
    eos_id = int(meta["eos_token_id"])
    V_model = int(meta["vocab_size_model"])

    z = np.load(data_dir / "wikitext103_qwen25.npz")
    train_chunks_np = z["train_chunks"].astype(np.int32)
    val_chunks_np = z["val_chunks"].astype(np.int32)
    train_chunks = torch.from_numpy(train_chunks_np)
    val_chunks = torch.from_numpy(val_chunks_np)

    train_index = None
    if args.arm == "c1_dva_softmax":
        t_idx = time.time()
        train_index = WikiSpanIndex(
            train_chunks_np, V_model, max_len=16, cap_per_tok=256, rand_pool_size=400_000,
            eos_id=eos_id, seed=1234, device=device,
        )
        print(f"Built wikitext-103 train span index in {time.time() - t_idx:.2f}s: {train_index.stats_str()}")

    # Seed LoRA + projector initialization cleanly
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    internal_arm = "p2_s2_unified" if args.arm == "c1_dva_softmax" else "p1_s2_convert"
    model = PretrainedS2LM(
        model_id=args.model,
        arm=internal_arm,
        lora_r=16,
        lora_alpha=32.0,
        lora_dropout=0.05,
        opt_dropout=0.1,
        grad_ckpt=args.grad_ckpt,
        device=device,
    )

    # Freeze unused heads for C0 and C1 so only true arm parameters train
    if args.arm in ("c0_softmax_lora", "c1_dva_softmax"):
        for p in model.b_head.parameters():
            p.requires_grad = False
    if args.arm == "c1_dva_softmax" and model.b_opt is not None:
        model.b_opt.requires_grad = False

    opt_groups, pcounts = model.optimizer_param_groups(base_lr=args.lr, head_lr=args.head_lr)
    all_trainable = [p for g in opt_groups for p in g["params"]]
    print(
        f"arm={args.arm}  name={args.name}  seed={args.seed}  ridge_seed={ridge_seed}  "
        f"trainable={pcounts['total_trainable']/1e6:.3f}M "
        f"(lora={pcounts['lora']/1e6:.3f}M, b_head={pcounts['b_head']}, opt_proj={pcounts['opt_proj_and_b']/1e6:.3f}M)"
    )

    # Step-0 assertions per arm
    step0_info = {}
    ridge_stats = {}
    if args.arm == "c0_softmax_lora":
        verify_chunked_softmax_ce_exactness(model, device)
        # Verify step-0 full wikitext-103 val NLL matches frozen P0 (3.07253) to < 1e-3
        ev0_full = eval_val_quick(model, val_chunks, device, is_s2=False, max_chunks=len(val_chunks), chunk_size=args.chunk_size)
        p0_ref = 3.072531145884126
        diff_p0 = abs(ev0_full["softmax_nll"] - p0_ref)
        print(f"[STEP-0 C0 CHECK] full val NLL={ev0_full['softmax_nll']:.5f} vs P0={p0_ref:.5f} (diff={diff_p0:.2e} < 1e-3)")
        assert diff_p0 < 1e-3, f"C0 step-0 NLL {ev0_full['softmax_nll']} diverged from P0 {p0_ref}!"
        assert not model.w_vocab.requires_grad
        step0_info = {"step0_full_val_nll": ev0_full["softmax_nll"], "diff_vs_p0": diff_p0}
        step0_val = eval_val_quick(model, val_chunks, device, is_s2=False, max_chunks=128, chunk_size=args.chunk_size)

    elif args.arm == "p1_s2_convert":
        verify_chunked_bce_exactness(model, device)
        t_r = time.time()
        ridge_stats = model.ridge_calibrate_b_head(
            train_chunks, device, n_batches=args.ridge_batches, batch_size=args.micro_batch,
            ridge_lambda=args.ridge_lambda, chunk_size=args.chunk_size, seed=ridge_seed,
        )
        print(
            f"[STEP-0 RIDGE CALIB seed={ridge_seed}] {ridge_stats['n_positions']:,} pos in {time.time() - t_r:.1f}s | "
            f"mean(-logZ)={ridge_stats['target_b_mean']:.3f}  b0={ridge_stats['b0_fitted']:.3f}  "
            f"RMSE={ridge_stats['ridge_rmse']:.4f}  R2={ridge_stats['ridge_r2']:.4f}"
        )
        step0_val = eval_val_quick(model, val_chunks, device, is_s2=True, max_chunks=128, chunk_size=args.chunk_size)
        p0_nll = step0_val["softmax_nll"]
        s2_nll0 = step0_val["norm_nll"]
        ps0 = step0_val["mean_prob_sum"]
        print(
            f"[STEP-0 P1 CHECK] P0={p0_nll:.4f}  S2_norm={s2_nll0:.4f} (delta={s2_nll0 - p0_nll:+.4f})  "
            f"E[sum p]={ps0:.4f}±{step0_val['std_prob_sum']:.4f}"
        )
        assert 0.75 <= ps0 <= 1.30
        assert s2_nll0 <= p0_nll + 0.15

    else:  # c1_dva_softmax
        verify_chunked_softmax_ce_exactness(model, device)
        verify_chunked_joint_softmax_exactness(model, device)
        # Calibrate P_opt's fixed per-dim standardization buffers (h_mean, h_std) on the exact same 128 train batches
        ridge_stats = model.ridge_calibrate_b_head(
            train_chunks, device, n_batches=args.ridge_batches, batch_size=args.micro_batch,
            ridge_lambda=args.ridge_lambda, chunk_size=args.chunk_size, seed=ridge_seed,
        )
        # Keep b_head frozen & unused for C1
        for p in model.b_head.parameters():
            p.requires_grad = False
        model.eval()
        with torch.no_grad():
            c_chk = train_chunks[: args.micro_batch].to(device, dtype=torch.long)
            q_chk = model.hidden(c_chk[:, :-1])
            tok_lg_std = float(F.linear(q_chk.reshape(-1, model.d)[:128], model.w_vocab).float().std().item())
            probe_rng = torch.Generator(device=device).manual_seed(args.seed + 7000)
            l_tot0, cinfo = compute_c1_joint_loss(
                model, c_chk, c_chk[:, 1:], q_chk, train_index, eos_id, args.chunk_size, probe_rng, check_alignment=True
            )
            dyn_std = cinfo["dyn_logit_std"]
            std_ratio = dyn_std / max(tok_lg_std, 1e-8)
            print(
                f"[STEP-0 C1 CHECK] tot={l_tot0.item():.4f} (noncut={cinfo['l_noncut_mean']:.4f}, cut_joint={cinfo['l_cut_mean']:.4f})  "
                f"std(dyn/tok)={dyn_std:.4f}/{tok_lg_std:.4f}={std_ratio:.3f}x (in [0.5, 2.0])  W_vocab.requires_grad={model.w_vocab.requires_grad}"
            )
            assert 0.5 <= std_ratio <= 2.0, f"C1 step-0 dyn/tok std ratio {std_ratio:.3f} outside [0.5, 2.0]!"
            assert not model.w_vocab.requires_grad
            step0_info = {
                "step0_total_loss": float(l_tot0.item()),
                "step0_noncut_ce": cinfo["l_noncut_mean"],
                "step0_cut_joint_ce": cinfo["l_cut_mean"],
                "step0_tok_logit_std": tok_lg_std,
                "step0_dyn_logit_std": dyn_std,
                "step0_std_ratio": std_ratio,
            }
        model.train()
        step0_val = eval_val_quick(model, val_chunks, device, is_s2=False, max_chunks=128, chunk_size=args.chunk_size)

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
    history = [{"step": 0, **step0_val}]

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()

    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        extra_a = 0.0
        extra_b = 0.0

        for micro in range(args.grad_accum):
            idx = torch.randint(0, len(train_chunks), (args.micro_batch,), generator=data_rng)
            c = train_chunks[idx].to(device, dtype=torch.long, non_blocking=True)
            x, y = c[:, :-1], c[:, 1:]

            q = model.hidden(x)
            if args.arm == "c0_softmax_lora":
                loss = chunked_softmax_ce_loss(q, y, model.w_vocab, chunk_size=args.chunk_size, reduction="mean")
            elif args.arm == "p1_s2_convert":
                b_q = model.context_bias(q)
                loss = chunked_s2_bce_loss(q, b_q, y, model.w_vocab, chunk_size=args.chunk_size)
            else:
                loss, cinfo = compute_c1_joint_loss(
                    model, c, y, q, train_index, eos_id, args.chunk_size, gpu_rng,
                    check_alignment=(step < 3 and micro == 0),
                )
                extra_a += cinfo["l_noncut_mean"] / args.grad_accum
                extra_b += cinfo["l_cut_mean"] / args.grad_accum

            loss_acc += float(loss.item()) / args.grad_accum
            assert torch.isfinite(loss), f"Non-finite loss at step {step}: {loss.item()}"
            (loss / args.grad_accum).backward()

        assert model.w_vocab.grad is None, "Frozen W_vocab received a gradient!"
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt.step()
        sched.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            el = time.time() - t0
            vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
            if args.arm == "c1_dva_softmax":
                print(
                    f"step {step:>5}/{args.steps}  tot {loss_acc:.4f}  noncut {extra_a:.4f}  cut_joint {extra_b:.4f}  "
                    f"lr {sched.get_last_lr()[0]:.2e}  vram {vram_mb:.0f}MiB  ({el:.0f}s)"
                )
            elif args.arm == "p1_s2_convert":
                print(
                    f"step {step:>5}/{args.steps}  bce {loss_acc:.4f}  b0 {model.b_head.bias.item():.3f}  "
                    f"lr {sched.get_last_lr()[0]:.2e}  vram {vram_mb:.0f}MiB  ({el:.0f}s)"
                )
            else:
                print(
                    f"step {step:>5}/{args.steps}  ce {loss_acc:.4f}  "
                    f"lr {sched.get_last_lr()[0]:.2e}  vram {vram_mb:.0f}MiB  ({el:.0f}s)"
                )

        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            ev = eval_val_quick(
                model, val_chunks, device, is_s2=(args.arm == "p1_s2_convert"),
                max_chunks=128, chunk_size=args.chunk_size,
            )
            ev["step"] = step + 1
            ev["elapsed_s"] = round(time.time() - t0, 1)
            history.append(ev)
            if args.arm == "p1_s2_convert":
                print(
                    f"  [VAL step {step + 1}] norm_nll={ev['norm_nll']:.4f} (sm={ev['softmax_nll']:.4f})  "
                    f"sum_p={ev['mean_prob_sum']:.4f}±{ev['std_prob_sum']:.4f}"
                )
            else:
                print(f"  [VAL step {step + 1}] softmax_nll={ev['softmax_nll']:.4f}")

    total_s = time.time() - t0
    peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    learned_scalars = {}
    if args.arm == "p1_s2_convert":
        learned_scalars = {
            "b0": float(model.b_head.bias.item()),
            "wb_l2_norm": float(model.b_head.weight.detach().float().norm().item()),
        }
    elif args.arm == "c1_dva_softmax":
        learned_scalars = {
            "out_gain_rms": float(model.opt_proj.out_gain.detach().float().pow(2).mean().sqrt().item()),
        }

    ckpt = {
        "trainable_state": model.trainable_state_dict(),
        "args": vars(args),
        "ridge_seed": ridge_seed,
        "param_counts": pcounts,
        "ridge_stats": ridge_stats,
        "step0_info": step0_info,
        "step0_val": step0_val,
        "learned_scalars": learned_scalars,
        "history": history,
        "train_seconds": total_s,
        "peak_vram_mb": peak_mem_mb,
    }
    torch.save(ckpt, run_dir / "model.pt")
    summary = {k: v for k, v in ckpt.items() if k != "trainable_state"}
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Done {args.name} in {total_s:.1f}s (peak VRAM {peak_mem_mb:.0f} MiB). Saved {run_dir / 'model.pt'}")


if __name__ == "__main__":
    main()
