#!/usr/bin/env python3
"""Canonical Hybrid Gated-DeltaNet + Gated-Attention OMM architecture for Qwen/Qwen3.5-0.8B.

Shared by Stage 1 (`train_14a_stage1_s2.py`), Stage 2 (`train_14a_stage2_omm.py`), and
Evaluation (`eval_14a_qwen35_08b_hybrid.py`) so every script shares a SINGLE class identity for
`HybridDualLoRALinear`, `HybridOMM35LM`, `MergedHybridCtxServer14a`, and `QuantizableHybridCtxServer14a`.

Key Architectural Guarantees:
  - Programmatically wraps ALL 186 `nn.Linear` projections inside `model.language_model.layers[0..23]`
    (18 Gated DeltaNet x 8 linears + 6 Gated Attention x 7 linears = 186; 0 vision modules wrapped!).
  - `ctx-LoRA` (r=32, alpha=64) across all 24 layers; `opt-LoRA` (r=16, alpha=32) STRICTLY on the top
    2 full hybrid blocks (`layers 16..23` = 6 DeltaNet + 2 Attention = 62 linears; `L0..15` frozen!).
  - `model.visual.*`, `embed_tokens`, `lm_head` (`W_vocab`, V=248,320), `conv1d`, norms, `A_log`,
    `dt_bias` strictly frozen (`max |grad| == 0.0`).
  - `b(q_t)` (1024 -> 1, 1,025 params) operates on UNNORMALIZED `q_t` alongside frozen `W_vocab`.
  - RMS-normalized menu query `q_hat = RMSNorm(q_t)` operates EXCLUSIVELY inside Level-1 & Level-2
    option scoring (`menu_scale * (q_hat · e_opt) + b_opt`).
  - Exact hybrid `DynamicCache` snapshot/restore (both `LinearAttentionLayer` conv/recurrent states
    AND `DynamicLayer` KV slices) so append-only Level-2 decoding never corrupts DeltaNet state.
"""
import contextlib
import copy
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    create_causal_mask,
    create_recurrent_attention_mask,
)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

QWEN35_MODEL_ID = "Qwen/Qwen3.5-0.8B"
DONE_OPT_TEXT = "PARAM: DONE | no more parameters"
OPT_MAX_TOK_L1 = 128
OPT_MAX_TOK_L2 = 64
MENU_SCALE_INIT = 8.5
MENU_SCALE_MIN = 1.0
MENU_SCALE_MAX = 25.0


# ==============================================================================
# 1. UTILITIES: GIT HYGIENE, RMSNORM, CHUNKED S2 BCE, CLOSED-FORM RIDGE b(q_t)
# ==============================================================================

def check_clean_git(
    allow_dirty_smoke: bool = False,
    out_path: Path | None = None,
    steps: int = 3000,
    mode: str = "train",
) -> dict:
    """Assert git working tree is completely clean unless running a /tmp scratch smoke test."""
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip()
    if status != "":
        is_tmp_ok = (
            allow_dirty_smoke
            and out_path is not None
            and str(out_path.resolve()).startswith("/tmp/")
            and (mode == "eval" or steps <= 100)
        )
        if not is_tmp_ok:
            raise RuntimeError(f"Refusing to run {mode} on dirty git tree:\n{status}")
    sha_full = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    sha_short = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    return {
        "git_sha": sha_full,
        "git_sha_short": sha_short,
        "git_branch": branch,
        "git_dirty": status != "",
    }


def rms_norm_q(q: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMS-normalize hidden state `q` along the last dim (`||q_hat||_rms == 1.0`)."""
    qf = q.float()
    return qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps)


def chunked_s2_bce_loss(
    q: torch.Tensor,
    b_q: torch.Tensor,
    targets: torch.Tensor,
    w_vocab: torch.Tensor,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Exact Zero-Softmax S2 multi-label BCE over V=248,320 without materializing full (N, V) logits."""
    qf = q.reshape(-1, q.shape[-1])
    bf = b_q.reshape(-1).float()
    yf = targets.reshape(-1).long()
    n = int(qf.shape[0])
    if n == 0:
        return torch.zeros((), dtype=torch.float32, device=q.device)
    total = torch.zeros((), dtype=torch.float32, device=q.device)
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        lg = F.linear(qf[s:e], w_vocab).float() + bf[s:e].unsqueeze(1)
        yc = yf[s:e]
        pos_lg = lg.gather(1, yc.unsqueeze(1)).squeeze(1)
        total = total + (F.softplus(lg).sum(dim=-1) - pos_lg).sum()
    return total / float(n)


@torch.no_grad()
def solve_exact_s2_root_newton(
    z_row: torch.Tensor,
    b_init: float = -16.0,
    n_iters: int = 24,
    tol: float = 1e-6,
) -> tuple[float, float]:
    """Solve `sum_v sigmoid(z_v + b*) = 1.0` via safeguarded Newton-bisection on `(V,)` float64 logits.

    Since `f(b) = sum_v sigmoid(z_v + b) - 1.0` is strictly increasing and
    `f(-logsumexp(z)) < 0` always (as `sigmoid(x) < exp(x)`), starting from
    `lo = -logsumexp(z)` with bracketed Newton-bisection guarantees `< tol`
    convergence on arbitrary sharp or flat logit rows.
    """
    zf = z_row.double()
    # Exact lower bound: sum sigmoid(z - lse) < sum exp(z - lse) = 1.0 -> f(lo) < 0
    lse = torch.logsumexp(zf, dim=0)
    lo = -lse
    b = lo.clone()
    p = torch.sigmoid(zf + b)
    f_val = p.sum() - 1.0
    res = float(f_val.abs().item())
    if res < tol:
        return float(b.item()), res

    # Fast unconstrained Newton from exact -logsumexp(z) (converges in 3-5 iters on 99.9% of rows)
    hi = None
    for _ in range(n_iters):
        if f_val < 0.0:
            lo = b
        else:
            hi = b
        df = (p * (1.0 - p)).sum()
        if df > 1e-12:
            cand = b - (f_val / df).clamp(-8.0, 8.0)
        else:
            cand = (0.5 * (lo + hi)) if (hi is not None) else (b + 4.0)
        # Safeguard inside [lo, hi] once upper bracket is established
        if hi is not None and not (lo < cand < hi):
            cand = 0.5 * (lo + hi)
        b = cand
        p = torch.sigmoid(zf + b)
        f_val = p.sum() - 1.0
        res = float(f_val.abs().item())
        if res < tol:
            return float(b.item()), res

    # Guaranteed bracketed bisection fallback for ultra-sharp near-1-hot rows
    step_hi = 2.0
    while hi is None:
        cand_hi = lo + step_hi
        if float((torch.sigmoid(zf + cand_hi).sum() - 1.0).item()) >= 0.0:
            hi = cand_hi
            break
        lo = cand_hi
        step_hi *= 2.0
        if step_hi > 1e6:
            break
    if hi is not None:
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            fm = torch.sigmoid(zf + mid).sum() - 1.0
            res = float(fm.abs().item())
            b = mid
            if res < tol or float((hi - lo).item()) < 1e-12:
                break
            if fm < 0.0:
                lo = mid
            else:
                hi = mid
    return float(b.item()), res


@torch.no_grad()
def fit_b_head_ridge_exact_s2(
    model,
    cal_chunks: torch.Tensor,
    device: torch.device,
    adapter_mode: str | None = "base",
    batch_size: int = 4,
    lambdas: tuple[float, ...] = (1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0),
) -> dict:
    """Closed-form Exact-S2-Root Ridge fit of `b(q_t) = w_b · q_t + b_0` (1,025 params, ~2–20s).

    Works identically on `HybridOMM35LM` (Stage-1 init with `adapter_mode="base"`) and
    `QuantizableHybridCtxServer14a` (FP8 2s recalibration with `adapter_mode=None`).
    """
    t0 = time.time()
    was_train = model.training
    model.eval()
    def _make_cm():
        return model.use_adapter_mode(adapter_mode) if (adapter_mode is not None and hasattr(model, "use_adapter_mode")) else contextlib.nullcontext()

    q_list, b_star_list = [], []
    pre_sp_sum, n_pos, max_res = 0.0, 0, 0.0
    b_init = float(model.b_head.bias.item()) if hasattr(model, "b_head") else -16.0

    with _make_cm():
        for s in range(0, len(cal_chunks), batch_size):
            batch = cal_chunks[s : s + batch_size].to(device=device, dtype=torch.long)
            x = batch[:, :-1]
            q = model.hidden(x)  # (B, T, d)
            q_flat = q.reshape(-1, q.shape[-1])
            b_cur = model.context_bias(q_flat).float() if hasattr(model, "context_bias") else None
            # Process logits in chunks of 32 to avoid (B*T, 248320) OOM
            for c0 in range(0, q_flat.shape[0], 32):
                c1 = min(q_flat.shape[0], c0 + 32)
                qc = q_flat[c0:c1]
                z = F.linear(qc, model.w_vocab).float()
                if b_cur is not None:
                    pre_sp_sum += float(torch.sigmoid(z + b_cur[c0:c1].unsqueeze(1)).double().sum().item())
                for j in range(z.shape[0]):
                    bi = float(b_cur[c0 + j].item()) if b_cur is not None else b_init
                    bs, res = solve_exact_s2_root_newton(z[j], b_init=bi)
                    if res > max_res:
                        max_res = res
                    b_star_list.append(bs)
                q_list.append(qc.float().cpu())
                n_pos += int(z.shape[0])

    Q = torch.cat(q_list, dim=0).double()  # (N, d)
    Y = torch.tensor(b_star_list, dtype=torch.float64)  # (N,)
    N, d = Q.shape

    # Stratified/shuffled 80/20 CV split across all domains for lambda selection (intercept unpenalized!)
    perm = torch.randperm(N, generator=torch.Generator().manual_seed(0))
    n_tr = int(0.8 * N)
    Q_tr, Y_tr = Q[perm[:n_tr]], Y[perm[:n_tr]]
    Q_va, Y_va = Q[perm[n_tr:]], Y[perm[n_tr:]]

    def solve_ridge(X: torch.Tensor, y: torch.Tensor, lam: float) -> tuple[torch.Tensor, float]:
        x_mean = X.mean(dim=0)
        y_mean = float(y.mean().item())
        Xc = X - x_mean
        yc = y - y_mean
        A = Xc.T @ Xc + lam * torch.eye(d, dtype=torch.float64)
        rhs = Xc.T @ yc
        w = torch.linalg.solve(A, rhs)
        b0 = y_mean - float((w @ x_mean).item())
        return w, b0

    best_lam, best_r2 = lambdas[0], -1e9
    for lam in lambdas:
        w, b0 = solve_ridge(Q_tr, Y_tr, lam)
        pred = Q_va @ w + b0
        ss_res = float(((Y_va - pred) ** 2).sum().item())
        ss_tot = float(((Y_va - Y_va.mean()) ** 2).sum().item())
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        if r2 > best_r2:
            best_r2 = r2
            best_lam = lam

    w_full, b0_full = solve_ridge(Q, Y, best_lam)
    pred_full = Q @ w_full + b0_full
    full_r2 = 1.0 - float(((Y - pred_full) ** 2).sum().item()) / max(float(((Y - Y.mean()) ** 2).sum().item()), 1e-12)

    model.b_head.weight.data.copy_(w_full.unsqueeze(0).to(device=model.b_head.weight.device, dtype=model.b_head.weight.dtype))
    model.b_head.bias.data.fill_(float(b0_full))

    # Measure post-fit E[sum p] on the calibration set
    post_sp_sum = 0.0
    with _make_cm():
        for s in range(0, len(cal_chunks), batch_size):
            batch = cal_chunks[s : s + batch_size].to(device=device, dtype=torch.long)
            q = model.hidden(batch[:, :-1]).reshape(-1, d)
            b_new = model.context_bias(q).float()
            for c0 in range(0, q.shape[0], 32):
                c1 = min(q.shape[0], c0 + 32)
                z = F.linear(q[c0:c1], model.w_vocab).float() + b_new[c0:c1].unsqueeze(1)
                post_sp_sum += float(torch.sigmoid(z).double().sum().item())

    if was_train:
        model.train()
    return {
        "n_cal_positions": n_pos,
        "recal_b_seconds": round(time.time() - t0, 3),
        "newton_max_abs_residual": round(max_res, 8),
        "ridge_lambda_star": float(best_lam),
        "cal_val_r2": round(best_r2, 5),
        "cal_full_r2": round(full_r2, 5),
        "cal_pre_sum_p": round(pre_sp_sum / max(1, n_pos), 4),
        "cal_post_sum_p": round(post_sp_sum / max(1, n_pos), 4),
        "b0_new": round(float(b0_full), 4),
        "wb_norm_new": round(float(w_full.norm().item()), 4),
    }


# ==============================================================================
# 2. PROGRAMMATIC HYBRID DUAL-LoRA WRAPPER (GATED DELTANET + GATED ATTENTION)
# ==============================================================================

class HybridDualLoRALinear(nn.Module):
    """Frozen BF16 base Linear + ctx-LoRA (r=32) + optional opt-LoRA (r=16, layers 16..23 only)."""

    def __init__(
        self,
        base_linear: nn.Linear,
        ctx_r: int = 32,
        ctx_alpha: float = 64.0,
        opt_r: int = 16,
        opt_alpha: float = 32.0,
        has_opt_lora: bool = False,
        ctx_dropout: float = 0.05,
        opt_dropout: float = 0.08,
    ):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False

        in_f = int(base_linear.in_features)
        out_f = int(base_linear.out_features)
        dev = base_linear.weight.device
        dt = base_linear.weight.dtype

        self.ctx_r = int(ctx_r)
        self.ctx_scale = float(ctx_alpha) / float(ctx_r)
        self.ctx_drop = nn.Dropout(p=ctx_dropout)
        self.lora_A = nn.Parameter(torch.empty((ctx_r, in_f), device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros((out_f, ctx_r), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        self.has_opt_lora = bool(has_opt_lora)
        self.opt_r = int(opt_r) if has_opt_lora else 0
        self.opt_scale = (float(opt_alpha) / float(opt_r)) if has_opt_lora else 0.0
        if self.has_opt_lora:
            self.opt_drop = nn.Dropout(p=opt_dropout)
            self.opt_lora_A = nn.Parameter(torch.empty((opt_r, in_f), device=dev, dtype=dt))
            self.opt_lora_B = nn.Parameter(torch.zeros((out_f, opt_r), device=dev, dtype=dt))
            nn.init.kaiming_uniform_(self.opt_lora_A, a=math.sqrt(5))

        self.adapter_mode = "ctx"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        mode = self.adapter_mode
        if mode == "ctx":
            dx = self.ctx_drop(x)
            out = out + F.linear(F.linear(dx, self.lora_A), self.lora_B) * self.ctx_scale
        elif mode == "opt" and self.has_opt_lora:
            dx = self.opt_drop(x)
            out = out + F.linear(F.linear(dx, self.opt_lora_A), self.opt_lora_B) * self.opt_scale
        return out


def wrap_qwen35_hybrid_dual_lora(
    base_model: Qwen3_5ForConditionalGeneration,
    opt_split_layer: int = 16,
    ctx_r: int = 32,
    ctx_alpha: float = 64.0,
    opt_r: int = 16,
    opt_alpha: float = 32.0,
    ctx_dropout: float = 0.05,
    opt_dropout: float = 0.08,
) -> tuple[list[HybridDualLoRALinear], dict]:
    """Programmatically wrap ALL nn.Linear projections inside `model.language_model.layers[0..23]`.

    Strictly skips `model.visual`, `embed_tokens`, `lm_head`, `conv1d`, norms, `A_log`, `dt_bias`.
    """
    layers = base_model.model.language_model.layers
    n_layers = len(layers)
    assert n_layers == 24, f"Expected 24 Qwen3.5-0.8B layers, got {n_layers}"

    wrapped: list[HybridDualLoRALinear] = []
    counts = {
        "total_wrapped": 0,
        "deltanet_wrapped": 0,
        "attn_wrapped": 0,
        "mlp_wrapped": 0,
        "other_wrapped": 0,
        "opt_lora_wrapped": 0,
        "visual_wrapped": 0,
        "wrapped_names_sample_l0": [],
        "wrapped_names_sample_l3": [],
    }

    for li, layer in enumerate(layers):
        has_opt = li >= opt_split_layer
        # Find all nn.Linear leaves inside this decoder layer
        targets: list[tuple[nn.Module, str, str, nn.Linear]] = []
        for sub_name, sub_mod in layer.named_modules():
            if isinstance(sub_mod, nn.Linear):
                parts = sub_name.split(".")
                parent = layer
                for p_attr in parts[:-1]:
                    parent = getattr(parent, p_attr)
                targets.append((parent, parts[-1], sub_name, sub_mod))

        for parent, attr, sub_name, lin in targets:
            w = HybridDualLoRALinear(
                lin,
                ctx_r=ctx_r, ctx_alpha=ctx_alpha,
                opt_r=opt_r, opt_alpha=opt_alpha,
                has_opt_lora=has_opt,
                ctx_dropout=ctx_dropout, opt_dropout=opt_dropout,
            )
            setattr(parent, attr, w)
            wrapped.append(w)
            counts["total_wrapped"] += 1
            if has_opt:
                counts["opt_lora_wrapped"] += 1
            if sub_name.startswith("linear_attn."):
                counts["deltanet_wrapped"] += 1
            elif sub_name.startswith("self_attn."):
                counts["attn_wrapped"] += 1
            elif sub_name.startswith("mlp."):
                counts["mlp_wrapped"] += 1
            else:
                counts["other_wrapped"] += 1
            if li == 0:
                counts["wrapped_names_sample_l0"].append(sub_name)
            elif li == 3:
                counts["wrapped_names_sample_l3"].append(sub_name)

    # Assert ZERO vision modules wrapped and exact hybrid linear counts!
    vis_lora = sum(1 for m in base_model.model.visual.modules() if isinstance(m, HybridDualLoRALinear))
    counts["visual_wrapped"] = vis_lora
    assert vis_lora == 0, f"Vision tower must have 0 LoRA wrappers, found {vis_lora}!"
    assert counts["other_wrapped"] == 0, f"Unexpected linear submodules outside linear_attn/self_attn/mlp!"
    assert counts["deltanet_wrapped"] == 90, f"Expected 90 DeltaNet linears (18x5), got {counts['deltanet_wrapped']}"
    assert counts["attn_wrapped"] == 24, f"Expected 24 Attention linears (6x4), got {counts['attn_wrapped']}"
    assert counts["mlp_wrapped"] == 72, f"Expected 72 MLP linears (24x3), got {counts['mlp_wrapped']}"
    assert counts["total_wrapped"] == 186, f"Expected 186 total wrapped linears, got {counts['total_wrapped']}"
    assert counts["opt_lora_wrapped"] == 62, f"Expected 62 opt-LoRA linears (L16..23), got {counts['opt_lora_wrapped']}"
    return wrapped, counts


# ==============================================================================
# 3. OPTION HEAD & REINJECTION ADAPTER (d = 1024)
# ==============================================================================

class SingleVecOptionHead14a(nn.Module):
    """Pool bidirectional option hidden states into a single RMS-scaled vector + learnable b_opt & menu_scale."""

    def __init__(self, d: int, target_rms: float, dropout: float = 0.10, menu_scale_init: float = MENU_SCALE_INIT):
        super().__init__()
        self.in_norm = nn.LayerNorm(d)
        self.attn_score = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d // 2, 1))
        self.proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.out_gain = nn.Parameter(torch.full((d,), float(target_rms), dtype=torch.float32))
        self.b_opt = nn.Parameter(torch.tensor(-math.log(15.0), dtype=torch.float32))
        self.menu_scale = nn.Parameter(torch.tensor(float(menu_scale_init), dtype=torch.float32))

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # h: (B, L, d), mask: (B, L) bool (True = valid token)
        hn = self.in_norm(h.float())
        a = self.attn_score(hn).squeeze(-1)
        a = a.masked_fill(~mask, -1e9)
        w = torch.softmax(a, dim=-1).unsqueeze(-1)
        pooled = (hn * w).sum(dim=1)
        # NO `+ pooled` skip: keeps step-0 `e_opt` orthogonal to Qwen3.5's residual anisotropy axis!
        v = self.proj(pooled)
        v_rms = v.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        return (v / v_rms) * self.out_gain


class ReinjectionAdapter14a(nn.Module):
    """Maps continuous option vector `e_opt` -> 1-slot `R_in(e_opt)` matched to `embed_tokens` RMS."""

    def __init__(self, d: int, target_rms: float, dropout: float = 0.10):
        super().__init__()
        self.in_ln = nn.LayerNorm(d)
        self.in_proj = nn.Linear(d, d, bias=False)
        nn.init.orthogonal_(self.in_proj.weight)
        self.mlp_ln = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
        )
        nn.init.zeros_(self.mlp[3].weight)
        nn.init.zeros_(self.mlp[3].bias)
        self.out_gain = nn.Parameter(torch.full((d,), float(target_rms), dtype=torch.float32))

    def forward(self, e_opt: torch.Tensor) -> torch.Tensor:
        base_x = self.in_proj(self.in_ln(e_opt.float()))
        h = base_x + self.mlp(self.mlp_ln(base_x))
        h_rms = h.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        return (h / h_rms) * self.out_gain


# ==============================================================================
# 4. UNIFIED HYBRID OMM MODEL (`HybridOMM35LM`)
# ==============================================================================

class HybridOMM35LM(nn.Module):
    """Zero-Softmax S2 + Pure Zero-Text Level-2 Agentic OMM on Qwen/Qwen3.5-0.8B."""

    def __init__(
        self,
        model_id: str = QWEN35_MODEL_ID,
        opt_split_layer: int = 16,
        ctx_lora_r: int = 32,
        ctx_lora_alpha: float = 64.0,
        opt_lora_r: int = 16,
        opt_lora_alpha: float = 32.0,
        ctx_dropout: float = 0.05,
        opt_dropout: float = 0.08,
        head_dropout: float = 0.10,
        menu_scale_init: float = MENU_SCALE_INIT,
        opt_grad_ckpt: bool = True,
        ctx_grad_ckpt: bool = False,
        ctx_ckpt_stride: int = 1,
        device: torch.device | str = "cuda",
    ):
        super().__init__()
        self.model_id = model_id
        self.opt_split_layer = int(opt_split_layer)
        self.opt_grad_ckpt = bool(opt_grad_ckpt)
        self.ctx_grad_ckpt = bool(ctx_grad_ckpt)
        self.ctx_ckpt_stride = max(1, int(ctx_ckpt_stride))

        self.base = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, local_files_only=True
        ).to(device)
        for p in self.base.parameters():
            p.requires_grad = False

        self.d = int(self.base.config.text_config.hidden_size)
        self.vocab_size = int(self.base.config.text_config.vocab_size)
        self.embed_elem_rms = float(
            self.base.model.language_model.embed_tokens.weight.detach().float().pow(2).mean().sqrt().item()
        )

        self.lora_modules, self.wrap_counts = wrap_qwen35_hybrid_dual_lora(
            self.base,
            opt_split_layer=opt_split_layer,
            ctx_r=ctx_lora_r, ctx_alpha=ctx_lora_alpha,
            opt_r=opt_lora_r, opt_alpha=opt_lora_alpha,
            ctx_dropout=ctx_dropout, opt_dropout=opt_dropout,
        )

        # S2 context bias head `b(q_t)` (1,025 params, float32) on UNNORMALIZED q_t
        self.b_head = nn.Linear(self.d, 1, bias=True, device=device, dtype=torch.float32)
        nn.init.zeros_(self.b_head.weight)
        nn.init.constant_(self.b_head.bias, -16.0)

        # Bidirectional 2-layer option encoder + pooling head + reinjection adapter (float32)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d,
            nhead=8,
            dim_feedforward=2 * self.d,
            dropout=head_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.opt_bi = nn.TransformerEncoder(enc_layer, num_layers=2).to(device=device, dtype=torch.float32)
        self.opt_head = SingleVecOptionHead14a(
            self.d, target_rms=self.embed_elem_rms, dropout=head_dropout, menu_scale_init=menu_scale_init
        ).to(device=device, dtype=torch.float32)
        self.reinj_adapter = ReinjectionAdapter14a(
            self.d, target_rms=self.embed_elem_rms, dropout=head_dropout
        ).to(device=device, dtype=torch.float32)

        self._cur_mode = "ctx"
        self.set_adapter_mode("ctx")

    @property
    def lm(self):
        return self.base.model.language_model

    @property
    def embed_tokens(self):
        return self.base.model.language_model.embed_tokens

    @property
    def w_vocab(self) -> torch.Tensor:
        return self.base.lm_head.weight

    def set_adapter_mode(self, mode: str):
        assert mode in ("ctx", "opt", "base")
        self._cur_mode = mode
        for m in self.lora_modules:
            m.adapter_mode = mode

    @contextlib.contextmanager
    def use_adapter_mode(self, mode: str):
        prev = self._cur_mode
        self.set_adapter_mode(mode)
        try:
            yield
        finally:
            self.set_adapter_mode(prev)

    def _forward_ctx_lm(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward `lm` cleanly with mode-locked per-layer checkpointing (NEVER mutates `lm.gradient_checkpointing`)."""
        lm = self.lm
        mode = self._cur_mode
        use_ckpt = bool(self.training and self.ctx_grad_ckpt and mode == "ctx")
        if not use_ckpt:
            out = lm(input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask, use_cache=False)
            return out.last_hidden_state

        if inputs_embeds is None:
            inputs_embeds = lm.embed_tokens(input_ids)
        B, S, _ = inputs_embeds.shape
        position_ids = torch.arange(S, device=inputs_embeds.device).view(1, 1, -1).expand(4, B, -1)
        text_position_ids = position_ids[0]
        rot_position_ids = position_ids[1:]
        mask_kwargs = {
            "config": lm.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "past_key_values": None,
            "position_ids": text_position_ids,
        }
        causal_mask_mapping = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }
        position_embeddings = lm.rotary_emb(inputs_embeds, rot_position_ids)
        h = inputs_embeds
        if not h.requires_grad:
            h = h.detach().requires_grad_(True)
        for i in range(len(lm.layers)):
            layer_i = lm.layers[i]
            mask_i = causal_mask_mapping[lm.config.layer_types[i]]
            if (i % self.ctx_ckpt_stride) == 0:
                def _run_ctx_layer(h_in, _layer=layer_i, _mask=mask_i):
                    with self.use_adapter_mode("ctx"):
                        return _layer(
                            h_in,
                            position_embeddings=position_embeddings,
                            attention_mask=_mask,
                            position_ids=text_position_ids,
                            use_cache=False,
                        )
                h = torch.utils.checkpoint.checkpoint(_run_ctx_layer, h, use_reentrant=False)
            else:
                with self.use_adapter_mode("ctx"):
                    h = layer_i(
                        h,
                        position_embeddings=position_embeddings,
                        attention_mask=mask_i,
                        position_ids=text_position_ids,
                        use_cache=False,
                    )
        return lm.norm(h)

    def hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self._forward_ctx_lm(input_ids=input_ids, attention_mask=attention_mask)

    def hidden_from_embeds(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self._forward_ctx_lm(inputs_embeds=inputs_embeds, attention_mask=attention_mask)

    def context_bias(self, q: torch.Tensor) -> torch.Tensor:
        return self.b_head(q.float()).squeeze(-1)

    def menu_local_token_logits(self, q: torch.Tensor, menu_ids: torch.Tensor) -> torch.Tensor:
        """Strictly menu-local S2 logits reading ONLY the K rows in `menu_ids` + `b(q_t)`."""
        w_m = self.w_vocab[menu_ids]  # (B, K, d)
        dots = (w_m.float() * q.float().unsqueeze(1)).sum(dim=-1)  # (B, K)
        return dots + self.context_bias(q).unsqueeze(1)

    def reinjection_s2_loss(
        self,
        prompt_ids_list: list[list[int]],
        target_ids_list: list[list[int]],
        reinj_vecs: list[torch.Tensor | None],
        device: torch.device,
        chunk_size: int = 32,
    ) -> torch.Tensor:
        """Exact S2 ChunkedS2BCELoss on y_{1:T} conditioned on optional 1-slot `R_in(e_opt)`."""
        B = len(prompt_ids_list)
        emb_layer = self.embed_tokens
        w_dtype = emb_layer.weight.dtype

        seq_embs, pred_starts, target_lens = [], [], []
        for i in range(B):
            p_ids = torch.tensor(prompt_ids_list[i], dtype=torch.long, device=device)
            t_ids = torch.tensor(target_ids_list[i], dtype=torch.long, device=device)
            with torch.no_grad():
                e_x = emb_layer(p_ids)
                e_y_in = emb_layer(t_ids[:-1]) if len(t_ids) > 1 else torch.empty((0, self.d), dtype=w_dtype, device=device)
            rv = reinj_vecs[i]
            if rv is not None:
                seq_i = torch.cat([e_x, rv.to(w_dtype).unsqueeze(0), e_y_in], dim=0)
                pred_starts.append(len(p_ids))
            else:
                seq_i = torch.cat([e_x, e_y_in], dim=0)
                pred_starts.append(len(p_ids) - 1)
            seq_embs.append(seq_i)
            target_lens.append(len(t_ids))

        max_len = max(s.shape[0] for s in seq_embs)
        padded = torch.zeros((B, max_len, self.d), dtype=w_dtype, device=device)
        attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
        for i, seq_i in enumerate(seq_embs):
            L_i = seq_i.shape[0]
            padded[i, :L_i] = seq_i
            attn_mask[i, :L_i] = 1

        with self.use_adapter_mode("ctx"):
            h_all = self.hidden_from_embeds(padded, attention_mask=attn_mask)

        ex_losses = []
        for i in range(B):
            st = pred_starts[i]
            tl = target_lens[i]
            q_i = h_all[i, st : st + tl]
            y_i = torch.tensor(target_ids_list[i], dtype=torch.long, device=device)
            b_i = self.context_bias(q_i)
            ex_losses.append(chunked_s2_bce_loss(q_i, b_i, y_i, self.w_vocab, chunk_size=chunk_size))
        return sum(ex_losses) / float(B)

    @torch.no_grad()
    def generate_with_reinjection(
        self,
        prompt_ids: list[int],
        reinj_vec: torch.Tensor | None,
        eos_id: int,
        device: torch.device,
        max_new_tokens: int = 64,
        collect_sum_p_steps: int = 0,
    ) -> tuple[list[int], list[float]]:
        """Greedy S2 rollout on Hybrid DynamicCache right after optional 1-slot `R_in`."""
        emb_layer = self.embed_tokens
        w_dtype = emb_layer.weight.dtype
        e_x = emb_layer(torch.tensor(prompt_ids, dtype=torch.long, device=device))
        if reinj_vec is not None:
            init_emb = torch.cat([e_x, reinj_vec.to(w_dtype).unsqueeze(0)], dim=0).unsqueeze(0)
        else:
            init_emb = e_x.unsqueeze(0)

        gen_ids: list[int] = []
        sum_ps: list[float] = []
        with self.use_adapter_mode("ctx"):
            out = self.lm(inputs_embeds=init_emb, use_cache=True)
            past = out.past_key_values
            q = out.last_hidden_state[0, -1]
            for step in range(max_new_tokens):
                lg_raw = F.linear(q, self.w_vocab).float()
                if step < collect_sum_p_steps:
                    b_q = float(self.context_bias(q.unsqueeze(0)).item())
                    sum_ps.append(float(torch.sigmoid(lg_raw + b_q).double().sum().item()))
                nxt = int(lg_raw.argmax().item())
                if nxt == eos_id:
                    break
                gen_ids.append(nxt)
                nxt_emb = emb_layer(torch.tensor([[nxt]], dtype=torch.long, device=device))
                out = self.lm(inputs_embeds=nxt_emb, past_key_values=past, use_cache=True)
                past = out.past_key_values
                q = out.last_hidden_state[0, -1]
        return gen_ids, sum_ps

    @torch.no_grad()
    def generate_batch_from_embed_seqs(
        self,
        seq_embs: list[torch.Tensor],
        eos_id: int,
        device: torch.device,
        max_new_tokens: int = 64,
        batch_size: int = 25,
        collect_sum_p_steps: int = 0,
        return_step0_logits: bool = False,
    ) -> tuple[list[list[int]], list[list[float]], list[torch.Tensor] | None]:
        """Left-padded batched greedy decode on Hybrid DynamicCache (cos >= 0.99989 vs Batch-1)."""
        emb_layer = self.embed_tokens
        w_dtype = emb_layer.weight.dtype
        N = len(seq_embs)
        all_gens: list[list[int]] = [[] for _ in range(N)]
        all_sps: list[list[float]] = [[] for _ in range(N)]
        all_lg0: list[torch.Tensor] | None = ([] if return_step0_logits else None)

        with self.use_adapter_mode("ctx"):
            for s in range(0, N, batch_size):
                chunk = seq_embs[s : s + batch_size]
                B = len(chunk)
                max_l = max(int(x.shape[0]) for x in chunk)
                pad_e = torch.zeros((B, max_l, self.d), dtype=w_dtype, device=device)
                mask = torch.zeros((B, max_l), dtype=torch.long, device=device)
                for i, sq in enumerate(chunk):
                    L = int(sq.shape[0])
                    pad_e[i, max_l - L :] = sq.to(device=device, dtype=w_dtype)
                    mask[i, max_l - L :] = 1

                out = self.lm(inputs_embeds=pad_e, attention_mask=mask, use_cache=True)
                past = out.past_key_values
                q = out.last_hidden_state[:, -1, :]  # (B, d)
                done = [False] * B

                for step in range(max_new_tokens):
                    lg_raw = F.linear(q, self.w_vocab).float()  # (B, V)
                    if step == 0 and return_step0_logits and all_lg0 is not None:
                        for i in range(B):
                            all_lg0.append(lg_raw[i].detach().cpu())
                    if step < collect_sum_p_steps:
                        b_q = self.context_bias(q).float()
                        sp = torch.sigmoid(lg_raw + b_q.unsqueeze(1)).double().sum(dim=-1).cpu().tolist()
                        for i in range(B):
                            if not done[i]:
                                all_sps[s + i].append(float(sp[i]))
                    nxts = lg_raw.argmax(dim=-1).tolist()
                    all_done = True
                    for i, nxt in enumerate(nxts):
                        if not done[i]:
                            if int(nxt) == eos_id:
                                done[i] = True
                            else:
                                all_gens[s + i].append(int(nxt))
                                all_done = False
                    if all_done:
                        break
                    nxt_t = torch.tensor([[int(x)] for x in nxts], dtype=torch.long, device=device)
                    mask = torch.cat([mask, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
                    out = self.lm(inputs_embeds=emb_layer(nxt_t), attention_mask=mask, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    q = out.last_hidden_state[:, -1, :]
        return all_gens, all_sps, all_lg0

    @torch.no_grad()
    def generate_batch_with_reinjection(
        self,
        prompt_ids_list: list[list[int]],
        reinj_vecs: list[torch.Tensor | None],
        eos_id: int,
        device: torch.device,
        max_new_tokens: int = 64,
        batch_size: int = 25,
        collect_sum_p_steps: int = 0,
    ) -> tuple[list[list[int]], list[list[float]]]:
        emb_layer = self.embed_tokens
        w_dtype = emb_layer.weight.dtype
        seqs = []
        for p_ids, rv in zip(prompt_ids_list, reinj_vecs):
            e_x = emb_layer(torch.tensor(p_ids, dtype=torch.long, device=device))
            if rv is not None:
                seqs.append(torch.cat([e_x, rv.to(w_dtype).unsqueeze(0)], dim=0))
            else:
                seqs.append(e_x)
        gens, sps, _ = self.generate_batch_from_embed_seqs(
            seqs, eos_id, device, max_new_tokens=max_new_tokens,
            batch_size=batch_size, collect_sum_p_steps=collect_sum_p_steps,
        )
        return gens, sps

    def effective_menu_scale(self) -> torch.Tensor:
        return self.opt_head.menu_scale.float().clamp(MENU_SCALE_MIN, MENU_SCALE_MAX)

    def scale_q_for_dot(self, q_cut: torch.Tensor) -> torch.Tensor:
        return self.effective_menu_scale() * rms_norm_q(q_cut)

    def score_options(self, q_cut: torch.Tensor, opt_rep: torch.Tensor) -> torch.Tensor:
        q_hat = rms_norm_q(q_cut)
        scale = self.effective_menu_scale()
        return scale * (q_hat.unsqueeze(1) * opt_rep.float()).sum(dim=-1) + self.opt_head.b_opt.float()

    def score_options_detached_opt(self, q_cut: torch.Tensor, opt_rep: torch.Tensor) -> torch.Tensor:
        q_hat = rms_norm_q(q_cut)
        scale = self.effective_menu_scale().detach()
        return scale * (q_hat.unsqueeze(1) * opt_rep.detach().float()).sum(dim=-1) + self.opt_head.b_opt.detach().float()

    def reinject_vec(self, e_opt: torch.Tensor) -> torch.Tensor:
        return self.reinj_adapter(e_opt)

    def encode_prompt_last_q(
        self,
        prompt_ids_list: list[list[int]],
        pad_id: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Encode variable-length prompts under `ctx` mode and extract last real-token hidden states `(B, d)`."""
        B = len(prompt_ids_list)
        lens = [max(1, len(p)) for p in prompt_ids_list]
        max_l = max(lens)
        inp = torch.full((B, max_l), int(pad_id), dtype=torch.long, device=device)
        mask = torch.zeros((B, max_l), dtype=torch.long, device=device)
        for i, p in enumerate(prompt_ids_list):
            if p:
                inp[i, : len(p)] = torch.tensor(p, dtype=torch.long, device=device)
                mask[i, : len(p)] = 1
            else:
                mask[i, 0] = 1
        with self.use_adapter_mode("ctx"):
            h = self.hidden(inp, attention_mask=mask)
        idx = torch.tensor([l - 1 for l in lens], dtype=torch.long, device=device)
        return h[torch.arange(B, device=device), idx]

    def _encode_opt_lm_split(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Frozen L0..15 under no_grad -> trainable L16..23 (+ norm) under mode-locked checkpoint.

        Matches full `lm(input_ids, attention_mask, use_cache=False)` in `opt` mode bit-for-bit,
        saves activation memory & backward compute on frozen L0..15, and guarantees recomputation
        ALWAYS executes with `adapter_mode == 'opt'` even after `use_adapter_mode` exits!
        """
        lm = self.lm
        with torch.no_grad(), self.use_adapter_mode("base"):
            inputs_embeds = lm.embed_tokens(input_ids)
            B, S, _ = inputs_embeds.shape
            position_ids = torch.arange(S, device=inputs_embeds.device).view(1, 1, -1).expand(4, B, -1)
            text_position_ids = position_ids[0]
            rot_position_ids = position_ids[1:]
            mask_kwargs = {
                "config": lm.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "past_key_values": None,
                "position_ids": text_position_ids,
            }
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }
            position_embeddings = lm.rotary_emb(inputs_embeds, rot_position_ids)
            h = inputs_embeds
            for i in range(self.opt_split_layer):
                h = lm.layers[i](
                    h,
                    position_embeddings=position_embeddings,
                    attention_mask=causal_mask_mapping[lm.config.layer_types[i]],
                    position_ids=text_position_ids,
                    use_cache=False,
                )

        h_mid = h.detach()
        if self.training and self.opt_grad_ckpt:
            h_cur = h_mid.requires_grad_(True)
            for i in range(self.opt_split_layer, len(lm.layers)):
                layer_i = lm.layers[i]
                mask_i = causal_mask_mapping[lm.config.layer_types[i]]

                def _run_opt_layer(h_in, _layer=layer_i, _mask=mask_i):
                    with self.use_adapter_mode("opt"):
                        return _layer(
                            h_in,
                            position_embeddings=position_embeddings,
                            attention_mask=_mask,
                            position_ids=text_position_ids,
                            use_cache=False,
                        )

                h_cur = torch.utils.checkpoint.checkpoint(_run_opt_layer, h_cur, use_reentrant=False)
            return lm.norm(h_cur)

        with self.use_adapter_mode("opt"):
            h_cur = h_mid
            for i in range(self.opt_split_layer, len(lm.layers)):
                h_cur = lm.layers[i](
                    h_cur,
                    position_embeddings=position_embeddings,
                    attention_mask=causal_mask_mapping[lm.config.layer_types[i]],
                    position_ids=text_position_ids,
                    use_cache=False,
                )
            return lm.norm(h_cur)

    def encode_option_texts_ids(
        self,
        opt_ids_list: list[list[int]],
        pad_id: int,
        device: torch.device,
        eval_batch_size: int = 64,
    ) -> torch.Tensor:
        """Encode option token ID lists under `opt` mode (frozen L0..15 + opt-LoRA L16..23 + opt_bi + opt_head)."""
        N = len(opt_ids_list)
        if N == 0:
            return torch.empty((0, self.d), dtype=torch.float32, device=device)

        def _enc_chunk(chunk_ids: list[list[int]]) -> torch.Tensor:
            B = len(chunk_ids)
            max_l = max(max(1, len(x)) for x in chunk_ids)
            inp = torch.full((B, max_l), int(pad_id), dtype=torch.long, device=device)
            mask = torch.zeros((B, max_l), dtype=torch.long, device=device)
            for i, x in enumerate(chunk_ids):
                if x:
                    inp[i, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
                    mask[i, : len(x)] = 1
                else:
                    mask[i, 0] = 1
            h_lm = self._encode_opt_lm_split(inp, mask)
            pad_bool = mask == 0
            h_bi = self.opt_bi(h_lm.float(), src_key_padding_mask=pad_bool)
            return self.opt_head(h_bi, mask == 1)

        if self.training or N <= eval_batch_size:
            return _enc_chunk(opt_ids_list)
        outs = []
        for s in range(0, N, eval_batch_size):
            outs.append(_enc_chunk(opt_ids_list[s : s + eval_batch_size]))
        return torch.cat(outs, dim=0)

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return {n: p.detach().cpu().clone() for n, p in self.named_parameters() if p.requires_grad}

    def load_trainable_state_dict(self, state: dict[str, torch.Tensor], strict: bool = True) -> int:
        p_map = dict(self.named_parameters())
        loaded = 0
        missing = []
        for k, v in state.items():
            if k in p_map:
                p_map[k].data.copy_(v.to(device=p_map[k].device, dtype=p_map[k].dtype))
                loaded += 1
            else:
                missing.append(k)
        if strict and missing:
            raise KeyError(f"Unexpected keys in trainable_state_dict: {missing[:5]}")
        return loaded

    def load_p1_warmstart(self, ckpt_path: str | Path) -> int:
        """Load Stage-1 `ctx-LoRA` + `b_head` weights cleanly into Stage-2 model."""
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck["trainable_state"] if "trainable_state" in ck else ck
        return self.load_trainable_state_dict(sd, strict=False)


def configure_14a_stage2_optim(
    model: HybridOMM35LM,
    ctx_lr: float = 1.2e-4,
    opt_lora_lr: float = 1.0e-4,
    opt_head_lr: float = 1.5e-4,
    scalar_lr: float = 5e-3,
    ctx_wd: float = 0.01,
    opt_lora_wd: float = 0.01,
    opt_head_wd: float = 0.015,
) -> tuple[list[dict], dict]:
    """Configure 14a Stage-2 optimizer groups (fixing 13d's opt-LoRA starvation: 1.0e-4 vs 2.5e-5)."""
    trunk_decay, trunk_nodecay = [], []
    opt_lora_decay, opt_lora_nodecay = [], []
    reinj_decay, opt_head_decay, opt_head_nodecay, opt_scalars = [], [], [], []
    counts = {
        "ctx_lora": 0, "b_head": 0, "opt_lora": 0,
        "opt_bi": 0, "opt_head": 0, "reinj_adapter": 0,
    }

    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_opt_lora = "opt_lora_" in n
        is_trunk = (not is_opt_lora) and (
            n.endswith(".lora_A") or n.endswith(".lora_B") or n.startswith("b_head.")
        )
        is_decay = (p.ndim >= 2) and (not n.startswith("b_head."))

        if is_trunk:
            (trunk_decay if is_decay else trunk_nodecay).append(p)
            counts["b_head" if n.startswith("b_head.") else "ctx_lora"] += p.numel()
        elif is_opt_lora:
            (opt_lora_decay if is_decay else opt_lora_nodecay).append(p)
            counts["opt_lora"] += p.numel()
        else:
            if p.ndim == 0 and n.startswith("opt_head."):
                opt_scalars.append(p)
            elif is_decay and n.startswith("reinj_adapter."):
                reinj_decay.append(p)
            elif is_decay:
                opt_head_decay.append(p)
            else:
                opt_head_nodecay.append(p)
            if n.startswith("opt_bi."):
                counts["opt_bi"] += p.numel()
            elif n.startswith("reinj_adapter."):
                counts["reinj_adapter"] += p.numel()
            else:
                counts["opt_head"] += p.numel()

    groups = []
    if trunk_decay:
        groups.append({"params": trunk_decay, "lr": ctx_lr, "weight_decay": ctx_wd})
    if trunk_nodecay:
        groups.append({"params": trunk_nodecay, "lr": ctx_lr, "weight_decay": 0.0})
    if opt_lora_decay:
        groups.append({"params": opt_lora_decay, "lr": opt_lora_lr, "weight_decay": opt_lora_wd})
    if opt_lora_nodecay:
        groups.append({"params": opt_lora_nodecay, "lr": opt_lora_lr, "weight_decay": 0.0})
    if reinj_decay:
        groups.append({"params": reinj_decay, "lr": opt_head_lr, "weight_decay": 0.01})
    if opt_head_decay:
        groups.append({"params": opt_head_decay, "lr": opt_head_lr, "weight_decay": opt_head_wd})
    if opt_head_nodecay:
        groups.append({"params": opt_head_nodecay, "lr": opt_head_lr, "weight_decay": 0.0})
    if opt_scalars:
        groups.append({"params": opt_scalars, "lr": scalar_lr, "weight_decay": 0.0})

    counts["total_trainable"] = sum(counts.values())
    counts["total_frozen"] = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return groups, counts


# ==============================================================================
# 5. HYBRID DynamicCache SNAPSHOT/RESTORE & APPEND-ONLY LEVEL-2 DECODER (14a)
# ==============================================================================

def snapshot_hybrid_cache(cache) -> list[dict]:
    """Capture exact lightweight snapshot of all 18 DeltaNet states + 6 Attention KV lengths (< 0.1 ms)."""
    snaps = []
    for layer in cache.layers:
        if hasattr(layer, "recurrent_states"):
            snaps.append({
                "kind": "linear",
                "conv_states": {k: (v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)) for k, v in layer.conv_states.items()},
                "recurrent_states": {k: (v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)) for k, v in layer.recurrent_states.items()},
                "has_previous_state": dict(layer.has_previous_state),
                "is_conv": dict(layer.is_conv_states_initialized),
                "is_rec": dict(layer.is_recurrent_states_initialized),
            })
        else:
            seq_l = int(layer.keys.shape[-2]) if (getattr(layer, "keys", None) is not None) else 0
            snaps.append({"kind": "attn", "seq_len": seq_l})
    return snaps


def restore_hybrid_cache(cache, snaps: list[dict]):
    """Restore exact DeltaNet recurrent/conv states and Attention KV lengths bit-for-bit."""
    for layer, sn in zip(cache.layers, snaps):
        if sn["kind"] == "linear":
            layer.conv_states = {k: (v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)) for k, v in sn["conv_states"].items()}
            layer.recurrent_states = {k: (v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)) for k, v in sn["recurrent_states"].items()}
            layer.has_previous_state = dict(sn["has_previous_state"])
            layer.is_conv_states_initialized = dict(sn["is_conv"])
            layer.is_recurrent_states_initialized = dict(sn["is_rec"])
        else:
            seq_l = sn["seq_len"]
            if getattr(layer, "keys", None) is not None:
                layer.keys = layer.keys[:, :, :seq_l, :]
                layer.values = layer.values[:, :, :seq_l, :]


def key_prefix_ids(tok, key: str) -> list[int]:
    return tok.encode(f"{json.dumps(key)}: ", add_special_tokens=False)


def value_target_ids(tok, val, eos_id: int, max_val_tokens: int = 96) -> list[int]:
    v_str = json.dumps(val, ensure_ascii=False)
    ids = tok.encode(v_str, add_special_tokens=False)[:max_val_tokens]
    return ids + [eos_id]


def encode_tool_response_block_ids(tok, tool_response_str: str, max_resp_tokens: int = 192) -> list[int]:
    head = tok.encode("}\n<tool_response>\n", add_special_tokens=False)
    body = tok.encode(str(tool_response_str), add_special_tokens=False)[:max_resp_tokens]
    tail = tok.encode("\n</tool_response>\n", add_special_tokens=False)
    return head + body + tail


def format_param_opt_14a(tool_name: str, key: str, param_spec: dict | None = None, drop_meta: bool = False) -> str:
    if drop_meta or not param_spec:
        return f"PARAM: {tool_name} | {key}"
    ptype = str(param_spec.get("type", "") or "").strip()
    pdesc = str(param_spec.get("desc", "") or "").strip()
    parts = [f"PARAM: {tool_name}", key]
    if ptype:
        parts.append(ptype)
    if pdesc:
        parts.append(pdesc)
    return " | ".join(parts)


def format_proceed_opt_14a(tool_opt_text: str) -> str:
    return f"PROCEED: {tool_opt_text}"


def format_missing_opt_14a(tool_name: str, key: str, param_spec: dict | None = None) -> str:
    if not param_spec:
        return f"MISSING: {tool_name} | {key}"
    ptype = str(param_spec.get("type", "") or "").strip()
    pdesc = str(param_spec.get("desc", "") or "").strip()
    parts = [f"MISSING: {tool_name}", key]
    if ptype:
        parts.append(ptype)
    if pdesc:
        parts.append(pdesc)
    return " | ".join(parts)


def format_clarify_cue_14a(key: str, param_spec: dict | None = None) -> str:
    pdesc = str((param_spec or {}).get("desc", "") or "").strip().rstrip(".")
    if pdesc:
        return f"\n[CLARIFY: {key} ({pdesc})]\n"
    return f"\n[CLARIFY: {key}]\n"


@torch.no_grad()
def score_l2_completeness_14a(
    model,
    q_cut: torch.Tensor,
    e_proceed: torch.Tensor,
    e_missing_opts: torch.Tensor,
    req_keys: list[str],
    delta_missing: float = 0.0,
    check_perm_rng: np.random.Generator | None = None,
) -> dict:
    """Score Level-2 pre-JSON completeness submenu `{PROCEED} U {MISSING(req_k)}` at `q_cut`."""
    if len(req_keys) == 0:
        return {
            "decision": "PROCEED",
            "missing_key": None,
            "missing_idx": -1,
            "proceed_lg": 0.0,
            "best_missing_lg": -999.0,
            "best_missing_key_raw": None,
            "margin_proceed_minus_missing": 999.0,
            "order_diff": 0.0,
        }
    e_bank = torch.cat([e_proceed.float().unsqueeze(0), e_missing_opts.float()], dim=0).unsqueeze(0)
    lg = model.score_options(q_cut, e_bank)[0]

    order_diff = 0.0
    if check_perm_rng is not None and e_bank.shape[1] > 1:
        perm = check_perm_rng.permutation(e_bank.shape[1]).tolist()
        lg_p = model.score_options(q_cut, e_bank[:, perm, :])[0]
        order_diff = float((lg_p - lg[perm]).abs().max().item())

    proc_lg = float(lg[0].item())
    miss_lgs = lg[1:]
    best_m_idx = int(miss_lgs.argmax().item())
    best_m_lg = float(miss_lgs[best_m_idx].item())

    lg_adj = lg.clone()
    lg_adj[1:] = lg_adj[1:] + float(delta_missing)
    win = int(lg_adj.argmax().item())
    if win == 0:
        return {
            "decision": "PROCEED",
            "missing_key": None,
            "missing_idx": -1,
            "proceed_lg": proc_lg,
            "best_missing_lg": best_m_lg,
            "best_missing_key_raw": req_keys[best_m_idx],
            "margin_proceed_minus_missing": proc_lg - best_m_lg,
            "order_diff": order_diff,
        }
    return {
        "decision": "MISSING",
        "missing_key": req_keys[win - 1],
        "missing_idx": win - 1,
        "proceed_lg": proc_lg,
        "best_missing_lg": best_m_lg,
        "best_missing_key_raw": req_keys[best_m_idx],
        "margin_proceed_minus_missing": proc_lg - best_m_lg,
        "order_diff": order_diff,
    }


@torch.no_grad()
def decode_level2_kv_14a(
    model,
    p_ids: list[int],
    r_tool: torch.Tensor,
    e_param_opts: torch.Tensor,
    e_done: torch.Tensor,
    schema_keys: list[str],
    tok,
    eos_id: int,
    device: torch.device,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int] | None = None,
    e_sub_param_map: dict[str, tuple[list[str], torch.Tensor]] | None = None,
    delta_done: float = 0.0,
    max_new_tokens: int = 128,
    max_keys: int = 8,
    past_ctx=None,
    cur_pos_init: int | None = None,
    check_l2_order_perm: np.random.Generator | None = None,
    return_kv: bool = False,
) -> dict:
    """Append-only Hybrid DeltaNet+Attention Level-2 decoder with exact snapshot/restore on trailing comma."""
    lm = model.lm
    emb_layer = model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    K = len(schema_keys)
    sub_map = e_sub_param_map or {}
    if close_brace_ids is None:
        close_brace_ids = tok.encode("}", add_special_tokens=False)

    if K == 0 and not return_kv:
        return {
            "json_str": "{}", "emitted_keys": [], "n_l2_hops": 0, "n_val_tokens": 0,
            "hit_token_cap": False, "l2_order_diff": 0.0, "step_margins": [],
        }

    ctx_cm = model.use_adapter_mode("ctx") if hasattr(model, "use_adapter_mode") else contextlib.nullcontext()
    with ctx_cm:
        if past_ctx is None:
            ids_t = torch.tensor([p_ids], dtype=torch.long, device=device)
            out_p = lm(input_ids=ids_t, use_cache=True)
            past = out_p.past_key_values
            L_p = len(p_ids)
        else:
            past = past_ctx
            L_p = int(cur_pos_init) if cur_pos_init is not None else int(past.get_seq_length())

        e_open = emb_layer(torch.tensor(open_brace_ids, dtype=torch.long, device=device))
        init_slots = torch.cat([r_tool.to(w_dtype).unsqueeze(0), e_open], dim=0).unsqueeze(0)
        L_init = int(init_slots.shape[1])
        out_init = lm(inputs_embeds=init_slots, past_key_values=past, use_cache=True)
        past = out_init.past_key_values
        q_cut = out_init.last_hidden_state[:, -1, :]
        cur_pos = L_p + L_init

        if K == 0:
            res = {
                "json_str": "{}", "emitted_keys": [], "n_l2_hops": 0, "n_val_tokens": 0,
                "hit_token_cap": False, "l2_order_diff": 0.0, "step_margins": [],
            }
            if return_kv:
                res["past"] = past
                res["cur_pos"] = cur_pos
            return res

        e_bank = torch.cat([e_param_opts.float(), e_done.float().unsqueeze(0)], dim=0)
        done_idx = K
        rem_indices = list(range(K))
        filled_parts: list[str] = []
        emitted_keys: list[str] = []
        n_l2_hops = 0
        n_val_tokens = 0
        hit_token_cap = False
        l2_order_diff = 0.0
        step_margins: list[float] = []
        comma_emb = emb_layer(torch.tensor(comma_sep_ids, dtype=torch.long, device=device)).unsqueeze(0)
        L_comma = int(comma_emb.shape[1])
        close_emb = emb_layer(torch.tensor(close_brace_ids, dtype=torch.long, device=device)).unsqueeze(0)
        L_close = int(close_emb.shape[1])
        pre_comma_snap = None

        def greedy_val_decode(h_v_init, past_cur, pos_cur):
            nonlocal n_val_tokens, hit_token_cap
            val_ids: list[int] = []
            h_v = h_v_init
            p_c = past_cur
            cp = pos_cur
            budget = max(0, max_new_tokens - n_val_tokens)
            for _ in range(budget):
                v_lg = F.linear(h_v, model.w_vocab)
                nxt = int(v_lg.argmax(dim=-1).item())
                if nxt == eos_id:
                    break
                val_ids.append(nxt)
                n_val_tokens += 1
                nxt_emb = emb_layer(torch.tensor([[nxt]], dtype=torch.long, device=device))
                out_s = lm(inputs_embeds=nxt_emb, past_key_values=p_c, use_cache=True)
                p_c = out_s.past_key_values
                h_v = out_s.last_hidden_state[:, -1:, :]
                cp += 1
            else:
                if budget == 0 or (len(val_ids) == budget):
                    v_lg = F.linear(h_v, model.w_vocab)
                    if int(v_lg.argmax(dim=-1).item()) != eos_id:
                        hit_token_cap = True
            return val_ids, p_c, cp

        for _ in range(min(max_keys, K)):
            if not rem_indices:
                break
            cand_idx = rem_indices + [done_idx]
            e_cand = e_bank[torch.tensor(cand_idx, dtype=torch.long, device=device)].unsqueeze(0)
            lg = model.score_options(q_cut, e_cand)[0].clone()

            if check_l2_order_perm is not None and len(cand_idx) > 1:
                perm = check_l2_order_perm.permutation(len(cand_idx)).tolist()
                lg_perm = model.score_options(q_cut, e_cand[:, perm, :])[0]
                diff = float((lg_perm - lg[perm]).abs().max().item())
                if diff > l2_order_diff:
                    l2_order_diff = diff

            n_l2_hops += 1
            best_param_pos = int(lg[:-1].argmax().item())
            step_margins.append(float((lg[best_param_pos] - lg[-1]).item()))

            lg[-1] = lg[-1] + float(delta_done)
            win_pos = int(lg.argmax().item())
            win_idx = cand_idx[win_pos]
            if win_idx == done_idx:
                break

            win_key = schema_keys[win_idx]
            rem_indices.remove(win_idx)
            emitted_keys.append(win_key)
            pre_comma_snap = None

            r_param = model.reinject_vec(e_param_opts[win_idx : win_idx + 1].float())[0].to(w_dtype).unsqueeze(0)
            k_ids = key_prefix_ids(tok, win_key)
            k_emb = emb_layer(torch.tensor(k_ids, dtype=torch.long, device=device))

            if win_key in sub_map and len(sub_map[win_key][0]) > 0:
                sub_keys, e_sub_opts = sub_map[win_key]
                Ks = len(sub_keys)
                sub_init = torch.cat([k_emb, r_param, e_open], dim=0).unsqueeze(0)
                out_si = lm(inputs_embeds=sub_init, past_key_values=past, use_cache=True)
                past = out_si.past_key_values
                q_sub = out_si.last_hidden_state[:, -1, :]
                cur_pos += int(sub_init.shape[1])

                e_sub_bank = torch.cat([e_sub_opts.float(), e_done.float().unsqueeze(0)], dim=0)
                sub_done_idx = Ks
                sub_rem = list(range(Ks))
                sub_parts: list[str] = []
                sub_pre_comma_snap = None

                for _s in range(Ks):
                    if not sub_rem:
                        break
                    scand = sub_rem + [sub_done_idx]
                    e_sc = e_sub_bank[torch.tensor(scand, dtype=torch.long, device=device)].unsqueeze(0)
                    slg = model.score_options(q_sub, e_sc)[0].clone()
                    if check_l2_order_perm is not None and len(scand) > 1:
                        sperm = check_l2_order_perm.permutation(len(scand)).tolist()
                        slg_p = model.score_options(q_sub, e_sc[:, sperm, :])[0]
                        sdiff = float((slg_p - slg[sperm]).abs().max().item())
                        if sdiff > l2_order_diff:
                            l2_order_diff = sdiff
                    n_l2_hops += 1
                    slg[-1] = slg[-1] + float(delta_done)
                    swin_idx = scand[int(slg.argmax().item())]
                    if swin_idx == sub_done_idx:
                        break
                    swin_key = sub_keys[swin_idx]
                    sub_rem.remove(swin_idx)
                    sub_pre_comma_snap = None

                    r_sub = model.reinject_vec(e_sub_opts[swin_idx : swin_idx + 1].float())[0].to(w_dtype).unsqueeze(0)
                    sk_ids = key_prefix_ids(tok, swin_key)
                    sk_slots = torch.cat([emb_layer(torch.tensor(sk_ids, dtype=torch.long, device=device)), r_sub], dim=0).unsqueeze(0)
                    out_sk = lm(inputs_embeds=sk_slots, past_key_values=past, use_cache=True)
                    past = out_sk.past_key_values
                    h_sv = out_sk.last_hidden_state[:, -1:, :]
                    cur_pos += int(sk_slots.shape[1])

                    sv_ids, past, cur_pos = greedy_val_decode(h_sv, past, cur_pos)
                    sv_str = tok.decode(sv_ids, skip_special_tokens=True).strip()
                    sub_parts.append(f"{json.dumps(swin_key)}: {sv_str}")

                    if hit_token_cap or not sub_rem:
                        break
                    sub_pre_comma_snap = snapshot_hybrid_cache(past)
                    out_sc = lm(inputs_embeds=comma_emb, past_key_values=past, use_cache=True)
                    past = out_sc.past_key_values
                    q_sub = out_sc.last_hidden_state[:, -1, :]
                    cur_pos += L_comma

                if sub_pre_comma_snap is not None:
                    restore_hybrid_cache(past, sub_pre_comma_snap)
                    cur_pos -= L_comma
                out_cl = lm(inputs_embeds=close_emb, past_key_values=past, use_cache=True)
                past = out_cl.past_key_values
                cur_pos += L_close
                filled_parts.append(f"{json.dumps(win_key)}: " + "{" + ", ".join(sub_parts) + "}")
            else:
                k_slots = torch.cat([k_emb, r_param], dim=0).unsqueeze(0)
                out_k = lm(inputs_embeds=k_slots, past_key_values=past, use_cache=True)
                past = out_k.past_key_values
                h_v = out_k.last_hidden_state[:, -1:, :]
                cur_pos += int(k_slots.shape[1])

                val_ids, past, cur_pos = greedy_val_decode(h_v, past, cur_pos)
                val_str = tok.decode(val_ids, skip_special_tokens=True).strip()
                filled_parts.append(f"{json.dumps(win_key)}: {val_str}")

            if hit_token_cap or not rem_indices:
                break

            if return_kv:
                pre_comma_snap = snapshot_hybrid_cache(past)
            out_c = lm(inputs_embeds=comma_emb, past_key_values=past, use_cache=True)
            past = out_c.past_key_values
            q_cut = out_c.last_hidden_state[:, -1, :]
            cur_pos += L_comma

        if return_kv and pre_comma_snap is not None:
            restore_hybrid_cache(past, pre_comma_snap)
            cur_pos -= L_comma

        out_str = "{" + ", ".join(filled_parts) + "}"
        res = {
            "json_str": out_str,
            "emitted_keys": emitted_keys,
            "n_l2_hops": n_l2_hops,
            "n_val_tokens": n_val_tokens,
            "hit_token_cap": hit_token_cap,
            "l2_order_diff": l2_order_diff,
            "step_margins": step_margins,
        }
        if return_kv:
            res["past"] = past
            res["cur_pos"] = cur_pos
        return res


# ==============================================================================
# 6. FP32-THEN-BF16 MERGED SERVING & FP8 QUANTIZATION (186 HYBRID LINEARS)
# ==============================================================================

@torch.no_grad()
def _fuse_hybrid_qwen35_trunk(
    unmerged: HybridOMM35LM,
    model_id: str,
    mode: str,
    device: torch.device,
) -> tuple[Qwen3_5ForConditionalGeneration, dict]:
    """Load clean Qwen3_5ForConditionalGeneration and fuse `ctx` (186) or `opt` (62) LoRA in FP32 -> BF16."""
    assert mode in ("ctx", "opt")
    fused = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.bfloat16, local_files_only=True
    ).to(device).eval()
    for p in fused.parameters():
        p.requires_grad = False

    n_fused = 0
    for li, (u_layer, f_layer) in enumerate(zip(unmerged.lm.layers, fused.model.language_model.layers)):
        for sub_name, u_mod in u_layer.named_modules():
            if not isinstance(u_mod, HybridDualLoRALinear):
                continue
            parts = sub_name.split(".")
            f_mod = f_layer
            for p_attr in parts:
                f_mod = getattr(f_mod, p_attr)
            assert isinstance(f_mod, nn.Linear), f"Expected nn.Linear at {li}.{sub_name}"
            if mode == "ctx":
                w_fp32 = u_mod.base.weight.detach().float() + (
                    (u_mod.lora_B.detach().float() @ u_mod.lora_A.detach().float()) * u_mod.ctx_scale
                )
                f_mod.weight.data.copy_(w_fp32.to(device=f_mod.weight.device, dtype=torch.bfloat16))
                n_fused += 1
            elif mode == "opt" and u_mod.has_opt_lora:
                w_fp32 = u_mod.base.weight.detach().float() + (
                    (u_mod.opt_lora_B.detach().float() @ u_mod.opt_lora_A.detach().float()) * u_mod.opt_scale
                )
                f_mod.weight.data.copy_(w_fp32.to(device=f_mod.weight.device, dtype=torch.bfloat16))
                n_fused += 1

    expected = 186 if mode == "ctx" else 62
    assert n_fused == expected, f"Expected {expected} fused linears for mode={mode}, got {n_fused}"
    return fused, {"mode": mode, "n_fused_linears": n_fused}


class FusedHybridOptEncoder14a(nn.Module):
    """Offline fused opt-LoRA encoder (62 linears fused in L16..23, plain BF16 nn.Linear)."""

    def __init__(self, unmerged: HybridOMM35LM, model_id: str, device: torch.device):
        super().__init__()
        self.base, self.merge_meta = _fuse_hybrid_qwen35_trunk(unmerged, model_id, "opt", device)
        self.d = int(unmerged.d)
        self.opt_bi = copy.deepcopy(unmerged.opt_bi).to(device=device, dtype=torch.float32).eval()
        self.opt_head = copy.deepcopy(unmerged.opt_head).to(device=device, dtype=torch.float32).eval()
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    @torch.no_grad()
    def encode_option_texts_ids(self, opt_ids_list: list[list[int]], pad_id: int, device: torch.device, eval_batch_size: int = 64) -> torch.Tensor:
        N = len(opt_ids_list)
        if N == 0:
            return torch.empty((0, self.d), dtype=torch.float32, device=device)
        outs = []
        for s in range(0, N, eval_batch_size):
            chunk = opt_ids_list[s : s + eval_batch_size]
            B = len(chunk)
            max_l = max(max(1, len(x)) for x in chunk)
            inp = torch.full((B, max_l), int(pad_id), dtype=torch.long, device=device)
            mask = torch.zeros((B, max_l), dtype=torch.long, device=device)
            for i, x in enumerate(chunk):
                if x:
                    inp[i, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
                    mask[i, : len(x)] = 1
                else:
                    mask[i, 0] = 1
            h_lm = self.base.model.language_model(input_ids=inp, attention_mask=mask, use_cache=False).last_hidden_state
            h_bi = self.opt_bi(h_lm.float(), src_key_padding_mask=(mask == 0))
            outs.append(self.opt_head(h_bi, mask == 1))
        return torch.cat(outs, dim=0)


class MergedHybridCtxServer14a(nn.Module):
    """Serving-only FP32-then-BF16 fused ctx-LoRA server (186 plain nn.Linear, frozen visual intact)."""

    def __init__(self, unmerged: HybridOMM35LM, model_id: str, device: torch.device):
        super().__init__()
        self.base, self.merge_meta = _fuse_hybrid_qwen35_trunk(unmerged, model_id, "ctx", device)
        self.d = int(unmerged.d)
        self.b_head = copy.deepcopy(unmerged.b_head).to(device=device, dtype=torch.float32).eval()
        self.b_opt = nn.Parameter(unmerged.opt_head.b_opt.detach().clone().to(device=device, dtype=torch.float32), requires_grad=False)
        self.menu_scale = nn.Parameter(
            unmerged.effective_menu_scale().detach().clone().to(device=device, dtype=torch.float32), requires_grad=False
        )
        self.reinj_adapter = copy.deepcopy(unmerged.reinj_adapter).to(device=device, dtype=torch.float32).eval()
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    @property
    def lm(self):
        return self.base.model.language_model

    @property
    def embed_tokens(self):
        return self.base.model.language_model.embed_tokens

    @property
    def w_vocab(self) -> torch.Tensor:
        return self.base.lm_head.weight

    def hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.lm(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state

    def context_bias(self, q: torch.Tensor) -> torch.Tensor:
        return self.b_head(q.float()).squeeze(-1)

    def menu_local_token_logits(self, q: torch.Tensor, menu_ids: torch.Tensor) -> torch.Tensor:
        """Strictly menu-local S2 logits reading ONLY the K rows in `menu_ids` + `b(q_t)`."""
        w_m = self.w_vocab[menu_ids]  # (B, K, d)
        dots = (w_m.float() * q.float().unsqueeze(1)).sum(dim=-1)  # (B, K)
        return dots + self.context_bias(q).unsqueeze(1)

    def reinject_vec(self, e_opt: torch.Tensor) -> torch.Tensor:
        return self.reinj_adapter(e_opt)

    def score_options(self, q_cut: torch.Tensor, opt_rep: torch.Tensor) -> torch.Tensor:
        return self.menu_scale.float() * (rms_norm_q(q_cut).unsqueeze(1) * opt_rep.float()).sum(dim=-1) + self.b_opt.float()


class QuantizableHybridCtxServer14a(MergedHybridCtxServer14a):
    """Supports per-channel FP8 E4M3 weight-only quantization of all 186 fused text-trunk Linears."""

    def __init__(self, unmerged: HybridOMM35LM, model_id: str, device: torch.device):
        super().__init__(unmerged, model_id, device)
        # Keep untied reference safety (embed_tokens & lm_head remain untouched in FP8 trunk quantization)

    @torch.no_grad()
    def apply_fp8_e4m3_trunk(self, device: torch.device) -> dict:
        fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
        n_q = 0
        rel_rmses = []
        max_abs = 0.0
        for layer in self.lm.layers:
            for mod in layer.modules():
                if isinstance(mod, nn.Linear):
                    w = mod.weight.detach().float()
                    scale = (w.abs().amax(dim=-1, keepdim=True) / fp8_max).clamp_min(1e-8)
                    wq = (w / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn).float() * scale
                    err = (w - wq)
                    rel_rmses.append(float(err.pow(2).mean().sqrt().item() / max(1e-8, float(w.pow(2).mean().sqrt().item()))))
                    max_abs = max(max_abs, float(err.abs().max().item()))
                    mod.weight.data.copy_(wq.to(device=device, dtype=torch.bfloat16))
                    n_q += 1
        assert n_q == 186, f"Expected 186 quantized text-trunk linears, got {n_q}"
        return {
            "arm": "fp8_e4m3",
            "n_trunk_linears_quantized": n_q,
            "trunk_mean_rel_rmse": round(float(np.mean(rel_rmses)), 5),
            "trunk_max_abs_err": round(max_abs, 5),
            "w_vocab_quantized": False,
            "visual_quantized": False,
        }


# ==============================================================================
# 7. PURE-PYTORCH QWEN3.5 VLM IMAGE PATCHIFIER (FOR GATE 7 VISION NON-REGRESSION)
# ==============================================================================

def encode_rgb_for_qwen35(
    rgb_u8: np.ndarray,
    prompt_text: str,
    tok,
    device: torch.device,
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    merge_size: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Qwen3.5 vision patchification for `(H, W, 3)` uint8 RGB images (H, W multiples of 32)."""
    x = rgb_u8.astype(np.float32).transpose(2, 0, 1) / 255.0
    x = (x - 0.5) / 0.5
    patches = np.repeat(x[None, ...], temporal_patch_size, axis=0)
    grid_t = patches.shape[0] // temporal_patch_size
    grid_h = x.shape[1] // patch_size
    grid_w = x.shape[2] // patch_size
    patches = patches.reshape(
        grid_t, temporal_patch_size, 3,
        grid_h // merge_size, merge_size, patch_size,
        grid_w // merge_size, merge_size, patch_size,
    )
    patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    flatten_patches = patches.reshape(grid_t * grid_h * grid_w, 3 * temporal_patch_size * patch_size * patch_size)
    n_vis_toks = (grid_t * grid_h * grid_w) // (merge_size * merge_size)
    img_str = "<|vision_start|>" + ("<|image_pad|>" * n_vis_toks) + "<|vision_end|>"
    full_txt = f"<|im_start|>user\n{img_str}{prompt_text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ids = torch.tensor([tok.encode(full_txt, add_special_tokens=False)], dtype=torch.long, device=device)
    img_pad_id = int(tok.convert_tokens_to_ids("<|image_pad|>"))
    mm_type = (ids == img_pad_id).long()
    pv = torch.from_numpy(flatten_patches).to(device=device, dtype=torch.bfloat16)
    grid = torch.tensor([[grid_t, grid_h, grid_w]], dtype=torch.long, device=device)
    return ids, pv, grid, mm_type
