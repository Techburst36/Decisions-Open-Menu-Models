#!/usr/bin/env python3
"""14c Bottleneck Option Encoder + Exact P1 S2-Bernoulli KL & Weight Anchor Utilities."""
import contextlib
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EXP14A_DIR = REPO_ROOT / "experiments" / "14a_qwen35_08b_hybrid"
if str(EXP14A_DIR) not in sys.path:
    sys.path.insert(0, str(EXP14A_DIR))

from hybrid_omm_model import (  # noqa: E402
    MENU_SCALE_INIT,
    QWEN35_MODEL_ID,
    HybridOMM35LM,
    rms_norm_q,
)


class BottleneckOptBi14c(nn.Module):
    """1-layer bottleneck bidirectional option encoder (1024 -> 512, ~2.62M params vs 14b's 16.78M)."""

    def __init__(
        self,
        d_in: int,
        d_bi: int = 512,
        nhead: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.20,
        proj_dropout: float = 0.15,
    ):
        super().__init__()
        self.d_in = int(d_in)
        self.d_bi = int(d_bi)
        self.proj_in = nn.Linear(d_in, d_bi)
        self.in_ln = nn.LayerNorm(d_bi)
        self.in_drop = nn.Dropout(proj_dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_bi,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=1)

    def forward(self, x: torch.Tensor, src_key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.in_drop(self.in_ln(self.proj_in(x.float())))
        return self.encoder(h, src_key_padding_mask=src_key_padding_mask)


class BottleneckOptionHead14c(nn.Module):
    """Attention-pool in bottleneck space (512) and project to d_out (1024), NO `+ pooled` skip (~0.92M params)."""

    def __init__(
        self,
        d_bi: int,
        d_out: int,
        target_rms: float,
        dropout: float = 0.15,
        menu_scale_init: float = MENU_SCALE_INIT,
    ):
        super().__init__()
        self.in_norm = nn.LayerNorm(d_bi)
        self.attn_score = nn.Sequential(
            nn.Linear(d_bi, d_bi // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_bi // 2, 1),
        )
        self.proj = nn.Sequential(
            nn.Linear(d_bi, d_bi),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_bi, d_out),
        )
        self.out_gain = nn.Parameter(torch.full((d_out,), float(target_rms), dtype=torch.float32))
        self.b_opt = nn.Parameter(torch.tensor(-math.log(15.0), dtype=torch.float32))
        self.menu_scale = nn.Parameter(torch.tensor(float(menu_scale_init), dtype=torch.float32))

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        hn = self.in_norm(h.float())
        a = self.attn_score(hn).squeeze(-1)
        a = a.masked_fill(~mask, -1e9)
        w = torch.softmax(a, dim=-1).unsqueeze(-1)
        pooled = (hn * w).sum(dim=1)
        v = self.proj(pooled)
        v_rms = v.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        return (v / v_rms) * self.out_gain


class BottleneckReinjectionAdapter14c(nn.Module):
    """Orthogonal residual reinjection adapter with bottlenecked MLP (1024 -> 512 -> 1024, ~2.10M params)."""

    def __init__(self, d: int, target_rms: float, mlp_dim: int = 512, dropout: float = 0.15):
        super().__init__()
        self.in_ln = nn.LayerNorm(d)
        self.in_proj = nn.Linear(d, d, bias=False)
        nn.init.orthogonal_(self.in_proj.weight)
        self.mlp_ln = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, d),
        )
        nn.init.zeros_(self.mlp[3].weight)
        nn.init.zeros_(self.mlp[3].bias)
        self.out_gain = nn.Parameter(torch.full((d,), float(target_rms), dtype=torch.float32))

    def forward(self, e_opt: torch.Tensor) -> torch.Tensor:
        base_x = self.in_proj(self.in_ln(e_opt.float()))
        h = base_x + self.mlp(self.mlp_ln(base_x))
        h_rms = h.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        return (h / h_rms) * self.out_gain


class HybridOMM35LM14c(HybridOMM35LM):
    """Qwen3.5-0.8B Hybrid OMM with bottlenecked 1-layer opt_bi (<= 5.7M total heads) + train-only option noise."""

    def __init__(
        self,
        model_id: str = QWEN35_MODEL_ID,
        opt_split_layer: int = 16,
        ctx_lora_r: int = 32,
        ctx_lora_alpha: float = 64.0,
        opt_lora_r: int = 8,
        opt_lora_alpha: float = 16.0,
        ctx_dropout: float = 0.05,
        opt_dropout: float = 0.15,
        head_dropout: float = 0.15,
        opt_bi_dim: int = 512,
        opt_bi_ffn: int = 1024,
        opt_bi_dropout: float = 0.20,
        opt_noise_std: float = 0.015,
        menu_scale_init: float = MENU_SCALE_INIT,
        opt_grad_ckpt: bool = True,
        ctx_grad_ckpt: bool = False,
        ctx_ckpt_stride: int = 1,
        device: torch.device | str = "cuda",
    ):
        super().__init__(
            model_id=model_id,
            opt_split_layer=opt_split_layer,
            ctx_lora_r=ctx_lora_r,
            ctx_lora_alpha=ctx_lora_alpha,
            opt_lora_r=opt_lora_r,
            opt_lora_alpha=opt_lora_alpha,
            ctx_dropout=ctx_dropout,
            opt_dropout=opt_dropout,
            head_dropout=head_dropout,
            menu_scale_init=menu_scale_init,
            opt_grad_ckpt=opt_grad_ckpt,
            ctx_grad_ckpt=ctx_grad_ckpt,
            ctx_ckpt_stride=ctx_ckpt_stride,
            device=device,
        )
        self.opt_noise_std = float(opt_noise_std)
        self.opt_bi_dim = int(opt_bi_dim)
        self.opt_bi_ffn = int(opt_bi_ffn)

        # Replace 14a/14b's 22.58M full-width heads with bottlenecked 1-layer option pooler (~5.64M total)
        self.opt_bi = BottleneckOptBi14c(
            d_in=self.d,
            d_bi=opt_bi_dim,
            nhead=8,
            dim_feedforward=opt_bi_ffn,
            dropout=opt_bi_dropout,
            proj_dropout=head_dropout,
        ).to(device=device, dtype=torch.float32)
        self.opt_head = BottleneckOptionHead14c(
            d_bi=opt_bi_dim,
            d_out=self.d,
            target_rms=self.embed_elem_rms,
            dropout=head_dropout,
            menu_scale_init=menu_scale_init,
        ).to(device=device, dtype=torch.float32)
        self.reinj_adapter = BottleneckReinjectionAdapter14c(
            d=self.d,
            target_rms=self.embed_elem_rms,
            mlp_dim=opt_bi_dim,
            dropout=head_dropout,
        ).to(device=device, dtype=torch.float32)

    def score_options(self, q_cut: torch.Tensor, opt_rep: torch.Tensor) -> torch.Tensor:
        q_hat = rms_norm_q(q_cut)
        scale = self.effective_menu_scale()
        e_use = opt_rep.float()
        if self.training and self.opt_noise_std > 0.0:
            e_rms = e_use.detach().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            e_use = e_use + (self.opt_noise_std * e_rms) * torch.randn_like(e_use)
        return scale * (q_hat.unsqueeze(1) * e_use).sum(dim=-1) + self.opt_head.b_opt.float()


def capture_p1_snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
    """Snapshot frozen P1 `ctx-LoRA` + `b_head` tensors (~41 MiB) right after P1 warm-start."""
    snap = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_ctx_lora = ("opt_lora_" not in n) and (n.endswith(".lora_A") or n.endswith(".lora_B"))
        if is_ctx_lora or n.startswith("b_head."):
            snap[n] = p.detach().clone()
    assert len(snap) == 374, f"Expected 374 P1 snapshot tensors, got {len(snap)}"
    return snap


@contextlib.contextmanager
def using_p1_ctx_weights(model: nn.Module, p1_snapshot: dict[str, torch.Tensor]):
    """Temporarily swap live `ctx-LoRA` + `b_head` parameter data with frozen P1 snapshot (use inside no_grad)."""
    p_map = dict(model.named_parameters())
    saved = {}
    try:
        for n, snap_t in p1_snapshot.items():
            p = p_map[n]
            saved[n] = p.data
            p.data = snap_t
        yield
    finally:
        for n, orig_data in saved.items():
            p_map[n].data = orig_data


def chunked_s2_bce_and_bernoulli_kl(
    q_ctx: torch.Tensor,
    b_ctx: torch.Tensor,
    targets: torch.Tensor,
    q_p1: torch.Tensor,
    b_p1: torch.Tensor,
    w_vocab: torch.Tensor,
    chunk_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused chunked S2 BCE + exact S2 Bernoulli KL(p_P1 || p_ctx) summed over V=248,320 (zero extra lg buffer)."""
    qf = q_ctx.reshape(-1, q_ctx.shape[-1])
    bf = b_ctx.reshape(-1).float()
    yf = targets.reshape(-1).long()
    qf_p1 = q_p1.detach().reshape(-1, q_p1.shape[-1])
    bf_p1 = b_p1.detach().reshape(-1).float()
    n = int(qf.shape[0])
    if n == 0:
        z = torch.zeros((), dtype=torch.float32, device=q_ctx.device)
        return z, z
    bce_total = torch.zeros((), dtype=torch.float32, device=q_ctx.device)
    kl_total = torch.zeros((), dtype=torch.float32, device=q_ctx.device)
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        lg = F.linear(qf[s:e], w_vocab).float() + bf[s:e].unsqueeze(1)
        sp_lg = F.softplus(lg)
        pos_lg = lg.gather(1, yf[s:e].unsqueeze(1)).squeeze(1)
        bce_total = bce_total + (sp_lg.sum(dim=-1) - pos_lg).sum()
        with torch.no_grad():
            lg_p1 = F.linear(qf_p1[s:e], w_vocab).float() + bf_p1[s:e].unsqueeze(1)
            sp_p1 = F.softplus(lg_p1)
            p_p1 = torch.sigmoid(lg_p1)
        kl_total = kl_total + ((sp_lg - sp_p1) - p_p1 * (lg - lg_p1)).sum()
    return bce_total / float(n), kl_total / float(n)


def compute_p1_ctx_l2_anchor(model: nn.Module, p1_snapshot: dict[str, torch.Tensor]) -> torch.Tensor:
    """0.5 * sum((w_ctx - w_p1)^2) across all 372 ctx-LoRA tensors (excludes b_head)."""
    p_map = dict(model.named_parameters())
    total = torch.zeros((), dtype=torch.float32, device=next(iter(p1_snapshot.values())).device)
    for n, snap_t in p1_snapshot.items():
        if n.startswith("b_head."):
            continue
        p = p_map[n]
        total = total + (p.float() - snap_t.float()).pow(2).sum()
    return 0.5 * total


def configure_14c_stage2_optim(
    model: HybridOMM35LM14c,
    ctx_lr: float = 3.5e-5,
    b_head_lr: float = 2.0e-4,
    opt_lora_lr: float = 5.0e-5,
    opt_head_lr: float = 3.5e-5,
    reinj_lr: float = 8.0e-5,
    scalar_lr: float = 5.0e-3,
    ctx_wd: float = 0.01,
    opt_lora_wd: float = 0.03,
    opt_head_wd: float = 0.05,
    reinj_wd: float = 0.01,
) -> tuple[list[dict], dict]:
    """Configure 14c Stage-2 AdamW groups with separate b_head, reinj, and heavily regularized opt_bi/opt_head."""
    ctx_decay, ctx_nodecay, b_head_params = [], [], []
    opt_lora_decay, opt_lora_nodecay = [], []
    opt_head_decay, opt_head_nodecay = [], []
    reinj_decay, reinj_nodecay = [], []
    opt_scalars = []
    counts = {
        "ctx_lora": 0, "b_head": 0, "opt_lora": 0,
        "opt_bi": 0, "opt_head": 0, "reinj_adapter": 0,
    }

    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_opt_lora = "opt_lora_" in n
        is_ctx_lora = (not is_opt_lora) and (n.endswith(".lora_A") or n.endswith(".lora_B"))
        is_decay = p.ndim >= 2

        if n.startswith("b_head."):
            b_head_params.append(p)
            counts["b_head"] += p.numel()
        elif is_ctx_lora:
            (ctx_decay if is_decay else ctx_nodecay).append(p)
            counts["ctx_lora"] += p.numel()
        elif is_opt_lora:
            (opt_lora_decay if is_decay else opt_lora_nodecay).append(p)
            counts["opt_lora"] += p.numel()
        elif n.startswith("reinj_adapter."):
            (reinj_decay if is_decay else reinj_nodecay).append(p)
            counts["reinj_adapter"] += p.numel()
        elif p.ndim == 0 and n.startswith("opt_head."):
            opt_scalars.append(p)
            counts["opt_head"] += p.numel()
        else:
            (opt_head_decay if is_decay else opt_head_nodecay).append(p)
            if n.startswith("opt_bi."):
                counts["opt_bi"] += p.numel()
            else:
                counts["opt_head"] += p.numel()

    groups = []
    if ctx_decay:
        groups.append({"params": ctx_decay, "lr": ctx_lr, "weight_decay": ctx_wd})
    if ctx_nodecay:
        groups.append({"params": ctx_nodecay, "lr": ctx_lr, "weight_decay": 0.0})
    if b_head_params:
        groups.append({"params": b_head_params, "lr": b_head_lr, "weight_decay": 0.0})
    if opt_lora_decay:
        groups.append({"params": opt_lora_decay, "lr": opt_lora_lr, "weight_decay": opt_lora_wd})
    if opt_lora_nodecay:
        groups.append({"params": opt_lora_nodecay, "lr": opt_lora_lr, "weight_decay": 0.0})
    if opt_head_decay:
        groups.append({"params": opt_head_decay, "lr": opt_head_lr, "weight_decay": opt_head_wd})
    if opt_head_nodecay:
        groups.append({"params": opt_head_nodecay, "lr": opt_head_lr, "weight_decay": 0.0})
    if reinj_decay:
        groups.append({"params": reinj_decay, "lr": reinj_lr, "weight_decay": reinj_wd})
    if reinj_nodecay:
        groups.append({"params": reinj_nodecay, "lr": reinj_lr, "weight_decay": 0.0})
    if opt_scalars:
        groups.append({"params": opt_scalars, "lr": scalar_lr, "weight_decay": 0.0})

    counts["total_trainable"] = sum(counts.values())
    counts["total_frozen"] = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    assert counts["total_trainable"] == sum(p.numel() for g in groups for p in g["params"])
    return groups, counts
