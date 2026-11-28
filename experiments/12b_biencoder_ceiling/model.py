"""Experiment 12b: Frozen-Encoder Capacity (Arm B1) vs. Symmetric Late-Interaction S2 (Arm B2).

Both arms share the exact same Qwen2.5-0.5B backbone (frozen W_vocab), P1 warm-started context
LoRA (r=16, alpha=32) + linear b(q_t), and upgraded shared option encoder E_opt_shared:
  1. Frozen layers 0..17 (adapter_mode="none", torch.no_grad(), BF16) -> zero ctx-LoRA leakage.
  2. Trainable layers 18..23 with disjoint Option-LoRA (r=8, alpha=16, dropout=0.05 on all 7
     projections, gradient checkpointed during training) + frozen final RMSNorm.
  3. Frozen-base per-dim standardization (h_mean, h_std) -> Linear(896->256) + learned relative-
     position embedding (pos / max(L_true - 1, 1) via 2-layer MLP 1->64->256) -> 1-layer Pre-LN
     bidirectional self-attention + MLP block (d=256, 4 heads, dropout=0.1, padding-masked).

Arm B1 (b1_single_vec_optlora):
  Masked learned attention pooling -> 2-layer residual MLP (256->896) -> RMSNorm (gain init to
  W_vocab RMS). Single-vector S2 logit: s_m = q_t · e_m + b_opt.

Arm B2 (b2_late_inter_s2):
  Context 2-layer residual MLP (896->896->8*128) + per-query RMSNorm -> Q_t in R^{8x128}.
  Precomputable option Linear(256->128) + per-token RMSNorm -> K_m in R^{Lx128}.
  Symmetric late interaction A = (Q_t K_m^T)/sqrt(128):
    u_i = max_r A_{r,i}, v_r = max_i A_{r,i}
    c_cov  = mean_r(v_r)
    c_end  = mean_i(u_i)
    c_veto = -(1/beta) * (logsumexp_i(-beta * u_i) - log L_true), beta = 4.0
    s_m    = alpha_q * c_cov + alpha_k * c_end + alpha_min * c_veto + b_opt.
"""
from contextlib import contextmanager
import importlib.util
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from transformers.models.qwen2.modeling_qwen2 import (
    create_causal_mask,
    create_sliding_window_causal_mask,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP11B_DIR = REPO_ROOT / "experiments" / "11b_pretrained_s2"


def _load_module(mod_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_m11b = _load_module("_exp11b_model", EXP11B_DIR / "model.py")
LORA_TARGETS = _m11b.LORA_TARGETS
chunked_s2_bce_loss = _m11b.chunked_s2_bce_loss


class DualLoRALinear(nn.Module):
    """Native PyTorch LoRA layer supporting disjoint Context-LoRA ('ctx') and optional Option-LoRA ('opt').

    Context-LoRA parameter names (`lora_A`, `lora_B`) match Experiment 11b's `LoRALinear` verbatim so
    warm-starting from 11b `p1_s2_convert/model.pt` loads bitwise-identically.
    """

    def __init__(
        self,
        base: nn.Linear,
        ctx_r: int = 16,
        ctx_alpha: float = 32.0,
        ctx_dropout: float = 0.05,
        has_opt_lora: bool = False,
        opt_r: int = 8,
        opt_alpha: float = 16.0,
        opt_dropout: float = 0.05,
    ):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False

        self.ctx_r = ctx_r
        self.ctx_scaling = ctx_alpha / float(ctx_r)
        self.ctx_drop = nn.Dropout(ctx_dropout)
        self.lora_A = nn.Parameter(torch.empty(ctx_r, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, ctx_r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        self.has_opt_lora = bool(has_opt_lora)
        if self.has_opt_lora:
            self.opt_r = opt_r
            self.opt_scaling = opt_alpha / float(opt_r)
            self.opt_drop = nn.Dropout(opt_dropout)
            self.opt_lora_A = nn.Parameter(torch.empty(opt_r, base.in_features, dtype=torch.float32))
            self.opt_lora_B = nn.Parameter(torch.zeros(base.out_features, opt_r, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.opt_lora_A, a=math.sqrt(5))
        else:
            self.opt_lora_A = None
            self.opt_lora_B = None

        self.adapter_mode = "ctx"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        mode = self.adapter_mode
        if mode == "ctx":
            xd = self.ctx_drop(x)
            delta = F.linear(F.linear(xd, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
            out = out + delta * self.ctx_scaling
        elif mode == "opt" and self.has_opt_lora:
            xd = self.opt_drop(x)
            delta = F.linear(F.linear(xd, self.opt_lora_A.to(x.dtype)), self.opt_lora_B.to(x.dtype))
            out = out + delta * self.opt_scaling
        return out


def inject_dual_lora(
    qwen_model: nn.Module,
    opt_split_layer: int = 18,
    ctx_r: int = 16,
    ctx_alpha: float = 32.0,
    ctx_dropout: float = 0.05,
    opt_r: int = 8,
    opt_alpha: float = 16.0,
    opt_dropout: float = 0.05,
) -> list[DualLoRALinear]:
    """Freeze all base params; inject ctx-LoRA on layers 0..23 and disjoint opt-LoRA on layers 18..23."""
    for p in qwen_model.parameters():
        p.requires_grad = False

    wrapped: list[DualLoRALinear] = []
    for layer_idx, layer in enumerate(qwen_model.layers):
        use_opt = layer_idx >= opt_split_layer
        for _, module in list(layer.named_modules()):
            for child_name, child in list(module.named_children()):
                if child_name in LORA_TARGETS and isinstance(child, nn.Linear):
                    dlora = DualLoRALinear(
                        child,
                        ctx_r=ctx_r,
                        ctx_alpha=ctx_alpha,
                        ctx_dropout=ctx_dropout,
                        has_opt_lora=use_opt,
                        opt_r=opt_r,
                        opt_alpha=opt_alpha,
                        opt_dropout=opt_dropout,
                    )
                    setattr(module, child_name, dlora)
                    wrapped.append(dlora)
    return wrapped


class BidirectionalOptionHead(nn.Module):
    """Shared E_opt bidirectional head: standardize(896) -> Linear(896->256) + rel_pos MLP ->
    1-layer Pre-LN bidirectional self-attention + MLP block (d=256, 4 heads, dropout=0.1, padding-masked).
    """

    def __init__(self, d_in: int = 896, d_bi: int = 256, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert d_bi % n_heads == 0
        self.d_in = d_in
        self.d_bi = d_bi
        self.n_heads = n_heads
        self.head_dim = d_bi // n_heads

        # Fixed per-dim statistics of frozen base hidden states (calibrated from P0 train prose at step 0)
        self.register_buffer("h_mean", torch.zeros(d_in, dtype=torch.float32))
        self.register_buffer("h_std", torch.ones(d_in, dtype=torch.float32))

        self.in_proj = nn.Linear(d_in, d_bi)
        self.pos_mlp = nn.Sequential(
            nn.Linear(1, 64),
            nn.GELU(),
            nn.Linear(64, d_bi),
        )

        # 1-layer Pre-LN bidirectional self-attention + MLP
        self.attn_ln = nn.LayerNorm(d_bi)
        self.qkv = nn.Linear(d_bi, 3 * d_bi)
        self.o_proj = nn.Linear(d_bi, d_bi)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        self.mlp_ln = nn.LayerNorm(d_bi)
        self.mlp = nn.Sequential(
            nn.Linear(d_bi, 4 * d_bi),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_bi, d_bi),
        )
        self.mlp_drop = nn.Dropout(dropout)
        self.out_ln = nn.LayerNorm(d_bi)

    def forward(self, h_l23: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """h_l23: (N, L, 896), mask: optional (N, L) bool (True=real) -> (N, L, 256) float32."""
        N, L, _ = h_l23.shape
        device = h_l23.device
        h = (h_l23.float() - self.h_mean) / self.h_std.clamp(min=1e-4)

        pos = torch.arange(L, device=device, dtype=torch.float32).unsqueeze(0)  # (1, L)
        if mask is not None:
            mask_b = mask.bool()
            true_L = mask_b.sum(dim=-1, keepdim=True).float()  # (N, 1)
            rel_pos = (pos / (true_L - 1.0).clamp(min=1.0)).clamp(0.0, 1.0)
            rel_pos = torch.where(mask_b, rel_pos, torch.zeros_like(rel_pos))
        else:
            mask_b = None
            denom = max(float(L - 1), 1.0)
            rel_pos = (pos / denom).expand(N, L)

        x = self.in_proj(h) + self.pos_mlp(rel_pos.unsqueeze(-1))

        # Bidirectional multi-head self-attention (exact float32 padding mask)
        xn = self.attn_ln(x)
        qkv = self.qkv(xn).view(N, L, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (N, H, L, hd)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.head_dim))
        if mask_b is not None:
            scores = scores.masked_fill(~mask_b[:, None, None, :], float("-inf"))
        attn_w = self.attn_drop(F.softmax(scores, dim=-1))
        attn_out = torch.matmul(attn_w, v).transpose(1, 2).contiguous().view(N, L, self.d_bi)
        x = x + self.resid_drop(self.o_proj(attn_out))

        # Bidirectional token-wise MLP
        x = x + self.mlp_drop(self.mlp(self.mlp_ln(x)))
        x = self.out_ln(x)
        if mask_b is not None:
            x = x * mask_b.unsqueeze(-1).float()
        return x


class SingleVecOptionHead(nn.Module):
    """Arm B1 head: masked attention pool (256) -> 2-layer residual MLP (256->896) -> RMSNorm * out_gain."""

    def __init__(self, d_bi: int = 256, d_out: int = 896, dropout: float = 0.1, init_elem_rms: float = 0.0156):
        super().__init__()
        self.d_bi = d_bi
        self.d_out = d_out

        # Zero-init attention pooling query -> clean uniform mean pool at step 0
        self.pool_ln = nn.LayerNorm(d_bi)
        self.pool_q = nn.Parameter(torch.zeros(d_bi, dtype=torch.float32))

        # Orthogonal projection 256 -> 896 + 2-layer residual MLP (zero-init out layer)
        self.up_ln = nn.LayerNorm(d_bi)
        self.up_proj = nn.Linear(d_bi, d_out, bias=False)
        nn.init.orthogonal_(self.up_proj.weight)

        self.mlp_ln = nn.LayerNorm(d_out)
        self.mlp = nn.Sequential(
            nn.Linear(d_out, 2 * d_out),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_out, d_out),
        )
        nn.init.zeros_(self.mlp[3].weight)
        nn.init.zeros_(self.mlp[3].bias)

        self.out_gain = nn.Parameter(torch.full((d_out,), float(init_elem_rms), dtype=torch.float32))
        self.b_opt = nn.Parameter(torch.tensor(-math.log(15.0), dtype=torch.float32))

    def encode_option_rep(self, h_bi: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """h_bi: (N, L, 256) -> e_m: (N, 896) float32."""
        p_scores = (self.pool_ln(h_bi) * self.pool_q).sum(dim=-1) / math.sqrt(float(self.d_bi))
        if mask is not None:
            p_scores = p_scores.masked_fill(~mask.bool(), float("-inf"))
        p_w = F.softmax(p_scores, dim=-1)
        pooled = (p_w.unsqueeze(-1) * h_bi).sum(dim=-2)  # (N, 256)
        base_x = self.up_proj(self.up_ln(pooled))  # (N, 896)
        x = base_x + self.mlp(self.mlp_ln(base_x))
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        return (x / rms) * self.out_gain

    def score_options(
        self,
        q_cut: torch.Tensor,
        opt_rep: torch.Tensor,
        opt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """q_cut: (N, 896), opt_rep: (N, K, 896) -> logits: (N, K) float32."""
        return (q_cut.float().unsqueeze(1) * opt_rep.float()).sum(dim=-1) + self.b_opt.float()


class LateInteractionS2Head(nn.Module):
    """Arm B2 head: symmetric bidirectional late-interaction S2 (M=8 context queries x L option keys)."""

    def __init__(
        self,
        d_ctx: int = 896,
        d_bi: int = 256,
        n_queries: int = 8,
        d_k: int = 128,
        beta: float = 4.0,
        dropout: float = 0.1,
        init_alpha: float = 1.5,
    ):
        super().__init__()
        self.d_ctx = d_ctx
        self.d_bi = d_bi
        self.n_queries = n_queries
        self.d_k = d_k
        self.beta = float(beta)

        # Context side: 2-layer residual MLP (896 -> 896 -> 8 * 128) + per-query RMSNorm
        self.ctx_mlp_ln = nn.LayerNorm(d_ctx)
        self.ctx_mlp = nn.Sequential(
            nn.Linear(d_ctx, d_ctx),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ctx, d_ctx),
        )
        nn.init.zeros_(self.ctx_mlp[3].weight)
        nn.init.zeros_(self.ctx_mlp[3].bias)
        self.ctx_out_ln = nn.LayerNorm(d_ctx)
        self.ctx_out_proj = nn.Linear(d_ctx, n_queries * d_k)

        # Option side (100% precomputable): Linear(256 -> 128) + per-token RMSNorm
        self.opt_k_proj = nn.Linear(d_bi, d_k)

        # Learnable combination scalars (wd=0.0)
        self.alpha_q = nn.Parameter(torch.tensor(float(init_alpha), dtype=torch.float32))
        self.alpha_k = nn.Parameter(torch.tensor(float(init_alpha), dtype=torch.float32))
        self.alpha_min = nn.Parameter(torch.tensor(float(init_alpha), dtype=torch.float32))
        self.b_opt = nn.Parameter(torch.tensor(-math.log(15.0), dtype=torch.float32))

    def encode_context_queries(
        self,
        q_cut: torch.Tensor,
        h_mean: torch.Tensor,
        h_std: torch.Tensor,
    ) -> torch.Tensor:
        """q_cut: (N, 896) -> Q_t: (N, M=8, d_k=128) unit-RMS-normalized float32."""
        h = (q_cut.float() - h_mean) / h_std.clamp(min=1e-4)
        h = h + self.ctx_mlp(self.ctx_mlp_ln(h))
        q_raw = self.ctx_out_proj(self.ctx_out_ln(h)).view(q_cut.shape[0], self.n_queries, self.d_k)
        rms = q_raw.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        return q_raw / rms

    def encode_option_rep(self, h_bi: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """h_bi: (N, L, 256) -> K_m: (N, L, d_k=128) unit-RMS-normalized float32."""
        k_raw = self.opt_k_proj(h_bi)
        rms = k_raw.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        k = k_raw / rms
        if mask is not None:
            k = k * mask.bool().unsqueeze(-1).float()
        return k

    def score_components(
        self,
        q_multi: torch.Tensor,
        k_opt: torch.Tensor,
        opt_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (s_m, c_cov, c_end, c_veto) for Q_t (N, 8, 128) and K_m (N, K, L, 128)."""
        # A: (N, K, 8, L) float32
        A = torch.einsum("nrd,nkld->nkrl", q_multi.float(), k_opt.float()) / math.sqrt(float(self.d_k))
        u = A.max(dim=-2).values  # (N, K, L): per-token endorsement O->Q

        if opt_mask is not None:
            mask_b = opt_mask.bool()  # (N, K, L)
            neg_inf_A = torch.full_like(A, float("-inf"))
            A_masked = torch.where(mask_b.unsqueeze(-2), A, neg_inf_A)
            v = A_masked.max(dim=-1).values  # (N, K, 8): per-query coverage Q->O

            mask_f = mask_b.float()
            true_L = mask_f.sum(dim=-1).clamp(min=1.0)  # (N, K)
            u_safe = torch.where(mask_b, u, torch.zeros_like(u))
            c_end = (u_safe * mask_f).sum(dim=-1) / true_L

            neg_inf_u = torch.full_like(u_safe, float("-inf"))
            neg_bu = torch.where(mask_b, -self.beta * u_safe, neg_inf_u)
            c_veto = -(torch.logsumexp(neg_bu, dim=-1) - torch.log(true_L)) / self.beta
        else:
            L_val = float(k_opt.shape[-2])
            v = A.max(dim=-1).values  # (N, K, 8)
            c_end = u.mean(dim=-1)
            c_veto = -(torch.logsumexp(-self.beta * u, dim=-1) - math.log(L_val)) / self.beta

        c_cov = v.mean(dim=-1)  # (N, K)
        s_m = (
            self.alpha_q * c_cov
            + self.alpha_k * c_end
            + self.alpha_min * c_veto
            + self.b_opt
        )
        return s_m, c_cov, c_end, c_veto

    def score_options(
        self,
        q_cut: torch.Tensor,
        opt_rep: torch.Tensor,
        h_mean: torch.Tensor,
        h_std: torch.Tensor,
        opt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q_multi = self.encode_context_queries(q_cut, h_mean, h_std)
        s_m, _, _, _ = self.score_components(q_multi, opt_rep, opt_mask=opt_mask)
        return s_m


class BiEncoderCeilingS2LM(nn.Module):
    """Qwen2.5-0.5B S2 model with P1 context-LoRA warm-start + shared split-layer Option-LoRA +
    bidirectional block + either Arm B1 (single-vector) or Arm B2 (late-interaction S2) head.
    """

    def __init__(
        self,
        model_id: str,
        arm: str,
        opt_split_layer: int = 18,
        ctx_lora_r: int = 16,
        ctx_lora_alpha: float = 32.0,
        opt_lora_r: int = 8,
        opt_lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
        head_dropout: float = 0.1,
        b2_init_alpha: float = 1.5,
        opt_grad_ckpt: bool = True,
        device: torch.device | str = "cuda",
    ):
        super().__init__()
        assert arm in ("b1_single_vec_optlora", "b2_late_inter_s2")
        self.model_id = model_id
        self.arm = arm
        self.opt_split_layer = int(opt_split_layer)
        self.opt_grad_ckpt = bool(opt_grad_ckpt)

        self.base = AutoModelForCausalLM.from_pretrained(
            model_id,
            local_files_only=True,
            dtype=torch.bfloat16,
        )
        self.base.config.use_cache = False
        self.d = int(self.base.config.hidden_size)
        self.vocab_size = int(self.base.lm_head.weight.shape[0])
        assert self.base.lm_head.bias is None, "Expected lm_head.bias=None for Qwen2.5-0.5B"
        self.w_vocab_elem_rms = float(self.base.lm_head.weight.detach().float().pow(2).mean().sqrt().item())

        for p in self.base.parameters():
            p.requires_grad = False

        self.lora_modules = inject_dual_lora(
            self.base.model,
            opt_split_layer=self.opt_split_layer,
            ctx_r=ctx_lora_r,
            ctx_alpha=ctx_lora_alpha,
            ctx_dropout=lora_dropout,
            opt_r=opt_lora_r,
            opt_alpha=opt_lora_alpha,
            opt_dropout=lora_dropout,
        )

        # Menu-local context scalar b(q_t) = w_b · q_t + b_0 (warm-started from P1)
        self.b_head = nn.Linear(self.d, 1, bias=True, dtype=torch.float32)
        nn.init.zeros_(self.b_head.weight)
        nn.init.constant_(self.b_head.bias, -math.log(float(self.vocab_size)))

        # Shared bidirectional option encoder head (identical across B1 and B2)
        self.opt_bi = BidirectionalOptionHead(d_in=self.d, d_bi=256, n_heads=4, dropout=head_dropout)

        if arm == "b1_single_vec_optlora":
            self.opt_head = SingleVecOptionHead(
                d_bi=256, d_out=self.d, dropout=head_dropout, init_elem_rms=self.w_vocab_elem_rms
            )
        else:
            self.opt_head = LateInteractionS2Head(
                d_ctx=self.d,
                d_bi=256,
                n_queries=8,
                d_k=128,
                beta=4.0,
                dropout=head_dropout,
                init_alpha=b2_init_alpha,
            )

        self.to(device)
        # Keep frozen base in BF16; keep all trainable adapters & heads in float32
        self.base.to(dtype=torch.bfloat16)
        for m in self.lora_modules:
            m.lora_A.data = m.lora_A.data.float()
            m.lora_B.data = m.lora_B.data.float()
            if m.has_opt_lora:
                m.opt_lora_A.data = m.opt_lora_A.data.float()
                m.opt_lora_B.data = m.opt_lora_B.data.float()
        self.b_head.to(dtype=torch.float32)
        self.opt_bi.to(dtype=torch.float32)
        self.opt_head.to(dtype=torch.float32)

    @property
    def w_vocab(self) -> torch.Tensor:
        return self.base.lm_head.weight

    @contextmanager
    def use_adapter_mode(self, mode: str):
        assert mode in ("none", "ctx", "opt")
        prev = [m.adapter_mode for m in self.lora_modules]
        for m in self.lora_modules:
            m.adapter_mode = mode
        try:
            yield
        finally:
            for m, st in zip(self.lora_modules, prev):
                m.adapter_mode = st

    @contextmanager
    def disable_adapter(self):
        with self.use_adapter_mode("none"):
            yield

    def hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Context trunk forward pass (respects current adapter_mode; defaults to 'ctx')."""
        out = self.base.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        return out.last_hidden_state

    def context_bias(self, q: torch.Tensor) -> torch.Tensor:
        return self.b_head(q.float()).squeeze(-1)

    def menu_local_token_logits(self, q: torch.Tensor, menu_ids: torch.Tensor) -> torch.Tensor:
        w_m = self.w_vocab[menu_ids].float()
        b_q = self.context_bias(q)
        return (q.float().unsqueeze(1) * w_m).sum(dim=-1) + b_q.unsqueeze(1)

    def _encode_option_backbone_batch(
        self,
        opt_ids: torch.Tensor,
        opt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Split-layer option backbone pass: layers 0..17 frozen (no_grad, adapter=none),
        layers 18..23 trainable Option-LoRA (adapter=opt, grad-checkpointed during training) + final norm.
        """
        m = self.base.model
        _, L_seq = opt_ids.shape
        attn_mask_in = opt_mask.to(torch.long) if opt_mask is not None else None

        # Bottom 18 layers: strictly frozen, zero activation memory, zero ctx-LoRA leakage
        with self.use_adapter_mode("none"), torch.no_grad():
            inputs_embeds = m.embed_tokens(opt_ids)
            position_ids = torch.arange(L_seq, device=opt_ids.device, dtype=torch.long).unsqueeze(0)
            mask_kwargs = {
                "config": m.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attn_mask_in,
                "past_key_values": None,
                "position_ids": position_ids,
            }
            causal_mask_mapping = {"full_attention": create_causal_mask(**mask_kwargs)}
            if m.has_sliding_layers:
                causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
            hidden_states = inputs_embeds
            position_embeddings = m.rotary_emb(hidden_states, position_ids)
            for i in range(self.opt_split_layer):
                hidden_states = m.layers[i](
                    hidden_states,
                    attention_mask=causal_mask_mapping[m.config.layer_types[i]],
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    use_cache=False,
                )

        # Top 6 layers (18..23): disjoint Option-LoRA only, checkpointed during training
        h = hidden_states.detach()
        use_ckpt = self.opt_grad_ckpt and self.training and torch.is_grad_enabled()
        if use_ckpt:
            h = h.requires_grad_(True)
        pos_cos = position_embeddings[0].detach()
        pos_sin = position_embeddings[1].detach()

        def _make_layer_fn(layer_idx: int):
            layer = m.layers[layer_idx]
            lmask = causal_mask_mapping[m.config.layer_types[layer_idx]]

            def _fn(hs: torch.Tensor) -> torch.Tensor:
                with self.use_adapter_mode("opt"):
                    return layer(
                        hs,
                        attention_mask=lmask,
                        position_embeddings=(pos_cos, pos_sin),
                        position_ids=position_ids,
                        use_cache=False,
                    )

            return _fn

        for i in range(self.opt_split_layer, len(m.layers)):
            fn = _make_layer_fn(i)
            if use_ckpt:
                h = torch.utils.checkpoint.checkpoint(fn, h, use_reentrant=False)
            else:
                h = fn(h)

        return m.norm(h)

    def encode_options(
        self,
        opt_ids: torch.Tensor,
        opt_mask: torch.Tensor | None = None,
        eval_batch_size: int = 256,
    ) -> torch.Tensor:
        """Encode options into precomputable arm representation:
          - Arm B1: (M, 896) float32 single vectors
          - Arm B2: (M, L, 128) float32 token key sequences
        """
        M = opt_ids.shape[0]
        if (not torch.is_grad_enabled()) and (M > eval_batch_size):
            outs = []
            for i in range(0, M, eval_batch_size):
                j = min(M, i + eval_batch_size)
                ids_b = opt_ids[i:j]
                mask_b = opt_mask[i:j] if opt_mask is not None else None
                h23 = self._encode_option_backbone_batch(ids_b, mask_b)
                h_bi = self.opt_bi(h23, mask=mask_b)
                outs.append(self.opt_head.encode_option_rep(h_bi, mask=mask_b))
            return torch.cat(outs, dim=0)

        h23 = self._encode_option_backbone_batch(opt_ids, opt_mask)
        h_bi = self.opt_bi(h23, mask=opt_mask)
        return self.opt_head.encode_option_rep(h_bi, mask=opt_mask)

    def score_options(
        self,
        q_cut: torch.Tensor,
        opt_rep: torch.Tensor,
        opt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score precomputed option representations against context queries q_cut (N, 896) -> (N, K)."""
        if self.arm == "b1_single_vec_optlora":
            return self.opt_head.score_options(q_cut, opt_rep, opt_mask=opt_mask)
        return self.opt_head.score_options(
            q_cut, opt_rep, self.opt_bi.h_mean, self.opt_bi.h_std, opt_mask=opt_mask
        )

    def load_p1_warmstart(self, p1_ckpt_path: str | Path) -> int:
        """Strictly warm-start context trunk LoRA (r=16) and linear b(q_t) from 11b P1 checkpoint."""
        ck = torch.load(p1_ckpt_path, map_location="cpu", weights_only=False)
        sd = ck["trainable_state"]
        own = dict(self.named_parameters())
        loaded = 0
        with torch.no_grad():
            for k, v in sd.items():
                assert k in own, f"P1 key missing from 12b model: {k}"
                assert "opt_lora_" not in k, f"Unexpected opt_lora key in P1 ckpt: {k}"
                own[k].copy_(v.to(device=own[k].device, dtype=own[k].dtype))
                loaded += 1
        expected_ctx = sum(
            1 for n in own if (n.endswith(".lora_A") or n.endswith(".lora_B") or n.startswith("b_head."))
        )
        assert loaded == expected_ctx, f"Expected {expected_ctx} P1 warm-start keys, loaded {loaded}"
        return loaded

    @torch.no_grad()
    def calibrate_frozen_h_stats(
        self,
        train_chunks: torch.Tensor,
        device: torch.device,
        n_batches: int = 128,
        batch_size: int = 4,
        seed: int = 42,
    ) -> dict:
        """Calibrate frozen-base per-dim standardization buffers (h_mean, h_std) on train prose."""
        self.eval()
        rng = torch.Generator().manual_seed(seed)
        d = self.d
        sum_x = torch.zeros(d, dtype=torch.float64, device=device)
        sum_x2 = torch.zeros(d, dtype=torch.float64, device=device)
        n_pos = 0
        with self.use_adapter_mode("none"):
            for _ in range(n_batches):
                idx = torch.randint(0, len(train_chunks), (batch_size,), generator=rng)
                c = train_chunks[idx].to(device, dtype=torch.long)
                q = self.hidden(c[:, :-1]).reshape(-1, d).double()
                sum_x += q.sum(dim=0)
                sum_x2 += (q ** 2).sum(dim=0)
                n_pos += q.shape[0]
        mean = sum_x / float(n_pos)
        std = (sum_x2 / float(n_pos) - mean ** 2).clamp(min=1e-6).sqrt()
        self.opt_bi.h_mean.copy_(mean.float())
        self.opt_bi.h_std.copy_(std.float())
        self.train()
        return {
            "n_positions": n_pos,
            "h_std_min": float(std.min().item()),
            "h_std_median": float(std.median().item()),
            "h_std_max": float(std.max().item()),
        }

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        sd = {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}
        sd["opt_bi.h_mean"] = self.opt_bi.h_mean.detach().cpu()
        sd["opt_bi.h_std"] = self.opt_bi.h_std.detach().cpu()
        return sd

    def load_trainable_state_dict(self, sd: dict[str, torch.Tensor]):
        own = dict(self.named_parameters())
        bufs = dict(self.named_buffers())
        with torch.no_grad():
            for k, v in sd.items():
                if k in own:
                    own[k].copy_(v.to(device=own[k].device, dtype=own[k].dtype))
                elif k in bufs:
                    bufs[k].copy_(v.to(device=bufs[k].device, dtype=bufs[k].dtype))
                else:
                    raise KeyError(f"Unexpected key in trainable_state_dict: {k}")

    def optimizer_param_groups(
        self,
        trunk_lr: float = 5e-5,
        opt_lr: float = 1.5e-4,
        scalar_lr: float = 5e-3,
    ) -> tuple[list[dict], dict]:
        """AdamW param groups:
          - Context trunk LoRA + b_head at trunk_lr (5e-5)
          - Option-LoRA + E_opt bidir block + B1/B2 head matrices/norms at opt_lr (1.5e-4)
          - 0D option scoring scalars (b_opt, alpha_q/k/min) at scalar_lr (5e-3, wd=0.0) so AdamW
            does not throttle scalar offset/combination weights over 3,000 steps.
          - wd=0.01 on >=2D matrices (excluding b_head), wd=0.0 on all 1D/0D/bias/scalar params.
        """
        trunk_decay, trunk_nodecay, opt_decay, opt_nodecay, opt_scalars = [], [], [], [], []
        counts = {
            "ctx_lora": 0,
            "b_head": 0,
            "opt_lora": 0,
            "opt_bi": 0,
            "opt_head": 0,
        }
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            is_trunk = n.endswith(".lora_A") or n.endswith(".lora_B") or n.startswith("b_head.")
            is_decay = (p.ndim >= 2) and (not n.startswith("b_head."))
            if is_trunk:
                (trunk_decay if is_decay else trunk_nodecay).append(p)
                if n.startswith("b_head."):
                    counts["b_head"] += p.numel()
                else:
                    counts["ctx_lora"] += p.numel()
            else:
                if p.ndim == 0 and n.startswith("opt_head."):
                    opt_scalars.append(p)
                else:
                    (opt_decay if is_decay else opt_nodecay).append(p)
                if "opt_lora_" in n:
                    counts["opt_lora"] += p.numel()
                elif n.startswith("opt_bi."):
                    counts["opt_bi"] += p.numel()
                else:
                    counts["opt_head"] += p.numel()

        groups = []
        if trunk_decay:
            groups.append({"params": trunk_decay, "lr": trunk_lr, "weight_decay": 0.01})
        if trunk_nodecay:
            groups.append({"params": trunk_nodecay, "lr": trunk_lr, "weight_decay": 0.0})
        if opt_decay:
            groups.append({"params": opt_decay, "lr": opt_lr, "weight_decay": 0.01})
        if opt_nodecay:
            groups.append({"params": opt_nodecay, "lr": opt_lr, "weight_decay": 0.0})
        if opt_scalars:
            groups.append({"params": opt_scalars, "lr": scalar_lr, "weight_decay": 0.0})

        counts["total_trainable"] = sum(counts.values())
        counts["total_base"] = sum(p.numel() for p in self.base.parameters() if not p.requires_grad)
        counts["decay_params"] = sum(p.numel() for p in trunk_decay + opt_decay)
        counts["nodecay_params"] = sum(p.numel() for p in trunk_nodecay + opt_nodecay + opt_scalars)
        return groups, counts
