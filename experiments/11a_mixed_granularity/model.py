"""Model definitions for Experiment 11a: Overlapping Mixed-Granularity Menus on Zero-Softmax S2.

Reuses the exact 5.322M d=256 causal transformer trunk from 09_disjoint_menu/model.py
(bitwise-identical trunk initialization to 09 Arm A and 10 Arm S2 under the same seed)
and the exact S2 unscaled dot-product + learnable scalar bias readout from 10_null_and_scale.

Adds an order-aware span encoder E_span (~401k params, matching 09b/09c E_opt) mapping any
variable-length token span L in [2..16] into the same R^256 vector space, scored against
the exact same query vector q_t with one shared length-agnostic scalar bias b_span.

Arms:
  - m0_iso_s2     : Detached control (q_span = q_t.detach()); trunk receives ONLY L_tok.
  - m1_unified_s2 : Unified shared-trunk S2 (q_span = q_t); trunk receives L_tok + L_span.
"""
import importlib.util
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
EXP09_DIR = HERE.parent / "09_disjoint_menu"


def _load_exp09_model():
    spec = importlib.util.spec_from_file_location("exp09_model_for_11a", EXP09_DIR / "model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_m09 = _load_exp09_model()
Block = _m09.Block


class OrderAwareSpanEncoder(nn.Module):
    """Order-aware variable-length span encoder (L in [2..max_len], ~401k params at d=256).

    Matches 09b/09c OrderAwareOptionEncoder:
      W_vocab.detach() lookup -> unit-RMS token norm + learned span_pos (init 0)
      -> 1-layer 4-head masked bidirectional self-attention + GELU MLP (dropout=0.1,
         zero-init residual outputs)
      -> masked learned single-query attention pooling (zero-init query -> mean-pool at step 0)
      -> unit RMSNorm * learnable per-dimension gain initialized to W_vocab element RMS.
    """

    def __init__(
        self,
        d: int = 256,
        heads: int = 4,
        max_len: int = 16,
        mlp_mult: int = 1,
        dropout: float = 0.1,
        init_elem_rms: float = 0.02,
    ):
        super().__init__()
        self.d = d
        self.heads = heads
        self.head_dim = d // heads
        self.max_len = max_len

        self.span_pos = nn.Parameter(torch.zeros(max_len, d))
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.attn_drop = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, mlp_mult * d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_mult * d, d),
        )
        # Zero-init residual projections so step-0 vector equals clean W_vocab mean-pool
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        nn.init.zeros_(self.mlp[3].weight)
        nn.init.zeros_(self.mlp[3].bias)

        # Masked single-query attention pooling (zero-init query -> uniform mean at step 0)
        self.pool_ln = nn.LayerNorm(d)
        self.pool_q = nn.Parameter(torch.zeros(d))

        # Per-dimension output RMS gain (wd=0.0) initialized to W_vocab element RMS
        self.out_gain = nn.Parameter(torch.full((d,), float(init_elem_rms)))

    def forward(
        self,
        span_ids: torch.Tensor,
        emb_weight: torch.Tensor,
        span_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        span_ids: (..., L) int64 with L <= max_len
        emb_weight: (V, d) — ALWAYS detached so L_span never corrupts W_vocab
        span_mask: optional (..., L) bool (True for real tokens, False for PAD)
        returns: (..., d) float32
        """
        orig_shape = span_ids.shape[:-1]
        L = span_ids.shape[-1]
        assert L <= self.max_len, f"Span length {L} exceeds max_len={self.max_len}"
        sids = span_ids.reshape(-1, L)
        N = sids.shape[0]
        smask = span_mask.reshape(-1, L).bool() if span_mask is not None else None

        # Always detach W_vocab lookup
        e = F.embedding(sids, emb_weight.detach())  # (N, L, d)
        e_rms = e.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        x = (e.float() / e_rms).to(e.dtype) + self.span_pos[:L].to(e.dtype)

        # 1-layer masked bidirectional self-attention
        h = self.ln1(x)
        q, k, v = (
            self.qkv(h)
            .view(N, L, 3, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )  # each (N, H, L, hd)

        if smask is None:
            # Fast exact path when all L tokens are valid (training batches at fixed L)
            ctx = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.attn_drop.p if self.training else 0.0,
                is_causal=False,
            )
            ctx = ctx.transpose(1, 2).reshape(N, L, self.d)
        else:
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(~smask[:, None, None, :], float("-inf"))
            attn = F.softmax(scores, dim=-1).to(v.dtype)
            attn = self.attn_drop(attn)
            ctx = torch.matmul(attn, v).transpose(1, 2).reshape(N, L, self.d)

        x = x + self.proj(ctx)
        x = x + self.mlp(self.ln2(x))

        # Masked single-query attention pooling
        p_scores = (self.pool_ln(x).float() * self.pool_q.float()).sum(dim=-1) / math.sqrt(self.d)
        if smask is not None:
            p_scores = p_scores.masked_fill(~smask, float("-inf"))
        p_weights = F.softmax(p_scores, dim=-1)  # (N, L) float32
        pooled = (p_weights.unsqueeze(-1) * x.float()).sum(dim=-2)  # (N, d) float32

        # Unit RMSNorm * learnable per-dim gain
        p_rms = pooled.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        out = (pooled / p_rms) * self.out_gain.float()
        return out.view(*orig_shape, self.d)


class MixedGranularityS2LM(nn.Module):
    """Unified zero-softmax S2 LM + multi-granularity span validity head."""

    def __init__(
        self,
        vocab: int,
        arm: str,
        d: int = 256,
        layers: int = 4,
        heads: int = 4,
        ctx: int = 256,
        max_span_len: int = 16,
        span_dropout: float = 0.1,
    ):
        super().__init__()
        assert arm in ("m0_iso_s2", "m1_unified_s2")
        self.vocab = vocab
        self.arm = arm
        self.d = d
        self.ctx = ctx
        self.max_span_len = max_span_len

        # 1) Trunk initialized FIRST — bitwise identical to 09 Arm A & 10 Arm S2 under same seed
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.01)

        # 2) Static token S2 bias (matches 10 Arm S2 exactly)
        self.b_tok = nn.Parameter(torch.tensor(-math.log(vocab)))

        # 3) Order-aware span encoder & shared length-agnostic span bias
        init_rms = float(self.emb.weight.detach().float().pow(2).mean().sqrt().item())
        self.span_enc = OrderAwareSpanEncoder(
            d=d,
            heads=heads,
            max_len=max_span_len,
            mlp_mult=1,
            dropout=span_dropout,
            init_elem_rms=init_rms,
        )
        self.b_span = nn.Parameter(torch.tensor(-math.log(15.0)))

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x) + self.pos(torch.arange(x.shape[1], device=x.device))
        for b in self.blocks:
            h = b(h)
        return self.ln(h)

    def raw_vocab_logits(self, q: torch.Tensor) -> torch.Tensor:
        """Unscaled dot product q @ W_vocab^T (exact 01/09/10 convention)."""
        return q @ self.emb.weight.T

    def encode_spans(
        self,
        span_ids: torch.Tensor,
        span_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.span_enc(span_ids, self.emb.weight, span_mask=span_mask)

    def score_span_vecs(
        self,
        q_cut: torch.Tensor,
        span_vecs: torch.Tensor,
        respect_arm_detach: bool = True,
    ) -> torch.Tensor:
        """Score span option vectors against query q_cut using the exact same unscaled dot product.

        q_cut: (N, d)
        span_vecs: (N, K, d)
        returns: (N, K) float32 logits = q_cut · e_s + b_span
        """
        q_use = q_cut.detach() if (respect_arm_detach and self.arm == "m0_iso_s2") else q_cut
        return (q_use.float().unsqueeze(1) * span_vecs.float()).sum(dim=-1) + self.b_span.float()

    def score_spans(
        self,
        q_cut: torch.Tensor,
        span_ids: torch.Tensor,
        span_mask: torch.Tensor | None = None,
        respect_arm_detach: bool = True,
    ) -> torch.Tensor:
        """Encode and score spans (N, K, L) against queries q_cut (N, d) -> (N, K) float32 logits."""
        vecs = self.encode_spans(span_ids, span_mask=span_mask)
        return self.score_span_vecs(q_cut, vecs, respect_arm_detach=respect_arm_detach)
