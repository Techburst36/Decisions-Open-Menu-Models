"""Model definitions for Experiment 10: Menu-Local NULL Abstention & Variable-K Calibration.

Reuses the exact 5.322M d=256 causal transformer trunk from 09_disjoint_menu/model.py
with bitwise-identical trunk initialization under the same seed across Arm A, S0, S1, and S2.

Arms:
  - s0_softmax_naive : trunk + W_vocab + learnable e_null (d=256); standard softmax over [M_t, e_null]
  - s1_softmax_logk  : same as S0 + menu-size prior s_null(M_t) = q @ e_null + alpha * log(|M_t|) + beta
  - s2_sigmoid_noul  : trunk + W_vocab + learnable scalar logit bias b (init -log(V));
                       independent per-option sigmoids trained with pure full-vocab summed BCE.
"""
import importlib.util
import math
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
EXP09_DIR = HERE.parent / "09_disjoint_menu"


def _load_exp09_model():
    spec = importlib.util.spec_from_file_location("exp09_model_for_10", EXP09_DIR / "model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_m09 = _load_exp09_model()
Block = _m09.Block


class NullScaleLM(nn.Module):
    """5.322M causal transformer supporting S0 (naive softmax+NULL), S1 (log-K softmax+NULL),
    and S2 (zero-softmax independent sigmoid / Noul)."""

    def __init__(
        self,
        vocab: int,
        arm: str,
        d: int = 256,
        layers: int = 4,
        heads: int = 4,
        ctx: int = 256,
    ):
        super().__init__()
        assert arm in ("s0_softmax_naive", "s1_softmax_logk", "s2_sigmoid_noul")
        self.vocab = vocab
        self.arm = arm
        self.d = d
        self.ctx = ctx

        # Trunk — initialized FIRST so weights are bitwise-identical to 09 Arm A under same seed
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.01)

        # Arm-specific head parameters (initialized AFTER trunk)
        if arm in ("s0_softmax_naive", "s1_softmax_logk"):
            self.e_null = nn.Parameter(torch.empty(d))
            nn.init.normal_(self.e_null, std=0.02)
            if arm == "s1_softmax_logk":
                self.alpha = nn.Parameter(torch.tensor(1.0))
                self.beta = nn.Parameter(torch.tensor(0.0))
        elif arm == "s2_sigmoid_noul":
            self.bias = nn.Parameter(torch.tensor(-math.log(vocab)))

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x) + self.pos(torch.arange(x.shape[1], device=x.device))
        for b in self.blocks:
            h = b(h)
        return self.ln(h)

    def raw_vocab_logits(self, q: torch.Tensor) -> torch.Tensor:
        """Unscaled dot product q @ W_vocab^T (matches 01/09 Arm A convention)."""
        return q @ self.emb.weight.T

    def null_logit(self, q: torch.Tensor, menu_size: float | torch.Tensor) -> torch.Tensor:
        """Compute s_null(M_t) for S0 or S1."""
        base = q.float() @ self.e_null.float()
        if self.arm == "s0_softmax_naive":
            return base
        elif self.arm == "s1_softmax_logk":
            if isinstance(menu_size, torch.Tensor):
                log_k = torch.log(menu_size.float())
            else:
                log_k = math.log(float(menu_size))
            return base + self.alpha.float() * log_k + self.beta.float()
        raise ValueError("null_logit is only defined for S0/S1")

    def menu_local_option_logits(self, q: torch.Tensor, menu_ids: torch.Tensor) -> torch.Tensor:
        """Strictly menu-local option logits reading ONLY the K rows in menu_ids.
        q: (N, d), menu_ids: (N, K) -> (N, K) float32."""
        w_m = self.emb.weight[menu_ids].float()  # (N, K, d)
        s = (q.float().unsqueeze(1) * w_m).sum(dim=-1)  # (N, K)
        if self.arm == "s2_sigmoid_noul":
            s = s + self.bias.float()
        return s
