"""Pretrained Qwen2.5-0.5B S2 Conversion (P1) & Self-Encoded Runtime Menus (P2) for Experiment 11b.

Architecture:
  - Frozen base backbone: Qwen/Qwen2.5-0.5B (494.03M params, d=896, 24 layers, V=151,936, BF16).
    Static W_vocab / lm_head stays 100% frozen (zero corruption of pretrained token geometry).
  - Native PyTorch LoRA (r=16, alpha=32, dropout=0.05) on q/k/v/o/gate/up/down_proj (~8.80M params),
    with a clean disable_adapter() context manager for frozen-backbone self-encoding.
  - Menu-local context scalar b(q_t) = w_b · q_t + b_0 (897 params, ridge-calibrated at step 0 on
    128 wikitext-103 train batches to target -logsumexp(q_t @ W_vocab^T)).
  - Exact chunked float32 S2 summed BCE (ChunkedS2BCELoss, chunk_size=128 -> ~78 MB peak VRAM even
    at V=151,936).
  - P2 Self-Encoder Option Head (E_self): runs frozen base backbone (disable_adapter + no_grad) on
    any arbitrary token sequence -> trainable lightweight projector P_opt (~3.22M params: masked
    attention pooling -> 2-layer residual MLP -> RMSNorm * learnable per-dim gain initialized to
    W_vocab RMS), scored against the exact same query q_t with shared scalar b_opt (init -log(15)).
"""
from contextlib import contextmanager
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    """Lightweight native PyTorch LoRA wrapper with exact zero-delta init and adapter toggle."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scaling = alpha / float(r)
        self.drop = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.adapter_enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.adapter_enabled:
            xd = self.drop(x)
            delta = F.linear(F.linear(xd, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
            out = out + delta * self.scaling
        return out


def inject_lora(model: nn.Module, r: int = 16, alpha: float = 32.0, dropout: float = 0.05) -> list[LoRALinear]:
    """Freeze all base parameters and replace target Linear layers with LoRALinear."""
    for p in model.parameters():
        p.requires_grad = False
    wrapped = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in LORA_TARGETS and isinstance(child, nn.Linear):
                lora = LoRALinear(child, r=r, alpha=alpha, dropout=dropout)
                setattr(module, child_name, lora)
                wrapped.append(lora)
    return wrapped


class ChunkedS2BCELoss(torch.autograd.Function):
    """Exact chunked float32 S2 summed BCE for large V (e.g. 151,936) with frozen W_vocab.

    Loss = mean_i [ sum_{j=1}^V softplus(q_i · W_j + b_i) - (q_i · W_{y_i} + b_i) ]
    Uses O(chunk_size * V) memory (~78 MB at chunk_size=128, V=151,936) in both forward and backward.
    """

    @staticmethod
    def forward(ctx, q: torch.Tensor, b: torch.Tensor, y: torch.Tensor, w_vocab: torch.Tensor, chunk_size: int):
        N = q.shape[0]
        w_dtype = w_vocab.dtype
        loss_sum = torch.zeros((), dtype=torch.float64, device=q.device)
        for i in range(0, N, chunk_size):
            j = min(N, i + chunk_size)
            qc = q[i:j].to(w_dtype)
            bc = b[i:j].float()
            yc = y[i:j]
            lg = F.linear(qc, w_vocab).float() + bc.unsqueeze(1)  # (C, V) float32
            tgt = lg.gather(1, yc.unsqueeze(1)).squeeze(1)
            loss_sum = loss_sum + (F.softplus(lg).sum(dim=-1) - tgt).double().sum()
        ctx.save_for_backward(q, b, y, w_vocab)
        ctx.chunk_size = chunk_size
        return (loss_sum / N).float()

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, b, y, w_vocab = ctx.saved_tensors
        N = q.shape[0]
        w_dtype = w_vocab.dtype
        scale = float(grad_out.item()) / float(N)
        grad_q = torch.empty_like(q)
        grad_b = torch.empty_like(b)
        for i in range(0, N, ctx.chunk_size):
            j = min(N, i + ctx.chunk_size)
            C = j - i
            qc = q[i:j].to(w_dtype)
            bc = b[i:j].float()
            yc = y[i:j]
            lg = F.linear(qc, w_vocab).float() + bc.unsqueeze(1)  # (C, V) float32
            g = torch.sigmoid(lg)  # (C, V) float32
            g.scatter_add_(1, yc.unsqueeze(1), torch.full((C, 1), -1.0, device=g.device, dtype=g.dtype))
            # Exact float32 grad_b
            grad_b[i:j] = (g.sum(dim=-1) * scale).to(b.dtype)
            # Exact matmul grad_q: cast g at O(1) scale to w_dtype (Ampere fp32 Tensor Core accumulation)
            # Wait: compute tiny-prob matmul accurately by scaling in fp32 AFTER matmul
            gq_c = torch.matmul(g.to(w_dtype), w_vocab).float() * scale
            grad_q[i:j] = gq_c.to(q.dtype)
        return grad_q, grad_b, None, None, None


def chunked_s2_bce_loss(
    q: torch.Tensor,
    b: torch.Tensor,
    y: torch.Tensor,
    w_vocab: torch.Tensor,
    chunk_size: int = 128,
) -> torch.Tensor:
    """q: (B, T, d) or (N, d); b: (B, T) or (N,); y: (B, T) or (N,)."""
    d = q.shape[-1]
    return ChunkedS2BCELoss.apply(q.reshape(-1, d), b.reshape(-1), y.reshape(-1), w_vocab, chunk_size)


class SelfEncodedProjector(nn.Module):
    """Lightweight trainable projector P_opt (~4.02M params at d=896) mapping frozen-backbone
    token hidden states H_opt (N, L, d) into one option vector aligned with W_vocab RMS.

    Applies per-dimension standardization (h_mean, h_std calibrated from frozen base on train
    prose at step 0) before pooling + orthogonal projection to eliminate Qwen2.5's ~200x outlier
    channels from drowning out semantic dimensions or colliding with q_t at step 0.
    """

    def __init__(self, d: int = 896, mlp_mult: int = 2, dropout: float = 0.1, init_elem_rms: float = 0.0156):
        super().__init__()
        self.d = d
        # Fixed per-dim statistics of frozen base hidden states (calibrated at step 0 on train)
        self.register_buffer("h_mean", torch.zeros(d, dtype=torch.float32))
        self.register_buffer("h_std", torch.ones(d, dtype=torch.float32))
        # Masked learned single-query attention pooling (zero-init query -> uniform mean-pool at step 0)
        self.pool_ln = nn.LayerNorm(d)
        self.pool_q = nn.Parameter(torch.zeros(d))
        # Orthogonal projection breaks step-0 outlier-channel collision with q_t
        self.in_ln = nn.LayerNorm(d)
        self.in_proj = nn.Linear(d, d, bias=False)
        nn.init.orthogonal_(self.in_proj.weight)
        # 2-layer residual MLP (zero-init output layer -> clean orthogonal map at step 0)
        self.mlp_ln = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, mlp_mult * d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_mult * d, d),
        )
        nn.init.zeros_(self.mlp[3].weight)
        nn.init.zeros_(self.mlp[3].bias)
        # Learnable per-dim RMSNorm gain initialized to match W_vocab element RMS (wd=0.0)
        self.out_gain = nn.Parameter(torch.full((d,), float(init_elem_rms)))

    def forward(self, h_opt: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """h_opt: (N, L, d), mask: optional (N, L) bool/int (1=real, 0=pad) -> (N, d) float32."""
        h = (h_opt.float() - self.h_mean) / self.h_std.clamp(min=1e-4)
        p_scores = (self.pool_ln(h) * self.pool_q).sum(dim=-1) / math.sqrt(self.d)
        if mask is not None:
            p_scores = p_scores.masked_fill(~mask.bool(), float("-inf"))
        p_weights = F.softmax(p_scores, dim=-1)  # (N, L)
        pooled = (p_weights.unsqueeze(-1) * h).sum(dim=-2)  # (N, d)
        base_x = self.in_proj(self.in_ln(pooled))
        x = base_x + self.mlp(self.mlp_ln(base_x))
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        return (x / rms) * self.out_gain


class PretrainedS2LM(nn.Module):
    """Pretrained causal LM grafted with LoRA, menu-local context scalar b(q_t), and optional E_self."""

    def __init__(
        self,
        model_id: str,
        arm: str,
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        opt_dropout: float = 0.1,
        grad_ckpt: bool = True,
        device: torch.device | str = "cuda",
    ):
        super().__init__()
        assert arm in ("p0_frozen_base", "p1_s2_convert", "p2_s2_unified")
        self.model_id = model_id
        self.arm = arm

        self.base = AutoModelForCausalLM.from_pretrained(
            model_id,
            local_files_only=True,
            dtype=torch.bfloat16,
        )
        self.base.config.use_cache = False
        self.d = int(self.base.config.hidden_size)
        self.vocab_size = int(self.base.lm_head.weight.shape[0])
        self.has_lm_bias = self.base.lm_head.bias is not None
        assert not self.has_lm_bias, "Expected lm_head.bias=None for Qwen2.5-0.5B"

        w_rms = float(self.base.lm_head.weight.detach().float().pow(2).mean().sqrt().item())
        self.w_vocab_elem_rms = w_rms

        # Freeze everything; inject LoRA for P1 & P2
        for p in self.base.parameters():
            p.requires_grad = False
        self.lora_modules: list[LoRALinear] = []
        if arm in ("p1_s2_convert", "p2_s2_unified"):
            self.lora_modules = inject_lora(self.base.model, r=lora_r, alpha=lora_alpha, dropout=lora_dropout)
            if grad_ckpt:
                self.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                # Enable input grads so checkpointed blocks propagate gradients to LoRA weights
                self.base.enable_input_require_grads()
            self._grad_ckpt_enabled = grad_ckpt
        else:
            self._grad_ckpt_enabled = False

        # Menu-local context scalar b(q_t) = w_b · q_t + b_0 (float32)
        self.b_head = nn.Linear(self.d, 1, bias=True, dtype=torch.float32)
        nn.init.zeros_(self.b_head.weight)
        nn.init.constant_(self.b_head.bias, -math.log(float(self.vocab_size)))

        # P2 self-encoded option projector P_opt + shared scalar bias b_opt
        if arm == "p2_s2_unified":
            self.opt_proj = SelfEncodedProjector(
                d=self.d, mlp_mult=2, dropout=opt_dropout, init_elem_rms=w_rms
            )
            self.b_opt = nn.Parameter(torch.tensor(-math.log(15.0), dtype=torch.float32))
        else:
            self.opt_proj = None
            self.b_opt = None

        self.to(device)
        # Keep frozen base in bfloat16, trainable adapters/heads in float32
        self.base.to(dtype=torch.bfloat16)
        for m in self.lora_modules:
            m.lora_A.data = m.lora_A.data.float()
            m.lora_B.data = m.lora_B.data.float()
        self.b_head.to(dtype=torch.float32)
        if self.opt_proj is not None:
            self.opt_proj.to(dtype=torch.float32)
            self.b_opt.data = self.b_opt.data.float()

    @property
    def w_vocab(self) -> torch.Tensor:
        return self.base.lm_head.weight

    @contextmanager
    def disable_adapter(self):
        prev = [m.adapter_enabled for m in self.lora_modules]
        for m in self.lora_modules:
            m.adapter_enabled = False
        try:
            yield
        finally:
            for m, st in zip(self.lora_modules, prev):
                m.adapter_enabled = st

    def hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        out = self.base.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        return out.last_hidden_state  # (B, T, d) bfloat16

    def context_bias(self, q: torch.Tensor) -> torch.Tensor:
        """Strictly menu-local scalar b(q_t) = w_b · q_t + b_0 -> (...,)."""
        return self.b_head(q.float()).squeeze(-1)

    def menu_local_token_logits(self, q: torch.Tensor, menu_ids: torch.Tensor) -> torch.Tensor:
        """Strictly menu-local static-token scoring reading ONLY rows in menu_ids.
        q: (N, d), menu_ids: (N, K) -> (N, K) float32."""
        w_m = self.w_vocab[menu_ids].float()  # (N, K, d)
        b_q = self.context_bias(q)  # (N,)
        return (q.float().unsqueeze(1) * w_m).sum(dim=-1) + b_q.unsqueeze(1)

    def encode_options_self(
        self,
        opt_ids: torch.Tensor,
        opt_mask: torch.Tensor | None = None,
        batch_size: int = 512,
    ) -> torch.Tensor:
        """Encode arbitrary option token sequences via frozen base backbone + trainable P_opt.
        opt_ids: (M, L) int64; opt_mask: optional (M, L) bool/int -> (M, d) float32."""
        assert self.opt_proj is not None
        M = opt_ids.shape[0]
        h_chunks = []
        # Temporarily disable gradient checkpointing in no_grad frozen self-encoding for speed
        was_gc = self._grad_ckpt_enabled and self.base.is_gradient_checkpointing
        if was_gc:
            self.base.gradient_checkpointing_disable()
        try:
            with self.disable_adapter(), torch.no_grad():
                for i in range(0, M, batch_size):
                    j = min(M, i + batch_size)
                    ids_b = opt_ids[i:j]
                    mask_b = opt_mask[i:j] if opt_mask is not None else None
                    out = self.base.model(input_ids=ids_b, attention_mask=mask_b, use_cache=False)
                    h_chunks.append(out.last_hidden_state)
        finally:
            if was_gc:
                self.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                self.base.enable_input_require_grads()
        h_all = torch.cat(h_chunks, dim=0)  # (M, L, d) detached bf16
        return self.opt_proj(h_all, mask=opt_mask)

    def score_option_vecs(self, q_cut: torch.Tensor, opt_vecs: torch.Tensor) -> torch.Tensor:
        """Score self-encoded option vectors (N, K, d) against query q_cut (N, d) -> (N, K) float32."""
        return (q_cut.float().unsqueeze(1) * opt_vecs.float()).sum(dim=-1) + self.b_opt.float()

    @torch.no_grad()
    def ridge_calibrate_b_head(
        self,
        train_chunks: torch.Tensor,
        device: torch.device,
        n_batches: int = 128,
        batch_size: int = 4,
        ridge_lambda: float = 1.0,
        chunk_size: int = 128,
        seed: int = 42,
    ) -> dict:
        """Closed-form float64 ridge regression for b(q_t) = w_b · q_t + b_0 on frozen P0."""
        self.eval()
        rng = torch.Generator().manual_seed(seed)
        d = self.d
        XtX = torch.zeros((d + 1, d + 1), dtype=torch.float64, device=device)
        Xty = torch.zeros((d + 1,), dtype=torch.float64, device=device)
        y_sum, y_sum2, n_pos = 0.0, 0.0, 0

        was_gc = self._grad_ckpt_enabled and self.base.is_gradient_checkpointing
        if was_gc:
            self.base.gradient_checkpointing_disable()
        try:
            with self.disable_adapter():
                for _ in range(n_batches):
                    idx = torch.randint(0, len(train_chunks), (batch_size,), generator=rng)
                    c = train_chunks[idx].to(device, dtype=torch.long)
                    x = c[:, :-1]
                    q = self.hidden(x).reshape(-1, d)  # (N_b, d) bf16
                    N_b = q.shape[0]
                    target_b = torch.empty((N_b,), dtype=torch.float64, device=device)
                    for i in range(0, N_b, chunk_size):
                        j = min(N_b, i + chunk_size)
                        lg = F.linear(q[i:j], self.w_vocab).float()
                        target_b[i:j] = -torch.logsumexp(lg, dim=-1).double()
                    phi = torch.cat([q.double(), torch.ones((N_b, 1), dtype=torch.float64, device=device)], dim=1)
                    XtX += phi.T @ phi
                    Xty += phi.T @ target_b
                    y_sum += target_b.sum().item()
                    y_sum2 += (target_b ** 2).sum().item()
                    n_pos += N_b
        finally:
            if was_gc:
                self.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                self.base.enable_input_require_grads()

        reg = torch.eye(d + 1, dtype=torch.float64, device=device) * ridge_lambda
        reg[d, d] = 0.0  # do not regularize intercept b_0
        theta = torch.linalg.solve(XtX + reg, Xty)
        w_b = theta[:d].float()
        b_0 = theta[d].float()
        self.b_head.weight.copy_(w_b.unsqueeze(0))
        self.b_head.bias.copy_(b_0.unsqueeze(0))

        # Populate P_opt's fixed per-dim standardization buffers from the exact same 128-batch stats!
        if self.opt_proj is not None:
            q_mean = (XtX[:d, d] / float(n_pos))
            q_ex2 = (torch.diag(XtX)[:d] / float(n_pos))
            q_std = (q_ex2 - q_mean ** 2).clamp(min=1e-6).sqrt()
            self.opt_proj.h_mean.copy_(q_mean.float())
            self.opt_proj.h_std.copy_(q_std.float())

        # Compute training R^2 of ridge fit
        y_mean = y_sum / n_pos
        ss_tot = max(1e-12, y_sum2 - n_pos * (y_mean ** 2))
        # Exact residual sum of squares via quadratic form: y^T y - 2 theta^T X^T y + theta^T X^T X theta
        ss_res = max(0.0, y_sum2 - 2.0 * (theta @ Xty).item() + (theta @ (XtX @ theta)).item())
        r2 = 1.0 - ss_res / ss_tot
        rmse = math.sqrt(ss_res / n_pos)
        self.train()
        return {
            "n_positions": n_pos,
            "target_b_mean": y_mean,
            "b0_fitted": float(b_0.item()),
            "wb_l2_norm": float(w_b.norm().item()),
            "ridge_rmse": rmse,
            "ridge_r2": r2,
        }

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Return trainable weights + opt_proj standardization buffers (h_mean, h_std)."""
        sd = {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}
        if self.opt_proj is not None:
            sd["opt_proj.h_mean"] = self.opt_proj.h_mean.detach().cpu()
            sd["opt_proj.h_std"] = self.opt_proj.h_std.detach().cpu()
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

    def optimizer_param_groups(self, base_lr: float, head_lr: float | None = None) -> tuple[list[dict], dict]:
        """Build AdamW parameter groups: LoRA & b_head at base_lr, scratch P_opt+b_opt at head_lr;
        wd=0.01 on >=2D matrices (excluding b_head), wd=0.0 on all 1D/0D norms/biases/gains/b_head."""
        hlr = base_lr if head_lr is None else head_lr
        lora_decay, lora_nodecay, head_decay, head_nodecay = [], [], [], []
        counts = {"lora": 0, "b_head": 0, "opt_proj_and_b": 0}
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            is_head = n.startswith("opt_proj.") or n == "b_opt"
            is_decay = (p.ndim >= 2) and (not n.startswith("b_head"))
            if is_head:
                (head_decay if is_decay else head_nodecay).append(p)
                counts["opt_proj_and_b"] += p.numel()
            else:
                (lora_decay if is_decay else lora_nodecay).append(p)
                if "lora_" in n:
                    counts["lora"] += p.numel()
                else:
                    counts["b_head"] += p.numel()
        groups = []
        if lora_decay:
            groups.append({"params": lora_decay, "lr": base_lr, "weight_decay": 0.01})
        if lora_nodecay:
            groups.append({"params": lora_nodecay, "lr": base_lr, "weight_decay": 0.0})
        if head_decay:
            groups.append({"params": head_decay, "lr": hlr, "weight_decay": 0.01})
        if head_nodecay:
            groups.append({"params": head_nodecay, "lr": hlr, "weight_decay": 0.0})
        counts["total_trainable"] = sum(counts.values())
        counts["total_base"] = sum(p.numel() for p in self.base.parameters() if not p.requires_grad)
        counts["decay_params"] = sum(p.numel() for p in lora_decay + head_decay)
        counts["nodecay_params"] = sum(p.numel() for p in lora_nodecay + head_nodecay)
        return groups, counts
