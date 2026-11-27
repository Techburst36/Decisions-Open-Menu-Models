"""Model definitions for Experiment 09b: 2x2 Factorial (Order-Aware E_opt x Stochastic Bridge).

Shares the exact 5.322M d=256 causal transformer trunk (bitwise-identical init under the
same seed) with 09_disjoint_menu/model.py.

Supports two OptionEncoder variants:
  - encoder_type="mean"  (Arm B2): exact 09_disjoint_menu bag-of-words mean-pool E_opt
    (zero encoder confound vs cell (0,0)).
  - encoder_type="order" (Arm B1, B3): order-aware gloss encoder:
      gloss token embeddings (from W_vocab, detached) -> unit-RMS token norm
      + learned positional embeddings (init 0)
      -> 1-layer 4-head bidirectional self-attention block (masked for PAD, residual +
         d->d->d GELU MLP, zero-init residual outputs, ~398k params total)
      -> learned attention-pooling query (init 0 -> uniform mean-pool at step 0)
      -> unit RMSNorm * learnable per-dimension gain initialized to W_vocab_active RMS
         (no weight decay on gain, allowing E_opt to match high-freq W_vocab norms).
"""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
EXP09_DIR = HERE.parent / "09_disjoint_menu"


def _load_module(alias: str, path: Path):
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_exp09_model = _load_module("exp09_model", EXP09_DIR / "model.py")
Block = _exp09_model.Block
OptionEncoder = _exp09_model.OptionEncoder
RMSNorm = _exp09_model.RMSNorm
load_gloss_spec = _exp09_model.load_gloss_spec


class OrderAwareOptionEncoder(nn.Module):
    """Order-aware gloss encoder with 1-layer self-attention, attention pooling,
    and free learnable per-dimension RMS gain (~398k params at d=256)."""

    def __init__(
        self,
        d: int = 256,
        heads: int = 4,
        max_gloss_len: int = 8,
        mlp_mult: int = 1,
        dropout: float = 0.1,
        detach_gloss_emb: bool = True,
        init_elem_rms: float = 0.02,
    ):
        super().__init__()
        self.d = d
        self.heads = heads
        self.head_dim = d // heads
        self.detach_gloss_emb = detach_gloss_emb

        self.gloss_pos = nn.Parameter(torch.zeros(max_gloss_len, d))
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
        # Zero-init residual projections so step-0 representation equals W_vocab mean-pool
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        nn.init.zeros_(self.mlp[3].weight)
        nn.init.zeros_(self.mlp[3].bias)

        # Learned single-query attention pooling (zero-init query -> exact mean-pool at step 0)
        self.pool_ln = nn.LayerNorm(d)
        self.pool_q = nn.Parameter(torch.zeros(d))

        # Learnable per-dimension gain initialized to W_vocab_active element RMS
        # (trained with weight_decay=0.0 so norms naturally match high-freq W_vocab)
        self.out_gain = nn.Parameter(torch.full((d,), float(init_elem_rms)))

    def forward(
        self,
        gloss_ids: torch.Tensor,
        gloss_mask: torch.Tensor,
        emb_weight: torch.Tensor,
        target_elem_rms: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        gloss_ids: (..., L) int64
        gloss_mask: (..., L) bool (True for real tokens, False for pad)
        emb_weight: (V, d)
        """
        orig_shape = gloss_ids.shape[:-1]
        L = gloss_ids.shape[-1]
        gids = gloss_ids.reshape(-1, L)
        gmask = gloss_mask.reshape(-1, L).bool()
        N = gids.shape[0]

        w = emb_weight.detach() if self.detach_gloss_emb else emb_weight
        e = F.embedding(gids, w)  # (N, L, d)
        # Unit-RMS normalize each token embedding before adding positional embeddings
        # so the self-attention block always sees O(1) scale even as W_vocab grows.
        e_rms = e.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        x = (e.float() / e_rms).to(e.dtype) + self.gloss_pos[:L].to(e.dtype)

        # 1-layer bidirectional self-attention over gloss tokens (masked for PAD keys)
        h = self.ln1(x)
        q, k, v = (
            self.qkv(h)
            .view(N, L, 3, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )  # each (N, H, L, hd)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Mask PAD key positions: gmask is (N, L) -> (N, 1, 1, L)
        scores = scores.masked_fill(~gmask[:, None, None, :], float("-inf"))
        attn = F.softmax(scores, dim=-1).to(v.dtype)
        attn = self.attn_drop(attn)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(N, L, self.d)
        x = x + self.proj(ctx)
        x = x + self.mlp(self.ln2(x))

        # Learned attention-pooling over valid gloss tokens
        p_scores = (self.pool_ln(x).float() * self.pool_q.float()).sum(dim=-1) / math.sqrt(self.d)
        p_scores = p_scores.masked_fill(~gmask, float("-inf"))
        p_weights = F.softmax(p_scores, dim=-1).to(x.dtype)  # (N, L)
        pooled = (p_weights.unsqueeze(-1) * x).sum(dim=-2)  # (N, d)

        # Unit RMSNorm scaled by free learnable per-dimension gain
        p_rms = pooled.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        out = (pooled.float() / p_rms).to(pooled.dtype) * self.out_gain.to(pooled.dtype)
        return out.view(*orig_shape, self.d)


class DisjointMenuLMv2(nn.Module):
    """5.322M causal transformer with configurable OptionEncoder ('mean' or 'order').

    Trunk is initialized FIRST so init is bitwise-identical to 09_disjoint_menu Arm A/B.
    """

    def __init__(
        self,
        vocab: int,
        d: int = 256,
        layers: int = 4,
        heads: int = 4,
        ctx: int = 256,
        encoder_type: str = "order",
        opt_dropout: float = 0.1,
        detach_gloss_emb: bool = True,
    ):
        super().__init__()
        self.vocab = vocab
        self.d = d
        self.ctx = ctx
        self.encoder_type = encoder_type

        # Trunk — bitwise identical to 09_disjoint_menu/model.py
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.01)

        if encoder_type == "mean":
            self.opt_enc = OptionEncoder(
                d=d,
                hidden_mult=2,
                dropout=opt_dropout,
                detach_gloss_emb=detach_gloss_emb,
            )
        elif encoder_type == "order":
            init_rms = float(self.emb.weight.detach().float().pow(2).mean().sqrt().item())
            self.opt_enc = OrderAwareOptionEncoder(
                d=d,
                heads=heads,
                max_gloss_len=8,
                mlp_mult=1,
                dropout=opt_dropout,
                detach_gloss_emb=detach_gloss_emb,
                init_elem_rms=init_rms,
            )
        else:
            raise ValueError(f"Unknown encoder_type: {encoder_type}")

    def sync_order_init_gain(self, active_vocab_ids: torch.Tensor):
        """Initialize out_gain exactly to W_vocab_active RMS at step 0."""
        if self.encoder_type == "order":
            rms = self.active_elem_rms(active_vocab_ids).item()
            with torch.no_grad():
                self.opt_enc.out_gain.fill_(rms)

    def hidden_from_embeds(self, tok_emb: torch.Tensor) -> torch.Tensor:
        T = tok_emb.shape[1]
        h = tok_emb + self.pos(torch.arange(T, device=tok_emb.device))
        for b in self.blocks:
            h = b(h)
        return self.ln(h)

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        return self.hidden_from_embeds(self.emb(x))

    def vocab_logits(self, q: torch.Tensor, active_vocab_ids: torch.Tensor | None = None) -> torch.Tensor:
        if active_vocab_ids is None:
            return q @ self.emb.weight.T
        w_active = self.emb.weight.index_select(0, active_vocab_ids)
        return q @ w_active.T

    def active_elem_rms(self, active_vocab_ids: torch.Tensor) -> torch.Tensor:
        w_active = self.emb.weight.detach().index_select(0, active_vocab_ids)
        return w_active.float().pow(2).mean().add(1e-12).sqrt()

    def encode_options(
        self,
        gloss_ids: torch.Tensor,
        gloss_mask: torch.Tensor,
        active_vocab_ids: torch.Tensor,
    ) -> torch.Tensor:
        target_rms = self.active_elem_rms(active_vocab_ids)
        return self.opt_enc(gloss_ids, gloss_mask, self.emb.weight, target_rms)

    def build_closed_loop_inputs(
        self,
        x: torch.Tensor,
        vocab_to_dyn_idx: torch.Tensor,
        dyn_embeds: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble (B, T, d) inputs for permanent dynamic eval/B1 training."""
        dyn_idx = vocab_to_dyn_idx[x]
        is_dyn = dyn_idx >= 0
        x_safe = x.masked_fill(is_dyn, 0)
        tok_emb = self.emb(x_safe)
        if is_dyn.any():
            dyn_gathered = dyn_embeds[dyn_idx.clamp(min=0)].to(tok_emb.dtype)
            tok_emb = torch.where(is_dyn.unsqueeze(-1), dyn_gathered, tok_emb)
        return tok_emb

    def build_stoch_closed_loop_inputs(
        self,
        x: torch.Tensor,
        vocab_to_pool400: torch.Tensor,
        drop_mask_400: torch.Tensor,
        pool400_embeds: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble (B, T, d) inputs for stochastic runtime deletion (Arms B2, B3).

        - x: (B, T) token IDs
        - vocab_to_pool400: (V,) maps permanent td -> 0..99, stoch -> 100..399, else -1
        - drop_mask_400: (B, 400) bool, True for all 0..99 (permanent) and for
          stoch_dynamic words dropped in window b (False for non-dropped stoch words!)
        - pool400_embeds: (400, d) encoded gloss vectors
        """
        pool_idx = vocab_to_pool400[x]  # (B, T), -1 or 0..399
        in_pool = pool_idx >= 0
        # Check per-window drop status for tokens in pool400
        dropped = drop_mask_400.gather(1, pool_idx.clamp(min=0)) & in_pool  # (B, T)
        # Mask dropped tokens to 0 before self.emb so permanent 0..99 rows are NEVER touched
        x_safe = x.masked_fill(dropped, 0)
        tok_emb = self.emb(x_safe)
        if dropped.any():
            dyn_gathered = pool400_embeds[pool_idx.clamp(min=0)].to(tok_emb.dtype)
            tok_emb = torch.where(dropped.unsqueeze(-1), dyn_gathered, tok_emb)
        return tok_emb


def load_stoch_spec(orig_gloss_path: Path, stoch_gloss_path: Path, device: torch.device):
    """Load both original 150 glosses and 300 stochastic bridge glosses."""
    gspec = load_gloss_spec(orig_gloss_path, device)
    sspec = json.loads(Path(stoch_gloss_path).read_text())
    V = gspec["V"]
    td_entries = gspec["td_entries"]
    zs_entries = gspec["zs_entries"]
    stoch_entries = sspec["entries"]
    assert len(stoch_entries) == 300

    td_set = {e["token_id"] for e in td_entries}
    zs_set = {e["token_id"] for e in zs_entries}
    stoch_set = {e["token_id"] for e in stoch_entries}
    assert stoch_set.isdisjoint(td_set) and stoch_set.isdisjoint(zs_set)
    # Hard runtime check on stochastic glosses
    orig150_set = td_set | zs_set
    for e in stoch_entries:
        gids = e["gloss_token_ids"]
        assert 2 <= len(gids) <= 5
        assert 1 not in gids
        assert all(g not in orig150_set for g in gids)

    pool400_entries = td_entries + stoch_entries
    assert len(pool400_entries) == 400
    max_len = max(len(e["gloss_token_ids"]) for e in pool400_entries)
    p400_gids = torch.zeros((400, max_len), dtype=torch.long)
    p400_gmask = torch.zeros((400, max_len), dtype=torch.bool)
    for i, e in enumerate(pool400_entries):
        seq = e["gloss_token_ids"]
        p400_gids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        p400_gmask[i, : len(seq)] = True

    v2p400 = torch.full((V,), -1, dtype=torch.long)
    for i, e in enumerate(pool400_entries):
        v2p400[e["token_id"]] = i

    # Map each pool400 index -> active_seen index (0..8091) or -1 (for 0..99 permanent td)
    v2as_cpu = gspec["vocab_to_active_seen"].cpu()
    p400_to_active = torch.full((400,), -1, dtype=torch.long)
    for i, e in enumerate(pool400_entries):
        p400_to_active[i] = int(v2as_cpu[e["token_id"]].item())
    assert (p400_to_active[:100] == -1).all()
    assert (p400_to_active[100:] >= 0).all()

    pos_to_code = {"noun": 0, "verb": 1, "adj": 2}
    stoch_pos_codes = np.array([pos_to_code[e["pos"]] for e in stoch_entries], dtype=np.int64)
    drop_rates = sspec["drop_rates"]
    drop_rate_arr = np.array(
        [drop_rates["noun"], drop_rates["verb"], drop_rates["adj"]], dtype=np.float64
    )
    stoch_drop_probs = drop_rate_arr[stoch_pos_codes]  # (300,)

    gspec.update({
        "stoch_entries": stoch_entries,
        "stoch_token_ids": torch.tensor([e["token_id"] for e in stoch_entries], dtype=torch.long, device=device),
        "pool400_entries": pool400_entries,
        "p400_gids": p400_gids.to(device),
        "p400_gmask": p400_gmask.to(device),
        "vocab_to_p400": v2p400.to(device),
        "p400_to_active": p400_to_active.to(device),
        "stoch_drop_probs": stoch_drop_probs,
        "drop_rates": drop_rates,
    })
    return gspec
