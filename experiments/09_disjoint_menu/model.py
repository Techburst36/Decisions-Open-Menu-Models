"""Model definitions for Experiment 09: Unified Disjoint Runtime Menus.

Reuses the exact 5.3M d=256 causal transformer trunk from 01_unified_menu/train.py
(4 layers, 4 heads, seq=256, tied embeddings, unscaled q @ M^T logits).

Arm A (lm_base): plain LM trunk over all 8,192 static vocab rows.
Arm B (disjoint_menu): identical trunk init + OptionEncoder E_opt.
  - E_opt embeds short 2-5 word in-vocab glosses using the model's own W_vocab
    (detached on lookup so gloss gradients never distort V_base embeddings or
    allow lookup-key memorization in W_vocab), mean-pools token embeddings,
    passes through a small 2-layer residual MLP (zero-init output projection),
    and applies RMSNorm scaled to match the live RMS row norm of W_vocab_active.
  - Unified softmax scores q_t against [W_vocab_active ; E_opt(M_dyn)] in one space.
  - Closed-loop re-injection feeds e_j = E_opt(gloss_j) directly as the input
    embedding at step t+1 whenever position t is a dynamic option (gradients kept).
"""
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return (x.float() / rms).to(x.dtype) * self.weight


class Block(nn.Module):
    """Identical causal transformer block to 01_unified_menu/train.py."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.heads = heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = (
            self.qkv(self.ln1(x))
            .view(B, T, 3, self.heads, D // self.heads)
            .permute(2, 0, 3, 1, 4)
        )
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(a.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x))


class OptionEncoder(nn.Module):
    """Encodes short in-vocab glosses into the shared W_vocab vector space."""

    def __init__(self, d: int, hidden_mult: int = 2, dropout: float = 0.1, detach_gloss_emb: bool = True):
        super().__init__()
        self.detach_gloss_emb = detach_gloss_emb
        self.mlp = nn.Sequential(
            nn.Linear(d, hidden_mult * d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_mult * d, d),
        )
        # Zero-init final residual projection so step-0 option vectors are pure
        # RMS-matched mean-pooled W_vocab embeddings (exact ~1.0x logit std ratio).
        nn.init.zeros_(self.mlp[3].weight)
        nn.init.zeros_(self.mlp[3].bias)
        self.out_norm = RMSNorm(d)

    def forward(
        self,
        gloss_ids: torch.Tensor,
        gloss_mask: torch.Tensor,
        emb_weight: torch.Tensor,
        target_elem_rms: torch.Tensor,
    ) -> torch.Tensor:
        """
        gloss_ids: (..., L) int64
        gloss_mask: (..., L) bool or float (1 for real tokens, 0 for pad)
        emb_weight: (V, d)
        target_elem_rms: scalar tensor = sqrt(mean(W_vocab_active^2))
                         so RMS row norm of output matches RMS row norm of W_vocab_active.
        """
        w = emb_weight.detach() if self.detach_gloss_emb else emb_weight
        e = F.embedding(gloss_ids, w)  # (..., L, d)
        m = gloss_mask.to(e.dtype).unsqueeze(-1)
        u = (e * m).sum(dim=-2) / m.sum(dim=-2).clamp(min=1.0)
        # Pre-normalize mean-pooled gloss to unit RMS so MLP sees O(1) scale throughout training
        u_rms = u.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        u_norm = (u.float() / u_rms).to(u.dtype)
        h = u_norm + self.mlp(u_norm)
        out = self.out_norm(h) * target_elem_rms.to(h.dtype)
        return out


class DisjointMenuLM(nn.Module):
    """5.3M causal transformer with optional disjoint runtime menu encoder E_opt.

    The trunk (emb, pos, blocks, ln) is initialized FIRST so Arm A (use_menu=False)
    and Arm B (use_menu=True) receive bitwise-identical trunk initializations under
    the same random seed.
    """

    def __init__(
        self,
        vocab: int,
        d: int = 256,
        layers: int = 4,
        heads: int = 4,
        ctx: int = 256,
        use_menu: bool = False,
        opt_hidden_mult: int = 2,
        opt_dropout: float = 0.1,
        detach_gloss_emb: bool = True,
    ):
        super().__init__()
        self.vocab = vocab
        self.d = d
        self.ctx = ctx
        self.use_menu = use_menu

        # Trunk — matched 1:1 with 01_unified_menu/train.py
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.01)

        # Option encoder (created AFTER trunk init so trunk RNG state is identical)
        if use_menu:
            self.opt_enc = OptionEncoder(
                d,
                hidden_mult=opt_hidden_mult,
                dropout=opt_dropout,
                detach_gloss_emb=detach_gloss_emb,
            )
        else:
            self.opt_enc = None

    def hidden_from_embeds(self, tok_emb: torch.Tensor) -> torch.Tensor:
        """Run causal transformer trunk on pre-assembled input embeddings (B, T, d)."""
        T = tok_emb.shape[1]
        h = tok_emb + self.pos(torch.arange(T, device=tok_emb.device))
        for b in self.blocks:
            h = b(h)
        return self.ln(h)

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        """Standard static-embedding trunk forward (Arm A)."""
        return self.hidden_from_embeds(self.emb(x))

    def vocab_logits(self, q: torch.Tensor, active_vocab_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Compute static vocab logits q @ W_vocab_active^T (unscaled, matching 01_unified_menu)."""
        if active_vocab_ids is None:
            return q @ self.emb.weight.T
        w_active = self.emb.weight.index_select(0, active_vocab_ids)
        return q @ w_active.T

    def active_elem_rms(self, active_vocab_ids: torch.Tensor) -> torch.Tensor:
        """Element-wise RMS of W_vocab_active (= RMS row norm / sqrt(d))."""
        w_active = self.emb.weight.detach().index_select(0, active_vocab_ids)
        return w_active.float().pow(2).mean().add(1e-12).sqrt()

    def encode_options(
        self,
        gloss_ids: torch.Tensor,
        gloss_mask: torch.Tensor,
        active_vocab_ids: torch.Tensor,
    ) -> torch.Tensor:
        assert self.opt_enc is not None
        target_rms = self.active_elem_rms(active_vocab_ids)
        return self.opt_enc(gloss_ids, gloss_mask, self.emb.weight, target_rms)

    def build_closed_loop_inputs(
        self,
        x: torch.Tensor,
        vocab_to_dyn_idx: torch.Tensor,
        dyn_embeds: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble (B, T, d) input embeddings with closed-loop re-injection.

        Every static position looks up self.emb(x); every dynamic position receives
        e_j = dyn_embeds[dyn_idx] directly (never indexing self.emb at deleted rows,
        and keeping gradients flowing through dyn_embeds into E_opt).
        """
        dyn_idx = vocab_to_dyn_idx[x]  # (B, T), >=0 for dynamic tokens, -1 for static
        is_dyn = dyn_idx >= 0
        # Safe static lookup: mask dynamic indices to 0 (PAD) before embedding lookup
        # so deleted rows in self.emb.weight are NEVER read or written.
        x_safe = x.masked_fill(is_dyn, 0)
        tok_emb = self.emb(x_safe)  # (B, T, d)
        if is_dyn.any():
            # Index dyn_embeds cleanly without in-place autograd issues
            dyn_gathered = dyn_embeds[dyn_idx.clamp(min=0)].to(tok_emb.dtype)
            tok_emb = torch.where(is_dyn.unsqueeze(-1), dyn_gathered, tok_emb)
        return tok_emb


def load_gloss_spec(gloss_path: Path, device: torch.device):
    """Load glosses.json and build all index lookup tables and padded gloss tensors."""
    spec = json.loads(Path(gloss_path).read_text())
    V = spec["vocab_size"]
    entries = spec["entries"]
    td_entries = [e for e in entries if e["split"] == "train_dynamic"]
    zs_entries = [e for e in entries if e["split"] == "zero_shot_dynamic"]
    assert len(td_entries) == 100 and len(zs_entries) == 50

    td_token_ids = [e["token_id"] for e in td_entries]
    zs_token_ids = [e["token_id"] for e in zs_entries]
    td_set = set(td_token_ids)
    zs_set = set(zs_token_ids)
    assert td_set.isdisjoint(zs_set)

    # Hard runtime sanity assertions on glosses
    all_dyn = td_set | zs_set
    for e in entries:
        gids = e["gloss_token_ids"]
        assert 2 <= len(gids) <= 5, f"Bad gloss len for {e['word']}: {gids}"
        assert 1 not in gids, f"<unk> found in gloss for {e['word']}"
        assert all(g not in all_dyn for g in gids), f"Dynamic word found in gloss for {e['word']}"

    # Active static vocab lists:
    # - seen mode (training & normal eval): all V except train_dynamic (8,092)
    # - zs mode (zero-shot eval): all V except train_dynamic and zero_shot_dynamic (8,042)
    active_seen_list = [i for i in range(V) if i not in td_set]
    active_zs_list = [i for i in range(V) if i not in all_dyn]
    assert len(active_seen_list) == V - 100 == 8092
    assert len(active_zs_list) == V - 150 == 8042

    def make_map(id_list):
        m = torch.full((V,), -1, dtype=torch.long)
        for idx, tid in enumerate(id_list):
            m[tid] = idx
        return m

    def pack_glosses(elist):
        max_len = max(len(e["gloss_token_ids"]) for e in elist)
        gids = torch.zeros((len(elist), max_len), dtype=torch.long)
        gmask = torch.zeros((len(elist), max_len), dtype=torch.bool)
        for i, e in enumerate(elist):
            seq = e["gloss_token_ids"]
            gids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            gmask[i, : len(seq)] = True
        return gids, gmask

    td_gids, td_gmask = pack_glosses(td_entries)
    zs_gids, zs_gmask = pack_glosses(zs_entries)
    both_entries = td_entries + zs_entries
    both_token_ids = td_token_ids + zs_token_ids
    both_gids, both_gmask = pack_glosses(both_entries)

    return {
        "spec": spec,
        "V": V,
        "td_entries": td_entries,
        "zs_entries": zs_entries,
        "both_entries": both_entries,
        "td_token_ids": torch.tensor(td_token_ids, dtype=torch.long, device=device),
        "zs_token_ids": torch.tensor(zs_token_ids, dtype=torch.long, device=device),
        "both_token_ids": torch.tensor(both_token_ids, dtype=torch.long, device=device),
        "active_seen_ids": torch.tensor(active_seen_list, dtype=torch.long, device=device),
        "active_zs_ids": torch.tensor(active_zs_list, dtype=torch.long, device=device),
        "vocab_to_active_seen": make_map(active_seen_list).to(device),
        "vocab_to_active_zs": make_map(active_zs_list).to(device),
        "vocab_to_td": make_map(td_token_ids).to(device),
        "vocab_to_zs": make_map(zs_token_ids).to(device),
        "vocab_to_both": make_map(both_token_ids).to(device),
        "td_gids": td_gids.to(device),
        "td_gmask": td_gmask.to(device),
        "zs_gids": zs_gids.to(device),
        "zs_gmask": zs_gmask.to(device),
        "both_gids": both_gids.to(device),
        "both_gmask": both_gmask.to(device),
    }
