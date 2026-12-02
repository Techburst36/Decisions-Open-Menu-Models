#!/usr/bin/env python3
"""Clean multi-turn inference wrapper for the 12a/OMM model with single-slot R_in EVICTION as the default.

Background (what 12e_hardening did, see experiments/12e_hardening/posthoc_diagnostics.py):
  Turn-2 "eviction" (Arm 2) was implemented as a TEXT-ONLY RE-PREFILL: the Turn-2 input embeddings were rebuilt as
  [E(T1_prompt), E(T1_gen), E(sep), E(T2_prompt)] with NO R_in slot, and the whole sequence was prefilled again from
  scratch (positions compacted, T1_gen hidden states recomputed without ever seeing R_in). The "resident" arm
  (Arm 1) kept the R_in slot in the sequence: [E(T1_prompt), R_in, E(T1_gen), E(sep), E(T2_prompt)].

This module provides one batched API with an explicit `evict_mode`:
  "mask"            (default) KV from Turn 1 is reused untouched; the R_in column gets attention_mask = 0 starting at
                    Turn 2. No KV copy. RoPE positions are preserved (the R_in slot still owns its position id, so
                    Turn-2 tokens continue at the original absolute positions).
  "splice"          Turn-1 KV is reused, but the R_in K/V column is physically deleted from every layer's cache
                    (per-row gather). Position ids preserved (explicit), so it is mathematically identical to "mask".
  "reprefill"       12e Arm-2 behavior: rebuild [T1_prompt, T1_gen, sep, T2_prompt] without the slot and prefill
                    everything again (positions compacted; T1_gen KV recomputed without R_in influence).
  "resident"        (reference only, NOT an eviction) keep R_in visible in Turn 2.
  "mask_single_pass"(diagnostic only) one-pass prefill of [T1_prompt, R_in, T1_gen, sep, T2] with the R_in column
                    masked for ALL tokens (so T1_gen is also recomputed without seeing R_in) and positions preserved.

Turn-1 KV note: for "mask"/"splice" the Turn-1 cache [T1_prompt, R_in, T1_gen] is obtained with one teacher-forced
prefill (identical in math to the incremental Turn-1 decode cache; 12e verified cos ~0.9999 / 1 BF16 ULP).

Everything is greedy S2 (argmax of the frozen W_vocab logits; sigmoid + context bias are monotone so argmax is exact).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

DEFAULT_EVICT_MODE = "tail_reprefill"
EVICT_MODES = ("tail_reprefill", "mask", "splice", "reprefill", "resident", "mask_single_pass")


# --------------------------------------------------------------------------- low-level primitives

def _pack_left(seqs, pos_list, zero_cols, d, w_dtype, device):
    """Left-pad a list of (L_i, d) embedding sequences. Returns emb (B,Lmax,d), mask (B,Lmax), pos (B,Lmax), lens."""
    B = len(seqs)
    lens = [int(s.shape[0]) for s in seqs]
    max_l = max(lens)
    emb = torch.zeros((B, max_l, d), dtype=w_dtype, device=device)
    mask = torch.zeros((B, max_l), dtype=torch.long, device=device)
    pos = torch.zeros((B, max_l), dtype=torch.long, device=device)
    for i, sq in enumerate(seqs):
        L = lens[i]
        pad = max_l - L
        if L > 0:
            emb[i, pad:] = sq.to(device=device, dtype=w_dtype)
            mask[i, pad:] = 1
            pos[i, pad:] = pos_list[i].to(device)
        for c in zero_cols[i]:
            mask[i, pad + c] = 0
    return emb, mask, pos, lens


@torch.no_grad()
def _decode(model, q, past, attn_mask, next_pos, eos_id, max_new_tokens):
    """Greedy S2 decode from last hidden q (B,d), cache, 2D mask (B,Lc), and per-row next position ids (B,)."""
    B = q.shape[0]
    device = q.device
    emb_layer = model.base.model.embed_tokens
    gens = [[] for _ in range(B)]
    finished = torch.zeros(B, dtype=torch.bool, device=device)
    cur_pos = next_pos.view(B, 1).clone().to(device)
    for _ in range(max_new_tokens):
        lg = F.linear(q, model.w_vocab).float()
        nxt = lg.argmax(dim=-1)
        nxt_cpu = nxt.tolist()
        fin_cpu = finished.tolist()
        for bi in range(B):
            if not fin_cpu[bi]:
                if nxt_cpu[bi] == eos_id:
                    finished[bi] = True
                else:
                    gens[bi].append(nxt_cpu[bi])
        if bool(finished.all()):
            break
        nxt_in = torch.where(finished, torch.full_like(nxt, eos_id), nxt)
        attn_mask = torch.cat([attn_mask, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
        out = model.base.model(
            inputs_embeds=emb_layer(nxt_in.unsqueeze(1)),
            attention_mask=attn_mask,
            position_ids=cur_pos,
            past_key_values=past,
            use_cache=True,
        )
        past = out.past_key_values
        q = out.last_hidden_state[:, -1, :]
        cur_pos = cur_pos + 1
    return gens


@torch.no_grad()
def generate_single_pass(model, seqs, pos_list, zero_cols, eos_id, device, max_new_tokens=72):
    """One-pass prefill of arbitrary (L_i, d) embedding sequences (optionally with masked columns), then decode."""
    w_dtype = model.base.model.embed_tokens.weight.dtype
    emb, mask, pos, lens = _pack_left(seqs, pos_list, zero_cols, model.d, w_dtype, device)
    with model.use_adapter_mode("ctx"):
        out = model.base.model(inputs_embeds=emb, attention_mask=mask, position_ids=pos, use_cache=True)
        q0 = out.last_hidden_state[:, -1, :]
        first_tok = F.linear(q0, model.w_vocab).float().argmax(dim=-1).tolist()
        next_pos = torch.tensor([int(pos_list[i][-1].item()) + 1 for i in range(len(seqs))], dtype=torch.long)
        gens = _decode(model, q0, out.past_key_values, mask, next_pos, eos_id, max_new_tokens)
    return gens, q0.float().cpu(), first_tok


@torch.no_grad()
def generate_two_phase(model, p1_seqs, r_cols, chunk_seqs, mode, eos_id, device, max_new_tokens=72):
    """Turn-2 generation that REUSES the Turn-1 KV cache and evicts the single R_in slot (mode in {mask, splice}).

    p1_seqs  : list of (L1_i, d) = [E(T1_prompt), R_in, E(T1_gen)] (R_in at index r_cols[i]; r_cols[i] < 0 -> no slot)
    chunk_seqs: list of (C_i, d) Turn-2 tokens (E(sep + T2_prompt) [+ optional new R_in]) appended after the cache
    """
    assert mode in ("mask", "splice")
    w_dtype = model.base.model.embed_tokens.weight.dtype
    B = len(p1_seqs)
    p1_pos = [torch.arange(int(s.shape[0]), dtype=torch.long) for s in p1_seqs]
    emb1, mask1, pos1, lens1 = _pack_left(p1_seqs, p1_pos, [[] for _ in range(B)], model.d, w_dtype, device)
    max_l1 = emb1.shape[1]
    r_abs = [(max_l1 - lens1[i]) + int(r_cols[i]) if r_cols[i] >= 0 else -1 for i in range(B)]

    with model.use_adapter_mode("ctx"):
        out1 = model.base.model(inputs_embeds=emb1, attention_mask=mask1, position_ids=pos1, use_cache=True)
        past = out1.past_key_values

        mask_t2 = mask1.clone()
        for i in range(B):
            if r_abs[i] >= 0:
                mask_t2[i, r_abs[i]] = 0

        if mode == "splice":
            # Physically delete exactly one K/V column per row (the R_in slot) so every row keeps the same length.
            if any(c < 0 for c in r_abs):
                raise ValueError("evict_mode='splice' requires an R_in slot in every row of the batch (use 'mask' otherwise)")
            keep = torch.ones_like(mask1, dtype=torch.bool)
            for i in range(B):
                keep[i, r_abs[i]] = False
            idx = torch.stack([torch.nonzero(keep[i]).squeeze(1) for i in range(B)], dim=0)  # (B, L-1)
            for layer in past.layers:
                k, v = layer.keys, layer.values
                gi = idx.view(B, 1, -1, 1).expand(-1, k.shape[1], -1, k.shape[3])
                layer.keys = k.gather(2, gi)
                layer.values = v.gather(2, gi)
            mask_t2 = mask_t2.gather(1, idx)

        chunk_pos = [lens1[i] + torch.arange(int(chunk_seqs[i].shape[0]), dtype=torch.long) for i in range(B)]
        emb2, mask2, pos2, lens2 = _pack_left(chunk_seqs, chunk_pos, [[] for _ in range(B)], model.d, w_dtype, device)
        full_mask = torch.cat([mask_t2, mask2], dim=1)
        out2 = model.base.model(
            inputs_embeds=emb2, attention_mask=full_mask, position_ids=pos2, past_key_values=past, use_cache=True
        )
        q0 = out2.last_hidden_state[:, -1, :]
        first_tok = F.linear(q0, model.w_vocab).float().argmax(dim=-1).tolist()
        next_pos = torch.tensor([lens1[i] + lens2[i] for i in range(B)], dtype=torch.long)
        gens = _decode(model, q0, out2.past_key_values, full_mask, next_pos, eos_id, max_new_tokens)
    return gens, q0.float().cpu(), first_tok




@torch.no_grad()
def generate_tail_reprefill(model, p1_prompt_seqs, tail_seqs, eos_id, device, max_new_tokens=72):
    """Turn-2 generation that preserves clean T1_prompt KV cache, crops at R_in, and re-prefills
    only [E(T1_gen), E(sep), E(T2_prompt) (+ optional new R_in_t2)] without Turn-1 R_in influence."""
    w_dtype = model.base.model.embed_tokens.weight.dtype
    B = len(p1_prompt_seqs)
    p1_pos = [torch.arange(int(s.shape[0]), dtype=torch.long) for s in p1_prompt_seqs]
    emb1, mask1, pos1, lens1 = _pack_left(p1_prompt_seqs, p1_pos, [[] for _ in range(B)], model.d, w_dtype, device)
    with model.use_adapter_mode("ctx"):
        out1 = model.base.model(inputs_embeds=emb1, attention_mask=mask1, position_ids=pos1, use_cache=True)
        past = out1.past_key_values
        tail_pos = [lens1[i] + torch.arange(int(tail_seqs[i].shape[0]), dtype=torch.long) for i in range(B)]
        emb2, mask2, pos2, lens2 = _pack_left(tail_seqs, tail_pos, [[] for _ in range(B)], model.d, w_dtype, device)
        full_mask = torch.cat([mask1, mask2], dim=1)
        out2 = model.base.model(
            inputs_embeds=emb2, attention_mask=full_mask, position_ids=pos2, past_key_values=past, use_cache=True
        )
        q0 = out2.last_hidden_state[:, -1, :]
        first_tok = F.linear(q0, model.w_vocab).float().argmax(dim=-1).tolist()
        next_pos = torch.tensor([lens1[i] + lens2[i] for i in range(B)], dtype=torch.long)
        gens = _decode(model, q0, out2.past_key_values, full_mask, next_pos, eos_id, max_new_tokens)
    return gens, q0.float().cpu(), first_tok


# --------------------------------------------------------------------------- public wrapper

class OMMMultiTurn:
    """Batched 2-turn inference for the OMM with single-slot R_in eviction on by default."""

    def __init__(self, model, tok, eos_id, device, evict_mode=DEFAULT_EVICT_MODE, sep_text="\n\n",
                 max_new_tokens=72, batch_size=32, prompt_trunc=128):
        assert evict_mode in EVICT_MODES
        self.model, self.tok, self.eos_id, self.device = model, tok, eos_id, device
        self.evict_mode = evict_mode
        self.sep_ids = tok.encode(sep_text, add_special_tokens=False)
        self.max_new_tokens, self.batch_size, self.prompt_trunc = max_new_tokens, batch_size, prompt_trunc
        self.emb = model.base.model.embed_tokens
        self.w_dtype = self.emb.weight.dtype

    # ---- helpers
    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)[-self.prompt_trunc:]

    def _E(self, ids):
        if len(ids) == 0:
            return torch.empty((0, self.model.d), dtype=self.w_dtype, device=self.device)
        return self.emb(torch.tensor(ids, dtype=torch.long, device=self.device))

    def _R(self, r):
        return r.to(device=self.device, dtype=self.w_dtype).unsqueeze(0)

    # ---- Turn 1
    @torch.no_grad()
    def turn1(self, prompt_ids_list, r_vecs):
        """Silent-steered Turn-1 generation: [E(prompt), R_in] -> greedy decode. r_vecs[i] may be None."""
        N = len(prompt_ids_list)
        gens = [None] * N
        for s in range(0, N, self.batch_size):
            e = min(N, s + self.batch_size)
            seqs, pos = [], []
            for i in range(s, e):
                parts = [self._E(prompt_ids_list[i])]
                if r_vecs[i] is not None:
                    parts.append(self._R(r_vecs[i]))
                sq = torch.cat(parts, dim=0)
                seqs.append(sq)
                pos.append(torch.arange(int(sq.shape[0]), dtype=torch.long))
            g, _, _ = generate_single_pass(self.model, seqs, pos, [[] for _ in seqs], self.eos_id, self.device, self.max_new_tokens)
            for j, i in enumerate(range(s, e)):
                gens[i] = g[j]
        return gens

    # ---- Turn 2
    @torch.no_grad()
    def turn2(self, t1_prompt_ids, r_vecs, t1_gen_ids, t2_prompt_ids, evict_mode=None, r_vecs_t2=None, return_diag=False):
        """Turn-2 generation after Turn 1. `r_vecs` is the Turn-1 injection that gets EVICTED (default behavior).
        `r_vecs_t2` (optional) is a NEW R_in injected at the end of the Turn-2 prompt (real multi-turn steering)."""
        mode = evict_mode or self.evict_mode
        assert mode in EVICT_MODES
        N = len(t1_prompt_ids)
        gens = [None] * N
        q0_all = [None] * N
        first_all = [None] * N
        e_sep = self._E(self.sep_ids)
        for s in range(0, N, self.batch_size):
            e = min(N, s + self.batch_size)
            seqs, pos, zero_cols, p1_seqs, r_cols, chunks = [], [], [], [], [], []
            for i in range(s, e):
                e_p, e_g, e_t2 = self._E(t1_prompt_ids[i]), self._E(t1_gen_ids[i]), self._E(t2_prompt_ids[i])
                has_r = r_vecs[i] is not None
                e_r = self._R(r_vecs[i]) if has_r else self._E([])
                tail = [e_sep, e_t2] + ([self._R(r_vecs_t2[i])] if (r_vecs_t2 is not None and r_vecs_t2[i] is not None) else [])
                if mode == "tail_reprefill":
                    p1_seqs.append(e_p)
                    chunks.append(torch.cat([e_g] + tail, dim=0))
                elif mode in ("mask", "splice"):
                    p1_seqs.append(torch.cat([e_p, e_r, e_g], dim=0))
                    r_cols.append(int(e_p.shape[0]) if has_r else -1)
                    chunks.append(torch.cat(tail, dim=0))
                elif mode == "reprefill":
                    sq = torch.cat([e_p, e_g] + tail, dim=0)
                    seqs.append(sq)
                    pos.append(torch.arange(int(sq.shape[0]), dtype=torch.long))
                    zero_cols.append([])
                else:  # resident / mask_single_pass
                    sq = torch.cat([e_p, e_r, e_g] + tail, dim=0)
                    seqs.append(sq)
                    pos.append(torch.arange(int(sq.shape[0]), dtype=torch.long))
                    zero_cols.append([int(e_p.shape[0])] if (mode == "mask_single_pass" and has_r) else [])
            if mode == "tail_reprefill":
                g, q0, ft = generate_tail_reprefill(self.model, p1_seqs, chunks, self.eos_id, self.device, self.max_new_tokens)
            elif mode in ("mask", "splice"):
                g, q0, ft = generate_two_phase(self.model, p1_seqs, r_cols, chunks, mode, self.eos_id, self.device, self.max_new_tokens)
            else:
                g, q0, ft = generate_single_pass(self.model, seqs, pos, zero_cols, self.eos_id, self.device, self.max_new_tokens)
            for j, i in enumerate(range(s, e)):
                gens[i], q0_all[i], first_all[i] = g[j], q0[j], ft[j]
        if return_diag:
            return gens, {"q0": torch.stack(q0_all, dim=0), "first_tok": first_all}
        return gens

    def chat(self, t1_prompts, r_vecs, t2_prompts, r_vecs_t2=None):
        """Strings in, strings out: Turn 1 (with injection) then Turn 2 with the default eviction."""
        t1_ids = [self.encode(p) for p in t1_prompts]
        t2_ids = [self.encode(p) for p in t2_prompts]
        t1_gen = self.turn1(t1_ids, r_vecs)
        t2_gen = self.turn2(t1_ids, r_vecs, t1_gen, t2_ids, r_vecs_t2=r_vecs_t2)
        dec = lambda gs: [self.tok.decode(g, skip_special_tokens=True) for g in gs]
        return dec(t1_gen), dec(t2_gen)
