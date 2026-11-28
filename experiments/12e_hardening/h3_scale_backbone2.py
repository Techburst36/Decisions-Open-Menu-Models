#!/usr/bin/env python3
"""Check H3 of Experiment 12e_hardening: Scale + Second Model Family Replication (HuggingFaceTB/SmolLM3-3B-Base).

Replicates the full two-stage OMM architecture at 6.2x scale on a distinct model family
(SmolLM3-3B-Base: 3.08B params, 36 layers, d=2048, V=128,256, GQA+NoPE, tied embeddings):
  - Stage H3a (P1_multi, 2,000 steps, seed=42): 4-domain balanced S2 conversion with frozen W_vocab,
    LoRA r=16/alpha=32 on all 7 projections (layers 0..35), float64 ridge b(q_t) init on 8,192 pos,
    audited against native Softmax P0 across WT103, TinyStories, and HellaSwag+ARC + WT103 Uniform drift.
  - Stage H3b (12a_unified_loop, 3,000 steps, seed=0): Warm-started from H3a, adds disjoint Option-LoRA
    on top 6 layers (30..35, layers 0..29 strictly frozen) + BidirectionalOptionHead + SingleVecOptionHead
    + ContinuousReinjectionAdapter R_in (matched to SmolLM3 embed_tokens RMS), trained with exact 12a
    5-loss stream-by-stream microbatched backward under <= 9.2 GiB VRAM, then full M1-M4 + H1 dev calibration.

Usage:
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python experiments/12e_hardening/h3_scale_backbone2.py --stage smoke
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python experiments/12e_hardening/h3_scale_backbone2.py --stage all --resume
"""
import argparse
from contextlib import contextmanager
import functools
import gc
import importlib.util
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EXP11B_DIR = REPO_ROOT / "experiments" / "11b_pretrained_s2"
EXP12B_DIR = REPO_ROOT / "experiments" / "12b_biencoder_ceiling"
EXP12A_DIR = REPO_ROOT / "experiments" / "12a_unified_loop"

MODEL_ID = "HuggingFaceTB/SmolLM3-3B-Base"
OPT_SPLIT_LAYER = 30  # Top 6 layers (30..35) Option-LoRA; layers 0..29 strictly frozen!
VRAM_LIMIT_MIB = 9420.8  # Pre-registered 9.2 GiB ceiling

print = functools.partial(print, flush=True)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sys.path.insert(0, str(EXP11B_DIR))
_m11b = _load_mod("_m11b_h3", EXP11B_DIR / "model.py")
LORA_TARGETS = _m11b.LORA_TARGETS
chunked_s2_bce_loss = _m11b.chunked_s2_bce_loss

_e11b = _load_mod("_e11b_h3", EXP11B_DIR / "eval.py")
binary_auroc = _e11b.binary_auroc
build_empirical_unigram_probs = _e11b.build_empirical_unigram_probs
build_fixed_m2_menus = _e11b.build_fixed_m2_menus
eval_metric2_null_and_ban = _e11b.eval_metric2_null_and_ban

_p1m = _load_mod("_p1m_h3", EXP12A_DIR / "train_p1_multi.py")
eval_corpus_s2_and_ban = _p1m.eval_corpus_s2_and_ban

_e12a = _load_mod("_e12a_h3", EXP12A_DIR / "eval.py")
eval_metric2_tools = _e12a.eval_metric2_tools
eval_metric3_steering = _e12a.eval_metric3_steering

_h1 = _load_mod("_h1_h3", HERE / "h1_calibration.py")
run_h1_calibration_on_model = _h1.run_h1_calibration_on_model

# Clear 11b 'model' from sys.modules/sys.path before loading 12a/train_12a.py
sys.modules.pop("model", None)
if str(EXP11B_DIR) in sys.path:
    sys.path.remove(str(EXP11B_DIR))

_m12b = _load_mod("_m12b_h3", EXP12B_DIR / "model.py")
DualLoRALinear = _m12b.DualLoRALinear
inject_dual_lora = _m12b.inject_dual_lora
BidirectionalOptionHead = _m12b.BidirectionalOptionHead
SingleVecOptionHead = _m12b.SingleVecOptionHead

_m12a = _load_mod("_m12a_h3", EXP12A_DIR / "model.py")
ContinuousReinjectionAdapter = _m12a.ContinuousReinjectionAdapter

_v12a = _load_mod("_v12a_h3", EXP12A_DIR / "verifiers.py")
STEERING_MODES = _v12a.STEERING_MODES
parse_tool_json = _v12a.parse_tool_json
verify_mode = _v12a.verify_mode

_t12a = _load_mod("_t12a_h3", EXP12A_DIR / "train_12a.py")
pretokenize_12a_pools = _t12a.pretokenize_12a_pools
make_tool_menu_batch = _t12a.make_tool_menu_batch
build_steering_target_ids = _t12a.build_steering_target_ids


def get_git_info() -> dict:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip())
    except Exception:
        sha, dirty = "unknown", True
    return {"git_sha": sha, "git_dirty": dirty}


# ------------------------------------------------------------------ Backbone-Agnostic SmolLM3-3B OMM Model

class SmolLM3UnifiedS2LM(nn.Module):
    """SmolLM3-3B-Base OMM supporting both Stage H3a (P1_multi, opt_heads=False) and Stage H3b
    (full 12a_unified_loop with Option-LoRA on layers 30..35 + R_in) with explicit adapter-safe
    gradient checkpointing (zero double-checkpointing, exact adapter_mode capture on recompute)."""

    def __init__(
        self,
        model_id: str = MODEL_ID,
        with_option_heads: bool = False,
        opt_split_layer: int = OPT_SPLIT_LAYER,
        ctx_lora_r: int = 16,
        ctx_lora_alpha: float = 32.0,
        opt_lora_r: int = 8,
        opt_lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
        head_dropout: float = 0.1,
        ctx_grad_ckpt: bool = True,
        opt_grad_ckpt: bool = True,
        device: torch.device | str = "cuda",
    ):
        super().__init__()
        self.model_id = model_id
        self.with_option_heads = bool(with_option_heads)
        self.opt_split_layer = int(opt_split_layer)
        self.ctx_grad_ckpt = bool(ctx_grad_ckpt)
        self.opt_grad_ckpt = bool(opt_grad_ckpt)

        self.base = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, dtype=torch.bfloat16)
        self.base.config.use_cache = False
        self.d = int(self.base.config.hidden_size)
        self.vocab_size = int(self.base.lm_head.weight.shape[0])
        assert self.base.lm_head.bias is None, "Expected lm_head.bias=None"
        self.w_vocab_elem_rms = float(self.base.lm_head.weight.detach().float().pow(2).mean().sqrt().item())
        self.embed_elem_rms = float(self.base.model.embed_tokens.weight.detach().float().pow(2).mean().sqrt().item())

        for p in self.base.parameters():
            p.requires_grad = False

        # Inject ctx-LoRA on all 36 layers, and disjoint opt-LoRA on layers 30..35 when with_option_heads=True
        split_for_inject = self.opt_split_layer if self.with_option_heads else len(self.base.model.layers)
        self.lora_modules = inject_dual_lora(
            self.base.model,
            opt_split_layer=split_for_inject,
            ctx_r=ctx_lora_r,
            ctx_alpha=ctx_lora_alpha,
            ctx_dropout=lora_dropout,
            opt_r=opt_lora_r,
            opt_alpha=opt_lora_alpha,
            opt_dropout=lora_dropout,
        )

        # Menu-local context scalar b(q_t) = w_b · q_t + b_0
        self.b_head = nn.Linear(self.d, 1, bias=True, dtype=torch.float32)
        nn.init.zeros_(self.b_head.weight)
        nn.init.constant_(self.b_head.bias, -math.log(float(self.vocab_size)))

        if self.with_option_heads:
            self.opt_bi = BidirectionalOptionHead(d_in=self.d, d_bi=256, n_heads=4, dropout=head_dropout)
            self.opt_head = SingleVecOptionHead(
                d_bi=256, d_out=self.d, dropout=head_dropout, init_elem_rms=self.w_vocab_elem_rms
            )
            self.reinj_adapter = ContinuousReinjectionAdapter(
                d=self.d, dropout=head_dropout, init_embed_rms=self.embed_elem_rms
            )
        else:
            self.opt_bi = None
            self.opt_head = None
            self.reinj_adapter = None

        self.to(device)
        self.base.to(dtype=torch.bfloat16)
        for m in self.lora_modules:
            m.lora_A.data = m.lora_A.data.float()
            m.lora_B.data = m.lora_B.data.float()
            if m.has_opt_lora:
                m.opt_lora_A.data = m.opt_lora_A.data.float()
                m.opt_lora_B.data = m.opt_lora_B.data.float()
        self.b_head.to(dtype=torch.float32)
        if self.with_option_heads:
            self.opt_bi.to(dtype=torch.float32)
            self.opt_head.to(dtype=torch.float32)
            self.reinj_adapter.to(dtype=torch.float32)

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

    def _build_masks_and_rope(
        self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor | None
    ) -> tuple[dict, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        m = self.base.model
        L_seq = inputs_embeds.shape[1]
        position_ids = torch.arange(L_seq, device=inputs_embeds.device, dtype=torch.long).unsqueeze(0)
        mask_kwargs = {
            "config": m.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "past_key_values": None,
            "position_ids": position_ids,
        }
        causal_mask_mapping = {"full_attention": create_causal_mask(**mask_kwargs)}
        if getattr(m, "has_sliding_layers", False):
            causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
        position_embeddings = m.rotary_emb(inputs_embeds, position_ids)
        return causal_mask_mapping, position_embeddings, position_ids

    def _forward_context_embeds(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass through SmolLM3 layers 0..35 respecting current adapter_mode; uses explicit
        adapter-capturing gradient checkpointing during training (zero double-checkpointing!)."""
        m = self.base.model
        active_mode = self.lora_modules[0].adapter_mode
        use_ckpt = self.ctx_grad_ckpt and self.training and torch.is_grad_enabled() and (active_mode != "none")

        if not use_ckpt:
            out = m(inputs_embeds=inputs_embeds, attention_mask=attention_mask, use_cache=False)
            return out.last_hidden_state

        causal_mask_mapping, position_embeddings, position_ids = self._build_masks_and_rope(
            inputs_embeds, attention_mask
        )
        pos_cos = position_embeddings[0].detach()
        pos_sin = position_embeddings[1].detach()

        h = inputs_embeds
        # Keep upstream grad graph intact when inputs_embeds already requires_grad (e.g. R_in slot!);
        # only mark requires_grad=True if inputs_embeds came from frozen embed_tokens.
        if not h.requires_grad:
            h = h.detach().requires_grad_(True)

        layer_types = getattr(m.config, "layer_types", ["full_attention"] * len(m.layers))

        def _make_layer_fn(layer_idx: int):
            layer = m.layers[layer_idx]
            lmask = causal_mask_mapping[layer_types[layer_idx]]

            def _fn(hs: torch.Tensor) -> torch.Tensor:
                with self.use_adapter_mode(active_mode):
                    return layer(
                        hs,
                        attention_mask=lmask,
                        position_embeddings=(pos_cos, pos_sin),
                        position_ids=position_ids,
                        use_cache=False,
                    )

            return _fn

        for i in range(len(m.layers)):
            h = torch.utils.checkpoint.checkpoint(_make_layer_fn(i), h, use_reentrant=False)
        return m.norm(h)

    def hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        with torch.no_grad():
            inputs_embeds = self.base.model.embed_tokens(input_ids)
        return self._forward_context_embeds(inputs_embeds, attention_mask=attention_mask)

    def hidden_from_embeds(
        self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self._forward_context_embeds(inputs_embeds, attention_mask=attention_mask)

    def context_bias(self, q: torch.Tensor) -> torch.Tensor:
        return self.b_head(q.float()).squeeze(-1)

    def menu_local_token_logits(self, q: torch.Tensor, menu_ids: torch.Tensor) -> torch.Tensor:
        w_m = self.w_vocab[menu_ids].float()
        b_q = self.context_bias(q)
        return (q.float().unsqueeze(1) * w_m).sum(dim=-1) + b_q.unsqueeze(1)

    def reinject_vec(self, e_opt: torch.Tensor) -> torch.Tensor:
        return self.reinj_adapter(e_opt)

    def _encode_option_backbone_batch(
        self, opt_ids: torch.Tensor, opt_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Split-layer option backbone pass: layers 0..29 frozen (no_grad, adapter=none),
        layers 30..35 trainable Option-LoRA (adapter=opt, grad-checkpointed during training) + final norm."""
        m = self.base.model
        attn_mask_in = opt_mask.to(torch.long) if opt_mask is not None else None
        layer_types = getattr(m.config, "layer_types", ["full_attention"] * len(m.layers))

        with self.use_adapter_mode("none"), torch.no_grad():
            inputs_embeds = m.embed_tokens(opt_ids)
            causal_mask_mapping, position_embeddings, position_ids = self._build_masks_and_rope(
                inputs_embeds, attn_mask_in
            )
            hidden_states = inputs_embeds
            for i in range(self.opt_split_layer):
                hidden_states = m.layers[i](
                    hidden_states,
                    attention_mask=causal_mask_mapping[layer_types[i]],
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    use_cache=False,
                )

        h = hidden_states.detach()
        use_ckpt = self.opt_grad_ckpt and self.training and torch.is_grad_enabled()
        if use_ckpt:
            h = h.requires_grad_(True)
        pos_cos = position_embeddings[0].detach()
        pos_sin = position_embeddings[1].detach()

        def _make_opt_layer_fn(layer_idx: int):
            layer = m.layers[layer_idx]
            lmask = causal_mask_mapping[layer_types[layer_idx]]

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
            fn = _make_opt_layer_fn(i)
            if use_ckpt:
                h = torch.utils.checkpoint.checkpoint(fn, h, use_reentrant=False)
            else:
                h = fn(h)
        return m.norm(h)

    def encode_options(
        self, opt_ids: torch.Tensor, opt_mask: torch.Tensor | None = None, eval_batch_size: int = 64
    ) -> torch.Tensor:
        M = opt_ids.shape[0]
        if (not torch.is_grad_enabled()) and (M > eval_batch_size):
            outs = []
            for i in range(0, M, eval_batch_size):
                j = min(M, i + eval_batch_size)
                ids_b = opt_ids[i:j]
                mask_b = opt_mask[i:j] if opt_mask is not None else None
                h_top = self._encode_option_backbone_batch(ids_b, mask_b)
                h_bi = self.opt_bi(h_top, mask=mask_b)
                outs.append(self.opt_head.encode_option_rep(h_bi, mask=mask_b))
            return torch.cat(outs, dim=0)

        h_top = self._encode_option_backbone_batch(opt_ids, opt_mask)
        h_bi = self.opt_bi(h_top, mask=opt_mask)
        return self.opt_head.encode_option_rep(h_bi, mask=opt_mask)

    def encode_option_texts_ids(
        self, opt_ids_list: list[list[int]], eos_id: int, device: torch.device, eval_batch_size: int = 64
    ) -> torch.Tensor:
        M = len(opt_ids_list)
        lens = [len(x) for x in opt_ids_list]
        max_l = max(lens)
        arr = torch.full((M, max_l), eos_id, dtype=torch.long, device=device)
        mask = torch.zeros((M, max_l), dtype=torch.bool, device=device)
        for i, ids in enumerate(opt_ids_list):
            arr[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            mask[i, : len(ids)] = True
        return self.encode_options(arr, opt_mask=mask, eval_batch_size=eval_batch_size)

    def encode_prompt_last_q(
        self, prompt_ids_list: list[list[int]], eos_id: int, device: torch.device
    ) -> torch.Tensor:
        B = len(prompt_ids_list)
        lens = [len(ids) for ids in prompt_ids_list]
        max_l = max(lens)
        ids_t = torch.full((B, max_l), eos_id, dtype=torch.long, device=device)
        mask_t = torch.zeros((B, max_l), dtype=torch.long, device=device)
        for i, ids in enumerate(prompt_ids_list):
            ids_t[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            mask_t[i, : len(ids)] = 1
        with self.use_adapter_mode("ctx"):
            h = self.hidden(ids_t, attention_mask=mask_t)
        last_idx = torch.tensor([l - 1 for l in lens], dtype=torch.long, device=device)
        return h[torch.arange(B, device=device), last_idx]

    def score_options(self, q_cut: torch.Tensor, opt_rep: torch.Tensor, opt_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.opt_head.score_options(q_cut, opt_rep, opt_mask=opt_mask)

    def reinjection_s2_loss(
        self,
        prompt_ids_list: list[list[int]],
        target_ids_list: list[list[int]],
        reinj_vecs: list[torch.Tensor | None],
        device: torch.device,
        chunk_size: int = 64,
    ) -> torch.Tensor:
        B = len(prompt_ids_list)
        emb_layer = self.base.model.embed_tokens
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
        # Preserve autograd cleanly when placing rv-carrying seq_i into padded batch
        rows = []
        attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
        for i, seq_i in enumerate(seq_embs):
            L_i = seq_i.shape[0]
            attn_mask[i, :L_i] = 1
            if L_i < max_len:
                pad = torch.zeros((max_len - L_i, self.d), dtype=w_dtype, device=device)
                rows.append(torch.cat([seq_i, pad], dim=0))
            else:
                rows.append(seq_i)
        padded = torch.stack(rows, dim=0)

        with self.use_adapter_mode("ctx"):
            h_all = self.hidden_from_embeds(padded, attention_mask=attn_mask)

        ex_losses = []
        for i in range(B):
            st, tl = pred_starts[i], target_lens[i]
            q_i = h_all[i, st : st + tl]
            y_i = torch.tensor(target_ids_list[i], dtype=torch.long, device=device)
            b_i = self.context_bias(q_i)
            ex_losses.append(chunked_s2_bce_loss(q_i, b_i, y_i, self.w_vocab, chunk_size=chunk_size))
        return sum(ex_losses) / float(B)

    @torch.no_grad()
    def reinjection_s2_nll(
        self, prompt_ids: list[int], target_ids: list[int], reinj_vec: torch.Tensor | None, device: torch.device, chunk_size: int = 64
    ) -> tuple[float, float]:
        emb_layer = self.base.model.embed_tokens
        w_dtype = emb_layer.weight.dtype
        p_t = torch.tensor(prompt_ids, dtype=torch.long, device=device)
        t_t = torch.tensor(target_ids, dtype=torch.long, device=device)
        e_x = emb_layer(p_t)
        e_y_in = emb_layer(t_t[:-1]) if len(t_t) > 1 else torch.empty((0, self.d), dtype=w_dtype, device=device)
        if reinj_vec is not None:
            seq = torch.cat([e_x, reinj_vec.to(w_dtype).unsqueeze(0), e_y_in], dim=0).unsqueeze(0)
            st = len(prompt_ids)
        else:
            seq = torch.cat([e_x, e_y_in], dim=0).unsqueeze(0)
            st = len(prompt_ids) - 1
        with self.use_adapter_mode("ctx"):
            h = self.base.model(inputs_embeds=seq, use_cache=False).last_hidden_state[0, st : st + len(target_ids)]
        b = self.context_bias(h).float()
        nll_sum = ps_sum = 0.0
        n_tok = len(target_ids)
        for i in range(0, n_tok, chunk_size):
            j = min(n_tok, i + chunk_size)
            lg = F.linear(h[i:j], self.w_vocab).float() + b[i:j].unsqueeze(1)
            yc = t_t[i:j]
            log_py = F.logsigmoid(lg.gather(1, yc.unsqueeze(1)).squeeze(1)).double()
            p_sum = torch.sigmoid(lg).double().sum(dim=-1)
            nll_sum += (torch.log(p_sum + 1e-12) - log_py).sum().item()
            ps_sum += p_sum.sum().item()
        return nll_sum / n_tok, ps_sum / n_tok

    @torch.no_grad()
    def generate_batch_with_reinjection(
        self,
        prompt_ids_list: list[list[int]],
        reinj_vecs: list[torch.Tensor | None],
        eos_id: int,
        device: torch.device,
        max_new_tokens: int = 64,
        collect_sum_p_mask: list[bool] | None = None,
        collect_sum_p_steps: int = 32,
        batch_size: int = 16,
    ) -> tuple[list[list[int]], list[float]]:
        """Left-padded batched greedy S2 rollout with KV cache (batch_size capped <= 16 for 3B VRAM!)."""
        bs = min(batch_size, 16)
        emb_layer = self.base.model.embed_tokens
        w_dtype = emb_layer.weight.dtype
        N = len(prompt_ids_list)
        all_gen: list[list[int]] = [[] for _ in range(N)]
        all_sum_p: list[float] = []

        for s in range(0, N, bs):
            e = min(N, s + bs)
            B = e - s
            seqs = []
            for i in range(s, e):
                p_t = torch.tensor(prompt_ids_list[i], dtype=torch.long, device=device)
                e_x = emb_layer(p_t)
                rv = reinj_vecs[i]
                seqs.append(torch.cat([e_x, rv.to(w_dtype).unsqueeze(0)], dim=0) if rv is not None else e_x)

            lens = [sq.shape[0] for sq in seqs]
            max_l = max(lens)
            init_emb = torch.zeros((B, max_l, self.d), dtype=w_dtype, device=device)
            attn_mask = torch.zeros((B, max_l), dtype=torch.long, device=device)
            pos_ids = torch.zeros((B, max_l), dtype=torch.long, device=device)
            for bi, sq in enumerate(seqs):
                L_i = sq.shape[0]
                pad = max_l - L_i
                init_emb[bi, pad:] = sq
                attn_mask[bi, pad:] = 1
                pos_ids[bi, pad:] = torch.arange(L_i, dtype=torch.long, device=device)

            cur_pos = torch.tensor(lens, dtype=torch.long, device=device).unsqueeze(1)
            finished = torch.zeros(B, dtype=torch.bool, device=device)
            col_flags = [bool(collect_sum_p_mask[i]) for i in range(s, e)] if collect_sum_p_mask is not None else [False] * B
            any_collect = any(col_flags)
            col_tensor = torch.tensor(col_flags, dtype=torch.bool, device=device)

            with self.use_adapter_mode("ctx"):
                out = self.base.model(inputs_embeds=init_emb, attention_mask=attn_mask, position_ids=pos_ids, use_cache=True)
                past = out.past_key_values
                q = out.last_hidden_state[:, -1, :]

                for step in range(max_new_tokens):
                    lg_raw = F.linear(q, self.w_vocab).float()
                    if any_collect and step < collect_sum_p_steps:
                        active_col = col_tensor & (~finished)
                        if active_col.any():
                            b_q = self.context_bias(q[active_col]).float()
                            ps_b = torch.sigmoid(lg_raw[active_col] + b_q.unsqueeze(1)).double().sum(dim=-1)
                            all_sum_p.extend(ps_b.cpu().tolist())

                    nxt = lg_raw.argmax(dim=-1)
                    nxt_cpu = nxt.cpu().tolist()
                    fin_cpu = finished.cpu().tolist()
                    for bi in range(B):
                        if not fin_cpu[bi]:
                            if nxt_cpu[bi] == eos_id:
                                finished[bi] = True
                            else:
                                all_gen[s + bi].append(nxt_cpu[bi])
                    if finished.all():
                        break

                    nxt_in = torch.where(finished, torch.full_like(nxt, eos_id), nxt)
                    nxt_emb = emb_layer(nxt_in.unsqueeze(1))
                    attn_mask = torch.cat([attn_mask, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
                    out = self.base.model(
                        inputs_embeds=nxt_emb,
                        attention_mask=attn_mask,
                        position_ids=cur_pos,
                        past_key_values=past,
                        use_cache=True,
                    )
                    past = out.past_key_values
                    q = out.last_hidden_state[:, -1, :]
                    cur_pos = cur_pos + 1

        return all_gen, all_sum_p

    @torch.no_grad()
    def calibrate_frozen_h_stats(
        self, train_chunks: torch.Tensor, device: torch.device, n_batches: int = 64, batch_size: int = 2, seed: int = 42
    ) -> dict:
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

    def load_h3a_warmstart(self, ckpt_path: Path) -> int:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck["trainable_state"]
        own = dict(self.named_parameters())
        loaded = 0
        with torch.no_grad():
            for k, v in sd.items():
                assert k in own, f"H3a key missing: {k}"
                assert "opt_lora_" not in k
                own[k].copy_(v.to(device=own[k].device, dtype=own[k].dtype))
                loaded += 1
        expected = sum(1 for n in own if (n.endswith(".lora_A") or n.endswith(".lora_B") or n.startswith("b_head.")))
        assert loaded == expected, f"Expected {expected} H3a keys, got {loaded}"
        return loaded

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        sd = {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}
        if self.with_option_heads:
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

    def optimizer_param_groups_h3a(self, base_lr: float = 1.5e-4) -> tuple[list[dict], dict]:
        decay, nodecay = [], []
        c_lora = c_b = 0
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if n.startswith("b_head."):
                nodecay.append(p)
                c_b += p.numel()
            else:
                (decay if p.ndim >= 2 else nodecay).append(p)
                c_lora += p.numel()
        groups = [
            {"params": decay, "lr": base_lr, "weight_decay": 0.01},
            {"params": nodecay, "lr": base_lr, "weight_decay": 0.0},
        ]
        return groups, {
            "lora": c_lora,
            "b_head": c_b,
            "total_trainable": c_lora + c_b,
            "total_base": sum(p.numel() for p in self.base.parameters() if not p.requires_grad),
        }

    def optimizer_param_groups_h3b(
        self, trunk_lr: float = 5e-5, opt_lr: float = 1.5e-4, scalar_lr: float = 5e-3
    ) -> tuple[list[dict], dict]:
        trunk_d, trunk_nd, opt_d, opt_nd, opt_sc = [], [], [], [], []
        counts = {"ctx_lora": 0, "b_head": 0, "opt_lora": 0, "opt_bi": 0, "opt_head": 0, "reinj_adapter": 0}
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            is_trunk = n.endswith(".lora_A") or n.endswith(".lora_B") or n.startswith("b_head.")
            is_decay = (p.ndim >= 2) and (not n.startswith("b_head."))
            if is_trunk:
                (trunk_d if is_decay else trunk_nd).append(p)
                counts["b_head" if n.startswith("b_head.") else "ctx_lora"] += p.numel()
            else:
                if p.ndim == 0 and n.startswith("opt_head."):
                    opt_sc.append(p)
                else:
                    (opt_d if is_decay else opt_nd).append(p)
                if "opt_lora_" in n:
                    counts["opt_lora"] += p.numel()
                elif n.startswith("opt_bi."):
                    counts["opt_bi"] += p.numel()
                elif n.startswith("reinj_adapter."):
                    counts["reinj_adapter"] += p.numel()
                else:
                    counts["opt_head"] += p.numel()
        groups = []
        if trunk_d:
            groups.append({"params": trunk_d, "lr": trunk_lr, "weight_decay": 0.01})
        if trunk_nd:
            groups.append({"params": trunk_nd, "lr": trunk_lr, "weight_decay": 0.0})
        if opt_d:
            groups.append({"params": opt_d, "lr": opt_lr, "weight_decay": 0.01})
        if opt_nd:
            groups.append({"params": opt_nd, "lr": opt_lr, "weight_decay": 0.0})
        if opt_sc:
            groups.append({"params": opt_sc, "lr": scalar_lr, "weight_decay": 0.0})
        counts["total_trainable"] = sum(counts.values())
        counts["total_base"] = sum(p.numel() for p in self.base.parameters() if not p.requires_grad)
        return groups, counts


# ------------------------------------------------------------------ Shared Data & Eval Helpers

def load_smollm3_corpora() -> dict:
    z = np.load(HERE / "data" / "smollm3_data.npz")
    return {
        "domains": [
            torch.from_numpy(z["wt103_chunks"].astype(np.int32)),
            torch.from_numpy(z["ts_chunks"].astype(np.int32)),
            torch.from_numpy(z["code_chunks"].astype(np.int32)),
            torch.from_numpy(z["math_sci_chunks"].astype(np.int32)),
        ],
        "wt_val": torch.from_numpy(z["wt103_val"].astype(np.int32)),
        "ood1_ts": torch.from_numpy(z["ood1_tinystories"].astype(np.int32)),
        "ood2_ha": torch.from_numpy(z["ood2_hs_arc"].astype(np.int32)),
    }


def sample_8chunks_balanced(domains: list[torch.Tensor], rng: torch.Generator) -> torch.Tensor:
    """Exact 2 chunks per domain = 8 chunks = 2,048 tokens/step."""
    rows = []
    for _ in range(2):
        for d_chunks in domains:
            idx = int(torch.randint(0, len(d_chunks), (1,), generator=rng).item())
            rows.append(d_chunks[idx])
    return torch.stack(rows, dim=0)  # (8, 257) CPU


@torch.no_grad()
def ridge_calibrate_4domain_3b(
    model: SmolLM3UnifiedS2LM,
    domains: list[torch.Tensor],
    device: torch.device,
    chunks_per_domain: int = 8,
    ridge_lambda: float = 1.0,
    chunk_size: int = 64,
    seed: int = 42,
) -> dict:
    """Balanced 4-domain float64 ridge fit of b(q_t) on frozen P0 (8,192 pos = 2,048/domain)."""
    model.eval()
    rng = torch.Generator().manual_seed(seed)
    d = model.d
    XtX = torch.zeros((d + 1, d + 1), dtype=torch.float64, device=device)
    Xty = torch.zeros((d + 1,), dtype=torch.float64, device=device)
    y_sum = y_sum2 = 0.0
    n_pos = 0

    with model.disable_adapter():
        for dom in domains:
            for _ in range(chunks_per_domain):
                idx = int(torch.randint(0, len(dom), (1,), generator=rng).item())
                c = dom[idx : idx + 1].to(device, dtype=torch.long)
                q = model.hidden(c[:, :-1]).reshape(-1, d)  # (256, 2048)
                N_b = q.shape[0]
                target_b = torch.empty((N_b,), dtype=torch.float64, device=device)
                for i in range(0, N_b, chunk_size):
                    j = min(N_b, i + chunk_size)
                    lg = F.linear(q[i:j], model.w_vocab).float()
                    target_b[i:j] = -torch.logsumexp(lg, dim=-1).double()
                phi = torch.cat([q.double(), torch.ones((N_b, 1), dtype=torch.float64, device=device)], dim=1)
                XtX += phi.T @ phi
                Xty += phi.T @ target_b
                y_sum += target_b.sum().item()
                y_sum2 += (target_b ** 2).sum().item()
                n_pos += N_b

    reg = torch.eye(d + 1, dtype=torch.float64, device=device) * ridge_lambda
    reg[d, d] = 0.0
    theta = torch.linalg.solve(XtX + reg, Xty)
    w_b = theta[:d].float()
    b_0 = theta[d].float()
    model.b_head.weight.copy_(w_b.unsqueeze(0))
    model.b_head.bias.copy_(b_0.unsqueeze(0))

    y_mean = y_sum / n_pos
    ss_tot = max(1e-12, y_sum2 - n_pos * (y_mean ** 2))
    ss_res = max(0.0, y_sum2 - 2.0 * (theta @ Xty).item() + (theta @ (XtX @ theta)).item())
    model.train()
    return {
        "n_positions": n_pos,
        "target_b_mean": y_mean,
        "b0_fitted": float(b_0.item()),
        "wb_l2_norm": float(w_b.norm().item()),
        "ridge_rmse": math.sqrt(ss_res / n_pos),
        "ridge_r2": 1.0 - ss_res / ss_tot,
    }


@torch.no_grad()
def eval_wt103_m1_and_drift_3b(
    model: SmolLM3UnifiedS2LM,
    wt_val: torch.Tensor,
    wt_ban_idx: np.ndarray,
    p0_py_wt: np.ndarray,
    fixed_menus: dict,
    device: torch.device,
) -> tuple[dict, dict]:
    """Full WT103 val S2 NLL + variable-K Uniform/Hard drift + Hard-Ban (batch_size=4, chunk_size=64 for 3B)."""
    model.eval()
    N_chunks, Tp1 = wt_val.shape
    T = Tp1 - 1
    total_pos = N_chunks * T
    w = model.w_vocab

    need_m2 = np.full(total_pos, -1, dtype=np.int64)
    need_m2[wt_ban_idx] = np.arange(len(wt_ban_idx), dtype=np.int64)
    q_m2 = torch.empty((len(wt_ban_idx), model.d), dtype=torch.bfloat16)
    s2_py = np.empty(len(wt_ban_idx), dtype=np.float64)
    s2_sum = np.empty(len(wt_ban_idx), dtype=np.float64)

    sm_sum = norm_sum = ps_sum = ps_sum2 = 0.0
    n_tok = 0
    with model.use_adapter_mode("ctx"):
        for s in range(0, N_chunks, 4):
            c = wt_val[s : s + 4].to(device, dtype=torch.long)
            x, y = c[:, :-1], c[:, 1:]
            q = model.hidden(x).reshape(-1, model.d)
            y_f = y.reshape(-1)
            b_f = model.context_bias(q).float()
            N_b = q.shape[0]
            base_flat = s * T
            for i in range(0, N_b, 64):
                j = min(N_b, i + 64)
                qc, yc = q[i:j], y_f[i:j]
                lg_raw = F.linear(qc, w).float()
                tgt_raw = lg_raw.gather(1, yc.unsqueeze(1)).squeeze(1)
                sm_sum += (torch.logsumexp(lg_raw, dim=-1) - tgt_raw).double().sum().item()
                s_lg = lg_raw + b_f[i:j].unsqueeze(1)
                tgt_s = s_lg.gather(1, yc.unsqueeze(1)).squeeze(1)
                log_py = F.logsigmoid(tgt_s).double()
                p_sum = torch.sigmoid(s_lg).double().sum(dim=-1)
                norm_sum += (torch.log(p_sum + 1e-12) - log_py).sum().item()
                ps_sum += p_sum.sum().item()
                ps_sum2 += (p_sum ** 2).sum().item()

                slots = need_m2[base_flat + i : base_flat + j]
                has_b = slots >= 0
                if has_b.any():
                    loc = np.nonzero(has_b)[0]
                    sl = slots[loc]
                    lt = torch.from_numpy(loc).to(device)
                    q_m2[sl] = qc[lt].cpu()
                    s2_py[sl] = torch.sigmoid(tgt_s[lt]).double().cpu().numpy()
                    s2_sum[sl] = p_sum[lt].cpu().numpy()
                n_tok += yc.numel()

    mean_ps = ps_sum / n_tok
    std_ps = math.sqrt(max(0.0, ps_sum2 / n_tok - mean_ps ** 2))
    m1_lm = {
        "n_positions": n_tok,
        "softmax_nll": sm_sum / n_tok,
        "softmax_ppl": math.exp(sm_sum / n_tok),
        "norm_nll": norm_sum / n_tok,
        "norm_ppl": math.exp(norm_sum / n_tok),
        "mean_prob_sum": mean_ps,
        "std_prob_sum": std_ps,
    }
    with model.use_adapter_mode("ctx"):
        m1_null = eval_metric2_null_and_ban(model, q_m2, s2_py, s2_sum, p0_py_wt, fixed_menus, device)
    return m1_lm, m1_null


# ------------------------------------------------------------------ Stage H3a: P1_multi on SmolLM3-3B

def run_stage_h3a(corpora: dict, args, device: torch.device, smoke_steps: int | None = None) -> dict:
    run_dir = HERE / "runs" / "h3a_p1_multi_smollm3"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "model.pt"
    audit_path = run_dir / "h3a_audit.json"
    resume_path = run_dir / "ckpt_resume.pt"

    if smoke_steps is None and args.skip_h3a and ckpt_path.exists() and audit_path.exists():
        print(f"[H3a] Skipping H3a training — loaded existing audit {audit_path}")
        return json.loads(audit_path.read_text(encoding="utf-8"))

    git_info = get_git_info()
    steps = smoke_steps if smoke_steps is not None else args.h3a_steps
    mb = args.h3a_mb
    assert 8 % mb == 0
    accum = 8 // mb

    torch.manual_seed(args.h3a_seed)
    np.random.seed(args.h3a_seed)
    model = SmolLM3UnifiedS2LM(
        model_id=MODEL_ID,
        with_option_heads=False,
        ctx_grad_ckpt=True,
        device=device,
    )
    opt_groups, pcounts = model.optimizer_param_groups_h3a(base_lr=args.h3a_lr)
    all_trainable = [p for g in opt_groups for p in g["params"]]
    print(
        f"[H3a SmolLM3-3B P1_multi] steps={steps} seed={args.h3a_seed} mb={mb} accum={accum} "
        f"base={pcounts['total_base']/1e6:.1f}M trainable={pcounts['total_trainable']/1e6:.2f}M"
    )

    domains = corpora["domains"]
    wt_val, ood1_ts, ood2_ha = corpora["wt_val"], corpora["ood1_ts"], corpora["ood2_ha"]
    wt_ban_idx = np.random.default_rng(2026).choice(wt_val.shape[0] * 256, size=10000, replace=False)
    o1_ban_idx = np.random.default_rng(2027).choice(ood1_ts.shape[0] * 256, size=5000, replace=False)
    o2_ban_idx = np.random.default_rng(2028).choice(ood2_ha.shape[0] * 256, size=5000, replace=False)

    # Compute P0 reference (skipped in quick smoke mode)
    p0_wt = p0_o1 = p0_o2 = None
    if smoke_steps is None:
        p0_wt = eval_corpus_s2_and_ban(model, wt_val, wt_ban_idx, None, device, is_p0=True, batch_size=4, chunk_size=64)
        p0_o1 = eval_corpus_s2_and_ban(model, ood1_ts, o1_ban_idx, None, device, is_p0=True, batch_size=4, chunk_size=64)
        p0_o2 = eval_corpus_s2_and_ban(model, ood2_ha, o2_ban_idx, None, device, is_p0=True, batch_size=4, chunk_size=64)
        print(
            f"[H3a P0 REF] WT103={p0_wt['softmax_nll']:.4f} | OOD1_TS={p0_o1['softmax_nll']:.4f} | OOD2_HS_ARC={p0_o2['softmax_nll']:.4f}"
        )

    ridge_stats = ridge_calibrate_4domain_3b(
        model, domains, device, chunks_per_domain=8 if smoke_steps is None else 2, chunk_size=64, seed=args.h3a_seed
    )
    print(f"[H3a RIDGE] R2={ridge_stats['ridge_r2']:.4f} b0={ridge_stats['b0_fitted']:.3f} ||w_b||={ridge_stats['wb_l2_norm']:.4f}")

    warmup = max(1, int(round(steps * 0.05)))
    opt = torch.optim.AdamW(opt_groups, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / max(1, steps))))
    )
    data_rng = torch.Generator().manual_seed(args.h3a_seed + 100)

    start_step = 0
    elapsed_prior = 0.0
    if smoke_steps is None and args.resume and resume_path.exists():
        rck = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(rck["trainable_state"])
        opt.load_state_dict(rck["opt_state"])
        sched.load_state_dict(rck["sched_state"])
        data_rng.set_state(rck["data_rng_state"])
        start_step = int(rck["next_step"])
        elapsed_prior = float(rck["elapsed_s"])
        print(f"[H3a RESUME] Loaded {resume_path} at step {start_step}/{steps}")

    model.train()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()

    for step in range(start_step, steps):
        opt.zero_grad(set_to_none=True)
        batch8 = sample_8chunks_balanced(domains, data_rng)
        tok_acc = 0.0
        for a in range(accum):
            c = batch8[a * mb : (a + 1) * mb].to(device, dtype=torch.long, non_blocking=True)
            x, y = c[:, :-1], c[:, 1:]
            with model.use_adapter_mode("ctx"):
                q = model.hidden(x)
                b_q = model.context_bias(q)
                lt = chunked_s2_bce_loss(q, b_q, y, model.w_vocab, chunk_size=64)
            assert torch.isfinite(lt), f"Non-finite H3a loss at step {step}"
            tok_acc += float(lt.item()) / accum
            (lt / accum).backward()

        assert model.w_vocab.grad is None, "Frozen W_vocab got gradient in H3a!"
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt.step()
        sched.step()

        if step % (5 if smoke_steps is not None else 200) == 0 or step == steps - 1:
            el = elapsed_prior + (time.time() - t0)
            vram = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            print(f"[H3a] step {step:>4}/{steps}  tok={tok_acc:.4f}  b0={model.b_head.bias.item():.3f}  vram={vram:.0f}MiB  ({el:.0f}s)")

        if smoke_steps is None and (step + 1) % 500 == 0 and (step + 1) < steps:
            torch.save(
                {
                    "next_step": step + 1,
                    "elapsed_s": elapsed_prior + (time.time() - t0),
                    "trainable_state": model.trainable_state_dict(),
                    "opt_state": opt.state_dict(),
                    "sched_state": sched.state_dict(),
                    "data_rng_state": data_rng.get_state(),
                },
                resume_path,
            )
            torch.cuda.empty_cache()

    total_s = elapsed_prior + (time.time() - t0)
    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    if smoke_steps is not None:
        sec_per_step = total_s / max(steps, 1)
        print(f"[H3a SMOKE] peak_vram={peak_vram:.1f} MiB (limit {VRAM_LIMIT_MIB:.0f} MiB), {sec_per_step:.2f}s/step")
        del model, opt
        gc.collect()
        torch.cuda.empty_cache()
        return {"peak_vram_mb": peak_vram, "sec_per_step": sec_per_step, "fits_vram": peak_vram <= VRAM_LIMIT_MIB}

    if resume_path.exists():
        resume_path.unlink()

    # Full 3-corpus + WT103 Uniform drift audit
    y_wt_m2 = wt_val[:, 1:].reshape(-1).numpy()[wt_ban_idx]
    p_uni = torch.full((model.vocab_size,), 1.0 / model.vocab_size, dtype=torch.float32, device=device)
    p_emp = build_empirical_unigram_probs(domains[0].numpy(), model.vocab_size, device)
    fixed_menus = build_fixed_m2_menus(y_wt_m2, model.vocab_size, p_uni, p_emp, device, seed=7777)

    aud_wt_lm, aud_wt_null = eval_wt103_m1_and_drift_3b(model, wt_val, wt_ban_idx, p0_wt["p0_py"], fixed_menus, device)
    aud_o1 = eval_corpus_s2_and_ban(model, ood1_ts, o1_ban_idx, p0_o1["p0_py"], device, is_p0=False, batch_size=4, chunk_size=64)
    aud_o2 = eval_corpus_s2_and_ban(model, ood2_ha, o2_ban_idx, p0_o2["p0_py"], device, is_p0=False, batch_size=4, chunk_size=64)

    hb_wt = aud_wt_null["hard_ban_high_conf_ge_050"]
    hb_o1 = aud_o1["hard_ban_high_conf_ge_050"]
    hb_o2 = aud_o2["hard_ban_high_conf_ge_050"]
    h3a_pass = bool(
        (0.95 <= aud_wt_lm["mean_prob_sum"] <= 1.05)
        and (0.95 <= aud_o1["mean_prob_sum"] <= 1.05)
        and (0.90 <= aud_o2["mean_prob_sum"] <= 1.10)
        and (hb_wt["auroc"] >= 0.96)
        and (hb_o1["auroc"] >= 0.95)
        and (hb_o2["auroc"] >= 0.95)
        and (aud_wt_null["uniform_drift_pp"] <= 2.0)
        and (aud_wt_lm["norm_nll"] <= 1.02 * p0_wt["softmax_nll"])
        and (aud_o1["norm_nll"] <= 1.02 * p0_o1["softmax_nll"])
    )

    audit = {
        "git_sha": git_info["git_sha"],
        "seed": args.h3a_seed,
        "param_counts": pcounts,
        "ridge_stats": ridge_stats,
        "train_seconds": round(total_s, 1),
        "peak_vram_mb": round(peak_vram, 1),
        "p0_ref": {
            "wt103_nll": p0_wt["softmax_nll"],
            "ood1_ts_nll": p0_o1["softmax_nll"],
            "ood2_hs_arc_nll": p0_o2["softmax_nll"],
        },
        "wt103": aud_wt_lm,
        "wt103_null_ban": aud_wt_null,
        "ood1_tinystories": aud_o1,
        "ood2_hs_arc": aud_o2,
        "h3a_pass": h3a_pass,
    }
    torch.save(
        {"trainable_state": model.trainable_state_dict(), "audit": audit, "git_info": git_info},
        ckpt_path,
    )
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[H3a AUDIT {'PASS' if h3a_pass else 'FAIL'}] WT103={aud_wt_lm['norm_nll']:.4f} (P0 {p0_wt['softmax_nll']:.4f}, sp={aud_wt_lm['mean_prob_sum']:.4f}, "
        f"UnifDrift={aud_wt_null['uniform_drift_pp']:.2f}pp, Ban={hb_wt['auroc']:.4f}) | "
        f"TS={aud_o1['norm_nll']:.4f} (P0 {p0_o1['softmax_nll']:.4f}, sp={aud_o1['mean_prob_sum']:.4f}, Ban={hb_o1['auroc']:.4f}) | "
        f"HS+ARC={aud_o2['norm_nll']:.4f} (P0 {p0_o2['softmax_nll']:.4f}, sp={aud_o2['mean_prob_sum']:.4f}, Ban={hb_o2['auroc']:.4f}) | "
        f"peak_VRAM={peak_vram:.0f}MiB ({total_s:.0f}s)"
    )

    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return audit


# ------------------------------------------------------------------ Stage H3b: Full 12a_unified_loop on SmolLM3-3B

def h3b_step0_assertions(
    model: SmolLM3UnifiedS2LM, pools: dict, tok, eos_id: int, device: torch.device, seed: int
) -> dict:
    py_rng = np.random.default_rng(seed + 999)

    def max_grad(pred) -> float:
        mx = 0.0
        for n, p in model.named_parameters():
            if pred(n) and p.grad is not None:
                mx = max(mx, float(p.grad.detach().abs().max().item()))
        return mx

    def norm_grad(pred) -> float:
        s = 0.0
        for n, p in model.named_parameters():
            if pred(n) and p.grad is not None:
                s += float(p.grad.detach().float().pow(2).sum().item())
        return math.sqrt(s)

    model.eval()
    with torch.no_grad():
        sample_opts = pools["tool_opt_ids"][:16]
        e_sample = model.encode_option_texts_ids(sample_opts, eos_id, device)
        r_sample = model.reinject_vec(e_sample)
        r_rms = float(r_sample.float().pow(2).mean().sqrt().item())
        rms_ratio = r_rms / max(model.embed_elem_rms, 1e-8)
        assert 0.8 <= rms_ratio <= 1.2, f"H3b R_in RMS ratio {rms_ratio:.3f} outside [0.8, 1.2]"

        q_p = model.encode_prompt_last_q([tok.encode(pools["pos_train"][0]["prompt"], add_special_tokens=False)[:64]], eos_id, device)
        lg_orig = model.score_options(q_p, e_sample.unsqueeze(0))
        perm = torch.tensor([15, 2, 10, 0, 7, 14, 3, 9, 1, 12, 5, 13, 4, 8, 11, 6], device=device)
        lg_perm = model.score_options(q_p, e_sample[perm].unsqueeze(0))
        od = float((lg_perm - lg_orig[:, perm]).abs().max().item())
        assert od < 1e-5, f"H3b order_diff violated: {od:.2e}"

    model.train()
    # 1) Detached-q L_tool_menu -> L0..29, W_vocab, ctx_lora get EXACT 0.0 grad
    model.zero_grad(set_to_none=True)
    p_ids, menu_tids, lbls = make_tool_menu_batch(pools, tok, py_rng, batch_size=2)
    q_cut = model.encode_prompt_last_q(p_ids, eos_id, device).detach()
    flat_t = [t for row in menu_tids for t in row]
    uniq_t = sorted(set(flat_t))
    t2u = {t: u for u, t in enumerate(uniq_t)}
    u_vecs = model.encode_option_texts_ids([pools["tool_opt_ids"][t] for t in uniq_t], eos_id, device)
    vecs = u_vecs[torch.tensor([t2u[t] for t in flat_t], dtype=torch.long, device=device)].view(2, 16, model.d)
    l_tm = F.binary_cross_entropy_with_logits(model.score_options(q_cut, vecs), torch.tensor(lbls, dtype=torch.float32, device=device))
    l_tm.backward()
    g_wv = max_grad(lambda n: "lm_head" in n or "embed_tokens" in n)
    g_l0_29 = max_grad(lambda n: any(f".layers.{k}." in n for k in range(model.opt_split_layer)))
    g_ctx = max_grad(lambda n: n.endswith(".lora_A") or n.endswith(".lora_B"))
    g_opt = norm_grad(lambda n: "opt_lora_" in n)
    assert g_wv == 0.0 and g_l0_29 == 0.0 and g_ctx == 0.0 and g_opt > 0.0, (
        f"H3b opt isolation failed: wv={g_wv}, l0_29={g_l0_29}, ctx={g_ctx}, opt={g_opt}"
    )

    # 2) L_steer_reinj end-to-end grad flow through R_in -> E_opt -> opt_lora
    model.zero_grad(set_to_none=True)
    ex = pools["train_prose"][0]
    p_s, t_s = build_steering_target_ids("UPPERCASE", ex, pools, tok, eos_id, py_rng)
    e_m = model.encode_option_texts_ids([pools["desc_train_ids"]["UPPERCASE"][0]], eos_id, device)
    r_m = model.reinject_vec(e_m)
    l_sr = model.reinjection_s2_loss([p_s], [t_s], [r_m[0]], device, chunk_size=64)
    l_sr.backward()
    g_wv_sr = max_grad(lambda n: "lm_head" in n or "embed_tokens" in n)
    g_rin_sr = norm_grad(lambda n: n.startswith("reinj_adapter."))
    g_opt_sr = norm_grad(lambda n: "opt_lora_" in n)
    assert g_wv_sr == 0.0 and g_rin_sr > 0.0 and g_opt_sr > 0.0, (
        f"H3b L_steer_reinj flow failed: wv={g_wv_sr}, rin={g_rin_sr}, opt={g_opt_sr}"
    )
    model.zero_grad(set_to_none=True)

    info = {
        "rin_rms_ratio": rms_ratio,
        "order_diff": od,
        "opt_enc_max_grad_wvocab": g_wv,
        "opt_enc_max_grad_L0_29": g_l0_29,
        "opt_enc_max_grad_ctx_lora": g_ctx,
        "steer_reinj_norm_grad_rin": g_rin_sr,
        "steer_reinj_norm_grad_opt_lora": g_opt_sr,
    }
    print(f"[H3b STEP-0 PASS] {info}")
    return info


def h3b_backward_5streams(
    model: SmolLM3UnifiedS2LM,
    domains: list[torch.Tensor],
    pools: dict,
    tok,
    eos_id: int,
    data_rng: torch.Generator,
    py_rng: np.random.Generator,
    device: torch.device,
    mb: int = 2,
) -> tuple[float, float, float, float, float]:
    """Mathematically identical 5-loss 12a objective with stream-by-stream microbatched backward for 3B VRAM!"""
    # 1) 1.0 * L_tok (8 chunks = 2/domain = 2,048 tok/step)
    batch8 = sample_8chunks_balanced(domains, data_rng)
    accum_tok = 8 // mb
    l_tok_v = 0.0
    for a in range(accum_tok):
        c = batch8[a * mb : (a + 1) * mb].to(device, dtype=torch.long, non_blocking=True)
        with model.use_adapter_mode("ctx"):
            q = model.hidden(c[:, :-1])
            b_q = model.context_bias(q)
            lt = chunked_s2_bce_loss(q, b_q, c[:, 1:], model.w_vocab, chunk_size=64)
        assert torch.isfinite(lt)
        l_tok_v += float(lt.item()) / accum_tok
        (1.0 * lt / accum_tok).backward()

    # 2) 1.0 * L_tool_menu (8 menus, microbatched in slices of mb)
    p_ids_all, menu_tids_all, lbls_all = make_tool_menu_batch(pools, tok, py_rng, batch_size=8)
    n_tm_mb = 8 // mb
    l_tm_v = 0.0
    for s in range(0, 8, mb):
        p_b = p_ids_all[s : s + mb]
        mt_b = menu_tids_all[s : s + mb]
        lb_b = lbls_all[s : s + mb]
        q_cut = model.encode_prompt_last_q(p_b, eos_id, device)
        flat_t = [t for row in mt_b for t in row]
        uniq_t = sorted(set(flat_t))
        t2u = {t: u for u, t in enumerate(uniq_t)}
        u_vecs = model.encode_option_texts_ids([pools["tool_opt_ids"][t] for t in uniq_t], eos_id, device)
        vecs = u_vecs[torch.tensor([t2u[t] for t in flat_t], dtype=torch.long, device=device)].view(mb, 16, model.d)
        ltm = F.binary_cross_entropy_with_logits(
            model.score_options(q_cut, vecs), torch.tensor(lb_b, dtype=torch.float32, device=device)
        )
        assert torch.isfinite(ltm)
        l_tm_v += float(ltm.item()) / n_tm_mb
        (1.0 * ltm / n_tm_mb).backward()

    # 3) 0.5 * L_tool_reinj (6 examples; single batch when mb>=4, else slices of mb)
    pos_ex = pools["pos_train"]
    tr_p, tr_t, tr_o = [], [], []
    for _ in range(6):
        ex = pos_ex[int(py_rng.integers(0, len(pos_ex)))]
        tr_p.append(tok.encode(ex["prompt"], add_special_tokens=False)[-192:])
        tr_t.append(tok.encode(ex["target_json"], add_special_tokens=False)[:96] + [eos_id])
        tr_o.append(pools["tool_opt_ids"][int(ex["tool_id"])])
    tr_mb = 6 if mb >= 4 else mb
    l_tr_v = 0.0
    for s in range(0, 6, tr_mb):
        e = min(6, s + tr_mb)
        w_slice = (e - s) / 6.0
        e_b = model.encode_option_texts_ids(tr_o[s:e], eos_id, device)
        r_b = model.reinject_vec(e_b)
        ltr = model.reinjection_s2_loss(tr_p[s:e], tr_t[s:e], [r_b[i] for i in range(e - s)], device, chunk_size=64)
        assert torch.isfinite(ltr)
        l_tr_v += float(ltr.item()) * w_slice
        (0.5 * w_slice * ltr).backward()

    # 4) 1.0 * L_steer_reinj (6 modes + 1 plain prose control = 7 examples; single batch when mb>=4)
    prose = pools["train_prose"]
    sr_p, sr_t, sr_d = [], [], []
    for mode in STEERING_MODES:
        ex = prose[int(py_rng.integers(0, len(prose)))]
        ps, ts = build_steering_target_ids(mode, ex, pools, tok, eos_id, py_rng)
        dp = pools["desc_train_ids"][mode]
        sr_p.append(ps)
        sr_t.append(ts)
        sr_d.append(dp[int(py_rng.integers(0, len(dp)))])
    ex_pl = prose[int(py_rng.integers(0, len(prose)))]
    sr_p.append(tok.encode(ex_pl["prompt"], add_special_tokens=False)[-128:])
    sr_t.append(tok.encode(" " + ex_pl["continuation"], add_special_tokens=False)[:80] + [eos_id])
    sr_d.append(None)

    sr_mb = 7 if mb >= 4 else mb
    l_sr_v = 0.0
    for s in range(0, 7, sr_mb):
        e = min(7, s + sr_mb)
        w_slice = (e - s) / 7.0
        non_null_idx = [i for i in range(s, e) if sr_d[i] is not None]
        r_list: list[torch.Tensor | None] = [None] * (e - s)
        if non_null_idx:
            e_m = model.encode_option_texts_ids([sr_d[i] for i in non_null_idx], eos_id, device)
            r_m = model.reinject_vec(e_m)
            for k, orig_i in enumerate(non_null_idx):
                r_list[orig_i - s] = r_m[k]
        lsr = model.reinjection_s2_loss(sr_p[s:e], sr_t[s:e], r_list, device, chunk_size=64)
        assert torch.isfinite(lsr)
        l_sr_v += float(lsr.item()) * w_slice
        (1.0 * w_slice * lsr).backward()

    # 5) 0.5 * L_steer_menu (6 cued + 2 uncued = 8 queries against active 6-mode menu; single batch when mb>=4)
    sm_p, sm_lbl = [], []
    for m_idx, mode in enumerate(STEERING_MODES):
        ex = prose[int(py_rng.integers(0, len(prose)))]
        cue = pools["cue_train"][mode][int(py_rng.integers(0, len(pools["cue_train"][mode])))]
        sm_p.append(tok.encode(f"Continue the following text as requested ({cue}):\n{ex['prompt']}", add_special_tokens=False)[-160:])
        row = [0.0] * 6
        row[m_idx] = 1.0
        sm_lbl.append(row)
    for _ in range(2):
        ex = prose[int(py_rng.integers(0, len(prose)))]
        sm_p.append(tok.encode(ex["prompt"], add_special_tokens=False)[-160:])
        sm_lbl.append([0.0] * 6)
    menu_d_ids = [
        pools["desc_train_ids"][m][int(py_rng.integers(0, len(pools["desc_train_ids"][m])))] for m in STEERING_MODES
    ]

    sm_mb = 8 if mb >= 4 else mb
    l_sm_v = 0.0
    n_sm_mb = 8 // sm_mb
    for s in range(0, 8, sm_mb):
        q_b = model.encode_prompt_last_q(sm_p[s : s + sm_mb], eos_id, device)
        e_menu = model.encode_option_texts_ids(menu_d_ids, eos_id, device)  # (6, 2048)
        lg = model.score_options(q_b, e_menu.unsqueeze(0).expand(sm_mb, 6, model.d))
        lsm = F.binary_cross_entropy_with_logits(lg, torch.tensor(sm_lbl[s : s + sm_mb], dtype=torch.float32, device=device))
        assert torch.isfinite(lsm)
        l_sm_v += float(lsm.item()) / n_sm_mb
        (0.5 * lsm / n_sm_mb).backward()

    return l_tok_v, l_tm_v, l_tr_v, l_sr_v, l_sm_v


def run_stage_h3b(
    corpora: dict,
    h3a_audit: dict | None,
    gl_data: dict,
    st_data: dict,
    fr_model: dict,
    tok,
    args,
    device: torch.device,
    smoke_steps: int | None = None,
) -> dict:
    eos_id = int(tok.eos_token_id)
    h3a_ckpt = HERE / "runs" / "h3a_p1_multi_smollm3" / "model.pt"
    run_dir = HERE / "runs" / "h3b_unified_smollm3"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "model.pt"
    resume_path = run_dir / "ckpt_resume.pt"

    pools = pretokenize_12a_pools(tok, gl_data, st_data, eos_id)
    domains = corpora["domains"]
    steps = smoke_steps if smoke_steps is not None else args.h3b_steps
    mb = args.h3b_mb

    torch.manual_seed(args.h3b_seed)
    np.random.seed(args.h3b_seed)
    model = SmolLM3UnifiedS2LM(
        model_id=MODEL_ID,
        with_option_heads=True,
        opt_split_layer=OPT_SPLIT_LAYER,
        ctx_grad_ckpt=True,
        opt_grad_ckpt=True,
        device=device,
    )

    if smoke_steps is None and args.skip_h3b and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(ck["trainable_state"])
        train_meta = {k: v for k, v in ck.items() if k != "trainable_state"}
        print(f"[H3b] Loaded existing trained checkpoint {ckpt_path}")
    else:
        if h3a_ckpt.exists():
            n_ld = model.load_h3a_warmstart(h3a_ckpt)
            print(f"[H3b] Warm-started {n_ld} keys from H3a checkpoint {h3a_ckpt}")
        else:
            assert smoke_steps is not None, f"Missing H3a checkpoint {h3a_ckpt}!"
            print("[H3b SMOKE] Running VRAM/grad smoke test with fresh init (no H3a ckpt yet)")

        cat_calib = torch.cat([d[:1024] for d in domains], dim=0)
        h_stats = model.calibrate_frozen_h_stats(cat_calib, device, n_batches=64 if smoke_steps is None else 4, batch_size=2, seed=42)
        step0_info = h3b_step0_assertions(model, pools, tok, eos_id, device, args.h3b_seed)
        torch.cuda.empty_cache()

        opt_groups, pcounts = model.optimizer_param_groups_h3b(
            trunk_lr=args.trunk_lr, opt_lr=args.opt_lr, scalar_lr=5e-3
        )
        all_trainable = [p for g in opt_groups for p in g["params"]]
        print(
            f"[H3b SmolLM3-3B 12a_unified_loop] steps={steps} seed={args.h3b_seed} mb={mb} "
            f"trainable={pcounts['total_trainable']/1e6:.2f}M (ctx={pcounts['ctx_lora']/1e6:.2f}M, "
            f"opt_lora={pcounts['opt_lora']/1e6:.2f}M, head+R_in={(pcounts['opt_bi']+pcounts['opt_head']+pcounts['reinj_adapter'])/1e6:.2f}M)"
        )

        warmup = max(1, int(round(steps * 0.05)))
        opt = torch.optim.AdamW(opt_groups, betas=(0.9, 0.95))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / max(1, steps))))
        )
        data_rng = torch.Generator().manual_seed(args.h3b_seed + 100)
        py_rng = np.random.default_rng(args.h3b_seed + 2026)

        start_step = 0
        elapsed_prior = 0.0
        if smoke_steps is None and args.resume and resume_path.exists():
            rck = torch.load(resume_path, map_location="cpu", weights_only=False)
            model.load_trainable_state_dict(rck["trainable_state"])
            opt.load_state_dict(rck["opt_state"])
            sched.load_state_dict(rck["sched_state"])
            data_rng.set_state(rck["data_rng_state"])
            py_rng.bit_generator.state = rck["py_rng_state"]
            start_step = int(rck["next_step"])
            elapsed_prior = float(rck["elapsed_s"])
            print(f"[H3b RESUME] Loaded {resume_path} at step {start_step}/{steps}")

        model.train()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.time()

        for step in range(start_step, steps):
            opt.zero_grad(set_to_none=True)
            l_tok_v, l_tm_v, l_tr_v, l_sr_v, l_sm_v = h3b_backward_5streams(
                model, domains, pools, tok, eos_id, data_rng, py_rng, device, mb=mb
            )
            assert model.w_vocab.grad is None, "Frozen W_vocab received gradient in H3b!"
            torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
            opt.step()
            sched.step()

            if step % (2 if smoke_steps is not None else 100) == 0 or step == steps - 1:
                el = elapsed_prior + (time.time() - t0)
                vram = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
                print(
                    f"[H3b] step {step:>4}/{steps}  tok={l_tok_v:.3f}  t_menu={l_tm_v:.3f}  t_reinj={l_tr_v:.3f}  "
                    f"s_reinj={l_sr_v:.3f}  s_menu={l_sm_v:.3f}  b_opt={model.opt_head.b_opt.item():.2f}  vram={vram:.0f}MiB  ({el:.0f}s)"
                )

            if smoke_steps is None and (step + 1) % 500 == 0 and (step + 1) < steps:
                torch.save(
                    {
                        "next_step": step + 1,
                        "elapsed_s": elapsed_prior + (time.time() - t0),
                        "trainable_state": model.trainable_state_dict(),
                        "opt_state": opt.state_dict(),
                        "sched_state": sched.state_dict(),
                        "data_rng_state": data_rng.get_state(),
                        "py_rng_state": py_rng.bit_generator.state,
                    },
                    resume_path,
                )
                torch.cuda.empty_cache()

        total_s = elapsed_prior + (time.time() - t0)
        peak_vram = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        if smoke_steps is not None:
            sec_per_step = total_s / max(steps, 1)
            print(f"[H3b SMOKE] peak_vram={peak_vram:.1f} MiB (limit {VRAM_LIMIT_MIB:.0f} MiB), {sec_per_step:.2f}s/step")
            del model, opt
            gc.collect()
            torch.cuda.empty_cache()
            return {"peak_vram_mb": peak_vram, "sec_per_step": sec_per_step, "fits_vram": peak_vram <= VRAM_LIMIT_MIB, "step0_info": step0_info}

        if resume_path.exists():
            resume_path.unlink()

        train_meta = {
            "git_info": get_git_info(),
            "seed": args.h3b_seed,
            "steps": steps,
            "mb": mb,
            "param_counts": pcounts,
            "h_stats": h_stats,
            "step0_info": step0_info,
            "learned_scalars": {
                "b0": float(model.b_head.bias.item()),
                "wb_l2_norm": float(model.b_head.weight.detach().float().norm().item()),
                "b_opt": float(model.opt_head.b_opt.item()),
                "opt_out_gain_rms": float(model.opt_head.out_gain.detach().float().pow(2).mean().sqrt().item()),
                "rin_out_gain_rms": float(model.reinj_adapter.out_gain.detach().float().pow(2).mean().sqrt().item()),
                "embed_tokens_rms": model.embed_elem_rms,
            },
            "train_seconds": round(total_s, 1),
            "peak_vram_mb": round(peak_vram, 1),
        }
        torch.save({"trainable_state": model.trainable_state_dict(), **train_meta}, ckpt_path)
        del opt
        gc.collect()
        torch.cuda.empty_cache()

    # ---- Full H3b M1-M4 + H1 Dev-Calibrated M4 Evaluation ----
    model.ctx_grad_ckpt = False
    model.opt_grad_ckpt = False
    model.eval()

    wt_val, ood1_ts, ood2_ha = corpora["wt_val"], corpora["ood1_ts"], corpora["ood2_ha"]
    wt_ban_idx = np.random.default_rng(2026).choice(wt_val.shape[0] * 256, size=10000, replace=False)
    o1_ban_idx = np.random.default_rng(2027).choice(ood1_ts.shape[0] * 256, size=5000, replace=False)
    o2_ban_idx = np.random.default_rng(2028).choice(ood2_ha.shape[0] * 256, size=5000, replace=False)

    p0_wt = eval_corpus_s2_and_ban(model, wt_val, wt_ban_idx, None, device, is_p0=True, batch_size=4, chunk_size=64)
    p0_o1 = eval_corpus_s2_and_ban(model, ood1_ts, o1_ban_idx, None, device, is_p0=True, batch_size=4, chunk_size=64)
    p0_o2 = eval_corpus_s2_and_ban(model, ood2_ha, o2_ban_idx, None, device, is_p0=True, batch_size=4, chunk_size=64)

    y_wt_m2 = wt_val[:, 1:].reshape(-1).numpy()[wt_ban_idx]
    p_uni = torch.full((model.vocab_size,), 1.0 / model.vocab_size, dtype=torch.float32, device=device)
    p_emp = build_empirical_unigram_probs(domains[0].numpy(), model.vocab_size, device)
    fixed_menus = build_fixed_m2_menus(y_wt_m2, model.vocab_size, p_uni, p_emp, device, seed=7777)

    print("\n[H3b Eval 1/4] Metric 1 (WT103 + TinyStories + HS+ARC) ...")
    wt_lm, wt_null = eval_wt103_m1_and_drift_3b(model, wt_val, wt_ban_idx, p0_wt["p0_py"], fixed_menus, device)
    with model.use_adapter_mode("ctx"):
        o1_res = eval_corpus_s2_and_ban(model, ood1_ts, o1_ban_idx, p0_o1["p0_py"], device, is_p0=False, batch_size=4, chunk_size=64)
        o2_res = eval_corpus_s2_and_ban(model, ood2_ha, o2_ban_idx, p0_o2["p0_py"], device, is_p0=False, batch_size=4, chunk_size=64)
    m1_res = {"wt103": wt_lm, "wt103_null_ban": wt_null, "ood1_tinystories": o1_res, "ood2_hs_arc": o2_res}

    print("[H3b Eval 2/4] Metric 2 (Unseen Tools + NULL + R_in causality) ...")
    m2_res, p2 = eval_metric2_tools(model, tok, gl_data, st_data, eos_id, device, n_pos=1000, n_reinj_nll=500, n_reinj_gen=200, seed=2026)

    print("[H3b Eval 3/4] Metric 3 (Silent Steering on 600 rollouts + controls) ...")
    m3_res, p3 = eval_metric3_steering(model, tok, st_data, fr_model, eos_id, device, seed=2026)

    print("[H3b Eval 4/4] Metric 4 + H1 Dev-Only Calibration (Raw, Variant A, Variant B) ...")
    h1_m4 = run_h1_calibration_on_model(model, tok, gl_data, st_data, fr_model, eos_id, device, seed=2026, run_full_dist_audit=False)

    (HERE / "runs" / "probe_samples_h3_smollm3.txt").write_text("\n".join(p2 + p3) + "\n", encoding="utf-8")

    # Compute exact pre-registered H3b verdicts
    m1_ok = bool(
        (wt_lm["norm_nll"] <= 1.02 * h3a_audit["wt103"]["norm_nll"])
        and (o1_res["norm_nll"] <= 1.02 * h3a_audit["ood1_tinystories"]["norm_nll"])
        and (wt_null["hard_ban_high_conf_ge_050"]["auroc"] >= 0.95)
        and (o1_res["hard_ban_high_conf_ge_050"]["auroc"] >= 0.95)
        and (0.95 <= wt_lm["mean_prob_sum"] <= 1.05)
        and (0.95 <= o1_res["mean_prob_sum"] <= 1.05)
        and (0.90 <= o2_res["mean_prob_sum"] <= 1.10)
    )
    m2_ok = bool(
        (m2_res["unseen_16way_top1"] >= 0.75)
        and (m2_res["unseen_overall_auroc"] >= 0.93)
        and (m2_res["prose_notool_null_auroc"] >= 0.90)
        and (m2_res["deleted_tool_hardban_null_auroc"] >= 0.80)
        and (m2_res["order_invariance_max_diff"] < 1e-5)
    )
    ctrls = m3_res["causality_controls"]
    m3_ok = bool(
        (m3_res["diagonal_mean"] >= 0.75)
        and (m3_res["off_diagonal_mean"] <= 0.10)
        and (ctrls["no_injection"]["mean_target_mode_rate"] <= 0.15)
        and (ctrls["zero_vector"]["mean_target_mode_rate"] <= 0.15)
        and (ctrls["norm_matched_gaussian"]["mean_target_mode_rate"] <= 0.15)
        and (0.85 <= m3_res["post_injection_sum_p"]["mean"] <= 1.15)
    )
    best_cal_joint = h1_m4["verdict"]["best_calibrated_joint_success"]
    m4_ok = bool(best_cal_joint >= 0.70)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "train_meta": train_meta,
        "metric1_backbone": m1_res,
        "metric2_tools": m2_res,
        "metric3_steering": m3_res,
        "metric4_autonomous_and_h1": h1_m4,
        "verdict": {
            "M1_pass": m1_ok,
            "M2_pass": m2_ok,
            "M3_pass": m3_ok,
            "M4_dev_calibrated_pass": m4_ok,
            "best_calibrated_m4_joint": best_cal_joint,
            "raw_m4_joint": h1_m4["m4_test_comparison"]["raw_12a"]["overall_joint_success"],
            "H3b_pass": bool(m1_ok and m2_ok and m3_ok and m4_ok),
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["smoke", "h3a", "h3b", "all"], default="all")
    ap.add_argument("--h3a-steps", type=int, default=2000)
    ap.add_argument("--h3b-steps", type=int, default=3000)
    ap.add_argument("--h3a-mb", type=int, default=2)
    ap.add_argument("--h3b-mb", type=int, default=2)
    ap.add_argument("--h3a-lr", type=float, default=1.5e-4)
    ap.add_argument("--trunk-lr", type=float, default=5e-5)
    ap.add_argument("--opt-lr", type=float, default=1.5e-4)
    ap.add_argument("--h3a-seed", type=int, default=42)
    ap.add_argument("--h3b-seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-h3a", action="store_true")
    ap.add_argument("--skip-h3b", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    git_info = get_git_info()
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    corpora = load_smollm3_corpora()
    gl_data = json.loads((EXP12A_DIR / "data" / "glaive_splits.json").read_text(encoding="utf-8"))
    st_data = json.loads((EXP12A_DIR / "data" / "steering_splits.json").read_text(encoding="utf-8"))
    fr_model = json.loads((EXP12A_DIR / "data" / "fr_verifier.json").read_text(encoding="utf-8"))

    if args.stage == "smoke":
        print(f"=== H3 VRAM & SPEED SMOKE TEST (H3a mb={args.h3a_mb}, H3b mb={args.h3b_mb}) ===")
        s_a = run_stage_h3a(corpora, args, device, smoke_steps=5)
        s_b = run_stage_h3b(corpora, None, gl_data, st_data, fr_model, tok, args, device, smoke_steps=5)
        print(f"SMOKE SUMMARY: H3a={s_a} | H3b={s_b}")
        return

    h3a_audit = None
    if args.stage in ("h3a", "all"):
        h3a_audit = run_stage_h3a(corpora, args, device)
    else:
        h3a_audit = json.loads((HERE / "runs" / "h3a_p1_multi_smollm3" / "h3a_audit.json").read_text(encoding="utf-8"))

    h3b_res = None
    if args.stage in ("h3b", "all"):
        h3b_res = run_stage_h3b(corpora, h3a_audit, gl_data, st_data, fr_model, tok, args, device)

    if h3b_res is not None:
        out = {
            "git_sha": git_info["git_sha"],
            "git_dirty": git_info["git_dirty"],
            "backbone": MODEL_ID,
            "opt_split_layer": OPT_SPLIT_LAYER,
            "seeds": {"h3a_p1_multi": args.h3a_seed, "h3b_stage2": args.h3b_seed, "eval_seed": 2026},
            "h3a_p1_multi": h3a_audit,
            "h3b_unified_loop": h3b_res,
            "verdict": {
                "H3a_pass": bool(h3a_audit["h3a_pass"]),
                "H3b_pass": bool(h3b_res["verdict"]["H3b_pass"]),
                "H3_overall_pass": bool(h3a_audit["h3a_pass"] and h3b_res["verdict"]["H3b_pass"]),
                **h3b_res["verdict"],
            },
        }
        out_path = HERE / "runs" / "h3_scale_backbone2.json"
        out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"\n[H3 FINAL VERDICT]: {out['verdict']} -> {out_path}")


if __name__ == "__main__":
    main()
