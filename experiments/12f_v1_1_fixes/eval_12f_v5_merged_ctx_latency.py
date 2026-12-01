#!/usr/bin/env python3
"""Pre-registered Experiment 12f_v5_merged_ctx_latency (Work Order 3A):
FP32-then-BF16 ctx-LoRA inference merge parity, E_opt isolation, and Batch-1 RTX 3080 latency
on unified_12f_v5_fork2/model.pt (pure eager PyTorch BF16 — NO torch.compile, NO Triton kernels).

Eval-only (zero retraining). Asserts a completely clean git tree at startup and stamps
git_sha + RNG seeds into experiments/12f_v1_1_fixes/results/eval_12f_v5_merged_ctx_latency.json.

Architecture:
  1. FusedOptEncoder: clean E_opt encoder using uncontaminated frozen base layers 0..17
     (plain nn.Linear) and FP32-then-BF16 fused (base + opt-LoRA) layers 18..23 (plain nn.Linear),
     plus copied opt_bi & opt_head (fp32). Zero ctx-LoRA leakage, zero DualLoRALinear wrappers.
  2. MergedCtxServer: pure serving trunk with all 24 layers FP32-then-BF16 fused
     (base + ctx-LoRA) into plain nn.Linear, plus copied b_head, b_opt, reinj_adapter (fp32)
     and tied w_vocab (bf16). Zero DualLoRALinear wrappers, zero opt-LoRA contamination.

Suite:
  - Part 1 (Gate 1 — Parity):
      * E_opt isolation on n=80 held-out test default interfaces (opt-fused vs unmerged).
      * Context trunk parity on n=32 aligned test prompts (Stage 2 prefill + Stage 3 Fork 2
        hydration: q_t cos, S2 vocab logit cos, M=16 score max |diff|, Top-1 & first-tok match).
      * 200-turn end-to-end quality parity at M=16 & M=80 vs bcca555 unmerged baseline.
  - Part 2 (Gate 2 — Sec 8 Merged Latency, Pure Eager BF16):
      * Exact Audit 3 timing protocol (50 warmup + 200 timed turns, seed=2026, max_new_tokens=128)
        at M=16 & M=80: Stage 1 (unmerged vs opt-fused cold enc), Stage 2 (warm prefill+routing),
        Stage 3 (Fork 2 hydration), Stage 4a (greedy JSON decode), Stage 4b (strict validation),
        dual-resident vs serving-only peak VRAM.
  - Part 3 (Descriptive Bonus Diagnostic — No Pass/Fail):
      * Merged Turn-2 KV-cache replay timing (n=30 steering episodes: 5 prompts x 6 modes)
        for compact_replay & gap_replay vs Audit 2 unmerged (118.6-120.6 ms/turn), confirming
        zero empty-<EOS> / mode-bleed regression.
"""
import argparse
import copy
import gc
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
from transformers.cache_utils import DynamicCache

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EXP12A_DIR = REPO_ROOT / "experiments" / "12a_unified_loop"
EXP12B_DIR = REPO_ROOT / "experiments" / "12b_biencoder_ceiling"

sys.path.insert(0, str(HERE))
from common import MODEL_ID, load_mod, print, write_json  # noqa: E402
import probe_fork2_sparse_schema as pf2  # noqa: E402

_m12a = load_mod("_model_12a_merged_lat", EXP12A_DIR / "model.py")
UnifiedLoopS2LM = _m12a.UnifiedLoopS2LM

_m12b = load_mod("_model_12b_merged_lat", EXP12B_DIR / "model.py")
DualLoRALinear = _m12b.DualLoRALinear
LORA_TARGETS = _m12b.LORA_TARGETS

_v12a = load_mod("_verifiers_12a_merged_lat", EXP12A_DIR / "verifiers.py")
STEERING_MODES = _v12a.STEERING_MODES
verify_mode = _v12a.verify_mode

SEEDS = {
    "sec8_latency_turns": 2026,  # Identical to eval_12f_v5_sec468_closure.py (bcca555)
    "parity_prompt_slice": "timed_turns[0:32]",  # First 32 timed turns (indices 50..81)
    "turn2_bonus_prompts": "test_prompts[0:5]_and_[50:55]",
}

# Frozen dev-fit gate params from bcca555 / dc97ab6 (used inside Stage 2 timing verbatim)
FROZEN_DEV_G1 = {"a": -2.875, "c": 0.0}
FROZEN_DEV_G2 = {
    "w_s1": 0.766803,
    "w_margin": 0.140423,
    "w_logM": -0.24117,
    "b_intercept": 3.295157,
    "tau_logit_star": 0.85,
}

# Logged unmerged bcca555 baselines (experiments/12f_v1_1_fixes/results/eval_12f_v5_sec468_closure.json)
REF_UNMERGED_BCCA555 = {
    "16": {
        "cold_enc_ms": 84.596,
        "cold_enc_p50_ms": 82.060,
        "warm_dec_ms": 103.343,
        "warm_dec_p50_ms": 102.242,
        "fork2_hyd_ms": 108.521,
        "fork2_hyd_p50_ms": 105.966,
        "warm_dec_plus_hyd_ms": 211.864,
        "warm_dec_plus_hyd_p50_ms": 210.522,
        "stage4a_decode_ms": 2105.497,
        "stage4a_decode_p50_ms": 1829.662,
        "ms_per_tok": 102.707,
        "mean_gen_tok": 20.50,
        "stage4b_val_ms": 0.117,
        "warm_e2e_ms": 2317.478,
        "warm_e2e_p50_ms": 2040.426,
        "peak_vram_mb": 1121.9,
        "quality": {
            "top1_acc": 0.995,
            "valid_json_no_dup": 0.990,
            "top1_and_T_sub_C": 0.985,
            "top1_and_exact_keys": 0.965,
        },
    },
    "80": {
        "cold_enc_ms": 88.075,
        "cold_enc_p50_ms": 85.229,
        "warm_dec_ms": 105.341,
        "warm_dec_p50_ms": 103.906,
        "fork2_hyd_ms": 112.352,
        "fork2_hyd_p50_ms": 109.413,
        "warm_dec_plus_hyd_ms": 217.694,
        "warm_dec_plus_hyd_p50_ms": 212.777,
        "stage4a_decode_ms": 2155.635,
        "stage4a_decode_p50_ms": 1841.032,
        "ms_per_tok": 105.642,
        "mean_gen_tok": 20.41,
        "stage4b_val_ms": 0.119,
        "warm_e2e_ms": 2373.449,
        "warm_e2e_p50_ms": 2084.543,
        "peak_vram_mb": 1121.9,
        "quality": {
            "top1_acc": 0.965,
            "valid_json_no_dup": 0.985,
            "top1_and_T_sub_C": 0.955,
            "top1_and_exact_keys": 0.935,
        },
    },
    "audit2_turn2_replay": {
        "gap_replay_state_upd_ms": 118.576,
        "gap_replay_t2_prefill_ms": 120.052,
        "gap_replay_empty_rate": 0.0111,
        "gap_replay_bleed_rate": 0.0000,
        "compact_replay_state_upd_ms": 120.599,
        "compact_replay_t2_prefill_ms": 120.005,
        "compact_replay_empty_rate": 0.0167,
        "compact_replay_bleed_rate": 0.0000,
    },
}

# Logged 12e H2 reference baselines (experiments/12e_hardening/runs/h2_prompted_baseline.json)
REF_12E_H2_PLORA = {
    "mean_menu_prompt_tokens": 402.58,
    "mean_raw_user_tokens": 55.19,
    "mean_total_prompt_tokens": 457.77,
    "mean_prefill_only_ms": 72.30,
    "p50_prefill_only_ms": 67.59,
    "mean_decision_latency_ms": 348.58,
    "p50_decision_latency_ms": 359.55,
}


# ==============================================================================
# UTILITIES
# ==============================================================================

def check_clean_git() -> dict:
    """Assert git working tree is completely clean before any evaluation."""
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip()
    assert status == "", f"Refusing to run evaluation on dirty git tree:\n{status}"
    sha_full = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    sha_short = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    return {
        "git_sha": sha_full,
        "git_sha_short": sha_short,
        "git_branch": branch,
        "git_dirty": False,
    }


def parse_strict_json_object(text: str) -> dict | None:
    """Strictly parse a JSON object: valid JSON dict, NO trailing junk, NO duplicate keys."""
    s = text.strip()
    if not s.startswith("{"):
        return None

    class _DupKeyError(ValueError):
        pass

    def _no_dup_pairs(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise _DupKeyError(f"Duplicate key: {k!r}")
            d[k] = v
        return d

    try:
        obj = json.loads(s, object_pairs_hook=_no_dup_pairs)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _ms_stats(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(a.size),
        "mean": round(float(a.mean()), 3),
        "std": round(float(a.std()), 3),
        "p50": round(float(np.percentile(a, 50)), 3),
        "p90": round(float(np.percentile(a, 90)), 3),
        "p95": round(float(np.percentile(a, 95)), 3),
    }


def _clone_cache(cache: DynamicCache) -> DynamicCache:
    """Deep-clone a transformers DynamicCache on GPU so arms never mutate each other."""
    nc = DynamicCache()
    for li, layer in enumerate(cache.layers):
        nc.update(layer.keys.clone(), layer.values.clone(), li)
    return nc


# ==============================================================================
# REUSABLE FP32-THEN-BF16 SERVING MERGE HELPERS (ZERO ctx/opt CROSS-LEAKAGE)
# ==============================================================================

@torch.no_grad()
def fuse_dual_lora_weight_fp32_to_bf16(dl: DualLoRALinear, mode: str) -> torch.Tensor:
    """Compute exact FP32-accumulated merged weight before casting once to BF16:
        W_merged = (W_base.fp32 + (alpha / r) * (B.fp32 @ A.fp32)).to(bfloat16)
    Supports mode in {'ctx', 'opt', 'none'}. Never mutates `dl` in place.
    """
    assert mode in ("ctx", "opt", "none")
    w_base = dl.base.weight.detach()
    if mode == "ctx":
        delta = (dl.lora_B.detach().float() @ dl.lora_A.detach().float()) * float(dl.ctx_scaling)
        return (w_base.float() + delta).to(torch.bfloat16)
    elif mode == "opt" and dl.has_opt_lora:
        delta = (dl.opt_lora_B.detach().float() @ dl.opt_lora_A.detach().float()) * float(dl.opt_scaling)
        return (w_base.float() + delta).to(torch.bfloat16)
    else:
        return w_base.clone().to(torch.bfloat16)


@torch.no_grad()
def _fuse_qwen_trunk_from_unmerged(
    unmerged: UnifiedLoopS2LM,
    model_id: str,
    mode: str,
    device: torch.device,
) -> tuple[nn.Module, dict]:
    """Build a fresh plain-nn.Linear Qwen2ForCausalLM with FP32-then-BF16 merged LoRA weights.

    - mode == 'ctx': fuses ctx-LoRA into layers 0..23 (168 projections).
    - mode == 'opt': leaves layers 0..17 as pristine frozen base nn.Linear (126 projections)
                     and fuses opt-LoRA into layers 18..23 (42 projections).
    """
    assert mode in ("ctx", "opt")
    fresh = AutoModelForCausalLM.from_pretrained(
        model_id,
        local_files_only=True,
        dtype=torch.bfloat16,
    ).to(device)
    fresh.config.use_cache = False

    # Verify non-LoRA backbone params are bitwise identical to unmerged.base
    assert torch.equal(fresh.model.embed_tokens.weight, unmerged.base.model.embed_tokens.weight)
    assert torch.equal(fresh.lm_head.weight, unmerged.base.lm_head.weight)
    assert torch.equal(fresh.model.norm.weight, unmerged.base.model.norm.weight)

    n_fused = 0
    n_base_untouched = 0
    max_delta_fused = 0.0
    max_delta_untouched = 0.0

    for layer_idx, (u_layer, f_layer) in enumerate(zip(unmerged.base.model.layers, fresh.model.layers)):
        assert torch.equal(f_layer.input_layernorm.weight, u_layer.input_layernorm.weight)
        assert torch.equal(f_layer.post_attention_layernorm.weight, u_layer.post_attention_layernorm.weight)

        u_mods = dict(u_layer.named_modules())
        f_mods = dict(f_layer.named_modules())
        for mod_name, u_mod in u_mods.items():
            for child_name, u_child in list(u_mod.named_children()):
                if child_name in LORA_TARGETS and isinstance(u_child, DualLoRALinear):
                    f_mod = f_mods[mod_name]
                    f_child = getattr(f_mod, child_name)
                    assert type(f_child) is nn.Linear, f"Expected plain nn.Linear, got {type(f_child)}"
                    assert torch.equal(f_child.weight, u_child.base.weight), (
                        f"Base weight mismatch at layer {layer_idx}.{mod_name}.{child_name}"
                    )
                    if u_child.base.bias is not None:
                        assert f_child.bias is not None and torch.equal(f_child.bias, u_child.base.bias)
                    else:
                        assert f_child.bias is None

                    apply_mode = "ctx" if mode == "ctx" else ("opt" if u_child.has_opt_lora else "none")
                    w_new = fuse_dual_lora_weight_fp32_to_bf16(u_child, apply_mode).to(device)
                    diff = float((w_new.float() - u_child.base.weight.detach().float()).abs().max().item())

                    # Construct a clean plain nn.Linear (preserving bias if present)
                    has_bias = u_child.base.bias is not None
                    lin = nn.Linear(
                        u_child.base.in_features,
                        u_child.base.out_features,
                        bias=has_bias,
                        device=device,
                        dtype=torch.bfloat16,
                    )
                    lin.weight.copy_(w_new)
                    if has_bias:
                        lin.bias.copy_(u_child.base.bias.detach().to(device=device, dtype=torch.bfloat16))
                    setattr(f_mod, child_name, lin)

                    if apply_mode in ("ctx", "opt"):
                        n_fused += 1
                        max_delta_fused = max(max_delta_fused, diff)
                    else:
                        n_base_untouched += 1
                        max_delta_untouched = max(max_delta_untouched, diff)

    for p in fresh.parameters():
        p.requires_grad = False
    fresh.eval()

    n_dlora = sum(isinstance(m, DualLoRALinear) for m in fresh.modules())
    assert n_dlora == 0, f"Found {n_dlora} residual DualLoRALinear modules in merged trunk!"
    if mode == "ctx":
        assert n_fused == 168 and n_base_untouched == 0, f"Unexpected ctx counts: {n_fused}, {n_base_untouched}"
        assert max_delta_fused > 1e-4, f"ctx-LoRA merge delta unexpectedly ~0: {max_delta_fused}"
    else:
        assert n_fused == 42 and n_base_untouched == 126, f"Unexpected opt counts: {n_fused}, {n_base_untouched}"
        assert max_delta_fused > 1e-4, f"opt-LoRA merge delta unexpectedly ~0: {max_delta_fused}"
        assert max_delta_untouched == 0.0, f"Base layers 0..17 contaminated in opt encoder: {max_delta_untouched}"

    meta = {
        "mode": mode,
        "n_dual_lora_remaining": n_dlora,
        "n_projections_fused": n_fused,
        "n_projections_base_untouched": n_base_untouched,
        "max_abs_delta_fused": round(max_delta_fused, 6),
        "max_abs_delta_untouched": round(max_delta_untouched, 6),
    }
    return fresh, meta


class FusedOptEncoder(nn.Module):
    """Isolated plain-nn.Linear E_opt encoder:
      - Layers 0..17: uncontaminated frozen base nn.Linear (zero ctx-LoRA leakage).
      - Layers 18..23: FP32-then-BF16 fused (base + opt-LoRA) plain nn.Linear.
      - BidirectionalOptionHead + SingleVecOptionHead (fp32).
    """

    def __init__(self, unmerged: UnifiedLoopS2LM, model_id: str, device: torch.device):
        super().__init__()
        fresh_lm, self.merge_meta = _fuse_qwen_trunk_from_unmerged(unmerged, model_id, mode="opt", device=device)
        self.qwen_model = fresh_lm.model
        del fresh_lm
        self.d = int(unmerged.d)
        self.opt_bi = copy.deepcopy(unmerged.opt_bi).to(device=device, dtype=torch.float32).eval()
        self.opt_head = copy.deepcopy(unmerged.opt_head).to(device=device, dtype=torch.float32).eval()
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    @torch.no_grad()
    def _encode_option_backbone_batch(
        self,
        opt_ids: torch.Tensor,
        opt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _, L_seq = opt_ids.shape
        attn_mask_in = opt_mask.to(torch.long) if opt_mask is not None else None
        position_ids = torch.arange(L_seq, device=opt_ids.device, dtype=torch.long).unsqueeze(0)
        out = self.qwen_model(
            input_ids=opt_ids,
            attention_mask=attn_mask_in,
            position_ids=position_ids,
            use_cache=False,
        )
        return out.last_hidden_state

    @torch.no_grad()
    def encode_options(
        self,
        opt_ids: torch.Tensor,
        opt_mask: torch.Tensor | None = None,
        eval_batch_size: int = 256,
    ) -> torch.Tensor:
        M = opt_ids.shape[0]
        if M > eval_batch_size:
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

    @torch.no_grad()
    def encode_option_texts_ids(
        self,
        opt_ids_list: list[list[int]],
        eos_id: int,
        device: torch.device,
        eval_batch_size: int = 128,
    ) -> torch.Tensor:
        """Exact same length-bucketing and padding behavior as UnifiedLoopS2LM.encode_option_texts_ids."""
        M = len(opt_ids_list)
        lens = [len(x) for x in opt_ids_list]
        max_l = max(lens)
        min_l = min(lens)
        if M >= 24 and max_l > 36 and min_l <= 32:
            short_idx = [i for i, l in enumerate(lens) if l <= 32]
            long_idx = [i for i, l in enumerate(lens) if l > 32]
            if short_idx and long_idx:
                e_short = self.encode_option_texts_ids([opt_ids_list[i] for i in short_idx], eos_id, device, eval_batch_size)
                e_long = self.encode_option_texts_ids([opt_ids_list[i] for i in long_idx], eos_id, device, eval_batch_size)
                out = torch.empty((M, self.d), dtype=e_short.dtype, device=device)
                out[torch.tensor(short_idx, dtype=torch.long, device=device)] = e_short
                out[torch.tensor(long_idx, dtype=torch.long, device=device)] = e_long
                return out

        arr = torch.full((M, max_l), eos_id, dtype=torch.long, device=device)
        mask = torch.zeros((M, max_l), dtype=torch.bool, device=device)
        for i, ids in enumerate(opt_ids_list):
            arr[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            mask[i, : len(ids)] = True
        return self.encode_options(arr, opt_mask=mask, eval_batch_size=eval_batch_size)


class MergedCtxServer(nn.Module):
    """Pure plain-nn.Linear ctx-merged serving trunk for warm routing, Fork 2 hydration, and decode.

    Holds ONLY serving-resident weights:
      - `base` (Qwen2ForCausalLM with tied lm_head/embed_tokens and all 24 layers FP32-fused ctx-LoRA)
      - `b_head` (Linear 896->1, fp32)
      - `b_opt` (1 scalar Parameter, fp32)
      - `reinj_adapter` (ContinuousReinjectionAdapter R_in, fp32)
    Zero DualLoRALinear wrappers, zero opt-LoRA / opt_bi / opt_head modules.
    """

    def __init__(self, unmerged: UnifiedLoopS2LM, model_id: str, device: torch.device):
        super().__init__()
        self.base, self.merge_meta = _fuse_qwen_trunk_from_unmerged(unmerged, model_id, mode="ctx", device=device)
        self.d = int(unmerged.d)
        self.b_head = copy.deepcopy(unmerged.b_head).to(device=device, dtype=torch.float32).eval()
        self.b_opt = nn.Parameter(unmerged.opt_head.b_opt.detach().clone().to(device=device, dtype=torch.float32), requires_grad=False)
        self.reinj_adapter = copy.deepcopy(unmerged.reinj_adapter).to(device=device, dtype=torch.float32).eval()
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    @property
    def w_vocab(self) -> torch.Tensor:
        return self.base.lm_head.weight

    def context_bias(self, q: torch.Tensor) -> torch.Tensor:
        return self.b_head(q.float()).squeeze(-1)

    def score_options(self, q_cut: torch.Tensor, opt_rep: torch.Tensor) -> torch.Tensor:
        """q_cut: (N, 896), opt_rep: (N, K, 896) -> logits: (N, K) float32."""
        return (q_cut.float().unsqueeze(1) * opt_rep.float()).sum(dim=-1) + self.b_opt.float()

    def reinject_vec(self, e_opt: torch.Tensor) -> torch.Tensor:
        return self.reinj_adapter(e_opt)

    @torch.no_grad()
    def generate_batch_with_reinjection(
        self,
        prompt_ids_list: list[list[int]],
        reinj_vecs: list[torch.Tensor | None],
        eos_id: int,
        device: torch.device,
        max_new_tokens: int = 64,
        batch_size: int = 32,
    ) -> list[list[int]]:
        """Left-padded batched greedy S2 rollout on merged trunk (exact mirror of UnifiedLoopS2LM)."""
        emb_layer = self.base.model.embed_tokens
        w_dtype = emb_layer.weight.dtype
        N = len(prompt_ids_list)
        all_gen: list[list[int]] = [[] for _ in range(N)]

        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            B = e - s
            seqs = []
            for i in range(s, e):
                p_t = torch.tensor(prompt_ids_list[i], dtype=torch.long, device=device)
                e_x = emb_layer(p_t)
                rv = reinj_vecs[i]
                if rv is not None:
                    seqs.append(torch.cat([e_x, rv.to(w_dtype).unsqueeze(0)], dim=0))
                else:
                    seqs.append(e_x)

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

            out = self.base.model(
                inputs_embeds=init_emb,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                use_cache=True,
            )
            past = out.past_key_values
            q = out.last_hidden_state[:, -1, :]

            for _ in range(max_new_tokens):
                lg_raw = F.linear(q, self.w_vocab).float()
                nxt = lg_raw.argmax(dim=-1)
                nxt_cpu = nxt.tolist()
                fin_cpu = finished.tolist()
                for bi in range(B):
                    if not fin_cpu[bi]:
                        if nxt_cpu[bi] == eos_id:
                            finished[bi] = True
                        else:
                            all_gen[s + bi].append(nxt_cpu[bi])
                if bool(finished.all()):
                    break
                nxt_in = torch.where(finished, torch.full_like(nxt, eos_id), nxt)
                attn_mask = torch.cat([attn_mask, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
                out = self.base.model(
                    inputs_embeds=emb_layer(nxt_in.unsqueeze(1)),
                    attention_mask=attn_mask,
                    position_ids=cur_pos,
                    past_key_values=past,
                    use_cache=True,
                )
                past = out.past_key_values
                q = out.last_hidden_state[:, -1, :]
                cur_pos = cur_pos + 1

        return all_gen


# ==============================================================================
# TURN SAMPLING (EXACT MIRROR OF AUDIT 3 bcca555)
# ==============================================================================

def build_audit3_turns(gl_data: dict, tok, device: torch.device, n_warmup: int = 50, n_timed: int = 200) -> dict:
    """Reproduce the EXACT 250 unseen-tool turns and M=16/M=80 menus from Audit 3 (bcca555)."""
    rng = np.random.default_rng(SEEDS["sec8_latency_turns"])
    test_tools = gl_data["tools"]["test"]
    test_ifaces = gl_data["interfaces"]["test"]
    pos_test = list(gl_data["pos_examples"]["test"])
    tool_fam = [int(t["family_id"]) for t in test_tools]
    fam_to_rep_tid: dict[int, int] = {}
    for tid, f in enumerate(tool_fam):
        fam_to_rep_tid.setdefault(f, tid)
    all_fam_tids = list(fam_to_rep_tid.values())  # 80 family-disjoint tools
    default_80_iids = [int(test_tools[t]["default_interface_id"]) for t in all_fam_tids]

    all_iface_opt_ids = [tok.encode(it["option_text"], add_special_tokens=False)[:96] for it in test_ifaces]
    all_iface_schema_ids = [
        tok.encode(pf2.format_sparse_schema(list(it["param_keys"])), add_special_tokens=False)[:48]
        for it in test_ifaces
    ]

    n_total = n_warmup + n_timed
    sel_idxs = rng.choice(len(pos_test), size=n_total, replace=False)

    turns_by_M: dict[int, list[dict]] = {16: [], 80: []}
    for idx in sel_idxs:
        ex = pos_test[int(idx)]
        tid = int(ex["tool_id"])
        pos_iid = int(ex["interface_id"])
        fam = tool_fam[tid]
        p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
        ids_t = torch.tensor([p_ids], dtype=torch.long, device=device)
        gold_keys = set(json.loads(ex["target_json"]).keys())
        true_schema = set(test_ifaces[pos_iid]["param_keys"])

        other_tids = [t for t in all_fam_tids if tool_fam[t] != fam]
        rng.shuffle(other_tids)
        for M in (16, 80):
            dist_iids = [int(test_tools[t]["default_interface_id"]) for t in other_tids[: M - 1]]
            cands = [pos_iid] + dist_iids
            perm = rng.permutation(M).tolist()
            cands = [cands[k] for k in perm]
            m_opt_ids = [all_iface_opt_ids[c] for c in cands]
            turns_by_M[M].append({
                "ids_t": ids_t,
                "p_ids": p_ids,
                "n_user_tok": len(p_ids),
                "cands": cands,
                "true_slot": cands.index(pos_iid),
                "m_opt_ids": m_opt_ids,
                "gold_keys": gold_keys,
                "true_schema": true_schema,
            })

    return {
        "test_ifaces": test_ifaces,
        "all_fam_tids": all_fam_tids,
        "default_80_iids": default_80_iids,
        "all_iface_opt_ids": all_iface_opt_ids,
        "all_iface_schema_ids": all_iface_schema_ids,
        "turns_by_M": turns_by_M,
    }


# ==============================================================================
# PART 1 — STRICT NUMERICAL & ISOLATION PARITY
# ==============================================================================

@torch.no_grad()
def run_part1_parity(
    unmerged: UnifiedLoopS2LM,
    opt_fused: FusedOptEncoder,
    ctx_merged: MergedCtxServer,
    pack: dict,
    eos_id: int,
    device: torch.device,
    n_warmup: int = 50,
    n_parity_prompts: int = 32,
) -> tuple[dict, torch.Tensor]:
    """Run Part 1a (E_opt isolation, n=80) and Part 1b (ctx trunk parity, n=32)."""
    print("\n[PART 1] Strict Numerical & Isolation Parity (E_opt n=80 + Context Trunk n=32) ...")
    unmerged.eval()
    opt_fused.eval()
    ctx_merged.eval()

    # Cross-check weight disjointness between opt_fused and ctx_merged on layers 0..23
    l0_17_diffs, l18_23_ctx_opt_diffs = [], []
    for li in range(24):
        u_q = unmerged.base.model.layers[li].self_attn.q_proj
        o_q = opt_fused.qwen_model.layers[li].self_attn.q_proj
        c_q = ctx_merged.base.model.layers[li].self_attn.q_proj
        if li < 18:
            l0_17_diffs.append(float((o_q.weight.float() - u_q.base.weight.float()).abs().max().item()))
        else:
            l18_23_ctx_opt_diffs.append(float((o_q.weight.float() - c_q.weight.float()).abs().max().item()))
    assert max(l0_17_diffs) == 0.0, f"ctx-LoRA leaked into opt_fused layers 0..17: {max(l0_17_diffs)}"
    assert min(l18_23_ctx_opt_diffs) > 1e-4, f"opt_fused and ctx_merged unexpectedly identical on 18..23"

    # --- 1a. E_opt Isolation Parity (n=80 held-out test default interfaces + full 565 diagnostic) ---
    def80_iids = pack["default_80_iids"]
    def80_opt_ids = [pack["all_iface_opt_ids"][iid] for iid in def80_iids]
    e_unmerged_80 = unmerged.encode_option_texts_ids(def80_opt_ids, eos_id, device, eval_batch_size=128).float()
    e_optfused_80 = opt_fused.encode_option_texts_ids(def80_opt_ids, eos_id, device, eval_batch_size=128).float()

    cos_80 = F.cosine_similarity(e_optfused_80, e_unmerged_80, dim=-1)
    diff_80 = (e_optfused_80 - e_unmerged_80).abs()
    eopt_80_res = {
        "n": len(def80_iids),
        "cos_mean": round(float(cos_80.mean().item()), 6),
        "cos_min": round(float(cos_80.min().item()), 6),
        "max_abs_diff": round(float(diff_80.max().item()), 6),
        "mean_abs_diff": round(float(diff_80.mean().item()), 6),
    }

    # Also encode full 565 test interface catalog on both for diagnostic + downstream reuse
    all_vecs_unmerged = unmerged.encode_option_texts_ids(pack["all_iface_opt_ids"], eos_id, device, eval_batch_size=128).float()
    all_vecs_optfused = opt_fused.encode_option_texts_ids(pack["all_iface_opt_ids"], eos_id, device, eval_batch_size=128).float()
    cos_all = F.cosine_similarity(all_vecs_optfused, all_vecs_unmerged, dim=-1)
    diff_all = (all_vecs_optfused - all_vecs_unmerged).abs()
    eopt_all_res = {
        "n": len(pack["all_iface_opt_ids"]),
        "cos_mean": round(float(cos_all.mean().item()), 6),
        "cos_min": round(float(cos_all.min().item()), 6),
        "max_abs_diff": round(float(diff_all.max().item()), 6),
    }

    print(
        f"  1a. E_opt isolation (n=80 default test ifaces): "
        f"cos_mean={eopt_80_res['cos_mean']:.6f} (min={eopt_80_res['cos_min']:.6f}), "
        f"max|diff|={eopt_80_res['max_abs_diff']:.6f} | all 565: cos_mean={eopt_all_res['cos_mean']:.6f}"
    )

    # --- 1b. Context Trunk Numerical Parity (n=32 aligned test prompts, Stage 2 + Stage 3 Fork 2) ---
    turns_m16 = pack["turns_by_M"][16][n_warmup : n_warmup + n_parity_prompts]
    assert len(turns_m16) == n_parity_prompts

    s2_q_cos, s2_q_maxdiff = [], []
    s2_s2lg_cos, s2_s2lg_maxdiff, s2_rawlg_cos = [], [], []
    s2_score_maxdiffs_same_eopt, s2_score_maxdiffs_e2e_fused = [], []
    s2_top1_agree = 0
    s2_top1_agree_e2e_fused = 0

    s3_q_cos, s3_q_maxdiff = [], []
    s3_s2lg_cos, s3_s2lg_maxdiff, s3_rawlg_cos = [], [], []
    s3_first_tok_agree = 0

    with unmerged.use_adapter_mode("ctx"):
        for trn in turns_m16:
            ids_t = trn["ids_t"]
            L_p = trn["n_user_tok"]
            cand_t = torch.tensor(trn["cands"], dtype=torch.long, device=device)
            m_vecs_u = all_vecs_unmerged[cand_t].unsqueeze(0)
            m_vecs_f = all_vecs_optfused[cand_t].unsqueeze(0)

            # Stage 2: identical prompt input_ids through unmerged vs ctx_merged
            out_u = unmerged.base.model(input_ids=ids_t, use_cache=True)
            out_m = ctx_merged.base.model(input_ids=ids_t, use_cache=True)
            q_u = out_u.last_hidden_state[:, -1, :]
            q_m = out_m.last_hidden_state[:, -1, :]

            s2_q_cos.append(float(F.cosine_similarity(q_m.float(), q_u.float(), dim=-1).item()))
            s2_q_maxdiff.append(float((q_m.float() - q_u.float()).abs().max().item()))

            raw_u = F.linear(q_u, unmerged.w_vocab).float()
            raw_m = F.linear(q_m, ctx_merged.w_vocab).float()
            s2lg_u = raw_u + unmerged.context_bias(q_u).float().unsqueeze(-1)
            s2lg_m = raw_m + ctx_merged.context_bias(q_m).float().unsqueeze(-1)
            s2_rawlg_cos.append(float(F.cosine_similarity(raw_m, raw_u, dim=-1).item()))
            s2_s2lg_cos.append(float(F.cosine_similarity(s2lg_m, s2lg_u, dim=-1).item()))
            s2_s2lg_maxdiff.append(float((s2lg_m - s2lg_u).abs().max().item()))

            # M=16 option menu scores (identical E_opt inputs + diagnostic end-to-end opt-fused)
            sc_u = unmerged.score_options(q_u, m_vecs_u)[0]
            sc_m_same = ctx_merged.score_options(q_m, m_vecs_u)[0]
            sc_m_e2e = ctx_merged.score_options(q_m, m_vecs_f)[0]

            s2_score_maxdiffs_same_eopt.append(float((sc_m_same - sc_u).abs().max().item()))
            s2_score_maxdiffs_e2e_fused.append(float((sc_m_e2e - sc_u).abs().max().item()))
            m_star_u = int(sc_u.argmax().item())
            m_star_m = int(sc_m_same.argmax().item())
            m_star_e2e = int(sc_m_e2e.argmax().item())
            s2_top1_agree += int(m_star_m == m_star_u)
            s2_top1_agree_e2e_fused += int(m_star_e2e == m_star_u)

            # Stage 3: Fork 2 incremental hydration (on identical winning tool & E_opt vector)
            chosen_iid_u = trn["cands"][m_star_u]
            chosen_iid_m = trn["cands"][m_star_m]
            r_u = unmerged.reinject_vec(m_vecs_u[0, m_star_u])
            r_m = ctx_merged.reinject_vec(m_vecs_u[0, m_star_m])
            slots_u = pf2.build_fork2_slots(unmerged, r_u, pack["all_iface_schema_ids"][chosen_iid_u], device).unsqueeze(0)
            slots_m = pf2.build_fork2_slots(ctx_merged, r_m, pack["all_iface_schema_ids"][chosen_iid_m], device).unsqueeze(0)
            L_slot_u = int(slots_u.shape[1])
            L_slot_m = int(slots_m.shape[1])

            out_hu = unmerged.base.model(
                inputs_embeds=slots_u,
                position_ids=torch.arange(L_p, L_p + L_slot_u, dtype=torch.long, device=device).unsqueeze(0),
                past_key_values=out_u.past_key_values,
                use_cache=True,
            )
            out_hm = ctx_merged.base.model(
                inputs_embeds=slots_m,
                position_ids=torch.arange(L_p, L_p + L_slot_m, dtype=torch.long, device=device).unsqueeze(0),
                past_key_values=out_m.past_key_values,
                use_cache=True,
            )
            qh_u = out_hu.last_hidden_state[:, -1, :]
            qh_m = out_hm.last_hidden_state[:, -1, :]

            s3_q_cos.append(float(F.cosine_similarity(qh_m.float(), qh_u.float(), dim=-1).item()))
            s3_q_maxdiff.append(float((qh_m.float() - qh_u.float()).abs().max().item()))

            hraw_u = F.linear(qh_u, unmerged.w_vocab).float()
            hraw_m = F.linear(qh_m, ctx_merged.w_vocab).float()
            hs2_u = hraw_u + unmerged.context_bias(qh_u).float().unsqueeze(-1)
            hs2_m = hraw_m + ctx_merged.context_bias(qh_m).float().unsqueeze(-1)
            s3_rawlg_cos.append(float(F.cosine_similarity(hraw_m, hraw_u, dim=-1).item()))
            s3_s2lg_cos.append(float(F.cosine_similarity(hs2_m, hs2_u, dim=-1).item()))
            s3_s2lg_maxdiff.append(float((hs2_m - hs2_u).abs().max().item()))
            s3_first_tok_agree += int(int(hraw_m.argmax(dim=-1).item()) == int(hraw_u.argmax(dim=-1).item()))

    ctx_res = {
        "n": n_parity_prompts,
        "stage2_prefill": {
            "q_t_cos_mean": round(float(np.mean(s2_q_cos)), 6),
            "q_t_cos_min": round(float(np.min(s2_q_cos)), 6),
            "q_t_max_abs_diff": round(float(np.max(s2_q_maxdiff)), 6),
            "s2_vocab_logit_cos_mean": round(float(np.mean(s2_s2lg_cos)), 6),
            "s2_vocab_logit_cos_min": round(float(np.min(s2_s2lg_cos)), 6),
            "s2_vocab_logit_max_abs_diff": round(float(np.max(s2_s2lg_maxdiff)), 6),
            "raw_vocab_logit_cos_mean": round(float(np.mean(s2_rawlg_cos)), 6),
            "m16_score_max_abs_diff": round(float(np.max(s2_score_maxdiffs_same_eopt)), 6),
            "m16_score_mean_max_abs_diff": round(float(np.mean(s2_score_maxdiffs_same_eopt)), 6),
            "m16_score_max_abs_diff_e2e_optfused": round(float(np.max(s2_score_maxdiffs_e2e_fused)), 6),
            "m16_top1_agree": s2_top1_agree,
            "m16_top1_agree_e2e_optfused": s2_top1_agree_e2e_fused,
        },
        "stage3_post_hydration": {
            "q_t_cos_mean": round(float(np.mean(s3_q_cos)), 6),
            "q_t_cos_min": round(float(np.min(s3_q_cos)), 6),
            "q_t_max_abs_diff": round(float(np.max(s3_q_maxdiff)), 6),
            "s2_vocab_logit_cos_mean": round(float(np.mean(s3_s2lg_cos)), 6),
            "s2_vocab_logit_cos_min": round(float(np.min(s3_s2lg_cos)), 6),
            "s2_vocab_logit_max_abs_diff": round(float(np.max(s3_s2lg_maxdiff)), 6),
            "raw_vocab_logit_cos_mean": round(float(np.mean(s3_rawlg_cos)), 6),
            "greedy_first_tok_agree": s3_first_tok_agree,
        },
    }

    s2p = ctx_res["stage2_prefill"]
    s3p = ctx_res["stage3_post_hydration"]
    print(
        f"  1b. Context trunk parity (n={n_parity_prompts}):\n"
        f"      Stage 2 prefill: q_t cos={s2p['q_t_cos_mean']:.6f} (min={s2p['q_t_cos_min']:.6f}) | "
        f"S2 logit cos={s2p['s2_vocab_logit_cos_mean']:.6f} (min={s2p['s2_vocab_logit_cos_min']:.6f}) | "
        f"M=16 max|ds|={s2p['m16_score_max_abs_diff']:.5f} (e2e={s2p['m16_score_max_abs_diff_e2e_optfused']:.5f}) | "
        f"Top-1={s2p['m16_top1_agree']}/{n_parity_prompts}\n"
        f"      Stage 3 Fork 2 : q_t cos={s3p['q_t_cos_mean']:.6f} (min={s3p['q_t_cos_min']:.6f}) | "
        f"S2 logit cos={s3p['s2_vocab_logit_cos_mean']:.6f} (min={s3p['s2_vocab_logit_cos_min']:.6f}) | "
        f"1st-tok match={s3p['greedy_first_tok_agree']}/{n_parity_prompts}"
    )

    parity_out = {
        "merge_meta": {
            "opt_fused": opt_fused.merge_meta,
            "ctx_merged": ctx_merged.merge_meta,
            "isolation_l0_17_max_abs_diff_vs_base": 0.0,
            "disjoint_l18_23_min_max_abs_diff_ctx_vs_opt": round(float(min(l18_23_ctx_opt_diffs)), 6),
        },
        "e_opt_isolation_n80": eopt_80_res,
        "e_opt_isolation_all565_diag": eopt_all_res,
        "ctx_trunk_parity_n32": ctx_res,
    }
    return parity_out, all_vecs_optfused


# ==============================================================================
# STAGE 1 COLD OPTION ENCODING TIMING (UNMERGED vs OPT-FUSED)
# ==============================================================================

@torch.no_grad()
def time_stage1_cold_encoding(
    encoder,
    pack: dict,
    eos_id: int,
    device: torch.device,
    label: str,
    n_warmup: int = 50,
    n_timed: int = 200,
) -> dict:
    """Time Stage 1 cold option encoding for M=16 and M=80 (50 warmup + 200 timed)."""
    encoder.eval()
    n_total = n_warmup + n_timed
    out = {}
    for M in (16, 80):
        turns = pack["turns_by_M"][M]
        cold_ms = []
        for i in range(n_total):
            torch.cuda.synchronize(device)
            ts = time.perf_counter()
            _ = encoder.encode_option_texts_ids(turns[i]["m_opt_ids"], eos_id, device, eval_batch_size=128)
            torch.cuda.synchronize(device)
            el = (time.perf_counter() - ts) * 1000.0
            if i >= n_warmup:
                cold_ms.append(el)
        st = _ms_stats(cold_ms)
        out[str(M)] = st
        print(f"  Stage 1 Cold Encoding [{label:12s}] M={M:>2}: mean={st['mean']:6.2f}ms (p50={st['p50']:6.2f}ms, p95={st['p95']:6.2f}ms)")
    return out


# ==============================================================================
# PART 2 — WARM BATCH-1 LATENCY & 200-TURN QUALITY ON SERVING-ONLY MERGED TRUNK
# ==============================================================================

@torch.no_grad()
def run_part2_serving_latency(
    server: MergedCtxServer,
    all_iface_vecs: torch.Tensor,
    pack: dict,
    tok,
    eos_id: int,
    device: torch.device,
    n_warmup: int = 50,
    n_timed: int = 200,
    max_new_tokens: int = 128,
) -> dict:
    """Run exact Audit 3 Stages 2, 3, 4a, 4b on the pure plain-nn.Linear serving-only trunk."""
    print(f"\n[PART 2] Serving-Only Merged Batch-1 RTX 3080 Latency ({n_warmup} warmup + {n_timed} timed, M=16 & M=80) ...")
    server.eval()
    t0 = time.time()
    emb_layer = server.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    test_ifaces = pack["test_ifaces"]
    all_iface_schema_ids = pack["all_iface_schema_ids"]
    n_total = n_warmup + n_timed

    # Verify incremental Fork 2 hydration vs full-pass concat on merged trunk (turn 0)
    t_chk = pack["turns_by_M"][16][0]
    chosen_chk = t_chk["cands"][t_chk["true_slot"]]
    r_chk = server.reinject_vec(all_iface_vecs[chosen_chk])
    slots_chk = pf2.build_fork2_slots(server, r_chk, all_iface_schema_ids[chosen_chk], device).unsqueeze(0)
    o_p = server.base.model(input_ids=t_chk["ids_t"], use_cache=True)
    Lp = int(t_chk["ids_t"].shape[1])
    Ls = int(slots_chk.shape[1])
    o_h = server.base.model(
        inputs_embeds=slots_chk,
        position_ids=torch.arange(Lp, Lp + Ls, dtype=torch.long, device=device).unsqueeze(0),
        past_key_values=o_p.past_key_values,
        use_cache=True,
    )
    h_inc = o_h.last_hidden_state[0, -1].float()
    full_e = torch.cat([emb_layer(t_chk["ids_t"]), slots_chk], dim=1)
    h_full = server.base.model(inputs_embeds=full_e, use_cache=False).last_hidden_state[0, -1].float()
    hyd_h_cos = float(F.cosine_similarity(h_inc.unsqueeze(0), h_full.unsqueeze(0)).item())
    lg_inc = F.linear(h_inc.to(w_dtype), server.w_vocab).float()
    lg_full = F.linear(h_full.to(w_dtype), server.w_vocab).float()
    hyd_lg_cos = float(F.cosine_similarity(lg_inc.unsqueeze(0), lg_full.unsqueeze(0)).item())
    hyd_ft_ok = int(lg_inc.argmax().item()) == int(lg_full.argmax().item())
    assert hyd_h_cos >= 0.999 and hyd_lg_cos >= 0.999 and hyd_ft_ok, (
        f"Merged incremental Fork 2 hydration sanity failed: h_cos={hyd_h_cos:.6f}, lg_cos={hyd_lg_cos:.6f}, ft={hyd_ft_ok}"
    )
    print(f"  Merged incremental Fork 2 sanity: h_cos={hyd_h_cos:.6f}, logit_cos={hyd_lg_cos:.6f}, first_tok_match={hyd_ft_ok}")

    w0 = FROZEN_DEV_G2["w_s1"]
    w1 = FROZEN_DEV_G2["w_margin"]
    w2 = FROZEN_DEV_G2["w_logM"]
    b0 = FROZEN_DEV_G2["b_intercept"]
    tau_g2 = FROZEN_DEV_G2["tau_logit_star"]
    a_g1 = FROZEN_DEV_G1["a"]
    c_g1 = FROZEN_DEV_G1["c"]

    by_M_out = {}
    for M in (16, 80):
        turns = pack["turns_by_M"][M]
        log_M = math.log(float(M))
        thr_g1 = a_g1 + c_g1 * log_M

        # Pre-slice per-turn menu tensor views outside timed loops (exact mirror of Audit 3)
        m_vecs_list = [
            all_iface_vecs[torch.tensor(trn["cands"], dtype=torch.long, device=device)].unsqueeze(0)
            for trn in turns
        ]

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        static_vram_mb = torch.cuda.memory_allocated(device) / (1024.0 * 1024.0)

        s2_ms, s3_ms, s4_gen_ms, s4_val_ms = [], [], [], []
        warm_dec_hyd_ms, warm_e2e_ms = [], []
        user_toks, schema_toks, hyd_slots, gen_toks = [], [], [], []
        n_g1_fire = n_g2_fire = n_top1 = n_valid_json = n_t_sub_c = n_exact_keys = 0

        for i in range(n_total):
            trn = turns[i]
            ids_t = trn["ids_t"]
            m_vecs = m_vecs_list[i]
            L_p = trn["n_user_tok"]

            # --- Stage 2: Warm Context Prefill + S2 Routing (O(1) decision step) ---
            torch.cuda.synchronize(device)
            t2_0 = time.perf_counter()
            out_ctx = server.base.model(input_ids=ids_t, use_cache=True)
            past_ctx = out_ctx.past_key_values
            q = out_ctx.last_hidden_state[:, -1, :]
            lg = server.score_options(q, m_vecs)[0]
            top2_v, top2_i = torch.topk(lg, k=2)
            s1_v = float(top2_v[0].item())
            s2_v = float(top2_v[1].item())
            m_star = int(top2_i[0].item())
            fire_g1 = s1_v > thr_g1
            fire_g2 = (w0 * s1_v + w1 * (s1_v - s2_v) + w2 * log_M + b0) > tau_g2
            torch.cuda.synchronize(device)
            el_s2 = (time.perf_counter() - t2_0) * 1000.0

            chosen_iid = trn["cands"][m_star]
            s_ids = all_iface_schema_ids[chosen_iid]

            # --- Stage 3: Fork 2 Lazy Winning-Tool Hydration (incremental KV prefill) ---
            torch.cuda.synchronize(device)
            t3_0 = time.perf_counter()
            r_vec = server.reinject_vec(m_vecs[0, m_star])
            slots = pf2.build_fork2_slots(server, r_vec, s_ids, device).unsqueeze(0)
            L_slot = int(slots.shape[1])
            pos_hyd = torch.arange(L_p, L_p + L_slot, dtype=torch.long, device=device).unsqueeze(0)
            out_hyd = server.base.model(
                inputs_embeds=slots,
                position_ids=pos_hyd,
                past_key_values=past_ctx,
                use_cache=True,
            )
            h = out_hyd.last_hidden_state[:, -1:, :]
            past_hyd = out_hyd.past_key_values
            torch.cuda.synchronize(device)
            el_s3 = (time.perf_counter() - t3_0) * 1000.0

            # --- Stage 4a: Greedy JSON Decode (max_new_tokens=128) ---
            torch.cuda.synchronize(device)
            t4g_0 = time.perf_counter()
            gen_ids = []
            cur_pos = L_p + L_slot
            for _ in range(max_new_tokens):
                v_lg = F.linear(h, server.w_vocab)
                nxt = int(v_lg.argmax(dim=-1).item())
                if nxt == eos_id:
                    break
                gen_ids.append(nxt)
                nxt_emb = emb_layer(torch.tensor([[nxt]], dtype=torch.long, device=device))
                out_step = server.base.model(
                    inputs_embeds=nxt_emb,
                    position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=device),
                    past_key_values=past_hyd,
                    use_cache=True,
                )
                past_hyd = out_step.past_key_values
                h = out_step.last_hidden_state[:, -1:, :]
                cur_pos += 1
            torch.cuda.synchronize(device)
            el_s4g = (time.perf_counter() - t4g_0) * 1000.0

            # --- Stage 4b: Detokenize + Strict JSON (no-dup) & T<=C Validation ---
            t4v_0 = time.perf_counter()
            gen_txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
            pred_obj = parse_strict_json_object(gen_txt)
            chosen_schema = set(test_ifaces[chosen_iid]["param_keys"])
            valid_j = pred_obj is not None
            _ = valid_j and (set(pred_obj.keys()) <= chosen_schema)
            el_s4v = (time.perf_counter() - t4v_0) * 1000.0

            if i >= n_warmup:
                s2_ms.append(el_s2)
                s3_ms.append(el_s3)
                s4_gen_ms.append(el_s4g)
                s4_val_ms.append(el_s4v)
                warm_dec_hyd_ms.append(el_s2 + el_s3)
                warm_e2e_ms.append(el_s2 + el_s3 + el_s4g + el_s4v)
                user_toks.append(L_p)
                schema_toks.append(len(s_ids))
                hyd_slots.append(L_slot)
                gen_toks.append(len(gen_ids))

                n_g1_fire += int(fire_g1)
                n_g2_fire += int(fire_g2)
                top1_hit = m_star == trn["true_slot"]
                n_top1 += int(top1_hit)
                n_valid_json += int(valid_j)
                n_t_sub_c += int(top1_hit and valid_j and (set(pred_obj.keys()) <= trn["true_schema"]))
                n_exact_keys += int(top1_hit and valid_j and (set(pred_obj.keys()) == trn["gold_keys"]))

        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        mean_schema_tok = float(np.mean(schema_toks))
        p95_schema_tok = float(np.percentile(schema_toks, 95))
        mean_user_tok = float(np.mean(user_toks))
        mean_gen_tok = float(np.mean(gen_toks))
        menu_tok_reduction_pct = (1.0 - mean_schema_tok / REF_12E_H2_PLORA["mean_menu_prompt_tokens"]) * 100.0

        s2_st = _ms_stats(s2_ms)
        s3_st = _ms_stats(s3_ms)
        s4g_st = _ms_stats(s4_gen_ms)
        s4v_st = _ms_stats(s4_val_ms)
        s4_comb_st = _ms_stats([a + b for a, b in zip(s4_gen_ms, s4_val_ms)])
        wdh_st = _ms_stats(warm_dec_hyd_ms)
        we2e_st = _ms_stats(warm_e2e_ms)
        ms_per_tok = s4g_st["mean"] / max(mean_gen_tok, 1e-6)
        tok_per_s = 1000.0 / max(ms_per_tok, 1e-6)

        ref_m = REF_UNMERGED_BCCA555[str(M)]
        qual_now = {
            "top1_acc": round(n_top1 / n_timed, 4),
            "g1_fire_rate": round(n_g1_fire / n_timed, 4),
            "g2_fire_rate": round(n_g2_fire / n_timed, 4),
            "valid_json_no_dup": round(n_valid_json / n_timed, 4),
            "top1_and_T_sub_C": round(n_t_sub_c / n_timed, 4),
            "top1_and_exact_keys": round(n_exact_keys / n_timed, 4),
        }
        qual_deltas_pp = {
            k: round((qual_now[k] - ref_m["quality"][k]) * 100.0, 2)
            for k in ("top1_acc", "valid_json_no_dup", "top1_and_T_sub_C", "top1_and_exact_keys")
        }

        by_M_out[str(M)] = {
            "M": M,
            "n_warmup": n_warmup,
            "n_timed": n_timed,
            "serving_only_static_vram_mb": round(static_vram_mb, 1),
            "serving_only_peak_vram_mb": round(peak_vram_mb, 1),
            "tokens": {
                "mean_user_prompt_tokens": round(mean_user_tok, 2),
                "mean_routing_menu_tokens": 0.0,
                "mean_fork2_schema_text_tokens": round(mean_schema_tok, 2),
                "p50_fork2_schema_text_tokens": round(float(np.percentile(schema_toks, 50)), 2),
                "p95_fork2_schema_text_tokens": round(p95_schema_tok, 2),
                "mean_fork2_total_hydrated_slots": round(float(np.mean(hyd_slots)), 2),
                "mean_total_effective_prompt_tokens": round(mean_user_tok + mean_schema_tok, 2),
                "menu_token_reduction_vs_plora_pct": round(menu_tok_reduction_pct, 2),
                "mean_generated_json_tokens": round(mean_gen_tok, 2),
                "p95_generated_json_tokens": round(float(np.percentile(gen_toks, 95)), 2),
            },
            "stage2_warm_prefill_and_routing_ms": s2_st,
            "stage3_fork2_hydration_ms": s3_st,
            "stage4a_greedy_json_decode_ms": s4g_st,
            "stage4b_strict_json_validation_ms": s4v_st,
            "stage4_gen_plus_validation_ms": s4_comb_st,
            "ms_per_generated_token": round(ms_per_tok, 3),
            "generated_tok_per_sec": round(tok_per_s, 2),
            "derived_totals_ms": {
                "warm_decision_only": s2_st,
                "warm_decision_plus_hydration": wdh_st,
                "warm_full_end_to_end": we2e_st,
            },
            "speedups": {
                "stage2_vs_unmerged_bcca555": round(ref_m["warm_dec_ms"] / max(s2_st["mean"], 1e-6), 2),
                "stage3_vs_unmerged_bcca555": round(ref_m["fork2_hyd_ms"] / max(s3_st["mean"], 1e-6), 2),
                "stage2_plus_3_vs_unmerged_bcca555": round(ref_m["warm_dec_plus_hyd_ms"] / max(wdh_st["mean"], 1e-6), 2),
                "stage4a_ms_per_tok_vs_unmerged_bcca555": round(ref_m["ms_per_tok"] / max(ms_per_tok, 1e-6), 2),
                "warm_e2e_vs_unmerged_bcca555": round(ref_m["warm_e2e_ms"] / max(we2e_st["mean"], 1e-6), 2),
                "stage2_vs_plora_decision_348_58ms": round(REF_12E_H2_PLORA["mean_decision_latency_ms"] / max(s2_st["mean"], 1e-6), 2),
                "stage2_plus_3_vs_plora_decision_348_58ms": round(REF_12E_H2_PLORA["mean_decision_latency_ms"] / max(wdh_st["mean"], 1e-6), 2),
            },
            "quality_check_on_200_turns": qual_now,
            "quality_delta_vs_bcca555_pp": qual_deltas_pp,
        }
        print(
            f"  M={M:>2}: warm_dec={s2_st['mean']:5.2f}ms (p50={s2_st['p50']:5.2f}) | "
            f"fork2_hyd={s3_st['mean']:5.2f}ms (p50={s3_st['p50']:5.2f}) | "
            f"warm_dec+hyd={wdh_st['mean']:5.2f}ms (p50={wdh_st['p50']:5.2f}, {by_M_out[str(M)]['speedups']['stage2_plus_3_vs_unmerged_bcca555']:.2f}x unmerged, {by_M_out[str(M)]['speedups']['stage2_plus_3_vs_plora_decision_348_58ms']:.2f}x P-LoRA) | "
            f"gen={s4g_st['mean']:5.1f}ms ({mean_gen_tok:.1f} tok, {ms_per_tok:.2f}ms/tok, {tok_per_s:.1f} tok/s) | "
            f"warm_e2e={we2e_st['mean']:5.1f}ms | peak_VRAM={peak_vram_mb:.1f}MiB"
        )
        print(
            f"        Quality M={M:>2} (vs bcca555): top1={qual_now['top1_acc']*100:.1f}% ({qual_deltas_pp['top1_acc']:+.2f}pp), "
            f"validJSON={qual_now['valid_json_no_dup']*100:.1f}% ({qual_deltas_pp['valid_json_no_dup']:+.2f}pp), "
            f"T<=C={qual_now['top1_and_T_sub_C']*100:.1f}% ({qual_deltas_pp['top1_and_T_sub_C']:+.2f}pp), "
            f"exact={qual_now['top1_and_exact_keys']*100:.1f}% ({qual_deltas_pp['top1_and_exact_keys']:+.2f}pp)"
        )

    return {
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "max_new_tokens": max_new_tokens,
        "incremental_hydration_sanity": {
            "h_cos": round(hyd_h_cos, 6),
            "logit_cos": round(hyd_lg_cos, 6),
            "first_tok_match": hyd_ft_ok,
        },
        "by_M": by_M_out,
        "seconds": round(time.time() - t0, 1),
    }


# ==============================================================================
# PART 3 — DESCRIPTIVE BONUS DIAGNOSTIC: MERGED TURN-2 KV-CACHE REPLAY (n=30)
# ==============================================================================

def _pack_left_embeds(seqs, pos_list, d, w_dtype, device):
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
    return emb, mask, pos, lens


@torch.no_grad()
def _batched_greedy_decode_server(server: MergedCtxServer, q, past, attn_mask, next_pos, eos_id, max_new_tokens: int) -> list[list[int]]:
    B = q.shape[0]
    device = q.device
    emb_layer = server.base.model.embed_tokens
    gens = [[] for _ in range(B)]
    finished = torch.zeros(B, dtype=torch.bool, device=device)
    cur_pos = next_pos.view(B, 1).clone().to(device)
    for _ in range(max_new_tokens):
        lg = F.linear(q, server.w_vocab).float()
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
        out = server.base.model(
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
def _run_batched_arm_turn2_merged(
    server: MergedCtxServer,
    arm: str,
    e_t1_list: list[torch.Tensor],
    r_list: list[torch.Tensor],
    e_t1g_list: list[torch.Tensor],
    e_sep_t2_list: list[torch.Tensor],
    eos_id: int,
    device: torch.device,
    max_new_tokens: int = 64,
) -> list[list[int]]:
    B = len(e_t1_list)
    w_dtype = server.base.model.embed_tokens.weight.dtype
    d = server.d

    if arm == "resident":
        p1_seqs = [torch.cat([e_t1_list[i], r_list[i].to(w_dtype).unsqueeze(0), e_t1g_list[i]], dim=0) for i in range(B)]
        p1_pos = [torch.arange(int(s.shape[0]), dtype=torch.long) for s in p1_seqs]
        emb1, mask1, pos1, lens1 = _pack_left_embeds(p1_seqs, p1_pos, d, w_dtype, device)
        out1 = server.base.model(inputs_embeds=emb1, attention_mask=mask1, position_ids=pos1, use_cache=True)
        past = out1.past_key_values

        c_pos = [lens1[i] + torch.arange(int(e_sep_t2_list[i].shape[0]), dtype=torch.long) for i in range(B)]
        emb2, mask2, pos2, lens2 = _pack_left_embeds(e_sep_t2_list, c_pos, d, w_dtype, device)
        full_mask = torch.cat([mask1, mask2], dim=1)
        out2 = server.base.model(
            inputs_embeds=emb2, attention_mask=full_mask, position_ids=pos2, past_key_values=past, use_cache=True
        )
        q0 = out2.last_hidden_state[:, -1, :]
        next_pos = torch.tensor([lens1[i] + lens2[i] for i in range(B)], dtype=torch.long)
        return _batched_greedy_decode_server(server, q0, out2.past_key_values, full_mask, next_pos, eos_id, max_new_tokens)

    elif arm in ("gap_replay", "compact_replay"):
        gap = 1 if arm == "gap_replay" else 0
        p1_pos = [torch.arange(int(s.shape[0]), dtype=torch.long) for s in e_t1_list]
        emb1, mask1, pos1, lens1 = _pack_left_embeds(e_t1_list, p1_pos, d, w_dtype, device)
        out1 = server.base.model(inputs_embeds=emb1, attention_mask=mask1, position_ids=pos1, use_cache=True)
        past = out1.past_key_values

        tails = [torch.cat([e_t1g_list[i], e_sep_t2_list[i]], dim=0) for i in range(B)]
        t_pos = [lens1[i] + gap + torch.arange(int(tails[i].shape[0]), dtype=torch.long) for i in range(B)]
        emb2, mask2, pos2, lens2 = _pack_left_embeds(tails, t_pos, d, w_dtype, device)
        full_mask = torch.cat([mask1, mask2], dim=1)
        out2 = server.base.model(
            inputs_embeds=emb2, attention_mask=full_mask, position_ids=pos2, past_key_values=past, use_cache=True
        )
        q0 = out2.last_hidden_state[:, -1, :]
        next_pos = torch.tensor([lens1[i] + gap + lens2[i] for i in range(B)], dtype=torch.long)
        return _batched_greedy_decode_server(server, q0, out2.past_key_values, full_mask, next_pos, eos_id, max_new_tokens)
    else:
        raise ValueError(arm)


@torch.no_grad()
def run_part3_turn2_replay_bonus(
    server: MergedCtxServer,
    r_by_mode: dict[str, torch.Tensor],
    tok,
    st_data: dict,
    fr_model: dict,
    eos_id: int,
    device: torch.device,
    n_prompts: int = 5,
    max_new_tokens: int = 64,
) -> dict:
    """Descriptive bonus diagnostic: Merged Turn-2 KV-cache replay timing & regression check (n=30)."""
    print(f"\n[PART 3 — BONUS] Merged Turn-2 KV-Cache Replay Speed (n={n_prompts * len(STEERING_MODES)} episodes) ...")
    server.eval()
    t0 = time.time()
    emb_layer = server.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    arms = ("resident", "gap_replay", "compact_replay")

    test_prompts = st_data["test_prompts"]
    t1_ids_list = [tok.encode(test_prompts[i]["prompt"], add_special_tokens=False)[-128:] for i in range(n_prompts)]
    t2_ids_list = [tok.encode(test_prompts[50 + i]["prompt"], add_special_tokens=False)[-128:] for i in range(n_prompts)]
    sep_ids = tok.encode("\n\n", add_special_tokens=False)

    e_t1_list = [emb_layer(torch.tensor(ids, dtype=torch.long, device=device)) for ids in t1_ids_list]
    e_sep_t2_list = [emb_layer(torch.tensor(sep_ids + ids, dtype=torch.long, device=device)) for ids in t2_ids_list]

    # Step 1: Generate Turn-1 once per (mode, prompt) on merged trunk
    t1_gen_by_mode: dict[str, list[list[int]]] = {}
    t1_pass_by_mode: dict[str, float] = {}
    for mode in STEERING_MODES:
        r_list = [r_by_mode[mode][i % 4] for i in range(n_prompts)]
        t1_gens = server.generate_batch_with_reinjection(
            t1_ids_list, r_list, eos_id, device, max_new_tokens=max_new_tokens, batch_size=n_prompts
        )
        t1_gen_by_mode[mode] = t1_gens
        t1_pass_by_mode[mode] = float(np.mean([
            bool(verify_mode(mode, tok.decode(g, skip_special_tokens=True), fr_model)) for g in t1_gens
        ]))

    # Warm up Batch-1 replay path (6 episodes)
    for wi in range(6):
        wm = STEERING_MODES[wi]
        g_w = t1_gen_by_mode[wm][0]
        e_g_w = emb_layer(torch.tensor(g_w, dtype=torch.long, device=device)) if g_w else torch.empty((0, server.d), dtype=w_dtype, device=device)
        p1_w = torch.cat([e_t1_list[0], r_by_mode[wm][0].to(w_dtype).unsqueeze(0), e_g_w], dim=0).unsqueeze(0)
        _ = server.base.model(inputs_embeds=p1_w, use_cache=True)
    torch.cuda.synchronize(device)

    # Step 2: Exact Batch-1 State-Update + Turn-2 Prefill timing & step-0 <EOS> shift (n=30)
    b1 = {arm: {"eos_rank": [], "s2_eos_delta": [], "state_update_ms": [], "t2_prefill_ms": []} for arm in arms}
    for mode in STEERING_MODES:
        for pi in range(n_prompts):
            e_p = e_t1_list[pi]
            e_r = r_by_mode[mode][pi % 4].to(w_dtype).unsqueeze(0)
            g_ids = t1_gen_by_mode[mode][pi]
            e_g = emb_layer(torch.tensor(g_ids, dtype=torch.long, device=device)) if g_ids else torch.empty((0, server.d), dtype=w_dtype, device=device)
            e_t2 = e_sep_t2_list[pi]

            L_p, L_g, L_2 = int(e_p.shape[0]), int(e_g.shape[0]), int(e_t2.shape[0])
            L_1 = L_p + 1 + L_g

            seq_t1 = torch.cat([e_p, e_r, e_g], dim=0).unsqueeze(0)
            pos_t1 = torch.arange(L_1, dtype=torch.long, device=device).unsqueeze(0)
            mask_t1 = torch.ones((1, L_1), dtype=torch.long, device=device)
            past_base = server.base.model(inputs_embeds=seq_t1, attention_mask=mask_t1, position_ids=pos_t1, use_cache=True).past_key_values
            caches = {a: _clone_cache(past_base) for a in arms}
            e_t2_b = e_t2.unsqueeze(0)
            e_g_b = e_g.unsqueeze(0)
            pos_t2_orig = torch.arange(L_1, L_1 + L_2, dtype=torch.long, device=device).unsqueeze(0)
            pos_t2_cmp = torch.arange(L_p + L_g, L_p + L_g + L_2, dtype=torch.long, device=device).unsqueeze(0)

            step0 = {}
            for arm in arms:
                past_a = caches[arm]
                torch.cuda.synchronize(device)
                t_su0 = time.perf_counter()
                if arm == "resident":
                    mask_in = torch.ones((1, L_1 + L_2), dtype=torch.long, device=device)
                    pos_in = pos_t2_orig
                elif arm == "gap_replay":
                    past_a.crop(-(1 + L_g))
                    if L_g > 0:
                        pos_g = torch.arange(L_p + 1, L_p + 1 + L_g, dtype=torch.long, device=device).unsqueeze(0)
                        mask_g = torch.ones((1, L_p + L_g), dtype=torch.long, device=device)
                        past_a = server.base.model(
                            inputs_embeds=e_g_b, attention_mask=mask_g, position_ids=pos_g,
                            past_key_values=past_a, use_cache=True,
                        ).past_key_values
                    mask_in = torch.ones((1, L_p + L_g + L_2), dtype=torch.long, device=device)
                    pos_in = pos_t2_orig
                elif arm == "compact_replay":
                    past_a.crop(-(1 + L_g))
                    if L_g > 0:
                        pos_g = torch.arange(L_p, L_p + L_g, dtype=torch.long, device=device).unsqueeze(0)
                        mask_g = torch.ones((1, L_p + L_g), dtype=torch.long, device=device)
                        past_a = server.base.model(
                            inputs_embeds=e_g_b, attention_mask=mask_g, position_ids=pos_g,
                            past_key_values=past_a, use_cache=True,
                        ).past_key_values
                    mask_in = torch.ones((1, L_p + L_g + L_2), dtype=torch.long, device=device)
                    pos_in = pos_t2_cmp
                torch.cuda.synchronize(device)
                su_ms = 0.0 if arm == "resident" else (time.perf_counter() - t_su0) * 1000.0

                torch.cuda.synchronize(device)
                t_pf0 = time.perf_counter()
                q0 = server.base.model(
                    inputs_embeds=e_t2_b, attention_mask=mask_in, position_ids=pos_in,
                    past_key_values=past_a, use_cache=True,
                ).last_hidden_state[:, -1, :]
                torch.cuda.synchronize(device)
                pf_ms = (time.perf_counter() - t_pf0) * 1000.0

                lg0 = F.linear(q0, server.w_vocab).float()[0]
                b0 = float(server.context_bias(q0).float().item())
                eos_s2 = float(lg0[eos_id].item()) + b0
                eos_rank = 1 + int((lg0 > lg0[eos_id]).sum().item())
                step0[arm] = {"eos_s2": eos_s2, "eos_rank": eos_rank, "su_ms": su_ms, "pf_ms": pf_ms}

            ref_s2 = step0["resident"]["eos_s2"]
            for arm in arms:
                b1[arm]["eos_rank"].append(step0[arm]["eos_rank"])
                b1[arm]["s2_eos_delta"].append(step0[arm]["eos_s2"] - ref_s2)
                b1[arm]["state_update_ms"].append(step0[arm]["su_ms"])
                b1[arm]["t2_prefill_ms"].append(step0[arm]["pf_ms"])

    # Step 3: Turn-2 Rollout Empty-<EOS> & Mode-Bleed Check (all 30 episodes)
    roll = {arm: {"empty": [], "bleed": [], "lens": []} for arm in arms}
    for mode in STEERING_MODES:
        r_list = [r_by_mode[mode][i % 4] for i in range(n_prompts)]
        e_t1g_list = [
            emb_layer(torch.tensor(g, dtype=torch.long, device=device)) if g else torch.empty((0, server.d), dtype=w_dtype, device=device)
            for g in t1_gen_by_mode[mode]
        ]
        for arm in arms:
            gens = _run_batched_arm_turn2_merged(
                server, arm, e_t1_list, r_list, e_t1g_list, e_sep_t2_list, eos_id, device, max_new_tokens=max_new_tokens
            )
            txts = [tok.decode(g, skip_special_tokens=True) for g in gens]
            roll[arm]["empty"].extend([(len(g) == 0) or (len(t.strip()) == 0) for g, t in zip(gens, txts)])
            roll[arm]["bleed"].extend([bool(verify_mode(mode, t, fr_model)) for t in txts])
            roll[arm]["lens"].extend([len(g) for g in gens])

    ref_a2 = REF_UNMERGED_BCCA555["audit2_turn2_replay"]
    arms_out = {}
    for arm in arms:
        su_st = _ms_stats(b1[arm]["state_update_ms"])
        pf_st = _ms_stats(b1[arm]["t2_prefill_ms"])
        unm_ref_su = ref_a2.get(f"{arm}_state_upd_ms")
        speedup_su = round(unm_ref_su / max(su_st["mean"], 1e-6), 2) if (unm_ref_su and su_st["mean"] > 0) else None
        arms_out[arm] = {
            "n": len(roll[arm]["empty"]),
            "eos_rank_median": float(np.median(b1[arm]["eos_rank"])),
            "s2_eos_logit_delta_vs_res": round(float(np.mean(b1[arm]["s2_eos_delta"])), 4),
            "empty_eos_rate": round(float(np.mean(roll[arm]["empty"])), 4),
            "empty_eos_count": int(sum(roll[arm]["empty"])),
            "mode_bleed_rate": round(float(np.mean(roll[arm]["bleed"])), 4),
            "mode_bleed_count": int(sum(roll[arm]["bleed"])),
            "mean_len_tok": round(float(np.mean(roll[arm]["lens"])), 2),
            "state_update_ms": su_st,
            "t2_prefill_ms": pf_st,
            "state_update_speedup_vs_audit2_unmerged": speedup_su,
        }
        sp_str = f" ({speedup_su:.2f}x vs unmerged)" if speedup_su else ""
        print(
            f"  {arm:15s}: state_upd={su_st['mean']:5.2f}ms (p50={su_st['p50']:5.2f}ms){sp_str} | "
            f"t2_prefill={pf_st['mean']:5.2f}ms | empty={arms_out[arm]['empty_eos_count']:2d}/30 ({arms_out[arm]['empty_eos_rate']*100:5.2f}%) | "
            f"bleed={arms_out[arm]['mode_bleed_count']:2d}/30 ({arms_out[arm]['mode_bleed_rate']*100:5.2f}%) | "
            f"EOS_med={arms_out[arm]['eos_rank_median']:5.1f} (dS2={arms_out[arm]['s2_eos_logit_delta_vs_res']:+.3f})"
        )

    return {
        "n_prompts_per_mode": n_prompts,
        "n_episodes_per_arm": n_prompts * len(STEERING_MODES),
        "max_new_tokens": max_new_tokens,
        "t1_target_pass_rate_by_mode": {k: round(v, 4) for k, v in t1_pass_by_mode.items()},
        "arms": arms_out,
        "reference_audit2_unmerged": ref_a2,
        "seconds": round(time.time() - t0, 1),
    }


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="experiments/12f_v1_1_fixes/runs/unified_12f_v5_fork2/model.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    git_info = check_clean_git()
    t0 = time.time()
    device = torch.device(args.device)
    print(f"=== PRE-REGISTERED MERGED ctx-LoRA PARITY & LATENCY: unified_12f_v5_fork2 [git_sha={git_info['git_sha_short']} clean=True] ===")

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    eos_id = int(tok.eos_token_id)
    gl_data = json.loads((EXP12A_DIR / "data" / "glaive_splits_aligned.json").read_text(encoding="utf-8"))
    st_data = json.loads((EXP12A_DIR / "data" / "steering_splits.json").read_text(encoding="utf-8"))
    fr_model = json.loads((EXP12A_DIR / "data" / "fr_verifier.json").read_text(encoding="utf-8"))

    # Load unmerged DualLoRALinear checkpoint
    unmerged = UnifiedLoopS2LM(
        model_id=MODEL_ID,
        opt_split_layer=18,
        ctx_lora_r=16,
        ctx_lora_alpha=32.0,
        opt_lora_r=8,
        opt_lora_alpha=16.0,
        lora_dropout=0.05,
        head_dropout=0.10,
        opt_grad_ckpt=False,
        device=device,
    )
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    unmerged.load_trainable_state_dict(ck["trainable_state"])
    unmerged.eval()
    ckpt_meta = {
        "ckpt": args.ckpt,
        "train_git_sha": ck.get("git_info", {}).get("git_sha", "unknown"),
        "train_seed": int(ck.get("args", {}).get("seed", 0)),
        "learned_scalars": ck.get("learned_scalars", {}),
    }
    del ck

    # Build isolated opt-fused E_opt encoder and pure ctx-merged serving trunk
    print("\n[BUILD] Constructing FP32-then-BF16 FusedOptEncoder (layers 18..23) & MergedCtxServer (layers 0..23) ...")
    opt_fused = FusedOptEncoder(unmerged, MODEL_ID, device)
    ctx_merged = MergedCtxServer(unmerged, MODEL_ID, device)
    print(
        f"  FusedOptEncoder: {opt_fused.merge_meta}\n"
        f"  MergedCtxServer: {ctx_merged.merge_meta}"
    )

    # Exact Audit 3 250-turn dataset (seed=2026)
    pack = build_audit3_turns(gl_data, tok, device, n_warmup=50, n_timed=200)

    # Part 1: Numerical & Isolation Parity (E_opt n=80 + Context Trunk n=32)
    parity_res, all_vecs_optfused = run_part1_parity(
        unmerged, opt_fused, ctx_merged, pack, eos_id, device, n_warmup=50, n_parity_prompts=32
    )

    # Precompute Part 3 steering R_in vectors from clean opt_fused BEFORE releasing opt_fused
    r_by_mode: dict[str, torch.Tensor] = {}
    for mode in STEERING_MODES:
        d_ids = [tok.encode(d, add_special_tokens=False)[:64] for d in st_data["desc_eval"][mode]]
        r_by_mode[mode] = ctx_merged.reinject_vec(opt_fused.encode_option_texts_ids(d_ids, eos_id, device)).detach()

    # Stage 1 (a): Unmerged DualLoRALinear E_opt reference timing
    print("\n[STAGE 1] Cold Option Encoding Timing (Unmerged Reference vs Opt-Fused, 50 warmup + 200 timed) ...")
    stage1_unmerged = time_stage1_cold_encoding(unmerged, pack, eos_id, device, label="unmerged", n_warmup=50, n_timed=200)

    # Release unmerged -> measure DUAL-RESIDENT VRAM (opt_fused + ctx_merged + E_opt bank)
    del unmerged
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    dual_resident_static_mb = torch.cuda.memory_allocated(device) / (1024.0 * 1024.0)

    # Stage 1 (b): Opt-fused plain-nn.Linear E_opt timing (under dual-resident memory footprint)
    stage1_optfused = time_stage1_cold_encoding(opt_fused, pack, eos_id, device, label="opt_fused", n_warmup=50, n_timed=200)
    # Touch 1 warm ctx pass while both trunks are loaded so dual_resident_peak reflects active dual-resident usage
    _ = ctx_merged.base.model(input_ids=pack["turns_by_M"][16][0]["ids_t"], use_cache=True)
    torch.cuda.synchronize(device)
    dual_resident_peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    print(
        f"  Dual-resident VRAM (ctx_merged + opt_fused + E_opt bank): "
        f"static={dual_resident_static_mb:.1f} MiB, peak={dual_resident_peak_mb:.1f} MiB"
    )

    # Release opt_fused -> PURE SERVING-ONLY STATE (ctx_merged + b_head + b_opt + R_in + E_opt bank)
    del opt_fused
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    serving_only_static_mb = torch.cuda.memory_allocated(device) / (1024.0 * 1024.0)
    print(f"  Serving-only resident VRAM (opt_fused released): static={serving_only_static_mb:.1f} MiB")

    # Part 2: Warm Batch-1 Latency & 200-Turn Quality on Serving-Only Merged Trunk
    part2_res = run_part2_serving_latency(
        ctx_merged, all_vecs_optfused, pack, tok, eos_id, device,
        n_warmup=50, n_timed=200, max_new_tokens=128,
    )
    serving_only_peak_mb = max(
        part2_res["by_M"]["16"]["serving_only_peak_vram_mb"],
        part2_res["by_M"]["80"]["serving_only_peak_vram_mb"],
    )

    # Attach Stage 1 cold encoding + derived cold totals into Part 2 summary cleanly
    for M_str in ("16", "80"):
        m_block = part2_res["by_M"][M_str]
        s1_u = stage1_unmerged[M_str]
        s1_f = stage1_optfused[M_str]
        m_block["stage1_cold_option_encoding_unmerged_ms"] = s1_u
        m_block["stage1_cold_option_encoding_optfused_ms"] = s1_f
        m_block["speedups"]["stage1_optfused_vs_unmerged_ref"] = round(s1_u["mean"] / max(s1_f["mean"], 1e-6), 2)
        m_block["speedups"]["stage1_optfused_vs_bcca555"] = round(REF_UNMERGED_BCCA555[M_str]["cold_enc_ms"] / max(s1_f["mean"], 1e-6), 2)
        m_block["derived_totals_ms"]["cold_optfused_decision_only_mean"] = round(
            s1_f["mean"] + m_block["stage2_warm_prefill_and_routing_ms"]["mean"], 3
        )
        m_block["derived_totals_ms"]["cold_optfused_decision_plus_hydration_mean"] = round(
            s1_f["mean"] + m_block["derived_totals_ms"]["warm_decision_plus_hydration"]["mean"], 3
        )
        m_block["derived_totals_ms"]["cold_optfused_full_end_to_end_mean"] = round(
            s1_f["mean"] + m_block["derived_totals_ms"]["warm_full_end_to_end"]["mean"], 3
        )

    # Part 3: Descriptive Bonus Diagnostic — Merged Turn-2 KV-Cache Replay Speed (n=30)
    part3_res = run_part3_turn2_replay_bonus(
        ctx_merged, r_by_mode, tok, st_data, fr_model, eos_id, device, n_prompts=5, max_new_tokens=64
    )

    # ==========================================================================
    # PRE-REGISTERED GATE 1 & GATE 2 VERDICTS (NEVER ALTER THRESHOLDS)
    # ==========================================================================
    e80 = parity_res["e_opt_isolation_n80"]
    s2p = parity_res["ctx_trunk_parity_n32"]["stage2_prefill"]
    s3p = parity_res["ctx_trunk_parity_n32"]["stage3_post_hydration"]

    qual_checks = {}
    all_qual_ok = True
    for M_str in ("16", "80"):
        q_now = part2_res["by_M"][M_str]["quality_check_on_200_turns"]
        q_ref = REF_UNMERGED_BCCA555[M_str]["quality"]
        for metric in ("top1_acc", "valid_json_no_dup", "top1_and_T_sub_C", "top1_and_exact_keys"):
            ok = abs(q_now[metric] - q_ref[metric]) <= (0.005 + 1e-9)
            qual_checks[f"M{M_str}_{metric}_within_0.5pp"] = ok
            all_qual_ok = all_qual_ok and ok

    gate1_details = {
        "e_opt_cos_mean_ge_0.9999": e80["cos_mean"] >= 0.9999,
        "e_opt_cos_min_ge_0.9995": e80["cos_min"] >= 0.9995,
        "ctx_stage2_q_t_cos_mean_ge_0.9999": s2p["q_t_cos_mean"] >= 0.9999,
        "ctx_stage3_q_t_cos_mean_ge_0.9999": s3p["q_t_cos_mean"] >= 0.9999,
        "ctx_stage2_s2_logit_cos_mean_ge_0.9999": s2p["s2_vocab_logit_cos_mean"] >= 0.9999,
        "ctx_stage3_s2_logit_cos_mean_ge_0.9999": s3p["s2_vocab_logit_cos_mean"] >= 0.9999,
        "ctx_m16_score_max_diff_le_0.05": s2p["m16_score_max_abs_diff"] <= 0.05,
        "ctx_m16_top1_agree_32_of_32": s2p["m16_top1_agree"] == 32,
        "ctx_first_tok_agree_32_of_32": s3p["greedy_first_tok_agree"] == 32,
        "quality_200turn_all_within_0.5pp": all_qual_ok,
        "quality_200turn_per_metric": qual_checks,
    }
    gate1_pass = all(
        v for k, v in gate1_details.items() if k != "quality_200turn_per_metric"
    )

    m16_wdh = part2_res["by_M"]["16"]["derived_totals_ms"]["warm_decision_plus_hydration"]["mean"]
    m80_wdh = part2_res["by_M"]["80"]["derived_totals_ms"]["warm_decision_plus_hydration"]["mean"]
    m16_mpt = part2_res["by_M"]["16"]["ms_per_generated_token"]
    m80_mpt = part2_res["by_M"]["80"]["ms_per_generated_token"]
    m16_e2e = part2_res["by_M"]["16"]["derived_totals_ms"]["warm_full_end_to_end"]["mean"]

    gate2_details = {
        "m16_warm_dec_plus_hyd_ms": m16_wdh,
        "m16_warm_dec_plus_hyd_le_60ms": m16_wdh <= 60.0,
        "m80_warm_dec_plus_hyd_ms": m80_wdh,
        "m80_warm_dec_plus_hyd_le_65ms": m80_wdh <= 65.0,
        "m16_stage4a_ms_per_tok": m16_mpt,
        "m80_stage4a_ms_per_tok": m80_mpt,
        "stage4a_ms_per_tok_le_25ms": (m16_mpt <= 25.0) and (m80_mpt <= 25.0),
        "m16_warm_e2e_ms": m16_e2e,
        "m16_warm_e2e_le_600ms": m16_e2e <= 600.0,
    }
    gate2_pass = bool(
        gate2_details["m16_warm_dec_plus_hyd_le_60ms"]
        and gate2_details["m80_warm_dec_plus_hyd_le_65ms"]
        and gate2_details["stage4a_ms_per_tok_le_25ms"]
        and gate2_details["m16_warm_e2e_le_600ms"]
    )

    out = {
        **git_info,
        "ckpt_meta": ckpt_meta,
        "seeds": SEEDS,
        "vram_mb": {
            "dual_resident_static_mb": round(dual_resident_static_mb, 1),
            "dual_resident_peak_mb": round(dual_resident_peak_mb, 1),
            "serving_only_static_mb": round(serving_only_static_mb, 1),
            "serving_only_peak_mb": round(serving_only_peak_mb, 1),
            "unmerged_bcca555_peak_mb": REF_UNMERGED_BCCA555["16"]["peak_vram_mb"],
        },
        "part1_parity": parity_res,
        "part2_latency": part2_res,
        "part3_turn2_replay_bonus": part3_res,
        "references": {
            "unmerged_bcca555": REF_UNMERGED_BCCA555,
            "plora_12e_h2": REF_12E_H2_PLORA,
        },
        "gates": {
            "Gate1_parity": gate1_pass,
            "Gate2_sec8_merged_latency": gate2_pass,
            "all_2_pass": bool(gate1_pass and gate2_pass),
            "details": {"Gate1": gate1_details, "Gate2": gate2_details},
        },
        "total_seconds": round(time.time() - t0, 1),
    }

    write_json("eval_12f_v5_merged_ctx_latency.json", out)

    print("\n" + "=" * 96)
    print(f"SUMMARY — 2 PRE-REGISTERED GATES [git_sha={git_info['git_sha_short']}, {out['total_seconds']}s]")
    print("=" * 96)
    print(f"  Gate1_parity               : {'PASS' if gate1_pass else 'FAIL'}")
    print(f"  Gate2_sec8_merged_latency  : {'PASS' if gate2_pass else 'FAIL'}")
    print(f"  ALL_2_PASS                 : {bool(gate1_pass and gate2_pass)}")
    print(
        f"  VRAM (MiB)                 : serving-only peak={serving_only_peak_mb:.1f} (static={serving_only_static_mb:.1f}) | "
        f"dual-resident peak={dual_resident_peak_mb:.1f} (static={dual_resident_static_mb:.1f}) | "
        f"unmerged bcca555={REF_UNMERGED_BCCA555['16']['peak_vram_mb']:.1f}"
    )


if __name__ == "__main__":
    main()
