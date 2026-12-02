#!/usr/bin/env python3
"""Pre-registered Experiment 13b_quant_check:
Post-Training Quantization Survival & Closed-Form S2 b(q_t) Ridge Recalibration Probe
on v2_13a_multiturn_l2/model.pt (07395b2).

Eval-only (zero training, zero external quantization wheel dependencies).
Strictly asserts `git status --porcelain == ""` at startup, stamps git_sha + RNG seeds into
experiments/13a_v2_multiturn_l2/results/eval_13b_quant_check.json, and enforces ZERO test fitting:
  - Closed-form exact-S2-root ridge recalibration of b(q_t) (897 params) uses strictly a balanced
    2,048-position calibration slice from p1_multi_qwen25.npz TRAIN chunks (512/domain x 4 domains).
  - Scalar refit of (tau_tool*, tau_steer*, delta_done*) uses strictly dev splits.

Quantization Arms (simulated from exact FP32-fused ctx weights -> dequantized BF16 on 168 trunk Linears;
precomputed clean BF16 E_opt vectors; embed_tokens, R_in, and b(q_t) kept BF16/FP32):
  1. bf16_ref      : Unquantized FP32-fused BF16 MergedCtxServer + BF16 W_vocab.
  2. fp8_e4m3      : Per-output-channel absmax FP8 (float8_e4m3fn) on 168 trunk Linears; BF16 W_vocab.
  3. nf4_g64       : QLoRA 16-level NF4 codebook, group-64 absmax on 168 trunk Linears; BF16 W_vocab (raw & +recal).
  4. int4_g128     : Symmetric 4-bit RTN [-7, 7], group-128 absmax on 168 trunk Linears; BF16 W_vocab (raw & +recal).
  5. int4_g128_lm8 : int4_g128 trunk + untied symmetric per-output-channel INT8 [-127, 127] on W_vocab (raw & +recal).

Pre-registered 2-Gate Suite:
  - Gate 1 (FP8 Zero-Recal Survival on fp8_e4m3 raw):
    WT103 & TS NLL <= 1.01x bf16_ref, E[sum p] in [0.97, 1.03], Ban AUROC >= 0.95;
    Sec 2 == 12/12; Unseen Tools (n=50) Arm-a T<=C/val == 100%, exact within <= 2.0 pp of bf16_ref;
    resident T2 Steering (n=60) empty <= 2.0% & bleed <= 2.0%;
    resident T2 Tool-Return (n=50, valid T1) empty <= 2.0%, re-fire <= 5.0%, grounding >= 90.0%.
  - Gate 2 (4-Bit Survival with 5-Second Ridge Recalibration on nf4_g64 + recal):
    E[sum p] in [0.97, 1.03] on WT103 & TS, Ban AUROC >= 0.94 on both, WT103 NLL <= 1.08x bf16_ref;
    Sec 2 >= 11/12; Unseen Tools (n=50) Arm-a T<=C/val == 100%, exact within <= 8.0 pp of bf16_ref;
    resident T2 Steering (n=60) empty <= 3.5% & bleed <= 3.5%;
    resident T2 Tool-Return (n=50, valid T1) empty <= 3.5%, re-fire <= 5.0%, grounding >= 85.0%.
"""
import argparse
import contextlib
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
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EXP11B_DIR = REPO_ROOT / "experiments" / "11b_pretrained_s2"
EXP12A_DIR = REPO_ROOT / "experiments" / "12a_unified_loop"
EXP12C_DIR = REPO_ROOT / "experiments" / "12c_hardening"
EXP12F_DIR = REPO_ROOT / "experiments" / "12f_v1_1_fixes"
RESULTS_DIR = HERE / "results"
MT_DATA_PATH = HERE / "data" / "glaive_multiturn_aligned.json"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXP12F_DIR))

from common import MODEL_ID, print  # noqa: E402
from diag_alignment import KEY_SWAP_PAIRS, key_f1  # noqa: E402
import eval_12f_v5_merged_ctx_latency as m3a  # noqa: E402
import eval_12f_v5_full_audit as fa5  # noqa: E402
import eval_12f_v5_dev_cal as dc5  # noqa: E402
import eval_12f_v5_sec468_closure as s468  # noqa: E402
import eval_12f_v6_level2 as e12v6  # noqa: E402
import eval_13a_v2_multiturn_l2 as e13a  # noqa: E402
import prep_multiturn_data as pmd  # noqa: E402
import train_13a_v2_multiturn_l2 as t13a  # noqa: E402

UnifiedLoopS2LM = m3a.UnifiedLoopS2LM
DualLoRALinear = m3a.DualLoRALinear
LORA_TARGETS = m3a.LORA_TARGETS
FusedOptEncoder = m3a.FusedOptEncoder
MergedCtxServer = m3a.MergedCtxServer

STEERING_MODES = fa5.STEERING_MODES
verify_mode = fa5.verify_mode
parse_tool_json = fa5.parse_tool_json
parse_strict_json_object = fa5.parse_strict_json_object
KEY_SWAP_PARAPHRASES = fa5.KEY_SWAP_PARAPHRASES
DONE_OPT_TEXT = t13a.DONE_OPT_TEXT
param_opt_text = t13a.param_opt_text
key_prefix_ids = t13a.key_prefix_ids
decode_level2_kv_ext = t13a.decode_level2_kv_ext
encode_tool_response_block_ids = t13a.encode_tool_response_block_ids
check_payload_grounding = pmd.check_payload_grounding

SEEDS = {
    "recal_p1_slice": 1337,
    "recal_ridge_split": 1338,
    "dev_tau_tool": 1111,
    "dev_tau_steer": 2127,
    "dev_delta_done": 2026,
    "m1_wt103_ban": 2026,
    "m1_ood1_ban": 2027,
    "m1_wt103_fixed_menus": 7777,
    "test_routing": 12345,
    "tier_b_unseen_tools": 2228,
    "tier_b_m3_steer": 2026,
    "tier_b_gate5_tool_mt": 2026,
}

# Exact QLoRA 16-level NormalFloat4 (NF4) lookup table (Dettmers et al., 2023)
NF4_CODEBOOK = torch.tensor(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ],
    dtype=torch.float32,
)

# Frozen 13a dev-calibrated reference scalars (from eval_13a_v2_multiturn_l2.json, git_sha=7b302d7)
FROZEN_13A_SCALARS = {
    "tau_tool_star": -4.30,
    "tau_steer_star": -4.45,
    "delta_done_star": -3.45,
}


def check_clean_git() -> dict:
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


def write_13b_json(filename: str, payload: dict) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / filename
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out_path


# ==============================================================================
# DETERMINISTIC PURE-PYTORCH SIMULATED WEIGHT QUANTIZERS (ZERO EXTERNAL WHEELS)
# ==============================================================================

@torch.no_grad()
def quantize_fp8_e4m3_per_channel(w_fp32: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Per-output-channel absmax-scaled FP8 (E4M3FN) round-trip -> BF16."""
    assert w_fp32.ndim == 2
    assert hasattr(torch, "float8_e4m3fn"), "torch.float8_e4m3fn unavailable"
    fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)  # 448.0
    scale = w_fp32.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / fp8_max
    w_scaled = (w_fp32 / scale).clamp(-fp8_max, fp8_max)
    w_q_fp8 = w_scaled.to(torch.float8_e4m3fn)
    w_deq = (w_q_fp8.float() * scale).to(torch.bfloat16)
    err = (w_deq.float() - w_fp32).abs()
    rel_rmse = float((w_deq.float() - w_fp32).pow(2).mean().sqrt().item() / (w_fp32.pow(2).mean().sqrt().item() + 1e-12))
    return w_deq, {"max_abs_err": float(err.max().item()), "rel_rmse": rel_rmse, "fp8_max": fp8_max}


@torch.no_grad()
def quantize_nf4_group(w_fp32: torch.Tensor, group_size: int = 64) -> tuple[torch.Tensor, dict]:
    """QLoRA 16-level NormalFloat4 quantization with group absmax scaling along input dim -> BF16."""
    assert w_fp32.ndim == 2
    out_f, in_f = w_fp32.shape
    assert in_f % group_size == 0, f"in_features={in_f} not divisible by group_size={group_size}"
    cb = NF4_CODEBOOK.to(device=w_fp32.device, dtype=torch.float32)  # (16,)
    wg = w_fp32.view(out_f, in_f // group_size, group_size)
    scale = wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    wn = (wg / scale).clamp(-1.0, 1.0)
    # Exact nearest-neighbor mapping onto the 16 NF4 levels using exact midpoints
    mids = 0.5 * (cb[:-1] + cb[1:])  # (15,) sorted strictly increasing
    idx = torch.bucketize(wn, mids)  # integers in [0, 15]
    assert int(idx.min().item()) >= 0 and int(idx.max().item()) <= 15
    w_deq = (cb[idx] * scale).view(out_f, in_f).to(torch.bfloat16)
    err = (w_deq.float() - w_fp32).abs()
    rel_rmse = float((w_deq.float() - w_fp32).pow(2).mean().sqrt().item() / (w_fp32.pow(2).mean().sqrt().item() + 1e-12))
    return w_deq, {
        "max_abs_err": float(err.max().item()),
        "rel_rmse": rel_rmse,
        "min_idx": int(idx.min().item()),
        "max_idx": int(idx.max().item()),
        "n_levels_max": 16,
    }


@torch.no_grad()
def quantize_int4_sym_group(w_fp32: torch.Tensor, group_size: int = 128) -> tuple[torch.Tensor, dict]:
    """Symmetric 4-bit RTN ([-7, 7], 15 levels) with group absmax scaling along input dim -> BF16."""
    assert w_fp32.ndim == 2
    out_f, in_f = w_fp32.shape
    assert in_f % group_size == 0, f"in_features={in_f} not divisible by group_size={group_size}"
    wg = w_fp32.view(out_f, in_f // group_size, group_size)
    scale = wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 7.0
    q_int = torch.round(wg / scale).clamp(-7.0, 7.0)
    assert float(q_int.min().item()) >= -7.0 and float(q_int.max().item()) <= 7.0
    w_deq = (q_int * scale).view(out_f, in_f).to(torch.bfloat16)
    err = (w_deq.float() - w_fp32).abs()
    rel_rmse = float((w_deq.float() - w_fp32).pow(2).mean().sqrt().item() / (w_fp32.pow(2).mean().sqrt().item() + 1e-12))
    return w_deq, {
        "max_abs_err": float(err.max().item()),
        "rel_rmse": rel_rmse,
        "q_min": int(q_int.min().item()),
        "q_max": int(q_int.max().item()),
        "n_levels_max": 15,
    }


@torch.no_grad()
def quantize_int8_sym_per_channel(w_fp32: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Symmetric per-output-channel INT8 ([-127, 127], <=255 levels) for W_vocab -> BF16."""
    assert w_fp32.ndim == 2
    scale = w_fp32.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
    q_int = torch.round(w_fp32 / scale).clamp(-127.0, 127.0)
    assert float(q_int.min().item()) >= -127.0 and float(q_int.max().item()) <= 127.0
    w_deq = (q_int * scale).to(torch.bfloat16)
    err = (w_deq.float() - w_fp32).abs()
    rel_rmse = float((w_deq.float() - w_fp32).pow(2).mean().sqrt().item() / (w_fp32.pow(2).mean().sqrt().item() + 1e-12))
    return w_deq, {
        "max_abs_err": float(err.max().item()),
        "rel_rmse": rel_rmse,
        "q_min": int(q_int.min().item()),
        "q_max": int(q_int.max().item()),
        "n_levels_max": 255,
    }


def verify_quantizers_unit_test() -> dict:
    """Fast deterministic bit-grid self-test on a tiny dummy tensor (zero eval data access)."""
    g = torch.Generator().manual_seed(42)
    w = torch.randn((16, 256), generator=g, dtype=torch.float32)

    w_fp8, m_fp8 = quantize_fp8_e4m3_per_channel(w)
    assert w_fp8.dtype == torch.bfloat16 and m_fp8["rel_rmse"] > 0.0 and m_fp8["rel_rmse"] < 0.05

    w_nf4, m_nf4 = quantize_nf4_group(w, group_size=64)
    # Check every group of 64 has <= 16 unique values
    nf4_max_u = max(int(w_nf4[r, c : c + 64].unique().numel()) for r in range(16) for c in range(0, 256, 64))
    assert nf4_max_u <= 16 and m_nf4["rel_rmse"] > 0.01

    w_i4, m_i4 = quantize_int4_sym_group(w, group_size=128)
    i4_max_u = max(int(w_i4[r, c : c + 128].unique().numel()) for r in range(16) for c in range(0, 256, 128))
    assert i4_max_u <= 15 and m_i4["rel_rmse"] > 0.01

    w_i8, m_i8 = quantize_int8_sym_per_channel(w)
    i8_max_u = max(int(w_i8[r].unique().numel()) for r in range(16))
    assert i8_max_u <= 255 and m_i8["rel_rmse"] > 0.0 and m_i8["rel_rmse"] < 0.02

    return {
        "fp8_rel_rmse": round(m_fp8["rel_rmse"], 5),
        "nf4_g64_max_uniq_per_grp": nf4_max_u,
        "nf4_g64_rel_rmse": round(m_nf4["rel_rmse"], 5),
        "int4_g128_max_uniq_per_grp": i4_max_u,
        "int4_g128_rel_rmse": round(m_i4["rel_rmse"], 5),
        "int8_max_uniq_per_row": i8_max_u,
        "int8_rel_rmse": round(m_i8["rel_rmse"], 5),
    }


# ==============================================================================
# QUANTIZABLE MERGED-CTX SERVER WRAPPER (COMPATIBLE WITH M1/M3/GATE4/GATE5)
# ==============================================================================

@torch.no_grad()
def extract_master_fp32_ctx_weights(unmerged: UnifiedLoopS2LM) -> dict[tuple[int, str, str], torch.Tensor]:
    """Extract exact FP32-accumulated merged weights for all 168 ctx nn.Linear projections (stored on CPU)."""
    master: dict[tuple[int, str, str], torch.Tensor] = {}
    for layer_idx, u_layer in enumerate(unmerged.base.model.layers):
        for mod_name, u_mod in u_layer.named_modules():
            for child_name, u_child in list(u_mod.named_children()):
                if child_name in LORA_TARGETS and isinstance(u_child, DualLoRALinear):
                    w_base = u_child.base.weight.detach().float()
                    delta = (u_child.lora_B.detach().float() @ u_child.lora_A.detach().float()) * float(u_child.ctx_scaling)
                    master[(layer_idx, mod_name, child_name)] = (w_base + delta).cpu()
    assert len(master) == 168, f"Expected 168 fused ctx projections, got {len(master)}"
    return master


class QuantizableCtxServer(MergedCtxServer):
    """MergedCtxServer extended with clean adapter-free helpers & exact FP32-source in-place quantization."""

    def __init__(self, unmerged: UnifiedLoopS2LM, model_id: str, device: torch.device):
        super().__init__(unmerged, model_id, device)
        self.vocab_size = int(self.base.lm_head.weight.shape[0])
        self._orig_b_head_state = copy.deepcopy(self.b_head.state_dict())
        self._orig_embed_bf16 = self.base.model.embed_tokens.weight.detach().clone()
        self._orig_w_vocab_fp32_cpu = self.base.lm_head.weight.detach().float().cpu()
        # Untie lm_head from embed_tokens cleanly right away (exact copy) so INT8 W_vocab NEVER touches embed_tokens!
        self.base.lm_head.weight = nn.Parameter(
            self.base.lm_head.weight.detach().clone().to(device=device, dtype=torch.bfloat16),
            requires_grad=False,
        )
        assert self.base.lm_head.weight.data_ptr() != self.base.model.embed_tokens.weight.data_ptr()
        assert torch.equal(self.base.lm_head.weight, self.base.model.embed_tokens.weight)

    @contextlib.contextmanager
    def use_adapter_mode(self, mode: str):
        yield

    @torch.no_grad()
    def hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.base.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state

    @torch.no_grad()
    def menu_local_token_logits(self, q: torch.Tensor, menu_ids: torch.Tensor) -> torch.Tensor:
        w_m = self.w_vocab[menu_ids]
        dots = torch.einsum("bd,bkd->bk", q.float(), w_m.float())
        return dots + self.context_bias(q).float().unsqueeze(1)

    @torch.no_grad()
    def encode_prompt_last_q(self, prompt_ids_list: list[list[int]], eos_id: int, device: torch.device) -> torch.Tensor:
        B = len(prompt_ids_list)
        lens = [len(ids) for ids in prompt_ids_list]
        max_l = max(lens)
        ids_t = torch.full((B, max_l), eos_id, dtype=torch.long, device=device)
        mask_t = torch.zeros((B, max_l), dtype=torch.long, device=device)
        for i, ids in enumerate(prompt_ids_list):
            ids_t[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            mask_t[i, : len(ids)] = 1
        h = self.hidden(ids_t, attention_mask=mask_t)
        last_idx = torch.tensor([l - 1 for l in lens], dtype=torch.long, device=device)
        return h[torch.arange(B, device=device), last_idx]

    @torch.no_grad()
    def restore_orig_b_head(self):
        self.b_head.load_state_dict(self._orig_b_head_state)

    @torch.no_grad()
    def set_b_head_weights(self, w_b: torch.Tensor, b_0: float):
        self.b_head.weight.copy_(w_b.view(1, self.d).to(device=self.b_head.weight.device, dtype=torch.float32))
        self.b_head.bias.fill_(float(b_0))

    @torch.no_grad()
    def apply_quantization_arm(
        self,
        arm: str,
        master_fp32: dict[tuple[int, str, str], torch.Tensor],
        device: torch.device,
    ) -> dict:
        """Quantize exact FP32 master ctx weights -> dequantized BF16 in-place on all 168 trunk nn.Linear layers.

        embed_tokens, R_in, and b(q_t) remain pristine BF16/FP32. W_vocab is quantized ONLY on int4_g128_lm8.
        """
        assert arm in ("bf16_ref", "fp8_e4m3", "nf4_g64", "int4_g128", "int4_g128_lm8")
        self.restore_orig_b_head()

        rel_rmses = []
        max_errs = []
        n_applied = 0

        for layer_idx, layer in enumerate(self.base.model.layers):
            mods = dict(layer.named_modules())
            for mod_name, mod in mods.items():
                for child_name, child in list(mod.named_children()):
                    key = (layer_idx, mod_name, child_name)
                    if key not in master_fp32:
                        continue
                    assert type(child) is nn.Linear
                    w_fp32 = master_fp32[key].to(device=device, dtype=torch.float32)
                    if arm == "bf16_ref":
                        w_new = w_fp32.to(torch.bfloat16)
                        err = float((w_new.float() - w_fp32).abs().max().item())
                        rel = float((w_new.float() - w_fp32).pow(2).mean().sqrt().item() / (w_fp32.pow(2).mean().sqrt().item() + 1e-12))
                    elif arm == "fp8_e4m3":
                        w_new, st = quantize_fp8_e4m3_per_channel(w_fp32)
                        err, rel = st["max_abs_err"], st["rel_rmse"]
                    elif arm == "nf4_g64":
                        w_new, st = quantize_nf4_group(w_fp32, group_size=64)
                        err, rel = st["max_abs_err"], st["rel_rmse"]
                    elif arm in ("int4_g128", "int4_g128_lm8"):
                        w_new, st = quantize_int4_sym_group(w_fp32, group_size=128)
                        err, rel = st["max_abs_err"], st["rel_rmse"]
                    child.weight.copy_(w_new)
                    rel_rmses.append(rel)
                    max_errs.append(err)
                    n_applied += 1

        assert n_applied == 168, f"Expected 168 quantized trunk projections, got {n_applied}"

        # W_vocab handling (untied from embed_tokens!)
        w_v_fp32 = self._orig_w_vocab_fp32_cpu.to(device=device, dtype=torch.float32)
        if arm == "int4_g128_lm8":
            w_v_q, lm_st = quantize_int8_sym_per_channel(w_v_fp32)
            self.base.lm_head.weight.copy_(w_v_q)
            lm_rel_rmse = lm_st["rel_rmse"]
            lm_max_err = lm_st["max_abs_err"]
            assert lm_rel_rmse > 1e-4, "INT8 W_vocab quantization error unexpectedly 0!"
        else:
            self.base.lm_head.weight.copy_(w_v_fp32.to(torch.bfloat16))
            lm_rel_rmse = 0.0
            lm_max_err = 0.0

        # Strictly assert embed_tokens remained bitwise untouched!
        assert torch.equal(self.base.model.embed_tokens.weight, self._orig_embed_bf16), (
            "embed_tokens was contaminated during quantization!"
        )
        mean_rel = float(np.mean(rel_rmses))
        if arm != "bf16_ref":
            assert mean_rel > 0.005, f"Quantization error unexpectedly tiny on {arm}: {mean_rel}"

        return {
            "arm": arm,
            "n_trunk_linears_quantized": n_applied,
            "trunk_mean_rel_rmse": round(mean_rel, 5),
            "trunk_max_abs_err": round(float(max(max_errs)), 5),
            "w_vocab_quantized": arm == "int4_g128_lm8",
            "w_vocab_rel_rmse": round(lm_rel_rmse, 5),
            "w_vocab_max_abs_err": round(lm_max_err, 5),
            "embed_tokens_untouched": True,
        }

    @torch.no_grad()
    def generate_batch_with_reinjection_sump(
        self,
        prompt_ids_list: list[list[int]],
        reinj_vecs: list[torch.Tensor | None],
        eos_id: int,
        device: torch.device,
        max_new_tokens: int = 64,
        collect_sum_p_steps: int = 32,
        batch_size: int = 32,
    ) -> tuple[list[list[int]], list[float]]:
        """Left-padded batched greedy S2 rollout ALSO collecting post-R_in E[sum p] on steps 0..collect-1."""
        emb_layer = self.base.model.embed_tokens
        w_dtype = emb_layer.weight.dtype
        N = len(prompt_ids_list)
        all_gen: list[list[int]] = [[] for _ in range(N)]
        all_sum_p: list[float] = []

        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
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
            out = self.base.model(inputs_embeds=init_emb, attention_mask=attn_mask, position_ids=pos_ids, use_cache=True)
            past = out.past_key_values
            q = out.last_hidden_state[:, -1, :]

            for step in range(max_new_tokens):
                lg_raw = F.linear(q, self.w_vocab).float()
                if step < collect_sum_p_steps:
                    b_q = self.context_bias(q).float()
                    ps = torch.sigmoid(lg_raw + b_q.unsqueeze(1)).double().sum(dim=-1)
                    active = (~finished).cpu().tolist()
                    ps_list = ps.cpu().tolist()
                    for bi in range(B):
                        if active[bi]:
                            all_sum_p.append(float(ps_list[bi]))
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

        return all_gen, all_sum_p


# ==============================================================================
# FAST CLOSED-FORM EXACT-S2-ROOT RIDGE RECALIBRATION OF b(q_t) (897 PARAMS)
# ==============================================================================

@torch.no_grad()
def recalibrate_b_head_ridge(
    server: QuantizableCtxServer,
    cal_chunks: torch.Tensor,
    device: torch.device,
) -> dict:
    """Closed-form Newton-root + FP64 Ridge recalibration of b(q_t) on 2,048 p1_multi TRAIN positions.

    ZERO eval/test data access. Solves exact S2 root b_i* s.t. sum_v sigmoid(q_i . W_vocab_v + b_i*) == 1.0
    via 8 Newton iterations initialized at -logsumexp(z_i), asserts max residual < 1e-4, selects optimal
    ridge lambda on an internal 80/20 cal split via single SVD, refits on all 2,048 positions, and writes
    (w_b, b_0) into server.b_head.
    """
    t0 = time.perf_counter()
    server.eval()
    w = server.w_vocab

    # 1) Extract 2,048 quantized hidden states q_i^quant
    q_list = []
    for s in range(0, len(cal_chunks), 4):
        c = cal_chunks[s : s + 4].to(device=device, dtype=torch.long)
        x = c[:, :-1]  # (B, 256)
        h = server.hidden(x).reshape(-1, server.d)
        q_list.append(h)
    q_all = torch.cat(q_list, dim=0)  # (2048, 896) bf16
    N = int(q_all.shape[0])
    assert N == 2048, f"Expected 2048 cal positions, got {N}"

    # 2) Compute exact S2 roots b_i* via 8 Newton steps + track pre-recal E[sum p]
    b_star = torch.empty((N,), dtype=torch.float64, device=device)
    max_res = 0.0
    pre_sum_p_acc = 0.0
    for i in range(0, N, 64):
        j = min(N, i + 64)
        qc = q_all[i:j]
        z = F.linear(qc, w).float()  # (64, V)
        b_orig = server.context_bias(qc).float()
        pre_sum_p_acc += float(torch.sigmoid(z + b_orig.unsqueeze(1)).double().sum(dim=-1).sum().item())

        b = -torch.logsumexp(z, dim=-1)  # Exact upper-bound-safe initialization (sum_p <= 1.0)
        for _ in range(10):
            p = torch.sigmoid(z + b.unsqueeze(1))
            f_val = p.double().sum(dim=-1) - 1.0
            df_val = (p * (1.0 - p)).double().sum(dim=-1).clamp_min(1e-12)
            b = b - (f_val / df_val).clamp(-2.0, 2.0).float()
        final_res = float((torch.sigmoid(z + b.unsqueeze(1)).double().sum(dim=-1) - 1.0).abs().max().item())
        max_res = max(max_res, final_res)
        b_star[i:j] = b.double()

    assert max_res < 1e-4, f"Newton S2-root residual too large: {max_res:.3e}"
    pre_cal_sum_p = pre_sum_p_acc / N

    # 3) Closed-form FP64 ridge regression with internal 80/20 split lambda selection
    X = q_all.double().cpu().numpy()  # (2048, 896)
    y = b_star.cpu().numpy()  # (2048,)
    rng = np.random.default_rng(SEEDS["recal_ridge_split"])
    perm = rng.permutation(N)
    n_tr = int(round(0.80 * N))
    tr_idx, va_idx = perm[:n_tr], perm[n_tr:]

    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_va, y_va = X[va_idx], y[va_idx]
    mu_tr = X_tr.mean(axis=0)
    y_mu_tr = float(y_tr.mean())
    Xc_tr = X_tr - mu_tr
    yc_tr = y_tr - y_mu_tr
    Xc_va = X_va - mu_tr

    U, S, Vt = np.linalg.svd(Xc_tr, full_matrices=False)
    Ut_y = U.T @ yc_tr
    lam_grid = (1e-2, 1e-1, 1.0, 10.0, 100.0, 500.0, 2000.0, 10000.0, 30000.0, 100000.0)
    best_lam, best_va_mse = 1e-2, float("inf")
    for lam in lam_grid:
        w_cand = Vt.T @ ((S / (S * S + lam)) * Ut_y)
        pred_va = y_mu_tr + Xc_va @ w_cand
        mse = float(np.mean((pred_va - y_va) ** 2))
        if mse < best_va_mse:
            best_va_mse = mse
            best_lam = float(lam)
    val_r2 = float(1.0 - best_va_mse / max(1e-12, float(np.var(y_va))))

    # Final refit on all 2,048 positions at best_lam
    mu_all = X.mean(axis=0)
    y_mu_all = float(y.mean())
    Xc_all = X - mu_all
    yc_all = y - y_mu_all
    Ua, Sa, Vta = np.linalg.svd(Xc_all, full_matrices=False)
    w_final = Vta.T @ ((Sa / (Sa * Sa + best_lam)) * (Ua.T @ yc_all))
    b0_final = float(y_mu_all - float(mu_all @ w_final))
    pred_all = b0_final + X @ w_final
    train_r2 = float(1.0 - np.mean((pred_all - y) ** 2) / max(1e-12, float(np.var(y))))

    server.set_b_head_weights(torch.from_numpy(w_final.astype(np.float32)), b0_final)

    # Verify post-recal cal E[sum p]
    post_sum_p_acc = 0.0
    for i in range(0, N, 64):
        j = min(N, i + 64)
        qc = q_all[i:j]
        z = F.linear(qc, w).float()
        b_new = server.context_bias(qc).float()
        post_sum_p_acc += float(torch.sigmoid(z + b_new.unsqueeze(1)).double().sum(dim=-1).sum().item())
    post_cal_sum_p = post_sum_p_acc / N

    elapsed_s = time.perf_counter() - t0
    return {
        "n_cal_positions": N,
        "recal_b_seconds": round(elapsed_s, 3),
        "newton_max_abs_residual": float(f"{max_res:.3e}"),
        "ridge_lambda_star": best_lam,
        "cal_val_r2": round(val_r2, 5),
        "cal_full_r2": round(train_r2, 5),
        "cal_pre_recal_sum_p": round(pre_cal_sum_p, 4),
        "cal_post_recal_sum_p": round(post_cal_sum_p, 4),
        "b0_new": round(b0_final, 4),
        "wb_norm_new": round(float(np.linalg.norm(w_final)), 4),
    }


@torch.no_grad()
def refit_dev_scalars(
    server: QuantizableCtxServer,
    gl_data: dict,
    st_data: dict,
    dev_iface_vecs: torch.Tensor,
    dev_pair_map: dict,
    e_done: torch.Tensor,
    steer_vecs_dev: list[torch.Tensor],
    tok,
    eos_id: int,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    device: torch.device,
    n_dev_l2: int = 100,
    max_new_tokens: int = 128,
) -> dict:
    """Strictly dev-only refit of tau_tool*, tau_steer*, and delta_done* (n=100 dev tools, ZERO test access)."""
    t0 = time.perf_counter()
    b_opt = float(server.b_opt.item())

    # 1) Recall-protected dev tau_tool* (M=16) using precomputed clean BF16 dev_iface_vecs
    dev_tools = gl_data["tools"]["dev"]
    pos_dev = gl_data["pos_examples"]["dev"]
    notool_dev = gl_data["notool_chat"]["dev"]
    prose_dev = st_data["dev_prompts"]
    tool_fam = [int(t["family_id"]) for t in dev_tools]
    fam_to_def_tid = {}
    for tid, f in enumerate(tool_fam):
        fam_to_def_tid.setdefault(f, tid)

    def enc_qs(prompts):
        qs = []
        for s in range(0, len(prompts), 32):
            ids = [tok.encode(p, add_special_tokens=False)[-192:] for p in prompts[s : s + 32]]
            qs.append(server.encode_prompt_last_q(ids, eos_id, device).float())
        return torch.cat(qs, dim=0)

    q_pos = enc_qs([ex["prompt"] for ex in pos_dev])
    q_nt = enc_qs([ex["prompt"] for ex in notool_dev[:200]])
    q_pr = enc_qs([ex["prompt"] for ex in prose_dev[:100]])
    def_iids_dev = torch.tensor([int(t["default_interface_id"]) for t in dev_tools], dtype=torch.long, device=device)

    dev_pack = {
        "tool_fam": tool_fam,
        "all_fam_tids": list(fam_to_def_tid.values()),
        "def_vecs": dev_iface_vecs[def_iids_dev],
        "all_iface_vecs": dev_iface_vecs,
        "pos_rows": pos_dev,
        "q_pos": q_pos,
        "q_nt": q_nt,
        "q_pr": q_pr,
    }
    d_pos, d_neg, d_nt, d_pr = dc5.collect_menu_logits(dev_pack, b_opt, M=16, seed=SEEDS["dev_tau_tool"])
    grid = np.linspace(-8.0, 2.0, 201)
    all_recs = [(round(float(tau), 4), dc5.score_at_tau(d_pos, d_neg, d_nt, d_pr, float(tau))) for tau in grid]
    cp_ok = [r for r in all_recs if r[1]["notool_chat_null"] >= 0.95 and r[1]["prose_null"] >= 0.95]
    assert cp_ok, "No dev tau_tool met chat/prose >= 0.95"
    prim = [r for r in cp_ok if r[1]["pos_fire_and_top1"] >= 0.96]
    if prim:
        tau_tool_star, m_tool = max(prim, key=lambda r: (r[1]["bal_pos_del"], r[1]["pos_fire_and_top1"]))
        tool_feas = True
    else:
        max_ft = max(r[1]["pos_fire_and_top1"] for r in cp_ok)
        near = [r for r in cp_ok if r[1]["pos_fire_and_top1"] >= max_ft - 0.005]
        tau_tool_star, m_tool = max(near, key=lambda r: (r[1]["bal_pos_del"], r[1]["pos_fire_and_top1"]))
        tool_feas = False

    m_tool_at_13a = dc5.score_at_tau(d_pos, d_neg, d_nt, d_pr, FROZEN_13A_SCALARS["tau_tool_star"])

    # 2) Multi-cue dev tau_steer* (for logging completeness, reusing precomputed steer_vecs_dev)
    rng_s = np.random.default_rng(SEEDS["dev_tau_steer"])
    cued_p, cued_m, cued_t, cued_modes = [], [], [], []
    p_cur = 0
    for m_idx, mode in enumerate(STEERING_MODES):
        dc = [st_data["cue_eval"][mode][0]] + list(e13a.EXTRA_DEV_CAL_CUES[mode])
        for c_idx, cue in enumerate(dc):
            for rep in range(6):
                pr = prose_dev[p_cur % len(prose_dev)]["prompt"]
                p_cur += 1
                m_vecs = torch.stack([steer_vecs_dev[j][(c_idx + rep) % 2] for j in range(6)], dim=0)
                perm = rng_s.permutation(6).tolist()
                cued_p.append(f"Continue the following text as requested ({cue}):\n{pr}")
                cued_m.append(m_vecs[perm])
                cued_t.append(perm.index(m_idx))
                cued_modes.append(mode)
    neut_p, neut_m = [], []
    for i in range(120):
        pr = prose_dev[i % len(prose_dev)]["prompt"]
        m_vecs = torch.stack([steer_vecs_dev[j][i % 2] for j in range(6)], dim=0)
        perm_n = rng_s.permutation(6).tolist()
        neut_p.append(pr)
        neut_m.append(m_vecs[perm_n])
    qc_s = enc_qs(cued_p)
    qn_s = enc_qs(neut_p)
    c_max = np.array([float(server.score_options(qc_s[i : i + 1], cued_m[i].unsqueeze(0))[0].max().item()) for i in range(len(cued_p))])
    c_top = np.array([int(server.score_options(qc_s[i : i + 1], cued_m[i].unsqueeze(0))[0].argmax().item()) == cued_t[i] for i in range(len(cued_p))])
    n_max = np.array([float(server.score_options(qn_s[i : i + 1], neut_m[i].unsqueeze(0))[0].max().item()) for i in range(len(neut_p))])
    m_masks = {m: np.array([cm == m for cm in cued_modes], dtype=bool) for m in STEERING_MODES}
    s_recs = []
    for tau in grid:
        ft = float(((c_max > tau) & c_top).mean())
        nn_r = float((n_max <= tau).mean())
        min_mft = min(float(((c_max[m_masks[m]] > tau) & c_top[m_masks[m]]).mean()) for m in STEERING_MODES)
        min_mf = min(float((c_max[m_masks[m]] > tau).mean()) for m in STEERING_MODES)
        s_recs.append((round(float(tau), 4), 0.5 * (ft + nn_r), ft, nn_r, min_mf, min_mft))
    s_pool = [r for r in s_recs if r[5] >= 0.90] or [r for r in s_recs if r[4] >= 0.90]
    if s_pool:
        best_b = max(r[1] for r in s_pool)
        s_ties = [r for r in s_pool if abs(r[1] - best_b) <= 1e-12]
    else:
        best_min = max(r[4] for r in s_recs)
        sub = [r for r in s_recs if abs(r[4] - best_min) <= 1e-12]
        best_b = max(r[1] for r in sub)
        s_ties = [r for r in sub if abs(r[1] - best_b) <= 1e-12]
    tau_steer_star = s_ties[len(s_ties) // 2][0]

    # 3) Fast dev delta_done* exact sweep on n=100 dev tools (using precomputed clean BF16 dev_pair_map!)
    dev_ifaces = gl_data["interfaces"]["dev"]
    dev_r_vecs = server.reinject_vec(dev_iface_vecs)
    rng_d = np.random.default_rng(SEEDS["dev_delta_done"])
    sel = rng_d.choice(len(pos_dev), size=min(n_dev_l2, len(pos_dev)), replace=False)

    emb_layer = server.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    e_open = emb_layer(torch.tensor(open_brace_ids, dtype=torch.long, device=device))
    comma_emb = emb_layer(torch.tensor(comma_sep_ids, dtype=torch.long, device=device)).unsqueeze(0)
    L_comma = int(comma_emb.shape[1])

    traces = []
    for idx in sel:
        ex = pos_dev[int(idx)]
        iid = int(ex["interface_id"])
        iface = dev_ifaces[iid]
        s_keys = list(iface["param_keys"])
        gold_keys = set(json.loads(ex["target_json"]).keys())
        p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
        K = len(s_keys)
        if K == 0:
            traces.append({"gold_keys": gold_keys, "margins": [], "parts": []})
            continue
        e_p = e12v6.get_iface_param_vecs(iface, dev_pair_map, server.d, device)
        e_bank = torch.cat([e_p, e_done.unsqueeze(0)], dim=0)
        L_p = len(p_ids)
        out_p = server.base.model(input_ids=torch.tensor([p_ids], dtype=torch.long, device=device), use_cache=True)
        past = out_p.past_key_values
        init_slots = torch.cat([dev_r_vecs[iid].to(w_dtype).unsqueeze(0), e_open], dim=0).unsqueeze(0)
        L_init = int(init_slots.shape[1])
        out_i = server.base.model(
            inputs_embeds=init_slots,
            position_ids=torch.arange(L_p, L_p + L_init, dtype=torch.long, device=device).unsqueeze(0),
            past_key_values=past, use_cache=True,
        )
        past = out_i.past_key_values
        q_cut = out_i.last_hidden_state[:, -1, :]
        cur_pos = L_p + L_init

        rem = list(range(K))
        margins, parts = [], []
        n_vtok = 0
        for _ in range(min(8, K)):
            if not rem:
                break
            cand_idx = rem + [K]
            e_cand = e_bank[torch.tensor(cand_idx, dtype=torch.long, device=device)].unsqueeze(0)
            lg = server.score_options(q_cut, e_cand)[0]
            bp = int(lg[:-1].argmax().item())
            margins.append(float((lg[bp] - lg[-1]).item()))
            win_idx = cand_idx[bp]
            win_key = s_keys[win_idx]
            rem.remove(win_idx)

            k_ids = key_prefix_ids(tok, win_key)
            k_emb = emb_layer(torch.tensor(k_ids, dtype=torch.long, device=device)).unsqueeze(0)
            L_k = int(k_emb.shape[1])
            out_k = server.base.model(
                inputs_embeds=k_emb,
                position_ids=torch.arange(cur_pos, cur_pos + L_k, dtype=torch.long, device=device).unsqueeze(0),
                past_key_values=past, use_cache=True,
            )
            past = out_k.past_key_values
            h_v = out_k.last_hidden_state[:, -1:, :]
            cur_pos += L_k

            val_ids = []
            budget = max(0, max_new_tokens - n_vtok)
            for _ in range(budget):
                nxt = int(F.linear(h_v, server.w_vocab).argmax(dim=-1).item())
                if nxt == eos_id:
                    break
                val_ids.append(nxt)
                n_vtok += 1
                out_s = server.base.model(
                    inputs_embeds=emb_layer(torch.tensor([[nxt]], dtype=torch.long, device=device)),
                    position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=device),
                    past_key_values=past, use_cache=True,
                )
                past = out_s.past_key_values
                h_v = out_s.last_hidden_state[:, -1:, :]
                cur_pos += 1
            parts.append(f"{json.dumps(win_key)}: {tok.decode(val_ids, skip_special_tokens=True).strip()}")
            if n_vtok >= max_new_tokens or not rem:
                break
            out_c = server.base.model(
                inputs_embeds=comma_emb,
                position_ids=torch.arange(cur_pos, cur_pos + L_comma, dtype=torch.long, device=device).unsqueeze(0),
                past_key_values=past, use_cache=True,
            )
            past = out_c.past_key_values
            q_cut = out_c.last_hidden_state[:, -1, :]
            cur_pos += L_comma
        traces.append({"gold_keys": gold_keys, "margins": margins, "parts": parts})

    def eval_delta(d_val: float) -> dict:
        n = len(traces)
        n_v = n_ex = tp = fp = fn = 0
        for tr in traces:
            stop_s = len(tr["parts"])
            for s, m_s in enumerate(tr["margins"]):
                if d_val > m_s:
                    stop_s = s
                    break
            obj = parse_strict_json_object("{" + ", ".join(tr["parts"][:stop_s]) + "}")
            gk = tr["gold_keys"]
            if obj is not None:
                n_v += 1
                pk = set(obj.keys())
                n_ex += int(pk == gk)
                tp += len(pk & gk)
                fp += len(pk - gk)
                fn += len(gk - pk)
            else:
                fn += len(gk)
        pr = tp / max(1, tp + fp)
        rc = tp / max(1, tp + fn)
        f1 = 2.0 * pr * rc / max(1e-9, pr + rc)
        return {"delta_done": round(float(d_val), 4), "valid": round(n_v / n, 4), "exact": round(n_ex / n, 4), "f1": round(f1, 4)}

    d_at_13a = eval_delta(FROZEN_13A_SCALARS["delta_done_star"])
    best_d = None
    best_k = (-1.0, -1.0, -1e9)
    for d in np.linspace(-4.0, 4.0, 161):
        r = eval_delta(float(d))
        ks = (r["exact"], r["f1"], -abs(float(d)))
        if ks > best_k:
            best_k = ks
            best_d = r

    return {
        "dev_refit_seconds": round(time.perf_counter() - t0, 2),
        "tau_tool_star": float(tau_tool_star),
        "tau_tool_delta_vs_13a": round(float(tau_tool_star) - FROZEN_13A_SCALARS["tau_tool_star"], 4),
        "tau_tool_primary_ge_96": tool_feas,
        "dev_M16_at_refit": m_tool,
        "dev_M16_at_13a_frozen": m_tool_at_13a,
        "tau_steer_star": float(tau_steer_star),
        "tau_steer_delta_vs_13a": round(float(tau_steer_star) - FROZEN_13A_SCALARS["tau_steer_star"], 4),
        "delta_done_star": float(best_d["delta_done"]),
        "delta_done_delta_vs_13a": round(float(best_d["delta_done"]) - FROZEN_13A_SCALARS["delta_done_star"], 4),
        "dev_l2_n100_at_refit": best_d,
        "dev_l2_n100_at_13a_frozen": d_at_13a,
    }


# ==============================================================================
# TIER A — M1 (WT103 + TINYSTORIES), LEVEL-1 ROUTING (M=16 & M=80), SEC 2 (n=12)
# ==============================================================================

@torch.no_grad()
def eval_m1_dual_bhead(
    server: QuantizableCtxServer,
    wt_val: torch.Tensor,
    ood1_ts: torch.Tensor,
    wt_ban_idx: np.ndarray,
    o1_ban_idx: np.ndarray,
    p0_wt_py: np.ndarray,
    p0_o1_py: np.ndarray,
    fixed_menus: dict,
    device: torch.device,
    b_head_variants: dict[str, tuple[torch.Tensor, float]],
) -> dict[str, dict]:
    """Evaluate exact WT103 (261,120 pos) & TinyStories (50,176 pos) M1 metrics for 1 or 2 b_heads in ONE trunk pass.

    ZERO approximation: `q` and `lg_raw` depend only on quantized trunk + W_vocab, so evaluating both
    frozen `raw` b_head and ridge `recal` b_head on the identical `q`/`lg_raw` is bit-identical to two passes.
    """
    server.eval()
    w = server.w_vocab
    vnames = list(b_head_variants.keys())
    bh_gpu = {
        vn: (wb.view(1, server.d).to(device=device, dtype=torch.float32), float(b0))
        for vn, (wb, b0) in b_head_variants.items()
    }

    # --- 1) WT103 full val (261,120 pos) + Uniform drift + Hard-Ban AUROC ---
    N_chunks, Tp1 = wt_val.shape
    T = Tp1 - 1
    total_pos = N_chunks * T
    need_m2 = np.full(total_pos, -1, dtype=np.int64)
    need_m2[wt_ban_idx] = np.arange(len(wt_ban_idx), dtype=np.int64)
    q_m2 = torch.empty((len(wt_ban_idx), server.d), dtype=torch.bfloat16)

    wt_acc = {
        vn: {
            "sm_sum": 0.0, "norm_sum": 0.0, "ps_sum": 0.0, "ps_sum2": 0.0,
            "s2_py": np.empty(len(wt_ban_idx), dtype=np.float64),
            "s2_sum": np.empty(len(wt_ban_idx), dtype=np.float64),
        }
        for vn in vnames
    }
    n_tok = 0
    for s in range(0, N_chunks, 8):
        c = wt_val[s : s + 8].to(device=device, dtype=torch.long)
        x, y = c[:, :-1], c[:, 1:]
        q = server.hidden(x).reshape(-1, server.d)
        y_f = y.reshape(-1)
        N_b = q.shape[0]
        base_flat = s * T
        qf = q.float()
        b_map = {vn: (F.linear(qf, wb).squeeze(-1) + b0) for vn, (wb, b0) in bh_gpu.items()}
        for i in range(0, N_b, 128):
            j = min(N_b, i + 128)
            qc, yc = q[i:j], y_f[i:j]
            lg_raw = F.linear(qc, w).float()
            tgt_raw = lg_raw.gather(1, yc.unsqueeze(1)).squeeze(1)
            sm_batch = float((torch.logsumexp(lg_raw, dim=-1) - tgt_raw).double().sum().item())

            slots = need_m2[base_flat + i : base_flat + j]
            has_b = slots >= 0
            loc = np.nonzero(has_b)[0] if has_b.any() else None
            sl = slots[loc] if loc is not None else None
            lt = torch.from_numpy(loc).to(device) if loc is not None else None
            if loc is not None:
                q_m2[sl] = qc[lt].cpu()

            for vn in vnames:
                b_ij = b_map[vn][i:j]
                s_lg = lg_raw + b_ij.unsqueeze(1)
                tgt_s = s_lg.gather(1, yc.unsqueeze(1)).squeeze(1)
                log_py = F.logsigmoid(tgt_s).double()
                p_sum = torch.sigmoid(s_lg).double().sum(dim=-1)
                a = wt_acc[vn]
                a["sm_sum"] += sm_batch
                a["norm_sum"] += float((torch.log(p_sum + 1e-12) - log_py).sum().item())
                a["ps_sum"] += float(p_sum.sum().item())
                a["ps_sum2"] += float((p_sum ** 2).sum().item())
                if loc is not None:
                    a["s2_py"][sl] = torch.sigmoid(tgt_s[lt]).double().cpu().numpy()
                    a["s2_sum"][sl] = p_sum[lt].cpu().numpy()
            n_tok += yc.numel()

    assert n_tok == 261120

    # --- 2) TinyStories OOD-1 (50,176 pos) + Hard-Ban AUROC ---
    N_ts, Tp1_ts = ood1_ts.shape
    T_ts = Tp1_ts - 1
    need_ts = np.full(N_ts * T_ts, -1, dtype=np.int64)
    need_ts[o1_ban_idx] = np.arange(len(o1_ban_idx), dtype=np.int64)
    ts_acc = {
        vn: {
            "sm_sum": 0.0, "norm_sum": 0.0, "ps_sum": 0.0, "ps_sum2": 0.0,
            "s2_py": np.empty(len(o1_ban_idx), dtype=np.float64),
            "s2_sum": np.empty(len(o1_ban_idx), dtype=np.float64),
        }
        for vn in vnames
    }
    n_tok_ts = 0
    for s in range(0, N_ts, 8):
        c = ood1_ts[s : s + 8].to(device=device, dtype=torch.long)
        x, y = c[:, :-1], c[:, 1:]
        q = server.hidden(x).reshape(-1, server.d)
        y_f = y.reshape(-1)
        N_b = q.shape[0]
        base_flat = s * T_ts
        qf = q.float()
        b_map = {vn: (F.linear(qf, wb).squeeze(-1) + b0) for vn, (wb, b0) in bh_gpu.items()}
        for i in range(0, N_b, 128):
            j = min(N_b, i + 128)
            qc, yc = q[i:j], y_f[i:j]
            lg_raw = F.linear(qc, w).float()
            tgt_raw = lg_raw.gather(1, yc.unsqueeze(1)).squeeze(1)
            sm_batch = float((torch.logsumexp(lg_raw, dim=-1) - tgt_raw).double().sum().item())

            slots = need_ts[base_flat + i : base_flat + j]
            has_b = slots >= 0
            loc = np.nonzero(has_b)[0] if has_b.any() else None
            sl = slots[loc] if loc is not None else None
            lt = torch.from_numpy(loc).to(device) if loc is not None else None

            for vn in vnames:
                b_ij = b_map[vn][i:j]
                s_lg = lg_raw + b_ij.unsqueeze(1)
                tgt_s = s_lg.gather(1, yc.unsqueeze(1)).squeeze(1)
                log_py = F.logsigmoid(tgt_s).double()
                p_sum = torch.sigmoid(s_lg).double().sum(dim=-1)
                a = ts_acc[vn]
                a["sm_sum"] += sm_batch
                a["norm_sum"] += float((torch.log(p_sum + 1e-12) - log_py).sum().item())
                a["ps_sum"] += float(p_sum.sum().item())
                a["ps_sum2"] += float((p_sum ** 2).sum().item())
                if loc is not None:
                    a["s2_py"][sl] = torch.sigmoid(tgt_s[lt]).double().cpu().numpy()
                    a["s2_sum"][sl] = p_sum[lt].cpu().numpy()
            n_tok_ts += yc.numel()

    assert n_tok_ts == 50176

    # --- 3) Compute Uniform drift & Hard-Ban AUROC per b_head variant ---
    out: dict[str, dict] = {}
    for vn in vnames:
        wb, b0 = b_head_variants[vn]
        server.set_b_head_weights(wb, b0)
        a_wt = wt_acc[vn]
        m1_null_wt = fa5._e12a.eval_metric2_null_and_ban(
            server, q_m2, a_wt["s2_py"], a_wt["s2_sum"], p0_wt_py, fixed_menus, device
        )
        # TinyStories Hard-Ban AUROC (exact 12a formula: high-conf P_P0 >= 0.50, 1 - s2_sum vs 1 - (s2_sum - s2_py))
        a_ts = ts_acc[vn]
        hc_mask = p0_o1_py >= 0.50
        null_pres = np.clip(1.0 - a_ts["s2_sum"][hc_mask], 0.0, 1.0)
        null_ban = np.clip(1.0 - (a_ts["s2_sum"][hc_mask] - a_ts["s2_py"][hc_mask]), 0.0, 1.0)
        ts_ban_auroc = float(fa5._e12a.binary_auroc(
            np.concatenate([null_pres, null_ban]),
            np.concatenate([np.zeros(len(null_pres), dtype=np.int64), np.ones(len(null_ban), dtype=np.int64)]),
        ))
        ts_ban_delta = float(np.mean(null_ban - null_pres))

        wt_ps_mean = a_wt["ps_sum"] / n_tok
        ts_ps_mean = a_ts["ps_sum"] / n_tok_ts
        out[vn] = {
            "wt103": {
                "n_positions": n_tok,
                "softmax_nll": round(a_wt["sm_sum"] / n_tok, 4),
                "norm_nll": round(a_wt["norm_sum"] / n_tok, 4),
                "mean_prob_sum": round(wt_ps_mean, 4),
                "std_prob_sum": round(math.sqrt(max(0.0, a_wt["ps_sum2"] / n_tok - wt_ps_mean ** 2)), 4),
                "uniform_drift_pp": round(float(m1_null_wt["uniform_drift_pp"]), 3),
                "hard_ban_auroc": round(float(m1_null_wt["hard_ban_high_conf_ge_050"]["auroc"]), 4),
                "hard_ban_delta": round(float(m1_null_wt["hard_ban_high_conf_ge_050"]["mean_delta_null"]), 4),
            },
            "tinystories": {
                "n_positions": n_tok_ts,
                "softmax_nll": round(a_ts["sm_sum"] / n_tok_ts, 4),
                "norm_nll": round(a_ts["norm_sum"] / n_tok_ts, 4),
                "mean_prob_sum": round(ts_ps_mean, 4),
                "std_prob_sum": round(math.sqrt(max(0.0, a_ts["ps_sum2"] / n_tok_ts - ts_ps_mean ** 2)), 4),
                "hard_ban_auroc": round(ts_ban_auroc, 4),
                "hard_ban_delta": round(ts_ban_delta, 4),
            },
        }
    return out


@torch.no_grad()
def eval_tier_a_routing(
    server: QuantizableCtxServer,
    gl_data: dict,
    st_data: dict,
    test_iface_vecs: torch.Tensor,
    tok,
    eos_id: int,
    device: torch.device,
    taus_by_variant: dict[str, float],
) -> dict[str, dict]:
    """Encode test routing queries ONCE per quantized trunk and score M=16 & M=80 Uniform for each tau."""
    b_opt = float(server.b_opt.item())
    test_tools = gl_data["tools"]["test"]
    pos_test = gl_data["pos_examples"]["test"]
    notool_test = gl_data["notool_chat"]["test"]
    prose_test = st_data["test_prompts"]
    tool_fam = [int(t["family_id"]) for t in test_tools]
    fam_to_def_tid = {}
    for tid, f in enumerate(tool_fam):
        fam_to_def_tid.setdefault(f, tid)

    def enc_qs(prompts):
        qs = []
        for s in range(0, len(prompts), 32):
            ids = [tok.encode(p, add_special_tokens=False)[-192:] for p in prompts[s : s + 32]]
            qs.append(server.encode_prompt_last_q(ids, eos_id, device).float())
        return torch.cat(qs, dim=0)

    def_iids_test = torch.tensor([int(t["default_interface_id"]) for t in test_tools], dtype=torch.long, device=device)
    test_pack = {
        "tool_fam": tool_fam,
        "all_fam_tids": list(fam_to_def_tid.values()),
        "def_vecs": test_iface_vecs[def_iids_test],
        "all_iface_vecs": test_iface_vecs,
        "pos_rows": pos_test,
        "q_pos": enc_qs([ex["prompt"] for ex in pos_test]),
        "q_nt": enc_qs([ex["prompt"] for ex in notool_test[:200]]),
        "q_pr": enc_qs([ex["prompt"] for ex in prose_test[:100]]),
    }
    t16 = dc5.collect_menu_logits(test_pack, b_opt, M=16, seed=SEEDS["test_routing"])
    t80 = dc5.collect_menu_logits(test_pack, b_opt, M=len(test_pack["all_fam_tids"]), seed=SEEDS["test_routing"])

    out = {}
    for vn, tau_val in taus_by_variant.items():
        out[vn] = {
            "tau_tool": round(float(tau_val), 4),
            "M16_uniform": dc5.score_at_tau(*t16, float(tau_val)),
            "M80_uniform": dc5.score_at_tau(*t80, float(tau_val)),
        }
    return out


@torch.no_grad()
def eval_tier_a_sec2_keyswap(
    server: QuantizableCtxServer,
    sec2_bank: list[dict],
    e_done: torch.Tensor,
    tok,
    eos_id: int,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    delta_done: float,
    device: torch.device,
    max_new_tokens: int = 128,
) -> dict:
    """Sec 2 Paraphrase (A vs A') vs Key-Swap (A vs B) on 12 families using precomputed clean E_opt."""
    n_sw = n_ident = n_hits = n_ap_ks = n_ap_txt = 0
    for item in sec2_bank:
        rp = server.reinject_vec(item["e_tools"])  # (3, d)
        p_ids = item["p_ids"]
        kA, kB = item["kA"], item["kB"]
        gA = decode_level2_kv_ext(server, p_ids, rp[0], item["e_kA"], e_done, [kA], tok, eos_id, device, open_brace_ids, comma_sep_ids, delta_done=delta_done, max_new_tokens=max_new_tokens)["json_str"]
        gAp = decode_level2_kv_ext(server, p_ids, rp[1], item["e_kA"], e_done, [kA], tok, eos_id, device, open_brace_ids, comma_sep_ids, delta_done=delta_done, max_new_tokens=max_new_tokens)["json_str"]
        gB = decode_level2_kv_ext(server, p_ids, rp[2], item["e_kB"], e_done, [kB], tok, eos_id, device, open_brace_ids, comma_sep_ids, delta_done=delta_done, max_new_tokens=max_new_tokens)["json_str"]

        oA, oAp, oB = parse_strict_json_object(gA), parse_strict_json_object(gAp), parse_strict_json_object(gB)
        hitA = bool(oA is not None and kA in oA)
        hitB = bool(oB is not None and kB in oB)
        ident = gA == gB
        sw = hitA and hitB and (not ident) and (set(oA.keys()) != set(oB.keys()))
        ap_ks = bool(oA is not None and oAp is not None and set(oA.keys()) == set(oAp.keys()))
        n_sw += int(sw)
        n_ident += int(ident)
        n_hits += int(hitA) + int(hitB)
        n_ap_ks += int(ap_ks)
        n_ap_txt += int(gA == gAp)

    return {
        "ab_switched_count": n_sw,
        "ab_switched": f"{n_sw}/12",
        "ab_identical_count": n_ident,
        "ab_key_hits_count": n_hits,
        "ab_key_hits": f"{n_hits}/24",
        "ap_exact_keyset_count": n_ap_ks,
        "ap_exact_keyset": f"{n_ap_ks}/12",
        "ap_exact_text_count": n_ap_txt,
    }


# ==============================================================================
# TIER B — GENERATIVE & MULTI-TURN SUITE (UNSEEN TOOLS n=50, M3 n=60, G4 n=60, G5 n=50)
# ==============================================================================

@torch.no_grad()
def eval_tier_b_unseen_tools_l2(
    server: QuantizableCtxServer,
    turns_50: list[dict],
    test_ifaces: list[dict],
    test_iface_vecs: torch.Tensor,
    test_pair_map: dict,
    e_done: torch.Tensor,
    tok,
    eos_id: int,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    tau_tool: float,
    delta_done: float,
    device: torch.device,
    max_new_tokens: int = 128,
) -> dict:
    """Zero-text Level 2 on fixed n=50 unseen test tools (Arm a closed-loop + Arm c oracle L1)."""
    r_iface_vecs = server.reinject_vec(test_iface_vecs)
    p_ids_all = [t["p_ids"] for t in turns_50]
    qs = torch.cat([server.encode_prompt_last_q(p_ids_all[s : s + 32], eos_id, device) for s in range(0, len(turns_50), 32)], dim=0)

    l2_cache: dict[tuple[int, int | None], dict] = {}

    def run_l2(i: int, chosen_iid: int | None) -> dict:
        key = (i, chosen_iid)
        if key in l2_cache:
            return l2_cache[key]
        if chosen_iid is None:
            res = {"json_str": "", "hit_token_cap": False}
        else:
            iface = test_ifaces[chosen_iid]
            e_p = e12v6.get_iface_param_vecs(iface, test_pair_map, server.d, device)
            res = decode_level2_kv_ext(
                server, p_ids_all[i], r_iface_vecs[chosen_iid], e_p, e_done, list(iface["param_keys"]),
                tok, eos_id, device, open_brace_ids, comma_sep_ids,
                delta_done=delta_done, max_new_tokens=max_new_tokens,
            )
        l2_cache[key] = res
        return res

    logits_50 = [
        server.score_options(qs[i : i + 1], turns_50[i]["menu_vecs"].unsqueeze(0))[0].cpu().numpy()
        for i in range(len(turns_50))
    ]

    def score_arm(oracle_l1: bool) -> dict:
        n = len(turns_50)
        n_route = n_joint = n_valid = n_tsc_ch = n_tsc_tr = n_exact = 0
        tp = fp = fn = 0
        n_abstain = n_wrong = 0
        for i, t in enumerate(turns_50):
            if oracle_l1:
                r_ok = True
                chosen_iid = t["true_iid"]
            else:
                lg = logits_50[i]
                if float(lg.max()) <= tau_tool:
                    n_abstain += 1
                    r_ok = False
                    chosen_iid = None
                else:
                    m_star = int(lg.argmax())
                    r_ok = m_star == t["true_slot"]
                    if not r_ok:
                        n_wrong += 1
                    chosen_iid = t["menu_iids"][m_star]

            gen_txt = run_l2(i, chosen_iid)["json_str"]
            gold_k = t["gold_keys"]
            true_s = t["true_schema"]
            ch_s = set(test_ifaces[chosen_iid]["param_keys"]) if chosen_iid is not None else set()
            obj = parse_strict_json_object(gen_txt) if chosen_iid is not None else None
            valid = obj is not None
            if valid:
                pk = set(obj.keys())
                tsc_tr = pk <= true_s
                tsc_ch = pk <= ch_s
                exact = pk == gold_k
                tp += len(pk & gold_k)
                fp += len(pk - gold_k)
                fn += len(gold_k - pk)
            else:
                tsc_tr = tsc_ch = exact = False
                fn += len(gold_k)

            n_route += int(r_ok)
            n_joint += int(r_ok and tsc_tr)
            n_valid += int(valid)
            n_tsc_ch += int(tsc_ch)
            n_tsc_tr += int(tsc_tr)
            n_exact += int(exact)

        pr = tp / max(1, tp + fp)
        rc = tp / max(1, tp + fn)
        f1 = 2.0 * pr * rc / max(1e-9, pr + rc)
        return {
            "n": n,
            "route_acc": round(n_route / n, 4),
            "strict_joint_success": round(n_joint / n, 4),
            "valid_json_no_dup": round(n_valid / n, 4),
            "t_sub_c_over_valid": round(n_tsc_ch / max(1, n_valid), 4),
            "exact_key_match": round(n_exact / n, 4),
            "key_recall_micro": round(rc, 4),
            "key_f1_micro": round(f1, 4),
            "n_abstain_miss": n_abstain,
            "n_wrong_tool": n_wrong,
        }

    return {
        "a_actual_closed_loop": score_arm(oracle_l1=False),
        "c_oracle_option": score_arm(oracle_l1=True),
    }


@torch.no_grad()
def eval_tier_b_m3_neutral_60(
    server: QuantizableCtxServer,
    st_data: dict,
    steer_desc_vecs: dict[str, torch.Tensor],
    fr_model: dict,
    tok,
    eos_id: int,
    device: torch.device,
    n_prompts: int = 10,
    max_new_tokens: int = 64,
) -> dict:
    """M3 Neutral Silent Steering on 10 held-out prompts x 6 modes = 60 rollouts (unseen descriptions)."""
    test_prompts = st_data["test_prompts"][:n_prompts]
    p_ids_list = [tok.encode(x["prompt"], add_special_tokens=False)[-128:] for x in test_prompts]

    diag_per_mode = {}
    off_hits = off_tot = 0
    all_sum_p = []
    for mode in STEERING_MODES:
        r_vecs = server.reinject_vec(steer_desc_vecs[mode])  # (4, d)
        r_list = [r_vecs[i % 4] for i in range(n_prompts)]
        gens, sp = server.generate_batch_with_reinjection_sump(
            p_ids_list, r_list, eos_id, device, max_new_tokens=max_new_tokens, collect_sum_p_steps=32, batch_size=n_prompts
        )
        all_sum_p.extend(sp)
        txts = [tok.decode(g, skip_special_tokens=True) for g in gens]
        diag_per_mode[mode] = round(float(np.mean([bool(verify_mode(mode, t, fr_model)) for t in txts])), 4)
        for t in txts:
            for mo in STEERING_MODES:
                if mo != mode:
                    off_tot += 1
                    off_hits += int(bool(verify_mode(mo, t, fr_model)))

    return {
        "n_rollouts": n_prompts * len(STEERING_MODES),
        "diagonal_mean": round(float(np.mean(list(diag_per_mode.values()))), 4),
        "diagonal_per_mode": diag_per_mode,
        "off_diagonal_mean": round(off_hits / max(1, off_tot), 4),
        "post_injection_sum_p_mean": round(float(np.mean(all_sum_p)), 4) if all_sum_p else 0.0,
    }


@torch.no_grad()
def eval_tier_b_gate4_resident_60(
    server: QuantizableCtxServer,
    st_data: dict,
    steer_desc_vecs: dict[str, torch.Tensor],
    fr_model: dict,
    tok,
    eos_id: int,
    device: torch.device,
    n_prompts: int = 10,
    max_new_tokens: int = 64,
) -> dict:
    """Gate 4 Native `resident` Turn-2 Steering Hygiene on 10 held-out prompts x 6 modes = 60 episodes."""
    emb_layer = server.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    test_prompts = st_data["test_prompts"]
    t1_ids = [tok.encode(test_prompts[i]["prompt"], add_special_tokens=False)[-128:] for i in range(n_prompts)]
    t2_ids = [tok.encode(test_prompts[50 + i]["prompt"], add_special_tokens=False)[-128:] for i in range(n_prompts)]
    sep_ids = tok.encode("\n\n", add_special_tokens=False)

    e_t1 = [emb_layer(torch.tensor(ids, dtype=torch.long, device=device)) for ids in t1_ids]
    e_sep_t2 = [emb_layer(torch.tensor(sep_ids + ids, dtype=torch.long, device=device)) for ids in t2_ids]

    all_empty, all_bleed, all_ne_bleed, all_lens = [], [], [], []
    t1_pass = {}
    for mode in STEERING_MODES:
        r_m = server.reinject_vec(steer_desc_vecs[mode])
        r_list = [r_m[i % 4] for i in range(n_prompts)]
        t1_gens = server.generate_batch_with_reinjection(
            t1_ids, r_list, eos_id, device, max_new_tokens=max_new_tokens, batch_size=n_prompts
        )
        t1_pass[mode] = round(float(np.mean([bool(verify_mode(mode, tok.decode(g, skip_special_tokens=True), fr_model)) for g in t1_gens])), 4)

        e_t1g = [
            emb_layer(torch.tensor(g, dtype=torch.long, device=device)) if len(g) > 0 else torch.empty((0, server.d), dtype=w_dtype, device=device)
            for g in t1_gens
        ]
        gens, _ = s468._run_batched_arm_turn2(
            server, "resident", e_t1, r_list, e_t1g, e_sep_t2, eos_id, device, max_new_tokens=max_new_tokens
        )
        txts = [tok.decode(g, skip_special_tokens=True) for g in gens]
        empties = [(len(g) == 0) or (len(t.strip()) == 0) for g, t in zip(gens, txts)]
        bleeds = [bool(verify_mode(mode, t, fr_model)) for t in txts]
        ne_bleeds = [bleeds[i] for i in range(n_prompts) if not empties[i]]
        all_empty.extend(empties)
        all_bleed.extend(bleeds)
        all_ne_bleed.extend(ne_bleeds)
        all_lens.extend([len(g) for g in gens])

    return {
        "n_episodes": n_prompts * len(STEERING_MODES),
        "t1_fixed_pass_mean": round(float(np.mean(list(t1_pass.values()))), 4),
        "t1_fixed_pass_by_mode": t1_pass,
        "empty_eos_count": int(sum(all_empty)),
        "empty_eos_rate": round(float(np.mean(all_empty)), 4),
        "mode_bleed_all_count": int(sum(all_bleed)),
        "mode_bleed_all": round(float(np.mean(all_bleed)), 4),
        "mode_bleed_nonempty": round(float(np.mean(all_ne_bleed)) if all_ne_bleed else 0.0, 4),
        "mean_len_tok": round(float(np.mean(all_lens)), 2),
    }


@torch.no_grad()
def eval_tier_b_gate5_tool_return_50(
    server: QuantizableCtxServer,
    g5_episodes_50: list[dict],
    test_ifaces: list[dict],
    test_iface_vecs: torch.Tensor,
    test_pair_map: dict,
    e_done: torch.Tensor,
    tok,
    eos_id: int,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    tau_tool: float,
    delta_done: float,
    device: torch.device,
    max_new_tokens: int = 128,
) -> dict:
    """Gate 5 Native `resident` Turn-2 Tool-Return Synthesis on fixed n=50 unseen-tool test episodes."""
    r_iface_vecs = server.reinject_vec(test_iface_vecs)
    emb_layer = server.base.model.embed_tokens
    recs = []

    for ep in g5_episodes_50:
        ex = ep["ex"]
        cands = ep["cands"]
        true_slot = ep["true_slot"]
        menu_vecs = ep["menu_vecs"].unsqueeze(0)  # (1, 16, d)
        p_ids = ep["p_ids"]

        ids_t = torch.tensor([p_ids], dtype=torch.long, device=device)
        out_p = server.base.model(input_ids=ids_t, use_cache=True)
        past_p = out_p.past_key_values
        q1 = out_p.last_hidden_state[:, -1, :]
        lg1 = server.score_options(q1, menu_vecs)[0]
        t1_abstain = float(lg1.max().item()) <= tau_tool
        m_star = -1 if t1_abstain else int(lg1.argmax().item())
        if t1_abstain:
            recs.append({
                "t1_fired": False, "t1_route_ok": False, "t1_valid_json": False,
                "has_checkable": bool(ex["has_checkable_leaves"]), "t2_empty": False,
                "post_refire": False, "json_echo": False, "grounded": False, "t2_len": 0,
            })
            continue

        chosen_iid = cands[m_star]
        chosen_iface = test_ifaces[chosen_iid]
        e_p = e12v6.get_iface_param_vecs(chosen_iface, test_pair_map, server.d, device)
        dec = decode_level2_kv_ext(
            server, p_ids, r_iface_vecs[chosen_iid], e_p, e_done, list(chosen_iface["param_keys"]),
            tok, eos_id, device, open_brace_ids, comma_sep_ids,
            delta_done=delta_done, max_new_tokens=max_new_tokens, past_ctx=past_p, return_kv=True,
        )
        t1_valid = parse_strict_json_object(dec["json_str"]) is not None
        resp_ids = encode_tool_response_block_ids(tok, ex["tool_response_str"])
        e_resp = emb_layer(torch.tensor(resp_ids, dtype=torch.long, device=device)).unsqueeze(0)
        past = dec["past"]
        cur_pos = int(dec["cur_pos"])
        L_resp = int(e_resp.shape[1])

        out_r = server.base.model(
            inputs_embeds=e_resp,
            position_ids=torch.arange(cur_pos, cur_pos + L_resp, dtype=torch.long, device=device).unsqueeze(0),
            past_key_values=past, use_cache=True,
        )
        past = out_r.past_key_values
        q_post = out_r.last_hidden_state[:, -1, :]
        cur_pos += L_resp

        lg_post = server.score_options(q_post, menu_vecs)[0]
        post_refire = float(lg_post.max().item()) > tau_tool

        t2_ids = []
        q_cur = q_post[0]
        for _ in range(max_new_tokens):
            nxt = int(F.linear(q_cur, server.w_vocab).argmax(dim=-1).item())
            if nxt == eos_id:
                break
            t2_ids.append(nxt)
            out_s = server.base.model(
                inputs_embeds=emb_layer(torch.tensor([[nxt]], dtype=torch.long, device=device)),
                position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=device),
                past_key_values=past, use_cache=True,
            )
            past = out_s.past_key_values
            q_cur = out_s.last_hidden_state[0, -1]
            cur_pos += 1

        t2_txt = tok.decode(t2_ids, skip_special_tokens=True).strip()
        t2_empty = (len(t2_ids) == 0) or (len(t2_txt) == 0)
        json_echo = t2_txt.startswith("{") or (parse_tool_json(t2_txt) is not None)
        gnd = check_payload_grounding(ex["tool_response_json"], t2_txt)
        recs.append({
            "t1_fired": True,
            "t1_route_ok": m_star == true_slot,
            "t1_valid_json": t1_valid,
            "has_checkable": bool(gnd["has_checkable_leaves"]),
            "t2_empty": t2_empty,
            "post_refire": post_refire,
            "json_echo": json_echo,
            "grounded": bool(gnd["grounded"]),
            "t2_len": len(t2_ids),
        })

    valid_t1 = [r for r in recs if r["t1_fired"] and r["t1_valid_json"]]
    chk_v = [r for r in valid_t1 if r["has_checkable"]]
    chk_all = [r for r in recs if r["has_checkable"]]
    n_v = max(1, len(valid_t1))
    return {
        "n_episodes": len(recs),
        "t1_fired_count": int(sum(r["t1_fired"] for r in recs)),
        "t1_valid_count": len(valid_t1),
        "t1_valid_and_routed_count": int(sum(r["t1_valid_json"] and r["t1_route_ok"] for r in recs)),
        "valid_t1": {
            "n": len(valid_t1),
            "empty_eos_rate": round(sum(r["t2_empty"] for r in valid_t1) / n_v, 4),
            "post_refire_rate": round(sum(r["post_refire"] for r in valid_t1) / n_v, 4),
            "raw_json_echo_rate": round(sum(r["json_echo"] for r in valid_t1) / n_v, 4),
            "checkable_n": len(chk_v),
            "grounded_count": int(sum(r["grounded"] for r in chk_v)),
            "payload_grounding_rate": round(sum(r["grounded"] for r in chk_v) / max(1, len(chk_v)), 4),
            "mean_t2_len_tok": round(float(np.mean([r["t2_len"] for r in valid_t1])) if valid_t1 else 0.0, 2),
        },
        "unconditional_50": {
            "checkable_n": len(chk_all),
            "grounded_count": int(sum(r["t1_fired"] and r["grounded"] for r in chk_all)),
            "payload_grounding_rate": round(sum(r["t1_fired"] and r["grounded"] for r in chk_all) / max(1, len(chk_all)), 4),
        },
    }


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="experiments/13a_v2_multiturn_l2/runs/v2_13a_multiturn_l2/model.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    git_info = check_clean_git()
    t_start = time.time()
    device = torch.device(args.device)
    print(f"=== PRE-REGISTERED 13b QUANTIZATION SURVIVAL PROBE [git_sha={git_info['git_sha_short']} clean=True] ===")

    unit_info = verify_quantizers_unit_test()
    print(f"[UNIT TEST PASS] Quantizer bit-grids verified: {unit_info}")

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    eos_id = int(tok.eos_token_id)
    open_brace_ids = tok.encode(" {", add_special_tokens=False)
    comma_sep_ids = tok.encode(", ", add_special_tokens=False)

    # Load datasets
    gl_data = json.loads((EXP12A_DIR / "data" / "glaive_splits_aligned.json").read_text(encoding="utf-8"))
    st_data = json.loads((EXP12A_DIR / "data" / "steering_splits.json").read_text(encoding="utf-8"))
    fr_model = json.loads((EXP12A_DIR / "data" / "fr_verifier.json").read_text(encoding="utf-8"))
    mt_data = json.loads(MT_DATA_PATH.read_text(encoding="utf-8"))

    z_wt = np.load(EXP11B_DIR / "data" / "wikitext103_qwen25.npz")
    wt_train_np = z_wt["train_chunks"].astype(np.int32)
    wt_val = torch.from_numpy(z_wt["val_chunks"].astype(np.int32))
    z_ood = np.load(EXP12C_DIR / "data" / "ood_qwen25.npz")
    ood1_ts = torch.from_numpy(z_ood["ood1_tinystories"].astype(np.int32))

    # Build strictly train-only balanced 2,048-position calibration slice from p1_multi_qwen25.npz (2 chunks x 4 domains)
    z_multi = np.load(EXP12A_DIR / "data" / "p1_multi_qwen25.npz")
    rng_cal = np.random.default_rng(SEEDS["recal_p1_slice"])
    cal_list = []
    for k_dom in ("wt103_chunks", "ts_chunks", "code_chunks", "math_sci_chunks"):
        arr = z_multi[k_dom].astype(np.int32)
        pick = rng_cal.choice(len(arr), size=2, replace=False)
        cal_list.append(torch.from_numpy(arr[pick]))
    cal_chunks_2048 = torch.cat(cal_list, dim=0)  # (8, 257) -> 2,048 positions
    assert cal_chunks_2048.shape == (8, 257)

    # Load 13a checkpoint, precompute frozen P0 M1 references & clean BF16 E_opt option banks ONCE, then free unmerged!
    unmerged = UnifiedLoopS2LM(
        model_id=MODEL_ID, opt_split_layer=18, ctx_lora_r=16, ctx_lora_alpha=32.0,
        opt_lora_r=8, opt_lora_alpha=16.0, lora_dropout=0.05, head_dropout=0.10,
        opt_grad_ckpt=False, device=device,
    )
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    unmerged.load_trainable_state_dict(ck["trainable_state"])
    unmerged.eval()
    ckpt_meta = {
        "ckpt": args.ckpt,
        "train_git_sha": ck.get("git_info", {}).get("git_sha", "unknown"),
        "train_seed": int(ck.get("args", {}).get("seed", 0)),
    }
    del ck

    wt_ban_idx = np.random.default_rng(SEEDS["m1_wt103_ban"]).choice(wt_val.shape[0] * 256, size=10000, replace=False)
    o1_ban_idx = np.random.default_rng(SEEDS["m1_ood1_ban"]).choice(ood1_ts.shape[0] * 256, size=5000, replace=False)
    print("\n[SETUP] Computing frozen P0 M1 references & precomputing clean BF16 E_opt banks ...")
    p0_wt = fa5._e12a.eval_corpus_s2_and_ban(unmerged, wt_val, wt_ban_idx, None, device, is_p0=True)
    unmerged.eval()
    p0_o1 = fa5._e12a.eval_corpus_s2_and_ban(unmerged, ood1_ts, o1_ban_idx, None, device, is_p0=True)
    unmerged.eval()

    y_wt_m2 = wt_val[:, 1:].reshape(-1).numpy()[wt_ban_idx]
    V_model = unmerged.vocab_size
    p_uni = torch.full((V_model,), 1.0 / V_model, dtype=torch.float32, device=device)
    p_emp = fa5._e12a.build_empirical_unigram_probs(wt_train_np, V_model, device)
    fixed_menus = fa5._e12a.build_fixed_m2_menus(y_wt_m2, V_model, p_uni, p_emp, device, seed=SEEDS["m1_wt103_fixed_menus"])

    # Clean offline BF16 E_opt precomputation via FusedOptEncoder
    opt_fused = FusedOptEncoder(unmerged, MODEL_ID, device)
    dev_ifaces = gl_data["interfaces"]["dev"]
    test_ifaces = gl_data["interfaces"]["test"]
    dev_iface_vecs = opt_fused.encode_option_texts_ids(
        [tok.encode(it["option_text"], add_special_tokens=False)[:96] for it in dev_ifaces], eos_id, device, eval_batch_size=128
    ).float()
    test_iface_vecs = opt_fused.encode_option_texts_ids(
        [tok.encode(it["option_text"], add_special_tokens=False)[:96] for it in test_ifaces], eos_id, device, eval_batch_size=128
    ).float()
    dev_pair_map, e_done = e12v6.precompute_param_option_bank(opt_fused, dev_ifaces, tok, eos_id, device)
    test_pair_map, _ = e12v6.precompute_param_option_bank(opt_fused, test_ifaces, tok, eos_id, device)

    steer_vecs_dev = [
        opt_fused.encode_option_texts_ids([tok.encode(d, add_special_tokens=False)[:64] for d in st_data["desc_eval"][m][0:2]], eos_id, device).float()
        for m in STEERING_MODES
    ]
    steer_desc_vecs_all4 = {
        m: opt_fused.encode_option_texts_ids([tok.encode(d, add_special_tokens=False)[:64] for d in st_data["desc_eval"][m]], eos_id, device).float()
        for m in STEERING_MODES
    }

    sec2_bank = []
    for name, desc, query, kA, kB, _ in KEY_SWAP_PAIRS:
        desc_p = KEY_SWAP_PARAPHRASES[name]
        ep = opt_fused.encode_option_texts_ids(
            [
                tok.encode(f"TOOL: {name} | {desc} | params: {kA}", add_special_tokens=False)[:96],
                tok.encode(f"TOOL: {name} | {desc_p} | params: {kA}", add_special_tokens=False)[:96],
                tok.encode(f"TOOL: {name} | {desc} | params: {kB}", add_special_tokens=False)[:96],
                tok.encode(param_opt_text(name, kA), add_special_tokens=False)[:48],
                tok.encode(param_opt_text(name, kB), add_special_tokens=False)[:48],
            ],
            eos_id, device,
        ).float()
        sec2_bank.append({
            "name": name, "kA": kA, "kB": kB,
            "p_ids": tok.encode(f"USER: {query}\n\nASSISTANT:", add_special_tokens=False)[-192:],
            "e_tools": ep[:3], "e_kA": ep[3:4], "e_kB": ep[4:5],
        })

    # Extract exact FP32 master ctx weights & build QuantizableCtxServer, then free unmerged & opt_fused
    master_fp32 = extract_master_fp32_ctx_weights(unmerged)
    server = QuantizableCtxServer(unmerged, MODEL_ID, device)
    orig_wb = server.b_head.weight.detach().clone().cpu()
    orig_b0 = float(server.b_head.bias.item())

    del unmerged, opt_fused
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Build fixed Tier B test subsets ONCE (shared identically across all arms!)
    test_tools = gl_data["tools"]["test"]
    pos_test = list(gl_data["pos_examples"]["test"])
    tool_fam = [int(t["family_id"]) for t in test_tools]
    fam_to_def_tid = {}
    for tid, f in enumerate(tool_fam):
        fam_to_def_tid.setdefault(f, tid)
    all_fam_tids = list(fam_to_def_tid.values())

    rng_ut = np.random.default_rng(SEEDS["tier_b_unseen_tools"])
    sel_ut = rng_ut.choice(len(pos_test), size=50, replace=False)
    turns_50 = []
    for idx in sel_ut:
        ex = pos_test[int(idx)]
        tid = int(ex["tool_id"])
        pos_iid = int(ex["interface_id"])
        dist = fa5._sample_family_disjoint_distractors(rng_ut, test_tools, tool_fam, all_fam_tids, tid, tool_fam[tid], 7, 15)
        cands = [pos_iid] + dist
        perm = rng_ut.permutation(16).tolist()
        cands = [cands[k] for k in perm]
        turns_50.append({
            "p_ids": tok.encode(ex["prompt"], add_special_tokens=False)[-192:],
            "menu_iids": cands,
            "menu_vecs": test_iface_vecs[torch.tensor(cands, device=device)],
            "true_slot": cands.index(pos_iid),
            "true_iid": pos_iid,
            "gold_keys": set(json.loads(ex["target_json"]).keys()),
            "true_schema": set(test_ifaces[pos_iid]["param_keys"]),
        })

    mt_test = list(mt_data["examples"]["test"])
    rng_g5 = np.random.default_rng(SEEDS["tier_b_gate5_tool_mt"])
    sel_g5 = rng_g5.choice(len(mt_test), size=50, replace=False)
    g5_episodes_50 = []
    for idx in sel_g5:
        ex = mt_test[int(idx)]
        tid = int(ex["tool_id"])
        pos_iid = int(ex["interface_id"])
        dist = fa5._sample_family_disjoint_distractors(rng_g5, test_tools, tool_fam, all_fam_tids, tid, tool_fam[tid], 7, 15)
        cands = [pos_iid] + dist
        perm = rng_g5.permutation(16).tolist()
        cands = [cands[k] for k in perm]
        g5_episodes_50.append({
            "ex": ex,
            "cands": cands,
            "true_slot": cands.index(pos_iid),
            "menu_vecs": test_iface_vecs[torch.tensor(cands, device=device)],
            "p_ids": tok.encode(ex["prompt"], add_special_tokens=False)[-192:],
        })

    # ==========================================================================
    # RUN ALL 5 QUANTIZATION ARMS (8 VARIANTS IN TIER A, CORE ARMS IN TIER B)
    # ==========================================================================
    quant_meta: dict[str, dict] = {}
    recal_info: dict[str, dict] = {}
    tier_a: dict[str, dict] = {}
    tier_b: dict[str, dict] = {}

    arm_schedule = [
        ("bf16_ref", False, True, False),
        ("fp8_e4m3", False, True, False),
        ("nf4_g64", True, True, True),       # raw also evaluated on Unseen Tools n=50!
        ("int4_g128", True, False, False),
        ("int4_g128_lm8", True, True, False),
    ]

    for arm, do_recal, run_tier_b_main, run_tier_b_raw_tools in arm_schedule:
        t_arm = time.time()
        print(f"\n{'='*92}\n[ARM: {arm}] Applying deterministic quantization (recal={do_recal}) ...\n{'='*92}")
        qinfo = server.apply_quantization_arm(arm, master_fp32, device)
        quant_meta[arm] = qinfo
        print(
            f"  Quantized {qinfo['n_trunk_linears_quantized']} trunk Linears: mean_rel_rmse={qinfo['trunk_mean_rel_rmse']:.5f}, "
            f"max_err={qinfo['trunk_max_abs_err']:.5f} | W_vocab_q={qinfo['w_vocab_quantized']} (rel_rmse={qinfo['w_vocab_rel_rmse']:.5f})"
        )

        # If recal arm: run fast closed-form b(q_t) ridge recalibration + dev scalar refit first so M1 runs in 1 pass!
        b_variants: dict[str, tuple[torch.Tensor, float]] = {f"{arm}_raw" if do_recal else arm: (orig_wb, orig_b0)}
        tau_variants: dict[str, float] = {f"{arm}_raw" if do_recal else arm: FROZEN_13A_SCALARS["tau_tool_star"]}
        delta_variants: dict[str, float] = {f"{arm}_raw" if do_recal else arm: FROZEN_13A_SCALARS["delta_done_star"]}

        if do_recal:
            b_rec = recalibrate_b_head_ridge(server, cal_chunks_2048, device)
            rec_wb = server.b_head.weight.detach().clone().cpu()
            rec_b0 = float(server.b_head.bias.item())
            dev_ref = refit_dev_scalars(
                server, gl_data, st_data, dev_iface_vecs, dev_pair_map, e_done, steer_vecs_dev,
                tok, eos_id, open_brace_ids, comma_sep_ids, device, n_dev_l2=100, max_new_tokens=128,
            )
            recal_info[arm] = {"b_head_ridge": b_rec, "dev_scalar_refit": dev_ref}
            b_variants[f"{arm}_recal"] = (rec_wb, rec_b0)
            tau_variants[f"{arm}_recal"] = dev_ref["tau_tool_star"]
            delta_variants[f"{arm}_recal"] = dev_ref["delta_done_star"]
            print(
                f"  [RECAL {arm}] b(q_t) ridge in {b_rec['recal_b_seconds']:.2f}s (lam={b_rec['ridge_lambda_star']}, "
                f"val_R2={b_rec['cal_val_r2']:.4f}, max_res={b_rec['newton_max_abs_residual']:.1e}, "
                f"cal sum_p: {b_rec['cal_pre_recal_sum_p']:.4f} -> {b_rec['cal_post_recal_sum_p']:.4f}) | "
                f"dev refit ({dev_ref['dev_refit_seconds']:.1f}s): tau_tool={dev_ref['tau_tool_star']:.2f} "
                f"(d={dev_ref['tau_tool_delta_vs_13a']:+.2f}), delta_done={dev_ref['delta_done_star']:+.2f} "
                f"(d={dev_ref['delta_done_delta_vs_13a']:+.2f}, dev100 exact={dev_ref['dev_l2_n100_at_refit']['exact']*100:.1f}%)"
            )

        # Tier A: M1 (single trunk pass for raw + recal), Routing (single query encode), Sec 2
        m1_both = eval_m1_dual_bhead(
            server, wt_val, ood1_ts, wt_ban_idx, o1_ban_idx, p0_wt["p0_py"], p0_o1["p0_py"], fixed_menus, device, b_variants
        )
        rt_both = eval_tier_a_routing(server, gl_data, st_data, test_iface_vecs, tok, eos_id, device, tau_variants)

        for vn in b_variants.keys():
            wb_v, b0_v = b_variants[vn]
            server.set_b_head_weights(wb_v, b0_v)
            s2 = eval_tier_a_sec2_keyswap(
                server, sec2_bank, e_done, tok, eos_id, open_brace_ids, comma_sep_ids, delta_variants[vn], device
            )
            tier_a[vn] = {
                "M1": m1_both[vn],
                "Routing": rt_both[vn],
                "Sec2_keyswap": s2,
                "scalars": {"tau_tool": tau_variants[vn], "delta_done": delta_variants[vn]},
            }
            m1_wt = m1_both[vn]["wt103"]
            m1_ts = m1_both[vn]["tinystories"]
            r16 = rt_both[vn]["M16_uniform"]
            r80 = rt_both[vn]["M80_uniform"]
            print(
                f"  [TIER A {vn:18s}] WT103 NLL={m1_wt['norm_nll']:.4f} E[sum p]={m1_wt['mean_prob_sum']:.4f} "
                f"drift={m1_wt['uniform_drift_pp']:.2f}pp ban={m1_wt['hard_ban_auroc']:.4f} | "
                f"TS NLL={m1_ts['norm_nll']:.4f} E[sum p]={m1_ts['mean_prob_sum']:.4f} ban={m1_ts['hard_ban_auroc']:.4f} | "
                f"M16 bal={r16['bal_pos_del']*100:.1f}% (top1={r16['pos_top1']*100:.1f}%) M80 bal={r80['bal_pos_del']*100:.1f}% | "
                f"Sec2={s2['ab_switched']} ({s2['ap_exact_keyset']} A')"
            )

        # Tier B: Optional raw Unseen Tools check on nf4_g64_raw to isolate recal impact
        if run_tier_b_raw_tools:
            vn_raw = f"{arm}_raw"
            server.set_b_head_weights(*b_variants[vn_raw])
            ut_raw = eval_tier_b_unseen_tools_l2(
                server, turns_50, test_ifaces, test_iface_vecs, test_pair_map, e_done,
                tok, eos_id, open_brace_ids, comma_sep_ids,
                tau_tool=tau_variants[vn_raw], delta_done=delta_variants[vn_raw], device=device,
            )
            tier_b[vn_raw] = {"UnseenTools_n50": ut_raw}
            print(
                f"  [TIER B {vn_raw:18s}] Unseen50 Arm-a: valid={ut_raw['a_actual_closed_loop']['valid_json_no_dup']*100:.1f}% "
                f"exact={ut_raw['a_actual_closed_loop']['exact_key_match']*100:.1f}% F1={ut_raw['a_actual_closed_loop']['key_f1_micro']*100:.1f}% "
                f"(Arm-c exact={ut_raw['c_oracle_option']['exact_key_match']*100:.1f}%)"
            )

        # Tier B: Full Generative & Resident Multi-Turn Suite on core arms
        if run_tier_b_main:
            vn_main = f"{arm}_recal" if do_recal else arm
            server.set_b_head_weights(*b_variants[vn_main])
            ut = eval_tier_b_unseen_tools_l2(
                server, turns_50, test_ifaces, test_iface_vecs, test_pair_map, e_done,
                tok, eos_id, open_brace_ids, comma_sep_ids,
                tau_tool=tau_variants[vn_main], delta_done=delta_variants[vn_main], device=device,
            )
            m3 = eval_tier_b_m3_neutral_60(server, st_data, steer_desc_vecs_all4, fr_model, tok, eos_id, device, n_prompts=10)
            g4 = eval_tier_b_gate4_resident_60(server, st_data, steer_desc_vecs_all4, fr_model, tok, eos_id, device, n_prompts=10)
            g5 = eval_tier_b_gate5_tool_return_50(
                server, g5_episodes_50, test_ifaces, test_iface_vecs, test_pair_map, e_done,
                tok, eos_id, open_brace_ids, comma_sep_ids,
                tau_tool=tau_variants[vn_main], delta_done=delta_variants[vn_main], device=device,
            )
            tier_b[vn_main] = {
                "UnseenTools_n50": ut,
                "M3_neutral_n60": m3,
                "Gate4_resident_steer_n60": g4,
                "Gate5_resident_tool_return_n50": g5,
            }
            print(
                f"  [TIER B {vn_main:18s}] Unseen50 Arm-a exact={ut['a_actual_closed_loop']['exact_key_match']*100:.1f}% "
                f"(valid={ut['a_actual_closed_loop']['valid_json_no_dup']*100:.1f}%, T<=C/val={ut['a_actual_closed_loop']['t_sub_c_over_valid']*100:.1f}%, "
                f"F1={ut['a_actual_closed_loop']['key_f1_micro']*100:.1f}%, Arm-c={ut['c_oracle_option']['exact_key_match']*100:.1f}%) | "
                f"M3 diag={m3['diagonal_mean']*100:.1f}% (post sum_p={m3['post_injection_sum_p_mean']:.4f}) | "
                f"G4 res empty={g4['empty_eos_rate']*100:.2f}% bleed={g4['mode_bleed_all']*100:.2f}%/{g4['mode_bleed_nonempty']*100:.2f}% (len={g4['mean_len_tok']:.1f}) | "
                f"G5 res (vT1={g5['t1_valid_count']}/50) empty={g5['valid_t1']['empty_eos_rate']*100:.2f}% "
                f"refire={g5['valid_t1']['post_refire_rate']*100:.2f}% echo={g5['valid_t1']['raw_json_echo_rate']*100:.2f}% "
                f"gnd={g5['valid_t1']['payload_grounding_rate']*100:.1f}% ({g5['valid_t1']['grounded_count']}/{g5['valid_t1']['checkable_n']})"
            )
        print(f"  [ARM {arm} finished in {time.time() - t_arm:.1f}s]")

    # ==========================================================================
    # EVALUATE PRE-REGISTERED 2-GATE PASS/FAIL LINES
    # ==========================================================================
    ref_wt_nll = tier_a["bf16_ref"]["M1"]["wt103"]["norm_nll"]
    ref_ts_nll = tier_a["bf16_ref"]["M1"]["tinystories"]["norm_nll"]
    ref_ut_exact = tier_b["bf16_ref"]["UnseenTools_n50"]["a_actual_closed_loop"]["exact_key_match"]

    # Gate 1 — FP8 Zero-Recal Survival (fp8_e4m3)
    fp8_a = tier_a["fp8_e4m3"]
    fp8_b = tier_b["fp8_e4m3"]
    gate1_det = {
        "wt103_nll_le_1_01x_ref": fp8_a["M1"]["wt103"]["norm_nll"] <= 1.01 * ref_wt_nll,
        "ts_nll_le_1_01x_ref": fp8_a["M1"]["tinystories"]["norm_nll"] <= 1.01 * ref_ts_nll,
        "wt103_sum_p_in_097_103": 0.97 <= fp8_a["M1"]["wt103"]["mean_prob_sum"] <= 1.03,
        "ts_sum_p_in_097_103": 0.97 <= fp8_a["M1"]["tinystories"]["mean_prob_sum"] <= 1.03,
        "wt103_ban_auroc_ge_095": fp8_a["M1"]["wt103"]["hard_ban_auroc"] >= 0.95,
        "ts_ban_auroc_ge_095": fp8_a["M1"]["tinystories"]["hard_ban_auroc"] >= 0.95,
        "sec2_keyswap_eq_12": fp8_a["Sec2_keyswap"]["ab_switched_count"] == 12,
        "unseen50_t_sub_c_eq_100": abs(fp8_b["UnseenTools_n50"]["a_actual_closed_loop"]["t_sub_c_over_valid"] - 1.0) <= 1e-9,
        "unseen50_exact_within_2pp": fp8_b["UnseenTools_n50"]["a_actual_closed_loop"]["exact_key_match"] >= (ref_ut_exact - 0.02 - 1e-9),
        "g4_empty_le_2pct": fp8_b["Gate4_resident_steer_n60"]["empty_eos_rate"] <= 0.02,
        "g4_bleed_all_le_2pct": fp8_b["Gate4_resident_steer_n60"]["mode_bleed_all"] <= 0.02,
        "g4_bleed_ne_le_2pct": fp8_b["Gate4_resident_steer_n60"]["mode_bleed_nonempty"] <= 0.02,
        "g5_empty_le_2pct": fp8_b["Gate5_resident_tool_return_n50"]["valid_t1"]["empty_eos_rate"] <= 0.02,
        "g5_refire_le_5pct": fp8_b["Gate5_resident_tool_return_n50"]["valid_t1"]["post_refire_rate"] <= 0.05,
        "g5_grounding_ge_90pct": fp8_b["Gate5_resident_tool_return_n50"]["valid_t1"]["payload_grounding_rate"] >= 0.90,
    }
    gate1_pass = bool(all(gate1_det.values()))

    # Gate 2 — 4-Bit Survival with 5-Second Ridge Recalibration (nf4_g64_recal)
    nf4_a = tier_a["nf4_g64_recal"]
    nf4_b = tier_b["nf4_g64_recal"]
    gate2_det = {
        "wt103_sum_p_in_097_103": 0.97 <= nf4_a["M1"]["wt103"]["mean_prob_sum"] <= 1.03,
        "ts_sum_p_in_097_103": 0.97 <= nf4_a["M1"]["tinystories"]["mean_prob_sum"] <= 1.03,
        "wt103_ban_auroc_ge_094": nf4_a["M1"]["wt103"]["hard_ban_auroc"] >= 0.94,
        "ts_ban_auroc_ge_094": nf4_a["M1"]["tinystories"]["hard_ban_auroc"] >= 0.94,
        "wt103_nll_le_1_08x_ref": nf4_a["M1"]["wt103"]["norm_nll"] <= 1.08 * ref_wt_nll,
        "sec2_keyswap_ge_11": nf4_a["Sec2_keyswap"]["ab_switched_count"] >= 11,
        "unseen50_t_sub_c_eq_100": abs(nf4_b["UnseenTools_n50"]["a_actual_closed_loop"]["t_sub_c_over_valid"] - 1.0) <= 1e-9,
        "unseen50_exact_within_8pp": nf4_b["UnseenTools_n50"]["a_actual_closed_loop"]["exact_key_match"] >= (ref_ut_exact - 0.08 - 1e-9),
        "g4_empty_le_3_5pct": nf4_b["Gate4_resident_steer_n60"]["empty_eos_rate"] <= 0.035,
        "g4_bleed_all_le_3_5pct": nf4_b["Gate4_resident_steer_n60"]["mode_bleed_all"] <= 0.035,
        "g4_bleed_ne_le_3_5pct": nf4_b["Gate4_resident_steer_n60"]["mode_bleed_nonempty"] <= 0.035,
        "g5_empty_le_3_5pct": nf4_b["Gate5_resident_tool_return_n50"]["valid_t1"]["empty_eos_rate"] <= 0.035,
        "g5_refire_le_5pct": nf4_b["Gate5_resident_tool_return_n50"]["valid_t1"]["post_refire_rate"] <= 0.05,
        "g5_grounding_ge_85pct": nf4_b["Gate5_resident_tool_return_n50"]["valid_t1"]["payload_grounding_rate"] >= 0.85,
    }
    gate2_pass = bool(all(gate2_det.values()))

    out = {
        **git_info,
        "ckpt_meta": ckpt_meta,
        "seeds": SEEDS,
        "frozen_13a_scalars": FROZEN_13A_SCALARS,
        "quantizer_unit_test": unit_info,
        "quantization_meta": quant_meta,
        "recalibration": recal_info,
        "TierA_all_8_variants": tier_a,
        "TierB_core_arms": tier_b,
        "gates": {
            "Gate1_fp8_zero_recal_survival": gate1_pass,
            "Gate2_nf4_g64_recal_survival": gate2_pass,
            "both_pass": bool(gate1_pass and gate2_pass),
            "details": {"Gate1": gate1_det, "Gate2": gate2_det},
        },
        "total_seconds": round(time.time() - t_start, 1),
    }

    write_13b_json("eval_13b_quant_check.json", out)

    print("\n" + "=" * 92)
    print(f"SUMMARY — 13b QUANTIZATION SURVIVAL PROBE [git_sha={git_info['git_sha_short']}, {out['total_seconds']}s]")
    print("=" * 92)
    print(f"  Gate1_fp8_zero_recal_survival : {'PASS' if gate1_pass else 'FAIL'}  {gate1_det}")
    print(f"  Gate2_nf4_g64_recal_survival  : {'PASS' if gate2_pass else 'FAIL'}  {gate2_det}")
    print(f"  BOTH_PASS                     : {out['gates']['both_pass']}")


if __name__ == "__main__":
    main()
