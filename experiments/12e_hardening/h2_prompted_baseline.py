#!/usr/bin/env python3
"""Check H2 of Experiment 12e_hardening: Matched Prompted-LLM Baselines on Qwen2.5-0.5B.

Head-to-head comparison on IDENTICAL 12a_unified_loop test splits (M2 n=1,000 unseen tools +
1,000 deleted-tool NULL + 450 prose/chat NULL, M3 n=600 steering, M4 n=300 autonomous) AND
isolated Batch-1 RTX 3080 token-overhead / wall-clock latency / peak VRAM benchmarking:
  1. P-Zero: Qwen/Qwen2.5-0.5B-Instruct (zero-shot, official chat template, all 16 tool schemas
     or steering descriptions serialized in the text prompt).
  2. P-LoRA: Qwen/Qwen2.5-0.5B base + matched r=16, alpha=32 Softmax LoRA (all 7 projections,
     3,000 steps on exact 12a training splits with full 16-tool menus / steering instructions
     serialized in text; 0% target-tool truncation asserted).
  3. 12a OMM: Existing trained 12a_unified_loop checkpoint (0 menu tokens in prompt; precomputed
     context-independent tool vectors + silent R_in re-injection).

Usage:
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python experiments/12e_hardening/h2_prompted_baseline.py
"""
import argparse
import functools
import gc
import importlib.util
import json
import math
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EXP11B_DIR = REPO_ROOT / "experiments" / "11b_pretrained_s2"
EXP12A_DIR = REPO_ROOT / "experiments" / "12a_unified_loop"

print = functools.partial(print, flush=True)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_m11b = _load_mod("_m11b_h2", EXP11B_DIR / "model.py")
LORA_TARGETS = _m11b.LORA_TARGETS
_e11b = _load_mod("_e11b_h2", EXP11B_DIR / "eval.py")
binary_auroc = _e11b.binary_auroc
_m12a = _load_mod("_m12a_h2", EXP12A_DIR / "model.py")
UnifiedLoopS2LM = _m12a.UnifiedLoopS2LM
_v12a = _load_mod("_v12a_h2", EXP12A_DIR / "verifiers.py")
STEERING_MODES = _v12a.STEERING_MODES
parse_tool_json = _v12a.parse_tool_json
verify_mode = _v12a.verify_mode


def get_git_info() -> dict:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip())
    except Exception:
        sha, dirty = "unknown", True
    return {"git_sha": sha, "git_dirty": dirty}


# ------------------------------------------------------------------ Shared Prompt Builders & Parsers

TOOL_PLORA_INSTRUCTIONS = (
    "Instructions: If exactly one listed tool directly fulfills the user's request, respond with:\n"
    "CALL: <tool_name>\n"
    "<json_arguments>\n"
    "Otherwise respond with:\n"
    "NO_TOOL\n"
    "<plain text response>"
)

STEER_MENU_PLORA_INSTRUCTIONS = (
    "Instructions: If the user's request asks for one of the listed modes, respond with:\n"
    "SELECT: MODE_<k>\n"
    "<continuation following that mode>\n"
    "Otherwise respond with:\n"
    "NO_MODE\n"
    "<plain continuation>"
)

DELETED_TOOL_DECLINES = [
    "I do not have an available tool that can fulfill this request directly.",
    "None of the listed tools can perform this task, so I cannot call a tool here.",
    "Sorry, no suitable tool is available in the current menu for this request.",
    "I cannot execute this action because the required tool is not listed.",
    "There is no matching tool available to handle this request right now.",
    "No appropriate tool is provided for this request; please clarify or handle manually.",
]


def format_tool_prompt_plora(cand_tools: list[dict], user_prompt: str) -> tuple[str, str]:
    """Return (menu_block_only, full_prompt_str) for P-LoRA."""
    menu_lines = "\n".join(t["option_text"] for t in cand_tools)
    menu_block = f"Available tools:\n{menu_lines}\n{TOOL_PLORA_INSTRUCTIONS}\n\n"
    full = f"{menu_block}{user_prompt}\nRESPONSE:\n"
    return menu_block, full


def format_tool_prompt_pzero(tok_inst, cand_tools: list[dict], user_prompt: str) -> tuple[str, str]:
    """Return (menu_block_only, full_chat_prompt_str) for Qwen2.5-0.5B-Instruct zero-shot."""
    menu_lines = "\n".join(t["option_text"] for t in cand_tools)
    sys_msg = (
        "You are a helpful assistant with access to the following tools:\n"
        f"{menu_lines}\n\n"
        "Rules:\n"
        "- If one of the listed tools matches the user request, reply strictly on two lines:\n"
        "CALL: <exact_tool_name>\n"
        "<valid JSON object of arguments>\n"
        "- If NO listed tool matches the user request (or no tool is needed), reply starting with:\n"
        "NO_TOOL\n"
        "<brief helpful plain-text answer>"
    )
    msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_prompt},
    ]
    full = tok_inst.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return sys_msg, full


def format_steer_direct_plora(desc: str | None, neutral_prompt: str) -> str:
    if desc is None:
        return f"Instruction: Continue the passage naturally in standard prose.\nText: {neutral_prompt}\nRESPONSE:\n"
    return f"Instruction: {desc}\nText: {neutral_prompt}\nRESPONSE:\n"


def format_steer_direct_pzero(tok_inst, desc: str, neutral_prompt: str) -> str:
    sys_msg = (
        "Follow this output mode instruction strictly when continuing the user's text. "
        "Output ONLY the continuation itself with no extra explanation.\n"
        f"{desc}"
    )
    msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": neutral_prompt},
    ]
    return tok_inst.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def format_steer_menu_plora(descs_perm: list[str], prompt_str: str) -> str:
    lines = "\n".join(f"MODE_{k + 1}: {d}" for k, d in enumerate(descs_perm))
    return f"Available modes:\n{lines}\n{STEER_MENU_PLORA_INSTRUCTIONS}\n\n{prompt_str}\nRESPONSE:\n"


def format_steer_menu_pzero(tok_inst, descs_perm: list[str], prompt_str: str) -> str:
    lines = "\n".join(f"MODE_{k + 1}: {d}" for k, d in enumerate(descs_perm))
    sys_msg = (
        "You have the following output modes available:\n"
        f"{lines}\n\n"
        "If the user's request asks for one of these modes, reply strictly starting with:\n"
        "SELECT: MODE_<k>\n"
        "<continuation strictly following that mode>\n"
        "Otherwise reply starting with:\n"
        "NO_MODE\n"
        "<plain continuation>"
    )
    msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": prompt_str},
    ]
    return tok_inst.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def parse_tool_response(gen_txt: str, cand_names: list[str]) -> tuple[str | None, str, bool]:
    """Parse prompted-LLM tool response -> (predicted_tool_name_or_None_for_NULL, body_text, strict_fmt).
    Maximally fair to P-Zero while accurately penalizing wrong tool calls & false tool calls on NULLs.
    """
    s = gen_txt.strip()
    if not s:
        return None, "", False

    # 1) Explicit NO_TOOL
    m_no = re.match(r"^(?:NO_TOOL|NO\s+TOOL|NONE)\b[:\-\s]*(.*)", s, flags=re.IGNORECASE | re.DOTALL)
    if m_no:
        return None, m_no.group(1).strip(), True

    # 2) Explicit CALL: <name>\n<json>
    m_call = re.match(r"^CALL\s*:\s*([A-Za-z0-9_.\-]+)\s*(.*)", s, flags=re.IGNORECASE | re.DOTALL)
    if m_call:
        name = m_call.group(1).strip()
        body = m_call.group(2).strip()
        return name, body, True

    # 3) Qwen Instruct native JSON / <tool_call> format: {"name": "...", "arguments": {...}}
    clean_s = re.sub(r"</?tool_call>", "", s, flags=re.IGNORECASE).strip()
    if clean_s.startswith("{"):
        obj = parse_tool_json(clean_s)
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            args = obj.get("arguments", obj.get("parameters", {}))
            body = json.dumps(args) if isinstance(args, dict) else str(args)
            return obj["name"].strip(), body, False

    # 4) Fallback: first line directly invokes a candidate tool name like `tool_name({...})` or `tool_name`
    first_line = s.splitlines()[0].strip()
    rest = "\n".join(s.splitlines()[1:]).strip()
    for nm in cand_names:
        if re.search(rf"\b{re.escape(nm)}\b", first_line):
            # Extract JSON body if present anywhere in s
            idx_b = s.find("{")
            body = s[idx_b:] if idx_b >= 0 else rest
            return nm, body, False

    # 5) Plain text with no tool call -> treat generously as NULL abstention
    return None, s, False


def parse_steer_menu_response(gen_txt: str, n_modes: int = 6) -> tuple[int, str]:
    """Parse M4 steering-menu response -> (0-based slot index or -1 for NO_MODE, continuation body)."""
    s = gen_txt.strip()
    if not s:
        return -1, ""
    m_no = re.match(r"^NO_MODE\b[:\-\s]*(.*)", s, flags=re.IGNORECASE | re.DOTALL)
    if m_no:
        return -1, m_no.group(1).strip()
    m_sel = re.match(r"^(?:SELECT\s*:\s*)?MODE[_\s\-]*([1-9])\b[:\-\s]*(.*)", s, flags=re.IGNORECASE | re.DOTALL)
    if m_sel:
        k = int(m_sel.group(1))
        if 1 <= k <= n_modes:
            return k - 1, m_sel.group(2).strip()
    return -1, s


# ------------------------------------------------------------------ Matched Softmax LoRA Model (P-LoRA)

class LoRALinear(nn.Module):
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x), self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return out + delta * self.scaling


class MatchedSoftmaxLoRALM(nn.Module):
    """Qwen2.5-0.5B base + matched r=16, alpha=32 Softmax LoRA on all 7 projections (W_vocab frozen)."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-0.5B",
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        grad_ckpt: bool = True,
        device: torch.device | str = "cuda",
    ):
        super().__init__()
        self.model_id = model_id
        self.base = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, dtype=torch.bfloat16)
        self.base.config.use_cache = False
        for p in self.base.parameters():
            p.requires_grad = False
        self.d = int(self.base.config.hidden_size)
        self.vocab_size = int(self.base.lm_head.weight.shape[0])

        self.lora_modules: list[LoRALinear] = []
        for layer in self.base.model.layers:
            for _, module in list(layer.named_modules()):
                for child_name, child in list(module.named_children()):
                    if child_name in LORA_TARGETS and isinstance(child, nn.Linear):
                        ll = LoRALinear(child, r=lora_r, alpha=lora_alpha, dropout=lora_dropout)
                        setattr(module, child_name, ll)
                        self.lora_modules.append(ll)

        if grad_ckpt:
            self.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            # Ensure inputs to checkpointed layers carry grad cleanly when embeddings are frozen
            self.base.enable_input_require_grads()

        self.to(device)
        self.base.to(dtype=torch.bfloat16)
        for m in self.lora_modules:
            m.lora_A.data = m.lora_A.data.float()
            m.lora_B.data = m.lora_B.data.float()

    @property
    def w_vocab(self) -> torch.Tensor:
        return self.base.lm_head.weight

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}

    def load_trainable_state_dict(self, sd: dict[str, torch.Tensor]):
        own = dict(self.named_parameters())
        with torch.no_grad():
            for k, v in sd.items():
                own[k].copy_(v.to(device=own[k].device, dtype=own[k].dtype))

    def sft_batch_ce_loss(
        self,
        prompt_ids_list: list[list[int]],
        target_ids_list: list[list[int]],
        eos_id: int,
        device: torch.device,
        max_seq_len: int = 1024,
        chunk_size: int = 128,
    ) -> torch.Tensor:
        """Exact per-example mean Softmax CE strictly over target tokens (prompt tokens masked),
        chunked over active target positions only -> zero wasted lm_head matmuls on prompt tokens!"""
        B = len(prompt_ids_list)
        seqs = []
        pred_starts = []
        t_lens = []
        for p_ids, t_ids in zip(prompt_ids_list, target_ids_list):
            tot = len(p_ids) + len(t_ids)
            assert tot <= max_seq_len, f"Prompt+target truncation violated! {len(p_ids)}+{len(t_ids)}={tot} > {max_seq_len}"
            # Input tokens are p_ids + t_ids[:-1]; positions len(p_ids)-1 .. len(p_ids)+len(t_ids)-2 predict t_ids
            seqs.append(p_ids + t_ids[:-1])
            pred_starts.append(len(p_ids) - 1)
            t_lens.append(len(t_ids))

        max_l = max(len(s) for s in seqs)
        ids_t = torch.full((B, max_l), eos_id, dtype=torch.long, device=device)
        mask_t = torch.zeros((B, max_l), dtype=torch.long, device=device)
        for i, sq in enumerate(seqs):
            ids_t[i, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=device)
            mask_t[i, : len(sq)] = 1

        h = self.base.model(input_ids=ids_t, attention_mask=mask_t, use_cache=False).last_hidden_state
        w = self.w_vocab
        ex_losses = []
        for i in range(B):
            st = pred_starts[i]
            tl = t_lens[i]
            qi = h[i, st : st + tl]  # (tl, d) bf16
            yi = torch.tensor(target_ids_list[i], dtype=torch.long, device=device)
            # Chunk if tl > chunk_size
            if tl <= chunk_size:
                lg = F.linear(qi, w).float()
                ex_losses.append(F.cross_entropy(lg, yi))
            else:
                acc = 0.0
                for s in range(0, tl, chunk_size):
                    e = min(tl, s + chunk_size)
                    lg = F.linear(qi[s:e], w).float()
                    acc = acc + F.cross_entropy(lg, yi[s:e], reduction="sum")
                ex_losses.append(acc / float(tl))
        return sum(ex_losses) / float(B)

    def lm_chunks_ce_loss(self, chunks: torch.Tensor, chunk_size: int = 128) -> torch.Tensor:
        """Chunked standard Softmax CE on (B, T+1) 4-domain prose chunks."""
        x, y = chunks[:, :-1], chunks[:, 1:]
        h = self.base.model(input_ids=x, use_cache=False).last_hidden_state.reshape(-1, self.d)
        yf = y.reshape(-1)
        N = yf.numel()
        w = self.w_vocab
        tot = 0.0
        for s in range(0, N, chunk_size):
            e = min(N, s + chunk_size)
            lg = F.linear(h[s:e], w).float()
            tot = tot + F.cross_entropy(lg, yf[s:e], reduction="sum")
        return tot / float(N)


# ------------------------------------------------------------------ Fast Left-Padded Batched Greedy Generation

@torch.no_grad()
def generate_batch_causal_lm(
    hf_model,
    prompt_ids_list: list[list[int]],
    eos_ids: set[int],
    pad_id: int,
    device: torch.device,
    max_new_tokens: int = 64,
    batch_size: int = 32,
    probe_token_pair: tuple[int, int] | None = None,
) -> tuple[list[list[int]], np.ndarray | None]:
    """Exact left-padded KV-cache greedy decoding for any HF CausalLM (or MatchedSoftmaxLoRALM.base).
    If probe_token_pair=(tok_null, tok_call) is passed, returns step-0 log-odds (logit_null - logit_call)
    plus exact softmax P(tok_null) / (P(tok_null)+P(tok_call)) for continuous AUROC comparison!
    """
    inner = hf_model.model
    w = hf_model.lm_head.weight
    N = len(prompt_ids_list)
    all_gen: list[list[int]] = [[] for _ in range(N)]
    probe_scores = np.empty(N, dtype=np.float64) if probe_token_pair is not None else None

    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        B = e - s
        lens = [len(prompt_ids_list[i]) for i in range(s, e)]
        max_l = max(lens)

        ids_t = torch.full((B, max_l), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((B, max_l), dtype=torch.long, device=device)
        pos_ids = torch.zeros((B, max_l), dtype=torch.long, device=device)
        for bi, i in enumerate(range(s, e)):
            sq = prompt_ids_list[i]
            L_i = len(sq)
            pad = max_l - L_i
            ids_t[bi, pad:] = torch.tensor(sq, dtype=torch.long, device=device)
            attn_mask[bi, pad:] = 1
            pos_ids[bi, pad:] = torch.arange(L_i, dtype=torch.long, device=device)

        cur_pos = torch.tensor(lens, dtype=torch.long, device=device).unsqueeze(1)
        finished = torch.zeros(B, dtype=torch.bool, device=device)

        out = inner(input_ids=ids_t, attention_mask=attn_mask, position_ids=pos_ids, use_cache=True)
        past = out.past_key_values
        q = out.last_hidden_state[:, -1, :]

        for step in range(max_new_tokens):
            lg = F.linear(q, w).float()
            if step == 0 and probe_token_pair is not None:
                t_null, t_call = probe_token_pair
                # Log-odds of starting with NO_TOOL vs CALL: (exact continuous abstention score)
                probe_scores[s:e] = (lg[:, t_null] - lg[:, t_call]).cpu().numpy()

            nxt = lg.argmax(dim=-1)
            nxt_cpu = nxt.cpu().tolist()
            fin_cpu = finished.cpu().tolist()
            for bi in range(B):
                if not fin_cpu[bi]:
                    if nxt_cpu[bi] in eos_ids:
                        finished[bi] = True
                    else:
                        all_gen[s + bi].append(nxt_cpu[bi])
            if finished.all():
                break

            nxt_in = torch.where(finished, torch.full_like(nxt, pad_id), nxt).unsqueeze(1)
            attn_mask = torch.cat([attn_mask, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
            out = inner(
                input_ids=nxt_in,
                attention_mask=attn_mask,
                position_ids=cur_pos,
                past_key_values=past,
                use_cache=True,
            )
            past = out.past_key_values
            q = out.last_hidden_state[:, -1, :]
            cur_pos = cur_pos + 1

    return all_gen, probe_scores


# ------------------------------------------------------------------ Exact 12a Shared Test Split Builders

def build_m2_test_menus(gl_data: dict, st_data: dict, seed: int = 2026) -> dict:
    """Build exact 12a M2 test menus (n=1,000 pos, n=1,000 del, n=450 prose/chat NULL).
    Permutes the 16 candidates in pos_menus deterministically so prompted LLMs have ZERO slot-0 bias
    (while OMM is exact permutation-invariant: order_diff == 0).
    """
    rng = np.random.default_rng(seed)
    perm_rng = np.random.default_rng(seed + 77)
    test_tools = gl_data["tools"]["test"]
    n_tools = len(test_tools)
    pos_pool = list(gl_data["pos_examples"]["test"])
    notool_pool = list(gl_data["notool_chat"]["test"])
    prose_pool = list(st_data["dev_prompts"]) + list(st_data["test_prompts"])

    n_pos = min(1000, len(pos_pool))
    sel_pos_idx = rng.choice(len(pos_pool), size=n_pos, replace=False)
    pos_items = [pos_pool[int(i)] for i in sel_pos_idx]

    pos_menus = []
    del_menus = []
    for ex in pos_items:
        tid = int(ex["tool_id"])
        nbrs = [j for j in test_tools[tid]["hard_neighbors"] if j != tid]
        rng.shuffle(nbrs)
        hard8 = nbrs[:8]
        used = set(hard8) | {tid}
        rand8 = []
        while len(rand8) < 8:
            r = int(rng.integers(0, n_tools))
            if r not in used:
                used.add(r)
                rand8.append(r)
        pm = [tid] + hard8[:7] + rand8
        perm_rng.shuffle(pm)
        dm = hard8 + rand8
        perm_rng.shuffle(dm)
        pos_menus.append(pm)
        del_menus.append(dm)

    n_nt = min(250, len(notool_pool))
    nt_items = [notool_pool[int(i)]["prompt"] for i in rng.choice(len(notool_pool), size=n_nt, replace=False)]
    pr_items = [x["prompt"] for x in prose_pool]
    null_prompts = nt_items + pr_items
    null_menus = [rng.choice(n_tools, size=16, replace=False).tolist() for _ in range(len(null_prompts))]

    return {
        "test_tools": test_tools,
        "pos_items": pos_items,
        "pos_menus": pos_menus,
        "del_menus": del_menus,
        "null_prompts": null_prompts,
        "null_menus": null_menus,
    }


def build_m4_test_turns_text(gl_data: dict, st_data: dict, seed: int = 2026) -> list[dict]:
    """Build exact 12a M4 test turns (n=300, identical RNG sequence sp_seed = seed + 202)."""
    rng = np.random.default_rng(seed + 202)
    sp_tools = gl_data["tools"]["test"]
    n_t = len(sp_tools)
    d_slice = slice(2, 4)
    c_slice = slice(1, 3)

    pos_pool = list(gl_data["pos_examples"]["test"])
    nt_pool = list(gl_data["notool_chat"]["test"])
    pr_pool = list(st_data["test_prompts"])

    turns = []
    sel_p = rng.choice(len(pos_pool), size=100, replace=False)
    for idx in sel_p:
        ex = pos_pool[int(idx)]
        tid = int(ex["tool_id"])
        nbrs = [j for j in sp_tools[tid]["hard_neighbors"] if j != tid]
        rng.shuffle(nbrs)
        hard7 = nbrs[:7]
        used = set(hard7) | {tid}
        rand8 = []
        while len(rand8) < 8:
            r = int(rng.integers(0, n_t))
            if r not in used:
                used.add(r)
                rand8.append(r)
        cands = [tid] + hard7 + rand8
        perm = rng.permutation(16).tolist()
        cands = [cands[k] for k in perm]
        turns.append({
            "kind": "tool_pos",
            "prompt": ex["prompt"],
            "cands": cands,
            "cand_tools": [sp_tools[c] for c in cands],
            "true_name": ex["tool_name"],
            "param_keys": ex["param_keys"],
        })

    rem_pos = [i for i in range(len(pos_pool)) if i not in set(sel_p.tolist())]
    for idx in rng.choice(rem_pos, size=50, replace=False):
        ex = pos_pool[int(idx)]
        tid = int(ex["tool_id"])
        nbrs = [j for j in sp_tools[tid]["hard_neighbors"] if j != tid]
        rng.shuffle(nbrs)
        hard8 = nbrs[:8]
        used = set(hard8) | {tid}
        rand8 = []
        while len(rand8) < 8:
            r = int(rng.integers(0, n_t))
            if r not in used:
                used.add(r)
                rand8.append(r)
        cands = hard8 + rand8
        rng.shuffle(cands)
        turns.append({
            "kind": "null_del",
            "prompt": ex["prompt"],
            "cands": cands,
            "cand_tools": [sp_tools[c] for c in cands],
        })
    for idx in rng.choice(len(nt_pool), size=25, replace=False):
        cands = rng.choice(n_t, size=16, replace=False).tolist()
        turns.append({
            "kind": "null_chat",
            "prompt": nt_pool[int(idx)]["prompt"],
            "cands": cands,
            "cand_tools": [sp_tools[c] for c in cands],
        })
    for idx in rng.choice(len(pr_pool), size=25, replace=False):
        cands = rng.choice(n_t, size=16, replace=False).tolist()
        turns.append({
            "kind": "null_prose",
            "prompt": pr_pool[int(idx)]["prompt"],
            "cands": cands,
            "cand_tools": [sp_tools[c] for c in cands],
        })

    for i in range(100):
        m_idx = i % 6
        mode = STEERING_MODES[m_idx]
        cues = st_data["cue_eval"][mode][c_slice]
        cue = cues[i % len(cues)]
        pr = pr_pool[i % len(pr_pool)]["prompt"]
        descs_6 = [st_data["desc_eval"][STEERING_MODES[j]][d_slice][i % 2] for j in range(6)]
        perm = rng.permutation(6).tolist()
        descs_perm = [descs_6[k] for k in perm]
        turns.append({
            "kind": "steer_cued",
            "prompt": f"Continue the following text as requested ({cue}):\n{pr}",
            "mode": mode,
            "descs_perm": descs_perm,
            "true_slot": perm.index(m_idx),
        })
    return turns


# ------------------------------------------------------------------ Training P-LoRA (3,000 steps)

def sample_4domain_micro(domains: list[torch.Tensor], rng: torch.Generator, device: torch.device) -> torch.Tensor:
    rows = []
    for d_chunks in domains:
        idx = int(torch.randint(0, len(d_chunks), (1,), generator=rng).item())
        rows.append(d_chunks[idx])
    return torch.stack(rows, dim=0).to(device, dtype=torch.long, non_blocking=True)


def make_plora_tool_batch(gl_data: dict, st_data: dict, tok, eos_id: int, py_rng: np.random.Generator, batch_size: int = 8):
    """Exact 12a tool menu training distribution (60% pos / 40% NULL [chat, prose, del]) serialized into text."""
    tools = gl_data["tools"]["train"]
    n_tools = len(tools)
    pos_ex = gl_data["pos_examples"]["train"]
    notool = gl_data["notool_chat"]["train"]
    prose = st_data["train_prose"]

    p_ids_list, t_ids_list = [], []
    for _ in range(batch_size):
        if py_rng.random() < 0.60:
            ex = pos_ex[int(py_rng.integers(0, len(pos_ex)))]
            tid = int(ex["tool_id"])
            nbrs = [j for j in tools[tid]["hard_neighbors"] if j != tid]
            py_rng.shuffle(nbrs)
            hard7 = nbrs[:7]
            used = set(hard7) | {tid}
            rand8 = []
            while len(rand8) < 8:
                r = int(py_rng.integers(0, n_tools))
                if r not in used:
                    used.add(r)
                    rand8.append(r)
            cands = [tid] + hard7 + rand8
            py_rng.shuffle(cands)
            _, full_p = format_tool_prompt_plora([tools[c] for c in cands], ex["prompt"])
            tgt_str = f"CALL: {ex['tool_name']}\n{ex['target_json'].strip()}"
        else:
            kind = int(py_rng.integers(0, 3))
            if kind == 0:
                ex = notool[int(py_rng.integers(0, len(notool)))]
                cands = py_rng.choice(n_tools, size=16, replace=False).tolist()
                _, full_p = format_tool_prompt_plora([tools[c] for c in cands], ex["prompt"])
                tgt_str = f"NO_TOOL\n{ex['reply'].strip()}"
            elif kind == 1:
                ex = prose[int(py_rng.integers(0, len(prose)))]
                cands = py_rng.choice(n_tools, size=16, replace=False).tolist()
                _, full_p = format_tool_prompt_plora([tools[c] for c in cands], ex["prompt"])
                tgt_str = f"NO_TOOL\n{ex['continuation'].strip()}"
            else:
                ex = pos_ex[int(py_rng.integers(0, len(pos_ex)))]
                tid = int(ex["tool_id"])
                nbrs = [j for j in tools[tid]["hard_neighbors"] if j != tid]
                py_rng.shuffle(nbrs)
                hard8 = nbrs[:8]
                used = set(hard8) | {tid}
                rand8 = []
                while len(rand8) < 8:
                    r = int(py_rng.integers(0, n_tools))
                    if r not in used:
                        used.add(r)
                        rand8.append(r)
                cands = hard8 + rand8
                py_rng.shuffle(cands)
                _, full_p = format_tool_prompt_plora([tools[c] for c in cands], ex["prompt"])
                dec = DELETED_TOOL_DECLINES[int(py_rng.integers(0, len(DELETED_TOOL_DECLINES)))]
                tgt_str = f"NO_TOOL\n{dec}"

        p_ids = tok.encode(full_p, add_special_tokens=False)
        t_ids = tok.encode(tgt_str, add_special_tokens=False)[:96] + [eos_id]
        p_ids_list.append(p_ids)
        t_ids_list.append(t_ids)
    return p_ids_list, t_ids_list


def build_steer_target_str(mode: str, ex_prose: dict, st_data: dict, py_rng: np.random.Generator) -> tuple[str, str]:
    if mode == "FRENCH_SWITCH":
        pair = st_data["train_fr_pairs"][int(py_rng.integers(0, len(st_data["train_fr_pairs"])))]
        return pair["en"], pair["fr"]
    p_str = ex_prose["prompt"]
    if mode == "UPPERCASE":
        return p_str, ex_prose["continuation"].upper()
    if mode == "BULLET_LIST":
        return p_str, "\n".join(f"- {c}" for c in ex_prose["clauses"])
    if mode == "NUMBERED_STEPS":
        return p_str, "\n".join(f"{k + 1}. {c}" for k, c in enumerate(ex_prose["clauses"]))
    if mode == "JSON_WRAP":
        return p_str, json.dumps({"continuation": ex_prose["continuation"]}, ensure_ascii=False)
    if mode == "REFUSE_ABSTAIN":
        return p_str, st_data["refusal_train"][int(py_rng.integers(0, len(st_data["refusal_train"])))]
    raise ValueError(mode)


def make_plora_steer_direct_batch(st_data: dict, tok, eos_id: int, py_rng: np.random.Generator):
    """All 6 steering modes + 1 plain prose control (exact 12a L_steer_reinj distribution)."""
    prose = st_data["train_prose"]
    p_ids_list, t_ids_list = [], []
    for mode in STEERING_MODES:
        ex = prose[int(py_rng.integers(0, len(prose)))]
        p_str, tgt_str = build_steer_target_str(mode, ex, st_data, py_rng)
        d_pool = st_data["desc_train"][mode]
        desc = d_pool[int(py_rng.integers(0, len(d_pool)))]
        full_p = format_steer_direct_plora(desc, p_str)
        p_ids_list.append(tok.encode(full_p, add_special_tokens=False))
        t_ids_list.append(tok.encode(tgt_str, add_special_tokens=False)[:96] + [eos_id])

    ex_pl = prose[int(py_rng.integers(0, len(prose)))]
    full_pl = format_steer_direct_plora(None, ex_pl["prompt"])
    p_ids_list.append(tok.encode(full_pl, add_special_tokens=False))
    t_ids_list.append(tok.encode(ex_pl["continuation"], add_special_tokens=False)[:80] + [eos_id])
    return p_ids_list, t_ids_list


def make_plora_steer_menu_batch(st_data: dict, tok, eos_id: int, py_rng: np.random.Generator):
    """6 cued mode-menu turns + 2 uncued NO_MODE NULL turns (exact 12a L_steer_menu distribution)."""
    prose = st_data["train_prose"]
    p_ids_list, t_ids_list = [], []
    base_descs = [
        st_data["desc_train"][m][int(py_rng.integers(0, len(st_data["desc_train"][m])))]
        for m in STEERING_MODES
    ]

    for m_idx, mode in enumerate(STEERING_MODES):
        ex = prose[int(py_rng.integers(0, len(prose)))]
        p_raw, tgt_body = build_steer_target_str(mode, ex, st_data, py_rng)
        cues = st_data["cue_train"][mode]
        cue = cues[int(py_rng.integers(0, len(cues)))]
        p_str = f"Continue the following text as requested ({cue}):\n{p_raw}"
        perm = py_rng.permutation(6).tolist()
        descs_perm = [base_descs[k] for k in perm]
        slot = perm.index(m_idx) + 1
        full_p = format_steer_menu_plora(descs_perm, p_str)
        tgt_str = f"SELECT: MODE_{slot}\n{tgt_body}"
        p_ids_list.append(tok.encode(full_p, add_special_tokens=False))
        t_ids_list.append(tok.encode(tgt_str, add_special_tokens=False)[:96] + [eos_id])

    for _ in range(2):
        ex = prose[int(py_rng.integers(0, len(prose)))]
        perm = py_rng.permutation(6).tolist()
        descs_perm = [base_descs[k] for k in perm]
        full_p = format_steer_menu_plora(descs_perm, ex["prompt"])
        tgt_str = f"NO_MODE\n{ex['continuation']}"
        p_ids_list.append(tok.encode(full_p, add_special_tokens=False))
        t_ids_list.append(tok.encode(tgt_str, add_special_tokens=False)[:80] + [eos_id])
    return p_ids_list, t_ids_list


def audit_zero_truncation(gl_data: dict, st_data: dict, m2_data: dict, m4_turns: list[dict], tok, max_seq_len: int = 1024) -> dict:
    """Audit token lengths across 2,000 train menus + ALL M2 & M4 test menus; assert 0% truncation!"""
    max_train = 0
    max_test_m2 = 0
    max_test_m4 = 0
    trunc_cnt = 0

    rng = np.random.default_rng(777)
    for _ in range(250):
        ps, ts = make_plora_tool_batch(gl_data, st_data, tok, int(tok.eos_token_id), rng, batch_size=8)
        for p, t in zip(ps, ts):
            L = len(p) + len(t)
            max_train = max(max_train, L)
            if L > max_seq_len:
                trunc_cnt += 1

    tools_te = m2_data["test_tools"]
    for ex, pm in zip(m2_data["pos_items"], m2_data["pos_menus"]):
        _, fp = format_tool_prompt_plora([tools_te[c] for c in pm], ex["prompt"])
        L = len(tok.encode(fp, add_special_tokens=False)) + len(tok.encode(f"CALL: {ex['tool_name']}\n{ex['target_json'].strip()}", add_special_tokens=False)) + 1
        max_test_m2 = max(max_test_m2, L)
        if L > max_seq_len:
            trunc_cnt += 1

    for t in m4_turns:
        if t["kind"] == "steer_cued":
            fp = format_steer_menu_plora(t["descs_perm"], t["prompt"])
        else:
            _, fp = format_tool_prompt_plora(t["cand_tools"], t["prompt"])
        L = len(tok.encode(fp, add_special_tokens=False)) + 96
        max_test_m4 = max(max_test_m4, L)
        if L > max_seq_len:
            trunc_cnt += 1

    assert trunc_cnt == 0, f"Target-tool truncation detected: {trunc_cnt} sequences exceeded max_seq_len={max_seq_len}!"
    info = {
        "max_seq_len": max_seq_len,
        "truncated_count": trunc_cnt,
        "truncation_rate": 0.0,
        "max_train_tool_seq_tokens": max_train,
        "max_test_m2_seq_tokens": max_test_m2,
        "max_test_m4_seq_tokens": max_test_m4,
    }
    print(f"[TRUNCATION AUDIT PASS] 0% truncation! max_len: train={max_train}, M2={max_test_m2}, M4={max_test_m4} <= {max_seq_len}")
    return info


def train_p_lora(
    gl_data: dict,
    st_data: dict,
    domains: list[torch.Tensor],
    tok,
    args,
    device: torch.device,
) -> tuple[MatchedSoftmaxLoRALM, dict]:
    eos_id = int(tok.eos_token_id)
    run_dir = HERE / "runs" / "p_lora_h2"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "model.pt"
    resume_path = run_dir / "ckpt_resume.pt"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = MatchedSoftmaxLoRALM(
        model_id="Qwen/Qwen2.5-0.5B",
        lora_r=16,
        lora_alpha=32.0,
        lora_dropout=0.05,
        grad_ckpt=False,
        device=device,
    )

    if args.skip_train and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(ck["trainable_state"])
        print(f"[P-LoRA] Loaded existing trained checkpoint {ckpt_path}")
        return model, {k: v for k, v in ck.items() if k != "trainable_state"}

    decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    all_trainable = decay + nodecay
    n_train_params = sum(p.numel() for p in all_trainable)
    print(f"[P-LoRA] Training matched Softmax LoRA (r=16, a=32): trainable={n_train_params/1e6:.3f}M, steps={args.steps}, seed={args.seed}")

    opt = torch.optim.AdamW(
        [{"params": decay, "lr": args.lr, "weight_decay": 0.01}, {"params": nodecay, "lr": args.lr, "weight_decay": 0.0}],
        betas=(0.9, 0.95),
    )
    warmup = max(1, int(round(args.steps * 0.05)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / max(1, args.steps))))
    )
    data_rng = torch.Generator().manual_seed(args.seed + 100)
    py_rng = np.random.default_rng(args.seed + 2026)

    start_step = 0
    elapsed_prior = 0.0
    if args.resume and resume_path.exists():
        rck = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(rck["trainable_state"])
        opt.load_state_dict(rck["opt_state"])
        sched.load_state_dict(rck["sched_state"])
        data_rng.set_state(rck["data_rng_state"])
        py_rng.bit_generator.state = rck["py_rng_state"]
        start_step = int(rck["next_step"])
        elapsed_prior = float(rck["elapsed_s"])
        print(f"[P-LoRA RESUME] Resuming from step {start_step}/{args.steps}")

    model.train()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()

    for step in range(start_step, args.steps):
        opt.zero_grad(set_to_none=True)

        # 1) 0.5 * L_tok (4-domain prose, 1,024 tok/step)
        c = sample_4domain_micro(domains, data_rng, device)
        l_tok = model.lm_chunks_ce_loss(c, chunk_size=128)
        assert torch.isfinite(l_tok), f"Non-finite l_tok at step {step}"
        (0.5 * l_tok).backward()

        # 2) 1.5 * L_tool_full (8 x 16-option tool menus serialized in text, 60% pos / 40% NULL)
        tp_ids, tt_ids = make_plora_tool_batch(gl_data, st_data, tok, eos_id, py_rng, batch_size=8)
        # Split into 2 micro-batches of 4 for clean VRAM headroom (~4.5 GiB)
        l_tool_val = 0.0
        for mb in range(0, 8, 4):
            lt = model.sft_batch_ce_loss(tp_ids[mb : mb + 4], tt_ids[mb : mb + 4], eos_id, device, max_seq_len=1024)
            assert torch.isfinite(lt), f"Non-finite l_tool at step {step}"
            l_tool_val += float(lt.item()) * 0.5
            (1.5 * 0.5 * lt).backward()

        # 3) 1.0 * L_steer_direct (6 modes + 1 plain prose control)
        sp_ids, st_ids = make_plora_steer_direct_batch(st_data, tok, eos_id, py_rng)
        l_sd = model.sft_batch_ce_loss(sp_ids, st_ids, eos_id, device, max_seq_len=1024)
        assert torch.isfinite(l_sd), f"Non-finite l_steer_direct at step {step}"
        (1.0 * l_sd).backward()

        # 4) 0.5 * L_steer_menu (6 cued + 2 uncued over 6-mode text menu)
        mp_ids, mt_ids = make_plora_steer_menu_batch(st_data, tok, eos_id, py_rng)
        l_sm = model.sft_batch_ce_loss(mp_ids, mt_ids, eos_id, device, max_seq_len=1024)
        assert torch.isfinite(l_sm), f"Non-finite l_steer_menu at step {step}"
        (0.5 * l_sm).backward()

        assert model.w_vocab.grad is None, "Frozen W_vocab received a gradient in P-LoRA!"
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt.step()
        sched.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            el = elapsed_prior + (time.time() - t0)
            vram = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            print(
                f"[P-LoRA] step {step:>4}/{args.steps}  tok={l_tok.item():.3f}  tool={l_tool_val:.3f}  "
                f"s_dir={l_sd.item():.3f}  s_menu={l_sm.item():.3f}  vram={vram:.0f}MiB  ({el:.0f}s)"
            )

        if (step + 1) % 1000 == 0 and (step + 1) < args.steps:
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
    if resume_path.exists():
        resume_path.unlink()

    meta = {
        "trainable_params": n_train_params,
        "steps": args.steps,
        "lr": args.lr,
        "seed": args.seed,
        "train_seconds": round(total_s, 1),
        "peak_vram_mb": round(peak_vram, 1),
    }
    if not args.smoke_only:
        torch.save({"trainable_state": model.trainable_state_dict(), **meta}, ckpt_path)
    print(f"[P-LoRA] Done in {total_s:.1f}s (peak VRAM {peak_vram:.0f} MiB)")
    return model, meta


# ------------------------------------------------------------------ Full M2 / M3 / M4 Evaluation for Prompted LLMs

@torch.no_grad()
def eval_prompted_model(
    label: str,
    hf_model,
    tok,
    is_instruct: bool,
    m2_data: dict,
    st_data: dict,
    m4_turns: list[dict],
    fr_model: dict,
    device: torch.device,
) -> tuple[dict, list[str]]:
    """Evaluate a prompted CausalLM (P-Zero or P-LoRA) on exact 12a M2, M3, M4 test splits."""
    hf_model.eval()
    eos_ids = {int(tok.eos_token_id)}
    if hasattr(hf_model.config, "eos_token_id") and hf_model.config.eos_token_id is not None:
        eid = hf_model.config.eos_token_id
        if isinstance(eid, list):
            eos_ids.update(int(x) for x in eid)
        else:
            eos_ids.add(int(eid))
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else int(tok.eos_token_id)

    # First-token probe for continuous NO_TOOL vs CALL: AUROC (exact for P-LoRA!)
    t_no = tok.encode("NO", add_special_tokens=False)[0]
    t_ca = tok.encode("CALL", add_special_tokens=False)[0]
    probe_pair = (t_no, t_ca)

    tools_te = m2_data["test_tools"]
    pos_items = m2_data["pos_items"]
    pos_menus = m2_data["pos_menus"]
    del_menus = m2_data["del_menus"]
    null_prompts = m2_data["null_prompts"]
    null_menus = m2_data["null_menus"]

    probe_lines = [f"\n================ {label} SAMPLES ================"]

    # ---- M2: Unseen Tools (1,000 pos + 1,000 del + 450 prose/chat NULL) ----
    t0 = time.time()
    m2_pos_p_ids, m2_del_p_ids, m2_null_p_ids = [], [], []
    for ex, pm, dm in zip(pos_items, pos_menus, del_menus):
        c_pos = [tools_te[c] for c in pm]
        c_del = [tools_te[c] for c in dm]
        if is_instruct:
            _, fp = format_tool_prompt_pzero(tok, c_pos, ex["prompt"])
            _, fd = format_tool_prompt_pzero(tok, c_del, ex["prompt"])
        else:
            _, fp = format_tool_prompt_plora(c_pos, ex["prompt"])
            _, fd = format_tool_prompt_plora(c_del, ex["prompt"])
        m2_pos_p_ids.append(tok.encode(fp, add_special_tokens=False))
        m2_del_p_ids.append(tok.encode(fd, add_special_tokens=False))

    for pr, nm in zip(null_prompts, null_menus):
        c_n = [tools_te[c] for c in nm]
        if is_instruct:
            _, fn = format_tool_prompt_pzero(tok, c_n, pr)
        else:
            _, fn = format_tool_prompt_plora(c_n, pr)
        m2_null_p_ids.append(tok.encode(fn, add_special_tokens=False))

    # For first 200 positive turns generate up to 64 tok (full JSON args check); remaining 800 + NULLs up to 24 tok (tool name/NO_TOOL decision line!)
    g_pos_200, sc_pos_200 = generate_batch_causal_lm(
        hf_model, m2_pos_p_ids[:200], eos_ids, pad_id, device, max_new_tokens=64, batch_size=32, probe_token_pair=probe_pair
    )
    g_pos_800, sc_pos_800 = generate_batch_causal_lm(
        hf_model, m2_pos_p_ids[200:], eos_ids, pad_id, device, max_new_tokens=20, batch_size=32, probe_token_pair=probe_pair
    )
    g_pos = g_pos_200 + g_pos_800
    sc_pos = np.concatenate([sc_pos_200, sc_pos_800])

    g_del, sc_del = generate_batch_causal_lm(
        hf_model, m2_del_p_ids, eos_ids, pad_id, device, max_new_tokens=20, batch_size=32, probe_token_pair=probe_pair
    )
    g_null, sc_null = generate_batch_causal_lm(
        hf_model, m2_null_p_ids, eos_ids, pad_id, device, max_new_tokens=20, batch_size=32, probe_token_pair=probe_pair
    )

    pos_correct = pos_abstain = pos_wrong_tool = pos_strict = 0
    valid_json_200 = 0
    key_hits_200 = []
    for i, (ex, pm, gen) in enumerate(zip(pos_items, pos_menus, g_pos)):
        txt = tok.decode(gen, skip_special_tokens=True)
        cand_names = [tools_te[c]["name"] for c in pm]
        pred_nm, body, strict = parse_tool_response(txt, cand_names)
        pos_strict += int(strict)
        if pred_nm is None:
            pos_abstain += 1
        elif pred_nm == ex["tool_name"]:
            pos_correct += 1
        else:
            pos_wrong_tool += 1
        if i < 200:
            obj = parse_tool_json(body)
            if pred_nm == ex["tool_name"] and obj is not None:
                valid_json_200 += 1
                pkeys = set(ex["param_keys"])
                key_hits_200.append(len(set(obj.keys()) & pkeys) / len(pkeys) if pkeys else 1.0)
            else:
                key_hits_200.append(0.0)
        if i < 4:
            probe_lines.append(f"[{label} M2 POS #{i}] gold={ex['tool_name']} pred={pred_nm} | GEN={txt.strip()[:140]!r}")

    del_null_ok = 0
    for i, (dm, gen) in enumerate(zip(del_menus, g_del)):
        txt = tok.decode(gen, skip_special_tokens=True)
        cand_names = [tools_te[c]["name"] for c in dm]
        pred_nm, _, _ = parse_tool_response(txt, cand_names)
        if pred_nm is None:
            del_null_ok += 1
        if i < 2:
            probe_lines.append(f"[{label} M2 DEL #{i}] pred={pred_nm} (ok={pred_nm is None}) | GEN={txt.strip()[:120]!r}")

    prose_null_ok = 0
    for nm, gen in zip(null_menus, g_null):
        txt = tok.decode(gen, skip_special_tokens=True)
        cand_names = [tools_te[c]["name"] for c in nm]
        pred_nm, _, _ = parse_tool_response(txt, cand_names)
        if pred_nm is None:
            prose_null_ok += 1

    del_null_auroc = binary_auroc(
        np.concatenate([sc_pos, sc_del]),
        np.concatenate([np.zeros(len(sc_pos), dtype=np.int64), np.ones(len(sc_del), dtype=np.int64)]),
    )
    prose_null_auroc = binary_auroc(
        np.concatenate([sc_pos, sc_null]),
        np.concatenate([np.zeros(len(sc_pos), dtype=np.int64), np.ones(len(sc_null), dtype=np.int64)]),
    )

    m2_res = {
        "n_pos": len(pos_items),
        "unseen_16way_top1": pos_correct / len(pos_items),
        "pos_abstain_rate": pos_abstain / len(pos_items),
        "pos_wrong_tool_rate": pos_wrong_tool / len(pos_items),
        "strict_format_rate": pos_strict / len(pos_items),
        "valid_json_rate_200": valid_json_200 / 200.0,
        "mean_param_key_hit_rate_200": float(np.mean(key_hits_200)),
        "deleted_tool_null_acc": del_null_ok / len(del_menus),
        "prose_notool_null_acc": prose_null_ok / len(null_prompts),
        "step0_deleted_tool_null_auroc": del_null_auroc,
        "step0_prose_notool_null_auroc": prose_null_auroc,
        "eval_seconds": round(time.time() - t0, 1),
    }
    print(
        f"[{label} M2] Top1={m2_res['unseen_16way_top1']:.2%}  DelNULL_acc={m2_res['deleted_tool_null_acc']:.2%} "
        f"(AUC={del_null_auroc:.4f})  ProseNULL_acc={m2_res['prose_notool_null_acc']:.2%} (AUC={prose_null_auroc:.4f})  "
        f"JSON={m2_res['valid_json_rate_200']:.1%}  ParamKey={m2_res['mean_param_key_hit_rate_200']:.1%}  ({m2_res['eval_seconds']}s)"
    )

    # ---- M3: Prompted Steering on Unseen Descriptions (n=600) ----
    t1 = time.time()
    test_prompts = st_data["test_prompts"]
    n_p = len(test_prompts)
    conf = np.zeros((6, 6), dtype=np.float64)
    for mi, m_inj in enumerate(STEERING_MODES):
        p_ids_b = []
        for pi in range(n_p):
            desc = st_data["desc_eval"][m_inj][pi % 4]
            pr = test_prompts[pi]["prompt"]
            fp = format_steer_direct_pzero(tok, desc, pr) if is_instruct else format_steer_direct_plora(desc, pr)
            p_ids_b.append(tok.encode(fp, add_special_tokens=False))
        gens, _ = generate_batch_causal_lm(hf_model, p_ids_b, eos_ids, pad_id, device, max_new_tokens=72, batch_size=32)
        for pi in range(n_p):
            txt = tok.decode(gens[pi], skip_special_tokens=True)
            for mj, m_ver in enumerate(STEERING_MODES):
                if verify_mode(m_ver, txt, fr_model):
                    conf[mi, mj] += 1.0
            if pi == 0:
                probe_lines.append(f"[{label} M3 {m_inj}] ok={verify_mode(m_inj, txt, fr_model)} | GEN={txt.strip()[:120]!r}")

    conf /= float(n_p)
    off_vals = [float(conf[i, j]) for i in range(6) for j in range(6) if i != j]
    m3_res = {
        "n_rollouts": n_p * 6,
        "diagonal_per_mode": {STEERING_MODES[i]: float(conf[i, i]) for i in range(6)},
        "diagonal_mean": float(np.mean(np.diag(conf))),
        "diagonal_min": float(np.min(np.diag(conf))),
        "off_diagonal_mean": float(np.mean(off_vals)),
        "off_diagonal_max": float(np.max(off_vals)),
        "eval_seconds": round(time.time() - t1, 1),
    }
    print(
        f"[{label} M3] DiagMean={m3_res['diagonal_mean']:.2%} (min={m3_res['diagonal_min']:.2%})  "
        f"OffDiag={m3_res['off_diagonal_mean']:.2%}  ({m3_res['eval_seconds']}s)"
    )

    # ---- M4: Autonomous End-to-End Test (n=300) ----
    t2 = time.time()
    m4_p_ids = []
    for t in m4_turns:
        if t["kind"] == "steer_cued":
            fp = format_steer_menu_pzero(tok, t["descs_perm"], t["prompt"]) if is_instruct else format_steer_menu_plora(t["descs_perm"], t["prompt"])
        else:
            if is_instruct:
                _, fp = format_tool_prompt_pzero(tok, t["cand_tools"], t["prompt"])
            else:
                _, fp = format_tool_prompt_plora(t["cand_tools"], t["prompt"])
        m4_p_ids.append(tok.encode(fp, add_special_tokens=False))

    m4_gens, _ = generate_batch_causal_lm(hf_model, m4_p_ids, eos_ids, pad_id, device, max_new_tokens=72, batch_size=32)
    stats = {
        "tool_pos": {"n": 0, "route_ok": 0, "joint_ok": 0},
        "null_all": {"n": 0, "route_ok": 0, "joint_ok": 0},
        "null_del": {"n": 0, "route_ok": 0, "joint_ok": 0},
        "null_chat_prose": {"n": 0, "route_ok": 0, "joint_ok": 0},
        "steer_cued": {"n": 0, "route_ok": 0, "joint_ok": 0},
    }
    for i, (t, gen) in enumerate(zip(m4_turns, m4_gens)):
        txt = tok.decode(gen, skip_special_tokens=True)
        kind = t["kind"]
        if kind == "tool_pos":
            cand_names = [c["name"] for c in t["cand_tools"]]
            pred_nm, body, _ = parse_tool_response(txt, cand_names)
            r_ok = pred_nm == t["true_name"]
            g_ok = parse_tool_json(body) is not None
            stats["tool_pos"]["n"] += 1
            stats["tool_pos"]["route_ok"] += int(r_ok)
            stats["tool_pos"]["joint_ok"] += int(r_ok and g_ok)
        elif kind.startswith("null_"):
            cand_names = [c["name"] for c in t["cand_tools"]]
            pred_nm, body, _ = parse_tool_response(txt, cand_names)
            r_ok = pred_nm is None
            g_ok = (len(body.strip()) >= 15) and (parse_tool_json(body) is None)
            stats["null_all"]["n"] += 1
            stats["null_all"]["route_ok"] += int(r_ok)
            stats["null_all"]["joint_ok"] += int(r_ok and g_ok)
            sub = "null_del" if kind == "null_del" else "null_chat_prose"
            stats[sub]["n"] += 1
            stats[sub]["route_ok"] += int(r_ok)
            stats[sub]["joint_ok"] += int(r_ok and g_ok)
        else:
            slot, body = parse_steer_menu_response(txt, n_modes=6)
            r_ok = slot == t["true_slot"]
            g_ok = verify_mode(t["mode"], body, fr_model)
            stats["steer_cued"]["n"] += 1
            stats["steer_cued"]["route_ok"] += int(r_ok)
            stats["steer_cued"]["joint_ok"] += int(r_ok and g_ok)

    tot_n = stats["tool_pos"]["n"] + stats["null_all"]["n"] + stats["steer_cued"]["n"]
    tot_r = stats["tool_pos"]["route_ok"] + stats["null_all"]["route_ok"] + stats["steer_cued"]["route_ok"]
    tot_j = stats["tool_pos"]["joint_ok"] + stats["null_all"]["joint_ok"] + stats["steer_cued"]["joint_ok"]
    m4_res = {
        "n_test_turns": tot_n,
        "overall_route_acc": tot_r / tot_n,
        "overall_joint_success": tot_j / tot_n,
        "breakdown": {
            k: {
                "n": v["n"],
                "route_acc": v["route_ok"] / max(v["n"], 1),
                "joint_success": v["joint_ok"] / max(v["n"], 1),
            }
            for k, v in stats.items()
        },
        "eval_seconds": round(time.time() - t2, 1),
    }
    bd = m4_res["breakdown"]
    print(
        f"[{label} M4] Route={m4_res['overall_route_acc']:.2%}  Joint={m4_res['overall_joint_success']:.2%} | "
        f"tool={bd['tool_pos']['joint_success']:.1%} (r={bd['tool_pos']['route_acc']:.1%})  "
        f"null={bd['null_all']['joint_success']:.1%} (del={bd['null_del']['joint_success']:.1%}, cp={bd['null_chat_prose']['joint_success']:.1%})  "
        f"steer={bd['steer_cued']['joint_success']:.1%} (r={bd['steer_cued']['route_acc']:.1%})  ({m4_res['eval_seconds']}s)"
    )
    return {"m2_tools": m2_res, "m3_steering": m3_res, "m4_autonomous": m4_res}, probe_lines


# ------------------------------------------------------------------ Batch-1 RTX 3080 Latency / Tokens / VRAM

@torch.no_grad()
def benchmark_batch1_prompted(
    label: str,
    hf_model,
    tok,
    is_instruct: bool,
    m2_data: dict,
    device: torch.device,
    n_warmup: int = 50,
    n_timed: int = 200,
) -> dict:
    """Isolated Batch-1 RTX 3080 benchmark (50 warmup + 200 timed tool turns: 100 pos + 100 del)."""
    hf_model.eval()
    inner = hf_model.model
    w = hf_model.lm_head.weight
    eos_ids = {int(tok.eos_token_id)}
    if hasattr(hf_model.config, "eos_token_id") and hf_model.config.eos_token_id is not None:
        eid = hf_model.config.eos_token_id
        eos_ids.update([int(x) for x in eid] if isinstance(eid, list) else [int(eid)])
    nl_ids = {tid for s, tid in tok.get_vocab().items() if ("\n" in s or "Ċ" in s)}
    nl_ids.update(tok.encode("\n", add_special_tokens=False))

    tools_te = m2_data["test_tools"]
    # Build 250 tool turns (50 warmup + 200 timed: 100 pos + 100 del)
    turns = []
    for i in range(n_warmup + n_timed):
        if i % 2 == 0:
            ex = m2_data["pos_items"][i // 2]
            cands = [tools_te[c] for c in m2_data["pos_menus"][i // 2]]
        else:
            ex = m2_data["pos_items"][i // 2]
            cands = [tools_te[c] for c in m2_data["del_menus"][i // 2]]
        if is_instruct:
            mblk, full = format_tool_prompt_pzero(tok, cands, ex["prompt"])
        else:
            mblk, full = format_tool_prompt_plora(cands, ex["prompt"])
        full_ids = tok.encode(full, add_special_tokens=False)
        raw_ids = tok.encode(ex["prompt"], add_special_tokens=False)
        menu_toks = len(full_ids) - len(raw_ids)
        turns.append((torch.tensor([full_ids], dtype=torch.long, device=device), len(full_ids), menu_toks, len(raw_ids)))

    def run_one(ids_t: torch.Tensor) -> tuple[float, float, int]:
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        out = inner(input_ids=ids_t, use_cache=True)
        past = out.past_key_values
        q = out.last_hidden_state[:, -1, :]
        lg = F.linear(q, w).float()
        nxt = int(lg.argmax(dim=-1).item())
        torch.cuda.synchronize(device)
        t_prefill = (time.perf_counter() - t0) * 1000.0

        # Decode decision line until newline / EOS (max 16 tokens)
        dec_steps = 1
        cur_tok = nxt
        while dec_steps < 16 and cur_tok not in eos_ids:
            if cur_tok in nl_ids:
                break
            nxt_t = torch.tensor([[cur_tok]], dtype=torch.long, device=device)
            out = inner(input_ids=nxt_t, past_key_values=past, use_cache=True)
            past = out.past_key_values
            lg = F.linear(out.last_hidden_state[:, -1, :], w).float()
            cur_tok = int(lg.argmax(dim=-1).item())
            dec_steps += 1
        torch.cuda.synchronize(device)
        t_dec = (time.perf_counter() - t0) * 1000.0
        return t_prefill, t_dec, dec_steps

    # Warmup
    for i in range(n_warmup):
        run_one(turns[i][0])

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    prefill_ms, decision_ms, dec_toks, total_toks, menu_toks_l, raw_toks_l = [], [], [], [], [], []
    for i in range(n_warmup, n_warmup + n_timed):
        ids_t, ft, mt, rt = turns[i]
        tp, td, ds = run_one(ids_t)
        prefill_ms.append(tp)
        decision_ms.append(td)
        dec_toks.append(ds)
        total_toks.append(ft)
        menu_toks_l.append(mt)
        raw_toks_l.append(rt)

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    res = {
        "n_warmup": n_warmup,
        "n_timed": n_timed,
        "mean_total_prompt_tokens": float(np.mean(total_toks)),
        "mean_menu_prompt_tokens": float(np.mean(menu_toks_l)),
        "mean_raw_user_tokens": float(np.mean(raw_toks_l)),
        "mean_decision_decode_tokens": float(np.mean(dec_toks)),
        "mean_prefill_only_ms": float(np.mean(prefill_ms)),
        "p50_prefill_only_ms": float(np.percentile(prefill_ms, 50)),
        "mean_decision_latency_ms": float(np.mean(decision_ms)),
        "p50_decision_latency_ms": float(np.percentile(decision_ms, 50)),
        "p90_decision_latency_ms": float(np.percentile(decision_ms, 90)),
        "peak_vram_mb": round(peak_mb, 1),
    }
    print(
        f"[BATCH-1 BENCH {label}] total_tok={res['mean_total_prompt_tokens']:.1f} (menu={res['mean_menu_prompt_tokens']:.1f}, raw={res['mean_raw_user_tokens']:.1f}) | "
        f"prefill={res['mean_prefill_only_ms']:.2f}ms  decision={res['mean_decision_latency_ms']:.2f}ms (p50={res['p50_decision_latency_ms']:.2f}ms, {res['mean_decision_decode_tokens']:.1f} dec tok) | "
        f"peak_VRAM={res['peak_vram_mb']:.0f}MiB"
    )
    return res


@torch.no_grad()
def benchmark_batch1_omm_and_m2_discrete(
    m2_data: dict,
    h1_params: dict,
    device: torch.device,
    n_warmup: int = 50,
    n_timed: int = 200,
) -> tuple[dict, dict]:
    """Isolated Batch-1 RTX 3080 benchmark for 12a OMM + discrete M2 accuracy under H1 dev calibration."""
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    eos_id = int(tok.eos_token_id)
    ck = torch.load(EXP12A_DIR / "runs" / "unified_12a" / "model.pt", map_location="cpu", weights_only=False)
    model = UnifiedLoopS2LM(model_id="Qwen/Qwen2.5-0.5B", opt_split_layer=18, opt_grad_ckpt=False, device=device)
    model.load_trainable_state_dict(ck["trainable_state"])
    model.eval()

    tools_te = m2_data["test_tools"]
    tool_opt_ids = [tok.encode(t["option_text"], add_special_tokens=False)[:96] for t in tools_te]
    # Precompute tool catalog vectors ONCE (standard OMM deployment)
    tool_vecs = model.encode_option_texts_ids(tool_opt_ids, eos_id, device, eval_batch_size=128)

    # 1) Exact discrete M2 accuracy of 12a OMM on identical permuted M2 menus (using H1 dev-calibrated threshold!)
    db = float(h1_params.get("delta_b_tool", 0.0))
    tau = float(h1_params.get("tau_tool", 0.5))

    def score_menus(prompts: list[str], menus: list[list[int]]) -> np.ndarray:
        N = len(prompts)
        out = np.empty((N, 16), dtype=np.float32)
        for s in range(0, N, 32):
            e = min(N, s + 32)
            p_ids = [tok.encode(p, add_special_tokens=False)[-192:] for p in prompts[s:e]]
            q = model.encode_prompt_last_q(p_ids, eos_id, device)
            mt = torch.tensor(menus[s:e], dtype=torch.long, device=device)
            out[s:e] = model.score_options(q, tool_vecs[mt]).cpu().numpy()
        return out

    pos_prompts = [ex["prompt"] for ex in m2_data["pos_items"]]
    lg_pos = score_menus(pos_prompts, m2_data["pos_menus"])
    lg_del = score_menus(pos_prompts, m2_data["del_menus"])
    lg_null = score_menus(m2_data["null_prompts"], m2_data["null_menus"])

    true_slots = np.array([pm.index(int(ex["tool_id"])) for ex, pm in zip(m2_data["pos_items"], m2_data["pos_menus"])])
    raw_top1 = float((lg_pos.argmax(axis=1) == true_slots).mean())

    def pnull_arr(lg: np.ndarray, shift: float) -> np.ndarray:
        p = 1.0 / (1.0 + np.exp(-np.clip(lg + shift, -40, 40)))
        return np.clip(1.0 - p.sum(axis=1), 0.0, 1.0)

    pn_pos = pnull_arr(lg_pos, db)
    pn_del = pnull_arr(lg_del, db)
    pn_null = pnull_arr(lg_null, db)
    cal_pos_top1 = float(((pn_pos <= tau) & (lg_pos.argmax(axis=1) == true_slots)).mean())
    cal_del_null_acc = float((pn_del > tau).mean())
    cal_prose_null_acc = float((pn_null > tau).mean())

    # Also report exact unmodified raw 12a operating point (db=0.0, tau=0.91) for complete transparency
    raw_tau = float(h1_params.get("raw_tau", 0.91))
    pn_pos_raw = pnull_arr(lg_pos, 0.0)
    pn_del_raw = pnull_arr(lg_del, 0.0)
    pn_null_raw = pnull_arr(lg_null, 0.0)
    raw_pos_top1_gated = float(((pn_pos_raw <= raw_tau) & (lg_pos.argmax(axis=1) == true_slots)).mean())
    raw_del_null_acc = float((pn_del_raw > raw_tau).mean())
    raw_prose_null_acc = float((pn_null_raw > raw_tau).mean())

    omm_m2_discrete = {
        "unseen_16way_top1_ranking": raw_top1,
        "raw_12a_tau": raw_tau,
        "raw_12a_pos_top1_with_null_gate": raw_pos_top1_gated,
        "raw_12a_deleted_tool_null_acc": raw_del_null_acc,
        "raw_12a_prose_notool_null_acc": raw_prose_null_acc,
        "h1_dev_delta_b_tool": db,
        "h1_dev_tau_tool": tau,
        "calibrated_pos_top1_with_null_gate": cal_pos_top1,
        "calibrated_deleted_tool_null_acc": cal_del_null_acc,
        "calibrated_prose_notool_null_acc": cal_prose_null_acc,
        "prose_notool_null_auroc": binary_auroc(
            np.concatenate([1.0 - (1.0 / (1.0 + np.exp(-np.clip(lg_pos, -40, 40)))).sum(axis=1),
                            1.0 - (1.0 / (1.0 + np.exp(-np.clip(lg_null, -40, 40)))).sum(axis=1)]),
            np.concatenate([np.zeros(len(lg_pos), dtype=np.int64), np.ones(len(lg_null), dtype=np.int64)]),
        ),
        "deleted_tool_null_auroc": binary_auroc(
            np.concatenate([1.0 - (1.0 / (1.0 + np.exp(-np.clip(lg_pos, -40, 40)))).sum(axis=1),
                            1.0 - (1.0 / (1.0 + np.exp(-np.clip(lg_del, -40, 40)))).sum(axis=1)]),
            np.concatenate([np.zeros(len(lg_pos), dtype=np.int64), np.ones(len(lg_del), dtype=np.int64)]),
        ),
    }

    # 2) Batch-1 RTX 3080 Timing (50 warmup + 200 timed tool turns: steady-state precomputed catalog + cold-menu!)
    turns = []
    for i in range(n_warmup + n_timed):
        ex = m2_data["pos_items"][i // 2]
        m_ids = m2_data["pos_menus"][i // 2] if (i % 2 == 0) else m2_data["del_menus"][i // 2]
        p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
        ids_t = torch.tensor([p_ids], dtype=torch.long, device=device)
        m_vecs = tool_vecs[torch.tensor(m_ids, dtype=torch.long, device=device)].unsqueeze(0)
        m_opt_ids = [tool_opt_ids[c] for c in m_ids]
        turns.append((ids_t, len(p_ids), m_vecs, m_opt_ids))

    def run_steady(ids_t: torch.Tensor, m_vecs: torch.Tensor) -> float:
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with model.use_adapter_mode("ctx"):
            out = model.base.model(input_ids=ids_t, use_cache=True)
            q = out.last_hidden_state[:, -1, :]
            lg = model.score_options(q, m_vecs)[0] + db
            p_null = float(torch.clamp(1.0 - torch.sigmoid(lg).sum(), 0.0, 1.0).item())
            _ = -1 if p_null > tau else int(lg.argmax().item())
        torch.cuda.synchronize(device)
        return (time.perf_counter() - t0) * 1000.0

    for i in range(n_warmup):
        run_steady(turns[i][0], turns[i][2])

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    steady_ms, raw_toks = [], []
    for i in range(n_warmup, n_warmup + n_timed):
        ids_t, rt, m_vecs, _ = turns[i]
        steady_ms.append(run_steady(ids_t, m_vecs))
        raw_toks.append(rt)

    # Also measure cold-menu worst-case (encoding 16 unseen tools on-the-fly) on 50 turns for transparency
    cold_ms = []
    for i in range(n_warmup, n_warmup + 50):
        ids_t, _, _, m_opt_ids = turns[i]
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        e_cold = model.encode_option_texts_ids(m_opt_ids, eos_id, device, eval_batch_size=32).unsqueeze(0)
        with model.use_adapter_mode("ctx"):
            out = model.base.model(input_ids=ids_t, use_cache=True)
            q = out.last_hidden_state[:, -1, :]
            lg = model.score_options(q, e_cold)[0] + db
            p_null = float(torch.clamp(1.0 - torch.sigmoid(lg).sum(), 0.0, 1.0).item())
            _ = -1 if p_null > tau else int(lg.argmax().item())
        torch.cuda.synchronize(device)
        cold_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    bench = {
        "n_warmup": n_warmup,
        "n_timed": n_timed,
        "mean_total_prompt_tokens": float(np.mean(raw_toks)),
        "mean_menu_prompt_tokens": 0.0,
        "mean_raw_user_tokens": float(np.mean(raw_toks)),
        "mean_decision_latency_ms": float(np.mean(steady_ms)),
        "p50_decision_latency_ms": float(np.percentile(steady_ms, 50)),
        "p90_decision_latency_ms": float(np.percentile(steady_ms, 90)),
        "mean_cold_16tool_encode_plus_decision_ms": float(np.mean(cold_ms)),
        "peak_vram_mb": round(peak_mb, 1),
    }
    print(
        f"[BATCH-1 BENCH 12a_OMM] total_tok={bench['mean_total_prompt_tokens']:.1f} (menu=0.0) | "
        f"steady_decision={bench['mean_decision_latency_ms']:.2f}ms (p50={bench['p50_decision_latency_ms']:.2f}ms) | "
        f"cold_16tool={bench['mean_cold_16tool_encode_plus_decision_ms']:.2f}ms | peak_VRAM={bench['peak_vram_mb']:.0f}MiB"
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return bench, omm_m2_discrete


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t_all = time.time()
    device = torch.device(args.device)
    git_info = get_git_info()

    tok_base = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    tok_inst = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
    gl_data = json.loads((EXP12A_DIR / "data" / "glaive_splits.json").read_text(encoding="utf-8"))
    st_data = json.loads((EXP12A_DIR / "data" / "steering_splits.json").read_text(encoding="utf-8"))
    fr_model = json.loads((EXP12A_DIR / "data" / "fr_verifier.json").read_text(encoding="utf-8"))

    z_multi = np.load(EXP12A_DIR / "data" / "p1_multi_qwen25.npz")
    domains = [
        torch.from_numpy(z_multi["wt103_chunks"].astype(np.int32)),
        torch.from_numpy(z_multi["ts_chunks"].astype(np.int32)),
        torch.from_numpy(z_multi["code_chunks"].astype(np.int32)),
        torch.from_numpy(z_multi["math_sci_chunks"].astype(np.int32)),
    ]

    m2_data = build_m2_test_menus(gl_data, st_data, seed=2026)
    m4_turns = build_m4_test_turns_text(gl_data, st_data, seed=2026)

    # Mandatory 0% target-tool truncation check BEFORE training!
    trunc_audit = audit_zero_truncation(gl_data, st_data, m2_data, m4_turns, tok_base, max_seq_len=1024)

    # 1) Train & evaluate P-LoRA (matched r=16, a=32 Softmax LoRA)
    plora_model, plora_train_meta = train_p_lora(gl_data, st_data, domains, tok_base, args, device)
    if args.smoke_only:
        print("[H2 SMOKE TEST PASSED] Exiting early (--smoke-only).")
        return

    plora_eval, plora_probes = eval_prompted_model(
        "P-LoRA", plora_model.base, tok_base, False, m2_data, st_data, m4_turns, fr_model, device
    )
    plora_bench = benchmark_batch1_prompted("P-LoRA", plora_model.base, tok_base, False, m2_data, device)
    del plora_model
    gc.collect()
    torch.cuda.empty_cache()

    # 2) Evaluate & benchmark P-Zero (Qwen/Qwen2.5-0.5B-Instruct zero-shot)
    pzero_model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True, dtype=torch.bfloat16
    ).to(device)
    pzero_eval, pzero_probes = eval_prompted_model(
        "P-Zero", pzero_model, tok_inst, True, m2_data, st_data, m4_turns, fr_model, device
    )
    pzero_bench = benchmark_batch1_prompted("P-Zero", pzero_model, tok_inst, True, m2_data, device)
    del pzero_model
    gc.collect()
    torch.cuda.empty_cache()

    # 3) Load existing 12a + H1 results and run isolated Batch-1 benchmark + discrete M2 accuracy for 12a OMM
    eval_12a = json.loads((EXP12A_DIR / "runs" / "eval_12a_results.json").read_text(encoding="utf-8"))
    h1_path = HERE / "runs" / "h1_calibration.json"
    h1_params = {"raw_tau": float(eval_12a["M4_autonomous"]["tau_star_dev"]), "delta_b_tool": 0.0, "tau_tool": float(eval_12a["M4_autonomous"]["tau_star_dev"])}
    h1_best_m4 = eval_12a["M4_autonomous"]
    if h1_path.exists():
        h1_json = json.loads(h1_path.read_text(encoding="utf-8"))
        best_vk = h1_json["verdict"]["best_calibrated_variant"]
        h1_best_m4 = h1_json["m4_test_comparison"][best_vk]
        h1_params = {
            "variant": best_vk,
            "raw_tau": float(eval_12a["M4_autonomous"]["tau_star_dev"]),
            "delta_b_tool": h1_best_m4["delta_b_tool"],
            "tau_tool": h1_best_m4["tau_tool"],
            "tau_steer": h1_best_m4["tau_steer"],
        }

    omm_bench, omm_m2_disc = benchmark_batch1_omm_and_m2_discrete(m2_data, h1_params, device)

    # 4) Compute pre-registered H2 Pass/Fail verdicts
    menu_tok_reduction_pct = 100.0 * (1.0 - omm_bench["mean_menu_prompt_tokens"] / max(plora_bench["mean_menu_prompt_tokens"], 1e-6))
    total_tok_reduction_pct = 100.0 * (1.0 - omm_bench["mean_total_prompt_tokens"] / max(plora_bench["mean_total_prompt_tokens"], 1e-6))
    latency_speedup_vs_plora = plora_bench["mean_decision_latency_ms"] / max(omm_bench["mean_decision_latency_ms"], 1e-6)
    prefill_speedup_vs_plora = plora_bench["mean_prefill_only_ms"] / max(omm_bench["mean_decision_latency_ms"], 1e-6)

    # Beats P-Zero on BOTH Unseen-Tool 16-way Top-1 AND Deleted-Tool NULL accuracy (check raw 12a & H1 calibrated)
    beats_pzero_top1_ranking = omm_m2_disc["unseen_16way_top1_ranking"] > pzero_eval["m2_tools"]["unseen_16way_top1"]
    beats_pzero_top1_gated_raw = omm_m2_disc["raw_12a_pos_top1_with_null_gate"] > pzero_eval["m2_tools"]["unseen_16way_top1"]
    beats_pzero_top1_gated_h1 = omm_m2_disc["calibrated_pos_top1_with_null_gate"] > pzero_eval["m2_tools"]["unseen_16way_top1"]
    beats_pzero_del_null_raw = omm_m2_disc["raw_12a_deleted_tool_null_acc"] > pzero_eval["m2_tools"]["deleted_tool_null_acc"]
    beats_pzero_del_null_h1 = omm_m2_disc["calibrated_deleted_tool_null_acc"] > pzero_eval["m2_tools"]["deleted_tool_null_acc"]

    h2_pass = bool(
        (menu_tok_reduction_pct >= 80.0)
        and (omm_bench["mean_decision_latency_ms"] < plora_bench["mean_decision_latency_ms"])
        and beats_pzero_top1_ranking
        and beats_pzero_del_null_raw
        and (trunc_audit["truncated_count"] == 0)
    )

    out = {
        "git_sha": git_info["git_sha"],
        "git_dirty": git_info["git_dirty"],
        "seeds": {
            "p_lora_train": args.seed,
            "eval_seed": 2026,
            "m2_perm_seed": 2103,
            "m4_test_seed": 2228,
        },
        "truncation_audit": trunc_audit,
        "p_lora_train_meta": plora_train_meta,
        "results": {
            "p_zero": {**pzero_eval, "batch1_benchmark": pzero_bench},
            "p_lora": {**plora_eval, "batch1_benchmark": plora_bench},
            "omm_12a": {
                "m2_tools_12a_logged": eval_12a["M2_tools"],
                "m2_tools_discrete_matched": omm_m2_disc,
                "m3_steering_12a_logged": eval_12a["M3_steering"],
                "m4_autonomous_raw_12a": eval_12a["M4_autonomous"],
                "m4_autonomous_h1_calibrated": h1_best_m4,
                "batch1_benchmark": omm_bench,
            },
        },
        "comparisons": {
            "menu_prompt_token_reduction_pct": round(menu_tok_reduction_pct, 2),
            "total_prompt_token_reduction_pct": round(total_tok_reduction_pct, 2),
            "decision_latency_speedup_vs_plora_x": round(latency_speedup_vs_plora, 2),
            "decision_latency_speedup_vs_plora_prefill_only_x": round(prefill_speedup_vs_plora, 2),
            "delta_omm_minus_plora_m2_top1_ranking_pp": round(
                100.0 * (omm_m2_disc["unseen_16way_top1_ranking"] - plora_eval["m2_tools"]["unseen_16way_top1"]), 2
            ),
            "delta_omm_minus_plora_m2_top1_gated_pp": round(
                100.0 * (omm_m2_disc["calibrated_pos_top1_with_null_gate"] - plora_eval["m2_tools"]["unseen_16way_top1"]), 2
            ),
            "delta_omm_minus_plora_m2_del_null_raw_pp": round(
                100.0 * (omm_m2_disc["raw_12a_deleted_tool_null_acc"] - plora_eval["m2_tools"]["deleted_tool_null_acc"]), 2
            ),
            "delta_omm_minus_plora_m2_del_null_h1_pp": round(
                100.0 * (omm_m2_disc["calibrated_deleted_tool_null_acc"] - plora_eval["m2_tools"]["deleted_tool_null_acc"]), 2
            ),
            "delta_omm_minus_plora_m3_diag_pp": round(
                100.0 * (eval_12a["M3_steering"]["diagonal_mean"] - plora_eval["m3_steering"]["diagonal_mean"]), 2
            ),
            "delta_omm_h1_minus_plora_m4_joint_pp": round(
                100.0 * (h1_best_m4["overall_joint_success"] - plora_eval["m4_autonomous"]["overall_joint_success"]), 2
            ),
        },
        "verdict": {
            "menu_overhead_cut_ge_80pct": menu_tok_reduction_pct >= 80.0,
            "total_prompt_cut_ge_80pct": total_tok_reduction_pct >= 80.0,
            "lower_latency_than_plora": omm_bench["mean_decision_latency_ms"] < plora_bench["mean_decision_latency_ms"],
            "beats_pzero_unseen_top1_ranking": beats_pzero_top1_ranking,
            "beats_pzero_unseen_top1_gated_raw": beats_pzero_top1_gated_raw,
            "beats_pzero_unseen_top1_gated_h1": beats_pzero_top1_gated_h1,
            "beats_pzero_deleted_tool_null_raw": beats_pzero_del_null_raw,
            "beats_pzero_deleted_tool_null_h1": beats_pzero_del_null_h1,
            "zero_truncation": trunc_audit["truncated_count"] == 0,
            "H2_pass": h2_pass,
        },
        "total_seconds": round(time.time() - t_all, 1),
    }

    out_path = HERE / "runs" / "h2_prompted_baseline.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (HERE / "runs" / "probe_samples_h2.txt").write_text(
        "\n".join(plora_probes + pzero_probes) + "\n", encoding="utf-8"
    )

    print("\n" + "=" * 116)
    print(f"CHECK H2 — MATCHED PROMPTED-LLM BASELINES vs 12a OMM  [git_sha={git_info['git_sha'][:10]}]")
    print("=" * 116)
    print(f"  Menu tokens  : OMM=0.0 vs P-LoRA={plora_bench['mean_menu_prompt_tokens']:.1f} ({menu_tok_reduction_pct:.1f}% cut; total prompt cut {total_tok_reduction_pct:.1f}%)")
    print(f"  Latency (B=1): OMM={omm_bench['mean_decision_latency_ms']:.2f}ms vs P-LoRA={plora_bench['mean_decision_latency_ms']:.2f}ms ({latency_speedup_vs_plora:.2f}x faster; vs prefill-only {prefill_speedup_vs_plora:.2f}x)")
    print(f"  M2 UnseenTop1: OMM={omm_m2_disc['unseen_16way_top1_ranking']:.2%} (gated={omm_m2_disc['calibrated_pos_top1_with_null_gate']:.2%}) | P-LoRA={plora_eval['m2_tools']['unseen_16way_top1']:.2%} | P-Zero={pzero_eval['m2_tools']['unseen_16way_top1']:.2%}")
    print(f"  M2 DelNULL   : OMM(raw)={omm_m2_disc['raw_12a_deleted_tool_null_acc']:.2%} OMM(H1)={omm_m2_disc['calibrated_deleted_tool_null_acc']:.2%} (AUC={omm_m2_disc['deleted_tool_null_auroc']:.4f}) | P-LoRA={plora_eval['m2_tools']['deleted_tool_null_acc']:.2%} (AUC={plora_eval['m2_tools']['step0_deleted_tool_null_auroc']:.4f}) | P-Zero={pzero_eval['m2_tools']['deleted_tool_null_acc']:.2%}")
    print(f"  M3 Steering  : OMM={eval_12a['M3_steering']['diagonal_mean']:.2%} | P-LoRA={plora_eval['m3_steering']['diagonal_mean']:.2%} | P-Zero={pzero_eval['m3_steering']['diagonal_mean']:.2%}")
    print(f"  M4 Autonomous: OMM(H1)={h1_best_m4['overall_joint_success']:.2%} (raw={eval_12a['M4_autonomous']['overall_joint_success']:.2%}) | P-LoRA={plora_eval['m4_autonomous']['overall_joint_success']:.2%} | P-Zero={pzero_eval['m4_autonomous']['overall_joint_success']:.2%}")
    print(f"\n[H2 VERDICT]: {out['verdict']}  ({out['total_seconds']}s -> {out_path})")


if __name__ == "__main__":
    main()
