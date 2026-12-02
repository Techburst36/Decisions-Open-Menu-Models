#!/usr/bin/env python3
"""500-step warm-started A/B probe: Decoupled h23 Reinjection (K=1 vs K=8) + Key-Contrastive Loss.

Warm-starts from unified_12f_v4_aligned/ckpt_resume.pt (@1000) so trunk + routing are already
converged, then trains a decoupled MultiSlotReinjectionHead directly on h23 (bypassing the
256-d routing bottleneck) with in-batch same-prompt key-swap pairs and 3x key-token weighting.
"""
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import EXP12A_DIR, get_git_info, print, write_json  # noqa: E402
import train_12f as t12f  # noqa: E402
import train_12f_aligned as t12a  # noqa: E402
from diag_alignment import KEY_SWAP_PAIRS, parse_json_dict  # noqa: E402

UnifiedLoopS2LM = t12f.UnifiedLoopS2LM
chunked_s2_bce_loss = t12f.chunked_s2_bce_loss
STEERING_MODES = t12f.STEERING_MODES
MENU_SIZES = t12f.MENU_SIZES
MENU_PROBS = t12f.MENU_PROBS

SWAP_PREFIXES = [
    "target", "input", "user", "item", "source", "dest", "primary", "main",
    "query", "filter", "start", "end", "max", "min", "unit", "code",
    "client", "order", "record", "field", "param", "val", "loc", "ref",
]
SWAP_SUFFIXES = [
    "name", "id", "val", "key", "str", "num", "text", "city", "date",
    "code", "type", "amount", "addr", "sym", "title", "tag", "label", "info",
]


class MultiSlotReinjectionHead(nn.Module):
    """Cross-attends K learned queries directly over h23 (M, L_opt, d) -> (M, K, d) continuous slots."""

    def __init__(self, d: int = 896, num_slots: int = 1, num_heads: int = 8, dropout: float = 0.1, init_embed_rms: float = 0.028):
        super().__init__()
        self.d = d
        self.num_slots = num_slots
        self.in_ln = nn.LayerNorm(d)
        self.queries = nn.Parameter(torch.randn(1, num_slots, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.attn_ln = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
        )
        nn.init.zeros_(self.mlp[3].weight)
        nn.init.zeros_(self.mlp[3].bias)
        self.out_gain = nn.Parameter(torch.full((d,), float(init_embed_rms), dtype=torch.float32))

    def forward(self, h23: torch.Tensor, opt_mask: torch.Tensor) -> torch.Tensor:
        """h23: (M, L, d), opt_mask: (M, L) bool (True=valid) -> (M, K, d) float32."""
        kv = self.in_ln(h23.float())
        q = self.queries.expand(kv.shape[0], -1, -1)
        kpm = ~opt_mask  # True = padded/ignored
        out, _ = self.attn(q, kv, kv, key_padding_mask=kpm, need_weights=False)
        x = out + self.mlp(self.attn_ln(out))
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        return (x / rms) * self.out_gain


def encode_h23_slots(
    model: UnifiedLoopS2LM,
    reinj_head: MultiSlotReinjectionHead,
    opt_ids_list: list[list[int]],
    eos_id: int,
    device: torch.device,
) -> torch.Tensor:
    """Encode option token lists through E_opt backbone -> decoupled K-slot reinj embeddings (M, K, d)."""
    M = len(opt_ids_list)
    max_l = max(len(x) for x in opt_ids_list)
    arr = torch.full((M, max_l), eos_id, dtype=torch.long, device=device)
    mask = torch.zeros((M, max_l), dtype=torch.bool, device=device)
    for i, ids in enumerate(opt_ids_list):
        arr[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        mask[i, : len(ids)] = True
    h23 = model._encode_option_backbone_batch(arr, mask)
    return reinj_head(h23, mask)


def tokenize_with_key_weights(tok, target_json: str, eos_id: int, key_weight: float = 3.0) -> tuple[list[int], list[float]]:
    """Tokenize target_json + EOS and assign key_weight to tokens overlapping JSON key names."""
    enc = tok(target_json, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"][:96]
    offsets = enc["offset_mapping"][:96]

    key_spans = [(m.start(1), m.end(1)) for m in re.finditer(r'"([^"]+)"\s*:', target_json)]
    weights = []
    for s, e in offsets:
        is_key = any(max(s, ks) < min(e, ke) for ks, ke in key_spans)
        weights.append(key_weight if is_key else 1.0)
    ids.append(eos_id)
    weights.append(1.0)
    return ids, weights


def weighted_multislot_s2_loss(
    model: UnifiedLoopS2LM,
    prompt_ids_list: list[list[int]],
    target_ids_list: list[list[int]],
    reinj_slots_list: list[torch.Tensor | None],
    device: torch.device,
    weights_list: list[list[float]] | None = None,
    chunk_size: int = 128,
) -> torch.Tensor:
    """Weighted S2 BCE loss with K-slot continuous reinjection (reinj_slots: (K, d) or None)."""
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    B = len(prompt_ids_list)

    seqs, starts, t_lens = [], [], []
    for i in range(B):
        p_t = torch.tensor(prompt_ids_list[i], dtype=torch.long, device=device)
        t_t = torch.tensor(target_ids_list[i], dtype=torch.long, device=device)
        e_x = emb_layer(p_t)
        e_y_in = emb_layer(t_t[:-1]) if len(t_t) > 1 else torch.empty((0, model.d), dtype=w_dtype, device=device)
        rs = reinj_slots_list[i]
        if rs is not None:
            if rs.ndim == 1:
                rs = rs.unsqueeze(0)
            k = rs.shape[0]
            seq = torch.cat([e_x, rs.to(w_dtype), e_y_in], dim=0)
            st = len(prompt_ids_list[i]) + k - 1
        else:
            seq = torch.cat([e_x, e_y_in], dim=0)
            st = len(prompt_ids_list[i]) - 1
        seqs.append(seq)
        starts.append(st)
        t_lens.append(len(target_ids_list[i]))

    max_len = max(s.shape[0] for s in seqs)
    pad_emb = torch.zeros((B, max_len, model.d), dtype=w_dtype, device=device)
    attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        pad_emb[i, : s.shape[0]] = s
        attn_mask[i, : s.shape[0]] = 1

    with model.use_adapter_mode("ctx"):
        h_all = model.hidden_from_embeds(pad_emb, attention_mask=attn_mask)

    h_cat, y_cat, w_cat = [], [], []
    for i in range(B):
        h_cat.append(h_all[i, starts[i] : starts[i] + t_lens[i]])
        y_cat.append(torch.tensor(target_ids_list[i], dtype=torch.long, device=device))
        if weights_list is not None:
            w_cat.append(torch.tensor(weights_list[i], dtype=torch.float32, device=device))
        else:
            w_cat.append(torch.ones((t_lens[i],), dtype=torch.float32, device=device))

    h_flat = torch.cat(h_cat, dim=0)
    y_flat = torch.cat(y_cat, dim=0)
    w_flat = torch.cat(w_cat, dim=0)
    b_flat = model.context_bias(h_flat).float()

    loss_sum = torch.zeros((), dtype=torch.float32, device=device)
    n_tok = h_flat.shape[0]
    for s in range(0, n_tok, chunk_size):
        e = min(n_tok, s + chunk_size)
        lg = F.linear(h_flat[s:e], model.w_vocab).float() + b_flat[s:e].unsqueeze(1)
        yc = y_flat[s:e]
        pos_lg = lg.gather(1, yc.unsqueeze(1)).squeeze(1)
        # Exact S2 BCE per token: sum_v log(1 + exp(lg_v)) - pos_lg
        tok_loss = F.softplus(lg).sum(dim=-1) - pos_lg
        loss_sum = loss_sum + (tok_loss * w_flat[s:e]).sum()
    return loss_sum / w_flat.sum().clamp_min(1.0)


@torch.no_grad()
def multislot_s2_nll(
    model: UnifiedLoopS2LM,
    prompt_ids: list[int],
    target_ids: list[int],
    reinj_slots: torch.Tensor,
    device: torch.device,
    chunk_size: int = 128,
) -> float:
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    p_t = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    t_t = torch.tensor(target_ids, dtype=torch.long, device=device)
    e_x = emb_layer(p_t)
    e_y_in = emb_layer(t_t[:-1]) if len(t_t) > 1 else torch.empty((0, model.d), dtype=w_dtype, device=device)
    rs = reinj_slots.unsqueeze(0) if reinj_slots.ndim == 1 else reinj_slots
    k = rs.shape[0]
    seq = torch.cat([e_x, rs.to(w_dtype), e_y_in], dim=0).unsqueeze(0)
    st = len(prompt_ids) + k - 1
    with model.use_adapter_mode("ctx"):
        h = model.hidden_from_embeds(seq)[0, st : st + len(target_ids)]
    b = model.context_bias(h).float()
    nll_sum = 0.0
    n_tok = len(target_ids)
    for i in range(0, n_tok, chunk_size):
        j = min(n_tok, i + chunk_size)
        lg = F.linear(h[i:j], model.w_vocab).float() + b[i:j].unsqueeze(1)
        yc = t_t[i:j]
        log_py = F.logsigmoid(lg.gather(1, yc.unsqueeze(1)).squeeze(1)).double()
        p_sum = torch.sigmoid(lg).double().sum(dim=-1)
        nll_sum += (torch.log(p_sum + 1e-12) - log_py).sum().item()
    return nll_sum / n_tok


@torch.no_grad()
def greedy_generate_multislot(
    model: UnifiedLoopS2LM,
    prompt_ids: list[int],
    reinj_slots: torch.Tensor,
    eos_id: int,
    device: torch.device,
    max_new_tokens: int = 48,
) -> list[int]:
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    p_t = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    e_x = emb_layer(p_t)
    rs = reinj_slots.unsqueeze(0) if reinj_slots.ndim == 1 else reinj_slots
    seq = torch.cat([e_x, rs.to(w_dtype)], dim=0).unsqueeze(0)

    gen = []
    with model.use_adapter_mode("ctx"):
        out = model.base.model(inputs_embeds=seq, use_cache=True)
        past = out.past_key_values
        h = out.last_hidden_state[0, -1:]
        for _ in range(max_new_tokens):
            b = model.context_bias(h).float()
            lg = F.linear(h, model.w_vocab).float() + b.unsqueeze(1)
            nxt = int(lg.argmax(dim=-1).item())
            if nxt == eos_id:
                break
            gen.append(nxt)
            nxt_emb = emb_layer(torch.tensor([[nxt]], dtype=torch.long, device=device))
            out = model.base.model(inputs_embeds=nxt_emb, past_key_values=past, use_cache=True)
            past = out.past_key_values
            h = out.last_hidden_state[0, -1:]
    return gen


def make_random_snake_key(existing: set[str], py_rng: np.random.Generator) -> str:
    for _ in range(20):
        p = SWAP_PREFIXES[int(py_rng.integers(0, len(SWAP_PREFIXES)))]
        s = SWAP_SUFFIXES[int(py_rng.integers(0, len(SWAP_SUFFIXES)))]
        cand = f"{p}_{s}" if py_rng.random() < 0.75 else p
        if cand not in existing:
            return cand
    return f"arg_{int(py_rng.integers(10, 999))}"


def compute_key_contrastive_tool_reinj_loss(
    model: UnifiedLoopS2LM,
    reinj_head: MultiSlotReinjectionHead,
    pools: dict,
    tok,
    eos_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
    n_pairs: int = 3,
    key_weight: float = 3.0,
    chunk_size: int = 128,
) -> torch.Tensor:
    """3 real rows + 3 same-prompt key-swapped twins = 6 examples, 3x key-token weighted."""
    pos_ex = pools["pos_train"]
    p_ids_list, t_ids_list, w_list, opt_ids_list = [], [], [], []

    for _ in range(n_pairs):
        ex = pos_ex[int(py_rng.integers(0, len(pos_ex)))]
        p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
        t_ids, w_tok = tokenize_with_key_weights(tok, ex["target_json"], eos_id, key_weight=key_weight)
        opt_ids = pools["iface_opt_ids"][int(ex["interface_id"])]

        p_ids_list.append(p_ids)
        t_ids_list.append(t_ids)
        w_list.append(w_tok)
        opt_ids_list.append(opt_ids)

        # Build same-prompt key-swapped twin
        obj = json.loads(ex["target_json"])
        if isinstance(obj, dict) and len(obj) >= 1:
            keys_in_t = list(obj.keys())
            k_old = keys_in_t[int(py_rng.integers(0, len(keys_in_t)))]
            k_new = make_random_snake_key(set(ex["param_keys"]) | set(keys_in_t), py_rng)

            new_obj = {(k_new if k == k_old else k): v for k, v in obj.items()}
            new_pkeys = [k_new if k == k_old else k for k in ex["param_keys"]]
            py_rng.shuffle(new_pkeys)
            new_opt = f"TOOL: {ex['tool_name']} | {ex['description']} | params: {', '.join(new_pkeys)}"
            new_tjson = " " + json.dumps(new_obj, ensure_ascii=False)

            t_ids2, w_tok2 = tokenize_with_key_weights(tok, new_tjson, eos_id, key_weight=key_weight)
            p_ids_list.append(p_ids)
            t_ids_list.append(t_ids2)
            w_list.append(w_tok2)
            opt_ids_list.append(tok.encode(new_opt, add_special_tokens=False)[:96])

    slots = encode_h23_slots(model, reinj_head, opt_ids_list, eos_id, device)  # (B, K, d)
    return weighted_multislot_s2_loss(
        model,
        p_ids_list,
        t_ids_list,
        [slots[i] for i in range(len(p_ids_list))],
        device,
        weights_list=w_list,
        chunk_size=chunk_size,
    )


def compute_multislot_steer_reinj_loss(
    model: UnifiedLoopS2LM,
    reinj_head: MultiSlotReinjectionHead,
    pools: dict,
    tok,
    eos_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
    cued_prob: float = 0.50,
    chunk_size: int = 128,
) -> torch.Tensor:
    prose = pools["train_prose"]
    p_ids_list, t_ids_list, desc_ids_list = [], [], []
    for mode in STEERING_MODES:
        ex = prose[int(py_rng.integers(0, len(prose)))]
        wrap_cue = bool(py_rng.random() < cued_prob)
        p_ids, t_ids = t12f.build_steering_target_ids_v3(mode, ex, pools, tok, eos_id, py_rng, wrap_with_cue=wrap_cue)
        d_pool = pools["desc_train_ids"][mode]
        d_ids = d_pool[int(py_rng.integers(0, len(d_pool)))]
        p_ids_list.append(p_ids)
        t_ids_list.append(t_ids)
        desc_ids_list.append(d_ids)

    slots = encode_h23_slots(model, reinj_head, desc_ids_list, eos_id, device)
    reinj_list: list[torch.Tensor | None] = [slots[i] for i in range(6)]

    ex_plain = prose[int(py_rng.integers(0, len(prose)))]
    p_ids_list.append(tok.encode(ex_plain["prompt"], add_special_tokens=False)[-128:])
    t_ids_list.append(tok.encode(" " + ex_plain["continuation"], add_special_tokens=False)[:80] + [eos_id])
    reinj_list.append(None)

    return weighted_multislot_s2_loss(model, p_ids_list, t_ids_list, reinj_list, device, chunk_size=chunk_size)


@torch.no_grad()
def eval_12pair_key_swap(model: UnifiedLoopS2LM, reinj_head: MultiSlotReinjectionHead, tok, eos_id: int, device: torch.device) -> dict:
    was_train = model.training
    model.eval()
    reinj_head.eval()

    n_ident, n_switched, n_hits = 0, 0, 0
    cos_rs, inters, details = [], [], []

    for name, desc, query, kA, kB, val in KEY_SWAP_PAIRS:
        oA = f"TOOL: {name} | {desc} | params: {kA}"
        oB = f"TOOL: {name} | {desc} | params: {kB}"
        s_pair = encode_h23_slots(
            model, reinj_head,
            [tok.encode(oA, add_special_tokens=False)[:96], tok.encode(oB, add_special_tokens=False)[:96]],
            eos_id, device,
        )  # (2, K, d)
        cr = F.cosine_similarity(s_pair[0].reshape(1, -1), s_pair[1].reshape(1, -1)).item()
        cos_rs.append(cr)

        p_ids = tok.encode(f"USER: {query}\n\nASSISTANT:", add_special_tokens=False)[-192:]
        vj = int(val) if val.isdigit() else val
        tA = tok.encode(" " + json.dumps({kA: vj}), add_special_tokens=False)[:96] + [eos_id]
        tB = tok.encode(" " + json.dumps({kB: vj}), add_special_tokens=False)[:96] + [eos_id]

        nAA = multislot_s2_nll(model, p_ids, tA, s_pair[0], device)
        nAB = multislot_s2_nll(model, p_ids, tB, s_pair[0], device)
        nBA = multislot_s2_nll(model, p_ids, tA, s_pair[1], device)
        nBB = multislot_s2_nll(model, p_ids, tB, s_pair[1], device)
        inter = 0.5 * ((nAB - nAA) + (nBA - nBB))
        inters.append(inter)

        gA = tok.decode(greedy_generate_multislot(model, p_ids, s_pair[0], eos_id, device), skip_special_tokens=True).strip()
        gB = tok.decode(greedy_generate_multislot(model, p_ids, s_pair[1], eos_id, device), skip_special_tokens=True).strip()
        oA_d, oB_d = parse_json_dict(gA), parse_json_dict(gB)
        hitA = bool(oA_d and kA in oA_d)
        hitB = bool(oB_d and kB in oB_d)
        ident = (gA == gB)
        switched = hitA and hitB and not ident
        n_ident += int(ident)
        n_switched += int(switched)
        n_hits += int(hitA) + int(hitB)
        details.append({"tool": name, "kA": kA, "kB": kB, "cos_r": cr, "int": inter, "switched": switched, "gA": gA, "gB": gB})

    if was_train:
        model.train()
        reinj_head.train()
    return {
        "identical": f"{n_ident}/12",
        "switched": f"{n_switched}/12",
        "key_hits": f"{n_hits}/24",
        "mean_cos_r": float(np.mean(cos_rs)),
        "mean_2x2_int": float(np.mean(inters)),
        "details": details,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--num-slots", type=int, required=True)
    ap.add_argument("--warmstart", default="experiments/12f_v1_1_fixes/runs/unified_12f_v4_aligned/ckpt_resume.pt")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--key-weight", type=float, default=3.0)
    ap.add_argument("--reinj-loss-weight", type=float, default=1.0)
    ap.add_argument("--reinj-lr", type=float, default=3e-4)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    eos_id = int(tok.eos_token_id)

    z_multi = np.load(EXP12A_DIR / "data" / "p1_multi_qwen25.npz")
    domains = [
        torch.from_numpy(z_multi["wt103_chunks"].astype(np.int32)),
        torch.from_numpy(z_multi["ts_chunks"].astype(np.int32)),
        torch.from_numpy(z_multi["code_chunks"].astype(np.int32)),
        torch.from_numpy(z_multi["math_sci_chunks"].astype(np.int32)),
    ]
    gl_data = json.loads((EXP12A_DIR / "data" / "glaive_splits_aligned.json").read_text(encoding="utf-8"))
    st_data = json.loads((EXP12A_DIR / "data" / "steering_splits.json").read_text(encoding="utf-8"))
    pools = t12a.pretokenize_aligned_pools(tok, gl_data, st_data, eos_id)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = UnifiedLoopS2LM(
        model_id="Qwen/Qwen2.5-0.5B", opt_split_layer=18,
        ctx_lora_r=16, ctx_lora_alpha=32.0, opt_lora_r=8, opt_lora_alpha=16.0,
        lora_dropout=0.05, head_dropout=0.10, opt_grad_ckpt=True, device=device,
    )
    ck = torch.load(args.warmstart, map_location="cpu", weights_only=False)
    model.load_trainable_state_dict(ck["trainable_state"])

    reinj_head = MultiSlotReinjectionHead(
        d=model.d, num_slots=args.num_slots, num_heads=8, dropout=0.10, init_embed_rms=model.embed_elem_rms
    ).to(device=device, dtype=torch.float32)

    opt_groups, _ = t12f.configure_v3_regularization_and_optim(
        model, trunk_lr=5e-5, opt_lr=1.5e-4, scalar_lr=5e-3,
        opt_lora_dropout=0.08, opt_head_dropout=0.12, opt_wd=0.015,
    )
    rh_decay = [p for n, p in reinj_head.named_parameters() if p.ndim >= 2]
    rh_nodecay = [p for n, p in reinj_head.named_parameters() if p.ndim < 2]
    opt_groups.append({"params": rh_decay, "lr": args.reinj_lr, "weight_decay": 0.01})
    opt_groups.append({"params": rh_nodecay, "lr": args.reinj_lr, "weight_decay": 0.0})
    all_trainable = [p for g in opt_groups for p in g["params"]]

    warmup_steps = max(1, int(round(args.steps * 0.10)))
    opt = torch.optim.AdamW(opt_groups, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup_steps) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / max(1, args.steps))))
    )
    data_rng = torch.Generator().manual_seed(args.seed + 300)
    py_rng = np.random.default_rng(args.seed + 4040)

    print(f"\n=== PROBE {args.name} (K={args.num_slots} decoupled h23, steps={args.steps}, key_w={args.key_weight}, warmstart={args.warmstart}) ===")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()

    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)

        l_tok_val = 0.0
        for _ in range(2):
            c = t12f.sample_4domain_micro(domains, data_rng, device)
            x, y = c[:, :-1], c[:, 1:]
            with model.use_adapter_mode("ctx"):
                q = model.hidden(x)
                b_q = model.context_bias(q)
                lt = chunked_s2_bce_loss(q, b_q, y, model.w_vocab, chunk_size=128)
            l_tok_val += float(lt.item()) / 2.0
            (0.5 * lt).backward()

        menu_m = int(py_rng.choice(MENU_SIZES, p=MENU_PROBS))
        l_tm, _ = t12a.compute_tool_menu_loss_aligned(
            model, pools, tok, eos_id, py_rng, device, batch_size=8, menu_size=menu_m,
            rank_weight=0.15, null_hinge_weight=0.02, augment=True,
        )
        (1.0 * l_tm).backward()

        l_tr = compute_key_contrastive_tool_reinj_loss(
            model, reinj_head, pools, tok, eos_id, py_rng, device,
            n_pairs=3, key_weight=args.key_weight, chunk_size=128,
        )
        (args.reinj_loss_weight * l_tr).backward()

        l_sr = compute_multislot_steer_reinj_loss(
            model, reinj_head, pools, tok, eos_id, py_rng, device, cued_prob=0.50, chunk_size=128
        )
        (1.0 * l_sr).backward()

        l_sm = t12f.compute_steer_menu_loss_v3(model, pools, tok, eos_id, py_rng, device)
        (0.5 * l_sm).backward()

        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt.step()
        sched.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            el = time.time() - t0
            vram = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
            print(
                f"[{args.name}] step {step:>3}/{args.steps} tok={l_tok_val:.3f} t_menu={l_tm.item():.3f} "
                f"t_reinj={l_tr.item():.3f} s_reinj={l_sr.item():.3f} vram={vram:.0f}MiB ({el:.0f}s)"
            )

    sw = eval_12pair_key_swap(model, reinj_head, tok, eos_id, device)
    print(
        f"\n[RESULT {args.name} K={args.num_slots}] switched={sw['switched']} | identical={sw['identical']} | "
        f"key_hits={sw['key_hits']} | cos_r={sw['mean_cos_r']:.4f} | 2x2_int={sw['mean_2x2_int']:+.4f} nats/tok"
    )
    for d in sw["details"]:
        print(f"  {d['tool']:16s} ({d['kA']} vs {d['kB']:14s}) cos_r={d['cos_r']:.3f} int={d['int']:+.3f} sw={int(d['switched'])} | A={d['gA']} | B={d['gB']}")

    run_dir = HERE / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "trainable_state": model.trainable_state_dict(),
        "reinj_head_state": reinj_head.state_dict(),
        "num_slots": args.num_slots,
        "key_swap": sw,
    }, run_dir / "model.pt")
    write_json(f"probe_{args.name}.json", {"name": args.name, "num_slots": args.num_slots, "key_swap": sw, "seconds": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
