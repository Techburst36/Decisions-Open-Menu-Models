#!/usr/bin/env python3
"""Step 3: 300-step Fork 1 probe — Native-Subspace Continuous Residual (embed_tokens + gate * proj(h23)).

Warm-starts from unified_12f_v4_aligned/ckpt_resume.pt (@1000) for an exact A/B against Fork 2's 300-step probe.
Injects R_in(e_{m*}) + [embed_tokens(param_ids) + gate * proj(h23_param)] directly into inputs_embeds,
preserving Qwen's native copy subspace at step 0 while allowing contextual h23 residuals to blend in.
"""
import argparse
import json
import math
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
from common import EXP12A_DIR, print, write_json  # noqa: E402
import train_12f as t12f  # noqa: E402
import train_12f_aligned as t12a  # noqa: E402
import probe_decoupled_reinj as pdr  # noqa: E402
from diag_alignment import KEY_SWAP_PAIRS, parse_json_dict  # noqa: E402

UnifiedLoopS2LM = t12f.UnifiedLoopS2LM
chunked_s2_bce_loss = t12f.chunked_s2_bce_loss
MENU_SIZES = t12f.MENU_SIZES
MENU_PROBS = t12f.MENU_PROBS


class NativeSubspaceResidualAdapter(nn.Module):
    """Blends contextual h23_param into native embed_tokens(param_ids) via a zero-init gated residual."""

    def __init__(self, d: int = 896, dropout: float = 0.1):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.proj = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
        )
        nn.init.zeros_(self.proj[3].weight)
        nn.init.zeros_(self.proj[3].bias)
        self.gate = nn.Parameter(torch.zeros(d, dtype=torch.float32))

    def forward(self, emb_native: torch.Tensor, h23_param: torch.Tensor) -> tuple[torch.Tensor, float, float]:
        """emb_native, h23_param: (L_p, d) -> blended (L_p, d) in emb_native.dtype."""
        res = self.proj(self.ln(h23_param.float())) * self.gate
        blended = emb_native.float() + res
        emb_rms = float(emb_native.detach().float().pow(2).mean().sqrt().item())
        res_rms = float(res.detach().float().pow(2).mean().sqrt().item())
        return blended.to(emb_native.dtype), res_rms, emb_rms


def split_opt_and_param_ids(tok, opt_text: str) -> tuple[list[int], int]:
    """Tokenize option_text and return (full_ids, param_start_idx) aligned to the 'params:' suffix."""
    marker = "| params:"
    idx = opt_text.lower().find(marker)
    if idx == -1:
        ids = tok.encode(opt_text, add_special_tokens=False)[:96]
        return ids, max(0, len(ids) - 1)
    prefix = opt_text[:idx]
    suffix = opt_text[idx:]
    pre_ids = tok.encode(prefix, add_special_tokens=False)[:64]
    suf_ids = tok.encode(suffix, add_special_tokens=False)[:32]
    if not suf_ids:
        suf_ids = pre_ids[-1:]
    return pre_ids + suf_ids, len(pre_ids)


def build_fork1_slots_batch(
    model: UnifiedLoopS2LM,
    res_adapter: NativeSubspaceResidualAdapter,
    opt_texts: list[str],
    tok,
    eos_id: int,
    device: torch.device,
) -> tuple[list[torch.Tensor], float]:
    """Encode option texts once -> R_in(e_m) + native-subspace residual slots for each option."""
    full_ids_list, p_starts = [], []
    for txt in opt_texts:
        ids, pst = split_opt_and_param_ids(tok, txt)
        full_ids_list.append(ids)
        p_starts.append(pst)

    M = len(full_ids_list)
    max_l = max(len(x) for x in full_ids_list)
    arr = torch.full((M, max_l), eos_id, dtype=torch.long, device=device)
    mask = torch.zeros((M, max_l), dtype=torch.bool, device=device)
    for i, ids in enumerate(full_ids_list):
        arr[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        mask[i, : len(ids)] = True

    h23 = model._encode_option_backbone_batch(arr, mask)  # (M, max_l, d)
    h_bi = model.opt_bi(h23, mask=mask)
    e_tools = model.opt_head.encode_option_rep(h_bi, mask=mask)
    r_vecs = model.reinject_vec(e_tools)

    emb_layer = model.base.model.embed_tokens
    slots_list = []
    ratios = []
    for i, (ids, pst) in enumerate(zip(full_ids_list, p_starts)):
        p_ids = ids[pst:]
        e_nat = emb_layer(torch.tensor(p_ids, dtype=torch.long, device=device))  # (L_p, d)
        h_p = h23[i, pst : pst + len(p_ids)]  # (L_p, d)
        blended, res_rms, emb_rms = res_adapter(e_nat, h_p)
        ratios.append(res_rms / max(1e-8, emb_rms))
        r_1 = r_vecs[i].unsqueeze(0).to(e_nat.dtype)
        slots_list.append(torch.cat([r_1, blended], dim=0))
    return slots_list, float(np.mean(ratios))


def compute_fork1_tool_reinj_loss(
    model: UnifiedLoopS2LM,
    res_adapter: NativeSubspaceResidualAdapter,
    pools: dict,
    tok,
    eos_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
    n_pairs: int = 3,
    key_weight: float = 3.0,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, float]:
    pos_ex = pools["pos_train"]
    p_ids_list, t_ids_list, w_list, opt_texts = [], [], [], []

    for _ in range(n_pairs):
        ex = pos_ex[int(py_rng.integers(0, len(pos_ex)))]
        p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
        t_ids, w_tok = pdr.tokenize_with_key_weights(tok, ex["target_json"], eos_id, key_weight=key_weight)
        pkeys = list(ex["param_keys"])
        py_rng.shuffle(pkeys)
        opt_txt = f"TOOL: {ex['tool_name']} | {ex['description']} | params: {', '.join(pkeys)}"

        p_ids_list.append(p_ids)
        t_ids_list.append(t_ids)
        w_list.append(w_tok)
        opt_texts.append(opt_txt)

        obj = json.loads(ex["target_json"])
        if isinstance(obj, dict) and len(obj) >= 1:
            keys_in_t = list(obj.keys())
            k_old = keys_in_t[int(py_rng.integers(0, len(keys_in_t)))]
            k_new = pdr.make_random_snake_key(set(ex["param_keys"]) | set(keys_in_t), py_rng)
            new_obj = {(k_new if k == k_old else k): v for k, v in obj.items()}
            new_pkeys = [k_new if k == k_old else k for k in ex["param_keys"]]
            py_rng.shuffle(new_pkeys)
            new_opt = f"TOOL: {ex['tool_name']} | {ex['description']} | params: {', '.join(new_pkeys)}"
            new_tjson = " " + json.dumps(new_obj, ensure_ascii=False)
            t_ids2, w_tok2 = pdr.tokenize_with_key_weights(tok, new_tjson, eos_id, key_weight=key_weight)
            p_ids_list.append(p_ids)
            t_ids_list.append(t_ids2)
            w_list.append(w_tok2)
            opt_texts.append(new_opt)

    slots_list, ratio = build_fork1_slots_batch(model, res_adapter, opt_texts, tok, eos_id, device)
    loss = pdr.weighted_multislot_s2_loss(
        model, p_ids_list, t_ids_list, slots_list, device, weights_list=w_list, chunk_size=chunk_size
    )
    return loss, ratio


@torch.no_grad()
def eval_fork1_suite(
    model: UnifiedLoopS2LM,
    res_adapter: NativeSubspaceResidualAdapter,
    gl_data: dict,
    tok,
    eos_id: int,
    device: torch.device,
    n_exec: int = 200,
) -> dict:
    model.eval()
    res_adapter.eval()

    # 1) 12-pair key-swap
    n_sw, n_id, n_hits = 0, 0, 0
    inters, details = [], []
    for name, desc, query, kA, kB, val in KEY_SWAP_PAIRS:
        oA = f"TOOL: {name} | {desc} | params: {kA}"
        oB = f"TOOL: {name} | {desc} | params: {kB}"
        slots_pair, _ = build_fork1_slots_batch(model, res_adapter, [oA, oB], tok, eos_id, device)
        sA, sB = slots_pair[0], slots_pair[1]
        p_ids = tok.encode(f"USER: {query}\n\nASSISTANT:", add_special_tokens=False)[-192:]
        vj = int(val) if val.isdigit() else val
        tA = tok.encode(" " + json.dumps({kA: vj}), add_special_tokens=False)[:96] + [eos_id]
        tB = tok.encode(" " + json.dumps({kB: vj}), add_special_tokens=False)[:96] + [eos_id]

        nAA = pdr.multislot_s2_nll(model, p_ids, tA, sA, device)
        nAB = pdr.multislot_s2_nll(model, p_ids, tB, sA, device)
        nBA = pdr.multislot_s2_nll(model, p_ids, tA, sB, device)
        nBB = pdr.multislot_s2_nll(model, p_ids, tB, sB, device)
        inter = 0.5 * ((nAB - nAA) + (nBA - nBB))
        inters.append(inter)

        gA = tok.decode(pdr.greedy_generate_multislot(model, p_ids, sA, eos_id, device, max_new_tokens=64), skip_special_tokens=True).strip()
        gB = tok.decode(pdr.greedy_generate_multislot(model, p_ids, sB, eos_id, device, max_new_tokens=64), skip_special_tokens=True).strip()
        oA_d, oB_d = parse_json_dict(gA), parse_json_dict(gB)
        hitA = bool(oA_d and kA in oA_d)
        hitB = bool(oB_d and kB in oB_d)
        ident = (gA == gB)
        sw = hitA and hitB and not ident
        n_sw += int(sw)
        n_id += int(ident)
        n_hits += int(hitA) + int(hitB)
        details.append({"tool": name, "kA": kA, "kB": kB, "int": inter, "sw": sw, "gA": gA, "gB": gB})

    # 2) 200 unseen test examples
    rng = np.random.default_rng(2026)
    test_ifaces = gl_data["interfaces"]["test"]
    pos_test = gl_data["pos_examples"]["test"]
    idxs = rng.choice(len(pos_test), size=min(n_exec, len(pos_test)), replace=False)

    n_valid, n_exact, n_sub = 0, 0, 0
    tp, fp, fn = 0, 0, 0
    ratios = []
    for i in idxs:
        ex = pos_test[int(i)]
        iface = test_ifaces[int(ex["interface_id"])]
        p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
        slots_b, ratio = build_fork1_slots_batch(model, res_adapter, [iface["option_text"]], tok, eos_id, device)
        ratios.append(ratio)
        gen_str = tok.decode(
            pdr.greedy_generate_multislot(model, p_ids, slots_b[0], eos_id, device, max_new_tokens=64),
            skip_special_tokens=True,
        ).strip()
        gold_obj = json.loads(ex["target_json"])
        gold_keys = set(gold_obj.keys()) if isinstance(gold_obj, dict) else set()
        schema_keys = set(iface["param_keys"])
        pred_obj = parse_json_dict(gen_str)
        if pred_obj is not None:
            n_valid += 1
            pred_keys = set(pred_obj.keys())
            n_exact += int(pred_keys == gold_keys)
            n_sub += int(pred_keys <= schema_keys)
            tp += len(pred_keys & gold_keys)
            fp += len(pred_keys - gold_keys)
            fn += len(gold_keys - pred_keys)
        else:
            fn += len(gold_keys)

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    n = len(idxs)
    return {
        "key_swap_12": {
            "switched": f"{n_sw}/12",
            "identical": f"{n_id}/12",
            "key_hits": f"{n_hits}/24",
            "mean_2x2_int": float(np.mean(inters)),
        },
        "execution_test": {
            "n_eval": n,
            "valid_json": round(n_valid / n, 4),
            "exact_key_match": round(n_exact / n, 4),
            "schema_compliant_T_sub_C": round(n_sub / n, 4),
            "key_precision": round(prec, 4),
            "key_recall": round(rec, 4),
            "key_f1": round(f1, 4),
            "mean_res_to_emb_rms": round(float(np.mean(ratios)), 4),
        },
        "swap_details": details,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="probe_fork1_native_res")
    ap.add_argument("--warmstart", default="experiments/12f_v1_1_fixes/runs/unified_12f_v4_aligned/ckpt_resume.pt")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--key-weight", type=float, default=3.0)
    ap.add_argument("--res-lr", type=float, default=3e-4)
    ap.add_argument("--log-every", type=int, default=50)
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

    res_adapter = NativeSubspaceResidualAdapter(d=model.d, dropout=0.10).to(device=device, dtype=torch.float32)

    opt_groups, _ = t12f.configure_v3_regularization_and_optim(
        model, trunk_lr=5e-5, opt_lr=1.5e-4, scalar_lr=5e-3,
        opt_lora_dropout=0.08, opt_head_dropout=0.12, opt_wd=0.015,
    )
    opt_groups.append({"params": [p for p in res_adapter.parameters() if p.ndim >= 2], "lr": args.res_lr, "weight_decay": 0.01})
    opt_groups.append({"params": [p for p in res_adapter.parameters() if p.ndim < 2], "lr": args.res_lr, "weight_decay": 0.0})
    all_trainable = [p for g in opt_groups for p in g["params"]]

    warmup_steps = max(1, int(round(args.steps * 0.10)))
    opt = torch.optim.AdamW(opt_groups, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup_steps) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / max(1, args.steps))))
    )
    data_rng = torch.Generator().manual_seed(args.seed + 300)
    py_rng = np.random.default_rng(args.seed + 4040)

    print(f"\n=== STEP 3: FORK 1 PROBE ({args.name}, embed_tokens + gate*proj(h23), steps={args.steps}) ===")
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

        l_tr, res_ratio = compute_fork1_tool_reinj_loss(
            model, res_adapter, pools, tok, eos_id, py_rng, device, n_pairs=3, key_weight=args.key_weight, chunk_size=128
        )
        (1.0 * l_tr).backward()

        l_sr = t12f.compute_steer_reinj_loss_v3(model, pools, tok, eos_id, py_rng, device, cued_prob=0.50, chunk_size=128)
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
                f"t_reinj={l_tr.item():.3f} s_reinj={l_sr.item():.3f} res/emb={res_ratio:.4f} vram={vram:.0f}MiB ({el:.0f}s)"
            )

    res = eval_fork1_suite(model, res_adapter, gl_data, tok, eos_id, device, n_exec=200)
    print("\n=== STEP 3 RESULT: FORK 1 NATIVE-SUBSPACE RESIDUAL ===")
    print(json.dumps({"key_swap_12": res["key_swap_12"], "execution_test": res["execution_test"]}, indent=2))
    for d in res["swap_details"]:
        print(f"  {d['tool']:16s} ({d['kA']} vs {d['kB']:14s}) int={d['int']:+.3f} sw={int(d['sw'])} | A={d['gA']} | B={d['gB']}")

    run_dir = HERE / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "trainable_state": model.trainable_state_dict(),
        "res_adapter_state": res_adapter.state_dict(),
        "eval": res,
    }, run_dir / "model.pt")
    write_json(f"eval_{args.name}.json", {**res, "seconds": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
