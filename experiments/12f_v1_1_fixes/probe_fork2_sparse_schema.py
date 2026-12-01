#!/usr/bin/env python3
"""300-step warm-started Fork 2 probe: Continuous Routing + Lazy O(1) Winning-Tool Schema Hydration.

Warm-starts from unified_12f_v4_aligned/ckpt_resume.pt (@1000).
- Routing (L_tool_menu, L_steer_menu) and steering (L_steer_reinj) stay 100% continuous (0 text).
- Tool execution (L_tool_reinj) injects R_in(e_{m*}) + compact winning-tool param tokens
  (" [PARAMS: k1, k2]") directly into the context stream, keeping prompt cost O(1) in menu size M.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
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


def format_sparse_schema(param_keys: list[str]) -> str:
    p_str = ", ".join(param_keys) if param_keys else "none"
    return f" [PARAMS: {p_str}]"


def build_fork2_slots(
    model: UnifiedLoopS2LM,
    r_vec: torch.Tensor,
    schema_ids: list[int],
    device: torch.device,
) -> torch.Tensor:
    """Concatenate 1 continuous R_in(e_{m*}) slot + native embed_tokens(schema_ids) -> (1+L_s, d)."""
    emb_layer = model.base.model.embed_tokens
    s_t = torch.tensor(schema_ids, dtype=torch.long, device=device)
    e_s = emb_layer(s_t)  # (L_s, d) bf16
    r_1 = r_vec.unsqueeze(0).to(e_s.dtype)  # (1, d)
    return torch.cat([r_1, e_s], dim=0)


def compute_fork2_tool_reinj_loss(
    model: UnifiedLoopS2LM,
    pools: dict,
    tok,
    eos_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
    n_pairs: int = 3,
    key_weight: float = 3.0,
    chunk_size: int = 128,
) -> torch.Tensor:
    pos_ex = pools["pos_train"]
    p_ids_list, t_ids_list, w_list, opt_ids_list, schema_ids_list = [], [], [], [], []

    for _ in range(n_pairs):
        ex = pos_ex[int(py_rng.integers(0, len(pos_ex)))]
        p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
        t_ids, w_tok = pdr.tokenize_with_key_weights(tok, ex["target_json"], eos_id, key_weight=key_weight)
        pkeys = list(ex["param_keys"])
        py_rng.shuffle(pkeys)

        p_ids_list.append(p_ids)
        t_ids_list.append(t_ids)
        w_list.append(w_tok)
        opt_ids_list.append(pools["iface_opt_ids"][int(ex["interface_id"])])
        schema_ids_list.append(tok.encode(format_sparse_schema(pkeys), add_special_tokens=False)[:48])

        # Same-prompt key-swapped twin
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
            opt_ids_list.append(tok.encode(new_opt, add_special_tokens=False)[:96])
            schema_ids_list.append(tok.encode(format_sparse_schema(new_pkeys), add_special_tokens=False)[:48])

    e_tools = model.encode_option_texts_ids(opt_ids_list, eos_id, device)
    r_vecs = model.reinject_vec(e_tools)
    slots_list = [build_fork2_slots(model, r_vecs[i], schema_ids_list[i], device) for i in range(len(p_ids_list))]

    return pdr.weighted_multislot_s2_loss(
        model, p_ids_list, t_ids_list, slots_list, device, weights_list=w_list, chunk_size=chunk_size
    )


@torch.no_grad()
def eval_fork2_12pair_key_swap(model: UnifiedLoopS2LM, tok, eos_id: int, device: torch.device) -> dict:
    was_train = model.training
    model.eval()
    n_ident, n_switched, n_hits = 0, 0, 0
    inters, details = [], []

    for name, desc, query, kA, kB, val in KEY_SWAP_PAIRS:
        oA = f"TOOL: {name} | {desc} | params: {kA}"
        oB = f"TOOL: {name} | {desc} | params: {kB}"
        ep = model.encode_option_texts_ids(
            [tok.encode(oA, add_special_tokens=False)[:96], tok.encode(oB, add_special_tokens=False)[:96]],
            eos_id, device,
        ).float()
        rp = model.reinject_vec(ep)
        sA = build_fork2_slots(model, rp[0], tok.encode(format_sparse_schema([kA]), add_special_tokens=False)[:48], device)
        sB = build_fork2_slots(model, rp[1], tok.encode(format_sparse_schema([kB]), add_special_tokens=False)[:48], device)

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

        gA = tok.decode(pdr.greedy_generate_multislot(model, p_ids, sA, eos_id, device), skip_special_tokens=True).strip()
        gB = tok.decode(pdr.greedy_generate_multislot(model, p_ids, sB, eos_id, device), skip_special_tokens=True).strip()
        oA_d, oB_d = parse_json_dict(gA), parse_json_dict(gB)
        hitA = bool(oA_d and kA in oA_d)
        hitB = bool(oB_d and kB in oB_d)
        ident = (gA == gB)
        switched = hitA and hitB and not ident
        n_ident += int(ident)
        n_switched += int(switched)
        n_hits += int(hitA) + int(hitB)
        details.append({"tool": name, "kA": kA, "kB": kB, "int": inter, "switched": switched, "gA": gA, "gB": gB})

    if was_train:
        model.train()
    return {
        "identical": f"{n_ident}/12",
        "switched": f"{n_switched}/12",
        "key_hits": f"{n_hits}/24",
        "mean_2x2_int": float(np.mean(inters)),
        "details": details,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="probe_fork2_sparse")
    ap.add_argument("--warmstart", default="experiments/12f_v1_1_fixes/runs/unified_12f_v4_aligned/ckpt_resume.pt")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--key-weight", type=float, default=3.0)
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

    opt_groups, _ = t12f.configure_v3_regularization_and_optim(
        model, trunk_lr=5e-5, opt_lr=1.5e-4, scalar_lr=5e-3,
        opt_lora_dropout=0.08, opt_head_dropout=0.12, opt_wd=0.015,
    )
    all_trainable = [p for g in opt_groups for p in g["params"]]
    warmup_steps = max(1, int(round(args.steps * 0.10)))
    opt = torch.optim.AdamW(opt_groups, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup_steps) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / max(1, args.steps))))
    )
    data_rng = torch.Generator().manual_seed(args.seed + 300)
    py_rng = np.random.default_rng(args.seed + 4040)

    print(f"\n=== FORK 2 PROBE {args.name} (R_in + sparse [PARAMS: ...], steps={args.steps}, key_w={args.key_weight}) ===")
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

        l_tr = compute_fork2_tool_reinj_loss(
            model, pools, tok, eos_id, py_rng, device, n_pairs=3, key_weight=args.key_weight, chunk_size=128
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
                f"t_reinj={l_tr.item():.3f} s_reinj={l_sr.item():.3f} vram={vram:.0f}MiB ({el:.0f}s)"
            )

    sw = eval_fork2_12pair_key_swap(model, tok, eos_id, device)
    print(
        f"\n[RESULT {args.name} FORK2] switched={sw['switched']} | identical={sw['identical']} | "
        f"key_hits={sw['key_hits']} | 2x2_int={sw['mean_2x2_int']:+.4f} nats/tok"
    )
    for d in sw["details"]:
        print(f"  {d['tool']:16s} ({d['kA']} vs {d['kB']:14s}) int={d['int']:+.3f} sw={int(d['switched'])} | A={d['gA']} | B={d['gB']}")

    run_dir = HERE / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"trainable_state": model.trainable_state_dict(), "key_swap": sw}, run_dir / "model.pt")
    write_json(f"probe_{args.name}.json", {"name": args.name, "key_swap": sw, "seconds": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
