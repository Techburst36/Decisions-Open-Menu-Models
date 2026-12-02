#!/usr/bin/env python3
"""Step 2: 300-step prototype of Level 2 Embedded Menus (Parameter Menu) on top of E_opt.

Zero [PARAMS: ...] text in the prompt. After Level 1 picks a tool (R_in(e_tool)):
- Level 2 scores remaining parameter options ("PARAM: <k> | tool: <name>") + "PARAM: DONE" via E_opt.
- Runtime deterministically emits `"<winning_key>": ` (100% T <= C by construction).
- Model generates only the value tokens via W_vocab until EOS, then loops back to Level 2 until DONE.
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

DONE_OPT_TEXT = "PARAM: DONE | finish tool call"


def param_opt_text(tool_name: str, key: str) -> str:
    return f"PARAM: {key} | tool: {tool_name}"


def encode_ctx_with_reinj_last_q(
    model: UnifiedLoopS2LM,
    prompt_ids_list: list[list[int]],
    reinj_vecs: list[torch.Tensor],
    prefix_ids_list: list[list[int]],
    device: torch.device,
) -> torch.Tensor:
    """Run ctx trunk on [prompt, R_in(e_tool), partial_json_prefix] -> last-token hidden q_cut (B, d)."""
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    B = len(prompt_ids_list)

    seqs, lens = [], []
    for i in range(B):
        e_p = emb_layer(torch.tensor(prompt_ids_list[i], dtype=torch.long, device=device))
        r_1 = reinj_vecs[i].unsqueeze(0).to(w_dtype)
        if prefix_ids_list[i]:
            e_pre = emb_layer(torch.tensor(prefix_ids_list[i], dtype=torch.long, device=device))
            seq = torch.cat([e_p, r_1, e_pre], dim=0)
        else:
            seq = torch.cat([e_p, r_1], dim=0)
        seqs.append(seq)
        lens.append(seq.shape[0])

    max_l = max(lens)
    pad_emb = torch.zeros((B, max_l, model.d), dtype=w_dtype, device=device)
    mask = torch.zeros((B, max_l), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        pad_emb[i, : s.shape[0]] = s
        mask[i, : s.shape[0]] = 1

    with model.use_adapter_mode("ctx"):
        h = model.hidden_from_embeds(pad_emb, attention_mask=mask)
    last_idx = torch.tensor([l - 1 for l in lens], dtype=torch.long, device=device)
    return h[torch.arange(B, device=device), last_idx]


def compute_level2_losses(
    model: UnifiedLoopS2LM,
    pools: dict,
    tok,
    eos_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
    batch_size: int = 6,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample Level 2 (param menu + value gen) transitions from pos_train."""
    pos_ex = pools["pos_train"]
    p_ids_list, tool_opt_ids = [], []
    menu_prefix_ids, menu_opt_texts, menu_targets = [], [], []
    val_p_ids, val_t_ids, val_tool_idx = [], [], []

    for b_idx in range(batch_size):
        ex = pos_ex[int(py_rng.integers(0, len(pos_ex)))]
        p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
        obj = json.loads(ex["target_json"])
        if not isinstance(obj, dict):
            obj = {}
        items = list(obj.items())
        schema_keys = list(ex["param_keys"])
        # Ensure all gold keys are in schema_keys
        for k, _ in items:
            if k not in schema_keys:
                schema_keys.append(k)

        p_ids_list.append(p_ids)
        tool_opt_ids.append(pools["iface_opt_ids"][int(ex["interface_id"])])

        # Pick a random step t in [0, len(items)] for Level 2 menu decision
        t_step = int(py_rng.integers(0, len(items) + 1))
        filled = items[:t_step]
        filled_keys = {k for k, _ in filled}
        rem_schema = [k for k in schema_keys if k not in filled_keys]
        py_rng.shuffle(rem_schema)

        if t_step == 0:
            prefix_str = " {"
        else:
            inner = ", ".join(f'{json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}' for k, v in filled)
            prefix_str = " {" + inner + ", "

        menu_prefix_ids.append(tok.encode(prefix_str, add_special_tokens=False)[:96])
        opts = [param_opt_text(ex["tool_name"], k) for k in rem_schema] + [DONE_OPT_TEXT]
        rem_gold = {k for k, _ in items[t_step:]}
        if rem_gold:
            lbls = [1.0 if k in rem_gold else 0.0 for k in rem_schema] + [0.0]
        else:
            lbls = [0.0] * len(rem_schema) + [1.0]
        menu_opt_texts.append(opts)
        menu_targets.append(lbls)

        # Also add a value-generation step if items is non-empty
        if items:
            v_step = int(py_rng.integers(0, len(items)))
            v_filled = items[:v_step]
            k_cur, v_cur = items[v_step]
            if v_step == 0:
                v_pre = f' {{{json.dumps(k_cur)}: '
            else:
                inner = ", ".join(f'{json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}' for k, v in v_filled)
                v_pre = f' {{{inner}, {json.dumps(k_cur)}: '
            val_p_ids.append((p_ids, tok.encode(v_pre, add_special_tokens=False)[:96]))
            val_t_ids.append(tok.encode(json.dumps(v_cur, ensure_ascii=False), add_special_tokens=False)[:48] + [eos_id])
            val_tool_idx.append(b_idx)

    # Encode tool vectors -> R_in(e_tool)
    e_tools = model.encode_option_texts_ids(tool_opt_ids, eos_id, device)
    r_tools = model.reinject_vec(e_tools)

    # 1) L_param_menu
    q_l2 = encode_ctx_with_reinj_last_q(model, p_ids_list, [r_tools[i] for i in range(batch_size)], menu_prefix_ids, device)
    flat_opts = [o for row in menu_opt_texts for o in row]
    uniq_opts = sorted(set(flat_opts))
    o_to_u = {o: u for u, o in enumerate(uniq_opts)}
    uniq_ids = [tok.encode(o, add_special_tokens=False)[:48] for o in uniq_opts]
    uniq_e = model.encode_option_texts_ids(uniq_ids, eos_id, device)

    l_menu_sum = torch.zeros((), dtype=torch.float32, device=device)
    for i in range(batch_size):
        idxs = torch.tensor([o_to_u[o] for o in menu_opt_texts[i]], dtype=torch.long, device=device)
        e_row = uniq_e[idxs].unsqueeze(0)  # (1, M_i, d)
        lg = model.score_options(q_l2[i : i + 1], e_row)[0]  # (M_i,)
        y = torch.tensor(menu_targets[i], dtype=torch.float32, device=device)
        bce = F.binary_cross_entropy_with_logits(lg, y)
        # Soft listwise CE over positive targets
        pos_mask = y > 0.5
        if pos_mask.any():
            lse = torch.logsumexp(lg, dim=0)
            pos_lse = torch.logsumexp(lg[pos_mask], dim=0)
            ce = lse - pos_lse
            l_menu_sum = l_menu_sum + bce + 0.35 * ce
        else:
            l_menu_sum = l_menu_sum + bce
    l_param_menu = l_menu_sum / batch_size

    # 2) L_val_gen (value tokens only, conditioned on prompt + R_in(e_tool) + deterministic key prefix)
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    slots_list = []
    vp_only = []
    for (p_ids, pre_ids), b_idx in zip(val_p_ids, val_tool_idx):
        e_pre = emb_layer(torch.tensor(pre_ids, dtype=torch.long, device=device))
        r_1 = r_tools[b_idx].unsqueeze(0).to(w_dtype)
        slots_list.append(torch.cat([r_1, e_pre], dim=0))
        vp_only.append(p_ids)

    l_val_gen = pdr.weighted_multislot_s2_loss(model, vp_only, val_t_ids, slots_list, device, chunk_size=chunk_size)
    return l_param_menu, l_val_gen


@torch.no_grad()
def decode_level2_embedded(
    model: UnifiedLoopS2LM,
    prompt_str: str,
    tool_name: str,
    opt_text: str,
    schema_keys: list[str],
    tok,
    eos_id: int,
    device: torch.device,
    max_keys: int = 8,
) -> tuple[str, dict]:
    """Run Level 2 embedded parameter menu loop -> JSON string + parsed dict."""
    p_ids = tok.encode(prompt_str, add_special_tokens=False)[-192:]
    e_tool = model.encode_option_texts_ids([tok.encode(opt_text, add_special_tokens=False)[:96]], eos_id, device)[0]
    r_tool = model.reinject_vec(e_tool)

    # Pre-encode all Level 2 parameter options + DONE
    all_opts = [param_opt_text(tool_name, k) for k in schema_keys] + [DONE_OPT_TEXT]
    e_opts = model.encode_option_texts_ids(
        [tok.encode(o, add_special_tokens=False)[:48] for o in all_opts], eos_id, device
    )  # (K+1, d)
    done_idx = len(schema_keys)

    rem_indices = list(range(len(schema_keys)))
    filled_parts: list[str] = []
    emb_layer = model.base.model.embed_tokens
    w_dtype = emb_layer.weight.dtype

    for step in range(min(max_keys, len(schema_keys))):
        prefix_str = " {" if step == 0 else " {" + ", ".join(filled_parts) + ", "
        pre_ids = tok.encode(prefix_str, add_special_tokens=False)[:96]
        q_l2 = encode_ctx_with_reinj_last_q(model, [p_ids], [r_tool], [pre_ids], device)

        cand_idx = rem_indices + [done_idx]
        e_cand = e_opts[torch.tensor(cand_idx, dtype=torch.long, device=device)].unsqueeze(0)
        lg = model.score_options(q_l2, e_cand)[0]
        win_pos = int(lg.argmax().item())
        win_idx = cand_idx[win_pos]
        if win_idx == done_idx:
            break

        win_key = schema_keys[win_idx]
        rem_indices.remove(win_idx)

        # Deterministic key emission -> generate value tokens via W_vocab until EOS
        v_pre = f' {{{json.dumps(win_key)}: ' if step == 0 else f' {{{", ".join(filled_parts)}, {json.dumps(win_key)}: '
        v_pre_ids = tok.encode(v_pre, add_special_tokens=False)[:96]
        slots = torch.cat([r_tool.unsqueeze(0).to(w_dtype), emb_layer(torch.tensor(v_pre_ids, dtype=torch.long, device=device))], dim=0)
        val_ids = pdr.greedy_generate_multislot(model, p_ids, slots, eos_id, device, max_new_tokens=48)
        val_str = tok.decode(val_ids, skip_special_tokens=True).strip()
        filled_parts.append(f"{json.dumps(win_key)}: {val_str}")

    out_str = "{" + ", ".join(filled_parts) + "}"
    return out_str, parse_json_dict(out_str)


@torch.no_grad()
def eval_level2_suite(model: UnifiedLoopS2LM, gl_data: dict, tok, eos_id: int, device: torch.device, n_exec: int = 200) -> dict:
    model.eval()
    # 1) 12-pair key-swap
    n_sw, n_id, n_hits = 0, 0, 0
    swap_details = []
    for name, desc, query, kA, kB, val in KEY_SWAP_PAIRS:
        p_str = f"USER: {query}\n\nASSISTANT:"
        oA = f"TOOL: {name} | {desc} | params: {kA}"
        oB = f"TOOL: {name} | {desc} | params: {kB}"
        gA, dA = decode_level2_embedded(model, p_str, name, oA, [kA], tok, eos_id, device)
        gB, dB = decode_level2_embedded(model, p_str, name, oB, [kB], tok, eos_id, device)
        hitA = bool(dA and kA in dA)
        hitB = bool(dB and kB in dB)
        ident = (gA == gB)
        sw = hitA and hitB and not ident
        n_sw += int(sw)
        n_id += int(ident)
        n_hits += int(hitA) + int(hitB)
        swap_details.append({"tool": name, "kA": kA, "kB": kB, "sw": sw, "gA": gA, "gB": gB})

    # 2) 200 unseen test examples
    rng = np.random.default_rng(2026)
    test_ifaces = gl_data["interfaces"]["test"]
    pos_test = gl_data["pos_examples"]["test"]
    idxs = rng.choice(len(pos_test), size=min(n_exec, len(pos_test)), replace=False)

    n_valid, n_exact, n_sub = 0, 0, 0
    tp, fp, fn = 0, 0, 0
    samples = []
    for i in idxs:
        ex = pos_test[int(i)]
        iface = test_ifaces[int(ex["interface_id"])]
        gen_str, pred_obj = decode_level2_embedded(
            model, ex["prompt"], ex["tool_name"], iface["option_text"], list(iface["param_keys"]), tok, eos_id, device
        )
        gold_obj = json.loads(ex["target_json"])
        gold_keys = set(gold_obj.keys()) if isinstance(gold_obj, dict) else set()
        schema_keys = set(iface["param_keys"])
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
        if len(samples) < 6:
            samples.append({"tool": ex["tool_name"], "schema": iface["param_keys"], "gold": ex["target_json"].strip(), "pred": gen_str})

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    n = len(idxs)
    return {
        "key_swap_12": {"switched": f"{n_sw}/12", "identical": f"{n_id}/12", "key_hits": f"{n_hits}/24"},
        "execution_test": {
            "n_eval": n,
            "valid_json": round(n_valid / n, 4),
            "exact_key_match": round(n_exact / n, 4),
            "schema_compliant_T_sub_C": round(n_sub / n, 4),
            "key_precision": round(prec, 4),
            "key_recall": round(rec, 4),
            "key_f1": round(f1, 4),
        },
        "swap_details": swap_details,
        "samples": samples,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="probe_level2_embedded")
    ap.add_argument("--warmstart", default="experiments/12f_v1_1_fixes/runs/unified_12f_v5_fork2/model.pt")
    ap.add_argument("--steps", type=int, default=300)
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
    data_rng = torch.Generator().manual_seed(args.seed + 500)
    py_rng = np.random.default_rng(args.seed + 6060)

    print(f"\n=== STEP 2: LEVEL 2 EMBEDDED MENU PROBE ({args.name}, steps={args.steps}) ===")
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

        l_pm, l_vg = compute_level2_losses(model, pools, tok, eos_id, py_rng, device, batch_size=6, chunk_size=128)
        (1.0 * l_pm + 1.0 * l_vg).backward()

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
                f"l2_menu={l_pm.item():.3f} l2_val={l_vg.item():.3f} s_reinj={l_sr.item():.3f} vram={vram:.0f}MiB ({el:.0f}s)"
            )

    res = eval_level2_suite(model, gl_data, tok, eos_id, device, n_exec=200)
    print("\n=== STEP 2 RESULT: LEVEL 2 EMBEDDED MENU (ZERO [PARAMS] TEXT) ===")
    print(json.dumps({"key_swap_12": res["key_swap_12"], "execution_test": res["execution_test"]}, indent=2))
    print("\n12-Pair Key-Swap:")
    for d in res["swap_details"]:
        print(f"  {d['tool']:16s} ({d['kA']} vs {d['kB']:14s}) sw={int(d['sw'])} | A={d['gA']} | B={d['gB']}")
    print("\nSample Test Generations:")
    for s in res["samples"][:5]:
        print(f"  [{s['tool']}] schema={s['schema']}\n    gold: {s['gold']}\n    pred: {s['pred']}")

    run_dir = HERE / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"trainable_state": model.trainable_state_dict(), "eval": res}, run_dir / "model.pt")
    write_json(f"eval_{args.name}.json", {**res, "seconds": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
