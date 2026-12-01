#!/usr/bin/env python3
"""Strict test evaluation for unified_12f_v5_fork2 on glaive_splits_aligned.json + steering_splits.json."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import EXP12A_DIR, print, write_json  # noqa: E402
import train_12f as t12f  # noqa: E402
import probe_decoupled_reinj as pdr  # noqa: E402
import probe_fork2_sparse_schema as pf2  # noqa: E402
from diag_alignment import parse_json_dict  # noqa: E402

UnifiedLoopS2LM = t12f.UnifiedLoopS2LM
STEERING_MODES = t12f.STEERING_MODES


@torch.no_grad()
def eval_tool_routing_test(model: UnifiedLoopS2LM, gl_data: dict, st_data: dict, tok, eos_id: int, device: torch.device) -> dict:
    rng = np.random.default_rng(12345)
    test_tools = gl_data["tools"]["test"]
    test_ifaces = gl_data["interfaces"]["test"]
    pos_test = gl_data["pos_examples"]["test"]
    notool_test = gl_data["notool_chat"]["test"]
    prose_test = st_data.get("eval_prose", st_data["train_prose"][:200])

    n_t = len(test_tools)
    tool_fam = [int(t["family_id"]) for t in test_tools]
    fam_to_default_tid: dict[int, int] = {}
    for tid, f in enumerate(tool_fam):
        fam_to_default_tid.setdefault(f, tid)
    all_fam_tids = list(fam_to_default_tid.values())  # 80 family-disjoint tools

    def_iids = [int(t["default_interface_id"]) for t in test_tools]
    def_vecs = model.encode_option_texts_ids(
        [tok.encode(test_ifaces[i]["option_text"], add_special_tokens=False)[:96] for i in def_iids],
        eos_id, device, eval_batch_size=128,
    ).float()
    all_iface_vecs = model.encode_option_texts_ids(
        [tok.encode(it["option_text"], add_special_tokens=False)[:96] for it in test_ifaces],
        eos_id, device, eval_batch_size=128,
    ).float()
    b_opt = float(model.opt_head.b_opt.item())

    # Encode prompts
    def encode_prompts(rows):
        qs = []
        for s in range(0, len(rows), 32):
            ids = [tok.encode(r["prompt"], add_special_tokens=False)[-192:] for r in rows[s : s + 32]]
            qs.append(model.encode_prompt_last_q(ids, eos_id, device).float())
        return torch.cat(qs, dim=0)

    q_pos = encode_prompts(pos_test)
    q_nt = encode_prompts(notool_test[:200])
    q_pr = encode_prompts(prose_test[:200])

    results = {}
    for M in (16, len(all_fam_tids)):
        top1, fire_pos, del_null = 0, 0, 0
        for k, ex in enumerate(pos_test):
            tid = int(ex["tool_id"])
            iid = int(ex["interface_id"])
            fam = tool_fam[tid]
            other_tids = [t for t in all_fam_tids if tool_fam[t] != fam]
            if M < len(all_fam_tids):
                dist = rng.choice(other_tids, size=M - 1, replace=False).tolist()
            else:
                dist = other_tids

            l_p = float((all_iface_vecs[iid] @ q_pos[k]).item()) + b_opt
            l_n = (def_vecs[torch.tensor(dist, device=device)] @ q_pos[k]).cpu().numpy() + b_opt
            top1 += int(l_p > float(l_n.max()))
            fire_pos += int(l_p > 0.0 and l_p > float(l_n.max()))
            # Deleted-tool NULL: max logit among M-1 distractors <= 0.0
            del_null += int(float(l_n.max()) <= 0.0)

        nt_null = 0
        for k in range(len(q_nt)):
            sel = rng.choice(all_fam_tids, size=M, replace=False).tolist() if M < len(all_fam_tids) else all_fam_tids
            l_n = (def_vecs[torch.tensor(sel, device=device)] @ q_nt[k]).cpu().numpy() + b_opt
            nt_null += int(float(l_n.max()) <= 0.0)

        pr_null = 0
        for k in range(len(q_pr)):
            sel = rng.choice(all_fam_tids, size=M, replace=False).tolist() if M < len(all_fam_tids) else all_fam_tids
            l_n = (def_vecs[torch.tensor(sel, device=device)] @ q_pr[k]).cpu().numpy() + b_opt
            pr_null += int(float(l_n.max()) <= 0.0)

        results[f"M={M}"] = {
            "pos_top1": round(top1 / len(pos_test), 4),
            "pos_fire_and_top1": round(fire_pos / len(pos_test), 4),
            "del_tool_null": round(del_null / len(pos_test), 4),
            "notool_chat_null": round(nt_null / len(q_nt), 4),
            "prose_null": round(pr_null / len(q_pr), 4),
        }
    return results


@torch.no_grad()
def eval_tool_execution_test(
    model: UnifiedLoopS2LM, gl_data: dict, tok, eos_id: int, device: torch.device, n_eval: int = 200
) -> dict:
    rng = np.random.default_rng(2026)
    test_ifaces = gl_data["interfaces"]["test"]
    pos_test = gl_data["pos_examples"]["test"]
    idxs = rng.choice(len(pos_test), size=min(n_eval, len(pos_test)), replace=False)

    n_valid_json, n_exact_keys, n_subset_schema = 0, 0, 0
    tp_total, fp_total, fn_total = 0, 0, 0
    samples = []

    for i in idxs:
        ex = pos_test[int(i)]
        iface = test_ifaces[int(ex["interface_id"])]
        p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
        opt_ids = tok.encode(iface["option_text"], add_special_tokens=False)[:96]
        e_vec = model.encode_option_texts_ids([opt_ids], eos_id, device)[0]
        r_vec = model.reinject_vec(e_vec)
        s_ids = tok.encode(pf2.format_sparse_schema(list(iface["param_keys"])), add_special_tokens=False)[:48]
        slots = pf2.build_fork2_slots(model, r_vec, s_ids, device)

        gen_ids = pdr.greedy_generate_multislot(model, p_ids, slots, eos_id, device, max_new_tokens=64)
        gen_str = tok.decode(gen_ids, skip_special_tokens=True).strip()

        gold_obj = json.loads(ex["target_json"])
        gold_keys = set(gold_obj.keys()) if isinstance(gold_obj, dict) else set()
        schema_keys = set(iface["param_keys"])
        pred_obj = parse_json_dict(gen_str)

        if pred_obj is not None:
            n_valid_json += 1
            pred_keys = set(pred_obj.keys())
            if pred_keys == gold_keys:
                n_exact_keys += 1
            if pred_keys <= schema_keys:
                n_subset_schema += 1
            tp_total += len(pred_keys & gold_keys)
            fp_total += len(pred_keys - gold_keys)
            fn_total += len(gold_keys - pred_keys)
        else:
            fn_total += len(gold_keys)

        if len(samples) < 8:
            samples.append({
                "tool": ex["tool_name"],
                "schema": iface["param_keys"],
                "gold": ex["target_json"].strip(),
                "pred": gen_str,
            })

    prec = tp_total / max(1, tp_total + fp_total)
    rec = tp_total / max(1, tp_total + fn_total)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    n = len(idxs)
    return {
        "n_eval": n,
        "valid_json": round(n_valid_json / n, 4),
        "exact_key_match": round(n_exact_keys / n, 4),
        "schema_compliant_T_sub_C": round(n_subset_schema / n, 4),
        "key_precision": round(prec, 4),
        "key_recall": round(rec, 4),
        "key_f1": round(f1, 4),
        "samples": samples,
    }


@torch.no_grad()
def eval_steering_test(model: UnifiedLoopS2LM, st_data: dict, tok, eos_id: int, device: torch.device) -> dict:
    eval_prose = st_data.get("eval_prose", st_data["train_prose"][:100])[:60]
    desc_eval = st_data.get("desc_eval", st_data["desc_train"])
    cue_eval = st_data["cue_eval"]

    menu_ids = [tok.encode(desc_eval[m][0], add_special_tokens=False)[:64] for m in STEERING_MODES]
    e_menu = model.encode_option_texts_ids(menu_ids, eos_id, device).float()
    b_opt = float(model.opt_head.b_opt.item())

    top1, fire_ok, total = 0, 0, 0
    for m_idx, m in enumerate(STEERING_MODES):
        cues = cue_eval[m]
        for k in range(min(20, len(eval_prose))):
            cue = cues[k % len(cues)]
            prompt_str = f"Continue the following text as requested ({cue}):\n{eval_prose[k]['prompt']}"
            q = model.encode_prompt_last_q([tok.encode(prompt_str, add_special_tokens=False)[-160:]], eos_id, device).float()[0]
            lg = (e_menu @ q).cpu().numpy() + b_opt
            top1 += int(int(np.argmax(lg)) == m_idx)
            fire_ok += int(int(np.argmax(lg)) == m_idx and float(lg[m_idx]) > 0.0)
            total += 1

    neutral_null = 0
    for k in range(min(40, len(eval_prose))):
        q = model.encode_prompt_last_q([tok.encode(eval_prose[k]["prompt"], add_special_tokens=False)[-160:]], eos_id, device).float()[0]
        lg = (e_menu @ q).cpu().numpy() + b_opt
        neutral_null += int(float(lg.max()) <= 0.0)

    return {
        "steer_menu_top1": round(top1 / max(1, total), 4),
        "steer_menu_fire_top1": round(fire_ok / max(1, total), 4),
        "steer_neutral_null": round(neutral_null / min(40, len(eval_prose)), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="experiments/12f_v1_1_fixes/runs/unified_12f_v5_fork2/model.pt")
    ap.add_argument("--n-exec", type=int, default=200)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    eos_id = int(tok.eos_token_id)

    gl_data = json.loads((EXP12A_DIR / "data" / "glaive_splits_aligned.json").read_text(encoding="utf-8"))
    st_data = json.loads((EXP12A_DIR / "data" / "steering_splits.json").read_text(encoding="utf-8"))

    model = UnifiedLoopS2LM(
        model_id="Qwen/Qwen2.5-0.5B", opt_split_layer=18,
        ctx_lora_r=16, ctx_lora_alpha=32.0, opt_lora_r=8, opt_lora_alpha=16.0,
        lora_dropout=0.05, head_dropout=0.10, opt_grad_ckpt=False, device=device,
    )
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_trainable_state_dict(ck["trainable_state"])
    model.eval()

    routing = eval_tool_routing_test(model, gl_data, st_data, tok, eos_id, device)
    execution = eval_tool_execution_test(model, gl_data, tok, eos_id, device, n_eval=args.n_exec)
    steering = eval_steering_test(model, st_data, tok, eos_id, device)
    swap = pf2.eval_fork2_12pair_key_swap(model, tok, eos_id, device)

    out = {
        "ckpt": args.ckpt,
        "routing_test": routing,
        "execution_test": {k: v for k, v in execution.items() if k != "samples"},
        "steering_test": steering,
        "key_swap_12": {k: v for k, v in swap.items() if k != "details"},
        "seconds": round(time.time() - t0, 1),
    }
    print("\n=== UNIFIED 12F v5 FORK 2 — STRICT ALIGNED TEST EVAL ===")
    print(json.dumps(out, indent=2))
    print("\nSample test generations:")
    for s in execution["samples"][:5]:
        print(f"  [{s['tool']}] schema={s['schema']}\n    gold: {s['gold']}\n    pred: {s['pred']}")
    write_json("eval_unified_12f_v5_fork2_aligned.json", {**out, "samples": execution["samples"]})


if __name__ == "__main__":
    main()
