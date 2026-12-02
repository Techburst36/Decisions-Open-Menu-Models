#!/usr/bin/env python3
"""Step 2 frozen-model diagnostics (Sections 1 & 2 of review):
A. Aligned (T <= C) vs Misaligned (T - C != empty) stratified NLL & strict-key generation,
   comparing cached representative (rep), row-specific oracle (row), hard-wrong (wrong), and zero.
B. 12-pair (24-probe) exact key-swap test: encoder/projection cosines, greedy switch rate,
   and 2x2 teacher-forced NLL interaction contrast.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import EXP12A_DIR, MODEL_ID, get_git_info, load_mod, print, write_json  # noqa: E402

_m12a = load_mod("_m12a_diag_align", EXP12A_DIR / "model.py")


def parse_json_dict(text: str):
    s = text.strip()
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(s[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def key_f1(pred_keys: set[str], gold_keys: set[str]) -> float:
    if not pred_keys and not gold_keys:
        return 1.0
    if not pred_keys or not gold_keys:
        return 0.0
    inter = len(pred_keys & gold_keys)
    return 2.0 * inter / (len(pred_keys) + len(gold_keys))


def format_like_glaive(sample_prompt: str, query: str) -> str:
    return f"USER: {query}\n\nASSISTANT:"


KEY_SWAP_PAIRS = [
    ("get_weather", "Get current weather conditions", "What is the current weather in Oslo?", "city", "location", "Oslo"),
    ("calculate_loan", "Calculate monthly loan payment", "Calculate a loan payment for 250000.", "principal", "loan_amount", "250000"),
    ("convert_currency", "Convert an amount between currencies", "Convert 150 USD to EUR.", "amount", "value", "150"),
    ("translate_text", "Translate text into another language", "Translate hello world into French.", "text", "content", "hello world"),
    ("get_stock_price", "Look up the latest stock price", "What is the stock price for AAPL?", "ticker", "symbol", "AAPL"),
    ("search_web", "Search the web for information", "Search for quantum computing news.", "query", "keyword", "quantum computing news"),
    ("send_email", "Send an email to a contact", "Send an email to alice@example.com.", "recipient", "to_address", "alice@example.com"),
    ("check_calendar", "List calendar events for a date", "Show my events on 2026-12-01.", "date", "start_date", "2026-12-01"),
    ("search_flights", "Search flights from a departure airport", "Find flights leaving from Montreal.", "origin", "departure_city", "Montreal"),
    ("play_music", "Play songs by an artist", "Play music by Daft Punk.", "artist", "singer", "Daft Punk"),
    ("find_recipe", "Find recipes using a main ingredient", "Find a dinner recipe with salmon.", "ingredient", "main_item", "salmon"),
    ("get_movie_info", "Look up details about a movie", "Get details about the movie Dune.", "title", "film_name", "Dune"),
]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="experiments/12f_v1_1_fixes/runs/unified_12f_v3/model.pt")
    ap.add_argument("--n-per-slice", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="diag_alignment_12f_v3.json")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    eos_id = int(tok.eos_token_id)

    model = _m12a.UnifiedLoopS2LM(model_id=MODEL_ID, opt_split_layer=18, opt_grad_ckpt=False, device=device)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_trainable_state_dict(ck["trainable_state"])
    model.eval()

    gl = json.loads((EXP12A_DIR / "data" / "glaive_splits.json").read_text(encoding="utf-8"))
    tools = {int(t["id"]): t for t in gl["tools"]["test"]}
    tool_list = gl["tools"]["test"]
    rows = gl["pos_examples"]["test"]

    aligned_rows, misaligned_rows = [], []
    for r in rows:
        t_keys = set(json.loads(r["target_json"]).keys())
        c_keys = set(tools[int(r["tool_id"])]["param_keys"])
        if t_keys <= c_keys:
            aligned_rows.append(r)
        else:
            misaligned_rows.append(r)

    rng = np.random.default_rng(args.seed)
    n_al = min(args.n_per_slice, len(aligned_rows))
    n_mi = min(args.n_per_slice, len(misaligned_rows))
    slices = {
        "aligned": [aligned_rows[i] for i in rng.choice(len(aligned_rows), n_al, replace=False)],
        "misaligned": [misaligned_rows[i] for i in rng.choice(len(misaligned_rows), n_mi, replace=False)],
    }

    # Encode all representative test tools
    rep_texts = [t["option_text"] for t in tool_list]
    rep_id_to_idx = {int(t["id"]): i for i, t in enumerate(tool_list)}
    e_rep_all = model.encode_option_texts_ids(
        [tok.encode(s, add_special_tokens=False)[:96] for s in rep_texts], eos_id, device, eval_batch_size=128
    ).float()
    r_rep_all = model.reinject_vec(e_rep_all)
    zero_vec = torch.zeros((model.d,), dtype=torch.float32, device=device)

    print(f"=== TEST A: Aligned vs Misaligned (ckpt={args.ckpt}, n_per_slice={args.n_per_slice}) ===")
    slice_results = {}
    for sname, srows in slices.items():
        # Build row-specific option_texts & hard-wrong IDs
        row_texts = []
        wrong_idxs = []
        for ex in srows:
            tid = int(ex["tool_id"])
            t = tools[tid]
            row_texts.append(f"TOOL: {t['name']} | {t['description']} | params: {', '.join(ex['param_keys'])}")
            hn = [int(h) for h in t.get("hard_neighbors", []) if isinstance(h, (int, np.integer)) and int(h) in rep_id_to_idx and int(h) != tid]
            w_idx = rep_id_to_idx[hn[0]] if hn else (rep_id_to_idx[tid] + 1) % len(tool_list)
            wrong_idxs.append(w_idx)

        e_row = model.encode_option_texts_ids(
            [tok.encode(s, add_special_tokens=False)[:96] for s in row_texts], eos_id, device, eval_batch_size=128
        ).float()
        r_row = model.reinject_vec(e_row)

        p_ids_list = [tok.encode(ex["prompt"], add_special_tokens=False)[-192:] for ex in srows]
        t_ids_list = [tok.encode(ex["target_json"], add_special_tokens=False)[:96] + [eos_id] for ex in srows]
        r_rep_list = [r_rep_all[rep_id_to_idx[int(ex["tool_id"])]] for ex in srows]
        r_row_list = [r_row[i] for i in range(len(srows))]
        r_wrg_list = [r_rep_all[wrong_idxs[i]] for i in range(len(srows))]

        # Cosine similarity between rep and row in e_opt and R_in space
        e_rep_slice = torch.stack([e_rep_all[rep_id_to_idx[int(ex["tool_id"])]] for ex in srows])
        cos_e = F.cosine_similarity(e_rep_slice, e_row, dim=-1).mean().item()
        cos_r = F.cosine_similarity(torch.stack(r_rep_list), r_row, dim=-1).mean().item()

        # Teacher-forced NLL
        nll = {k: [] for k in ("rep", "row", "wrong", "zero")}
        for i in range(len(srows)):
            nll["rep"].append(model.reinjection_s2_nll(p_ids_list[i], t_ids_list[i], r_rep_list[i], device)[0])
            nll["row"].append(model.reinjection_s2_nll(p_ids_list[i], t_ids_list[i], r_row_list[i], device)[0])
            nll["wrong"].append(model.reinjection_s2_nll(p_ids_list[i], t_ids_list[i], r_wrg_list[i], device)[0])
            nll["zero"].append(model.reinjection_s2_nll(p_ids_list[i], t_ids_list[i], zero_vec, device)[0])
        nll_mean = {k: float(np.mean(v)) for k, v in nll.items()}

        # Greedy rollouts for rep, row, wrong
        gens = {}
        gen_metrics = {}
        for cond, rlist in (("rep", r_rep_list), ("row", r_row_list), ("wrong", r_wrg_list)):
            ids_out, _ = model.generate_batch_with_reinjection(
                p_ids_list, rlist, eos_id, device, max_new_tokens=64, batch_size=32
            )
            txts = [tok.decode(g, skip_special_tokens=True).strip() for g in ids_out]
            gens[cond] = txts
            vjson, exact, sub_c, sub_r, f1s = [], [], [], [], []
            for ex, txt in zip(srows, txts):
                obj = parse_json_dict(txt)
                gold_k = set(json.loads(ex["target_json"]).keys())
                c_k = set(tools[int(ex["tool_id"])]["param_keys"])
                r_k = set(ex["param_keys"])
                if obj is None:
                    vjson.append(0.0); exact.append(0.0); sub_c.append(0.0); sub_r.append(0.0); f1s.append(0.0)
                else:
                    pk = set(obj.keys())
                    vjson.append(1.0)
                    exact.append(float(pk == gold_k))
                    sub_c.append(float(pk <= c_k))
                    sub_r.append(float(pk <= r_k))
                    f1s.append(key_f1(pk, gold_k))
            gen_metrics[cond] = {
                "valid_json": float(np.mean(vjson)),
                "exact_keys": float(np.mean(exact)),
                "key_f1": float(np.mean(f1s)),
                "keys_in_C": float(np.mean(sub_c)),
                "keys_in_R": float(np.mean(sub_r)),
            }

        id_rep_row = float(np.mean([a == b for a, b in zip(gens["rep"], gens["row"])]))
        id_rep_wrg = float(np.mean([a == b for a, b in zip(gens["rep"], gens["wrong"])]))

        slice_results[sname] = {
            "n": len(srows),
            "cos_rep_vs_row": {"e_opt": cos_e, "R_in": cos_r},
            "nll": nll_mean,
            "nll_deltas": {
                "zero_minus_rep": nll_mean["zero"] - nll_mean["rep"],
                "wrong_minus_rep": nll_mean["wrong"] - nll_mean["rep"],
                "rep_minus_row": nll_mean["rep"] - nll_mean["row"],
                "wrong_minus_row": nll_mean["wrong"] - nll_mean["row"],
            },
            "gen": gen_metrics,
            "identical_gen": {"rep_eq_row": id_rep_row, "rep_eq_wrong": id_rep_wrg},
        }
        d = slice_results[sname]["nll_deltas"]
        print(f"\n[{sname.upper()} n={len(srows)}] cos(rep,row): e_opt={cos_e:.4f} R_in={cos_r:.4f}")
        print(
            f"  NLL: rep={nll_mean['rep']:.4f} | row={nll_mean['row']:.4f} | wrong={nll_mean['wrong']:.4f} | zero={nll_mean['zero']:.4f}"
            f"  || d(wrg-rep)={d['wrong_minus_rep']:+.4f}  d(rep-row)={d['rep_minus_row']:+.4f}"
        )
        for cond in ("rep", "row", "wrong"):
            gm = gen_metrics[cond]
            print(
                f"  GEN[{cond:5s}]: valid={gm['valid_json']*100:5.1f}%  exact_keys={gm['exact_keys']*100:5.1f}%  "
                f"key_F1={gm['key_f1']*100:5.1f}%  in_C={gm['keys_in_C']*100:5.1f}%  in_R={gm['keys_in_R']*100:5.1f}%"
            )
        print(f"  IDENTICAL OUTPUTS: rep==row {id_rep_row*100:5.1f}% | rep==wrong {id_rep_wrg*100:5.1f}%")

    # === TEST B: Exact Key-Swap Probe & 2x2 Interaction ===
    print("\n=== TEST B: 12-Pair (24-Probe) Exact Key-Swap & 2x2 Interaction ===")
    sample_prompt = rows[0]["prompt"]
    pair_details = []
    n_identical = 0
    n_switched = 0
    n_hit_target = 0
    interactions, cos_es, cos_rs = [], [], []

    for name, desc, query, kA, kB, val in KEY_SWAP_PAIRS:
        optA = f"TOOL: {name} | {desc} | params: {kA}"
        optB = f"TOOL: {name} | {desc} | params: {kB}"
        e_pair = model.encode_option_texts_ids(
            [tok.encode(optA, add_special_tokens=False)[:96], tok.encode(optB, add_special_tokens=False)[:96]],
            eos_id, device, eval_batch_size=8
        ).float()
        r_pair = model.reinject_vec(e_pair)
        ce = F.cosine_similarity(e_pair[0:1], e_pair[1:2]).item()
        cr = F.cosine_similarity(r_pair[0:1], r_pair[1:2]).item()
        cos_es.append(ce); cos_rs.append(cr)

        p_str = format_like_glaive(sample_prompt, query)
        p_ids = tok.encode(p_str, add_special_tokens=False)[-192:]
        v_json = int(val) if val.isdigit() else val
        tA_str = " " + json.dumps({kA: v_json})
        tB_str = " " + json.dumps({kB: v_json})
        tA_ids = tok.encode(tA_str, add_special_tokens=False)[:96] + [eos_id]
        tB_ids = tok.encode(tB_str, add_special_tokens=False)[:96] + [eos_id]

        nll_AA = model.reinjection_s2_nll(p_ids, tA_ids, r_pair[0], device)[0]
        nll_AB = model.reinjection_s2_nll(p_ids, tB_ids, r_pair[0], device)[0]
        nll_BA = model.reinjection_s2_nll(p_ids, tA_ids, r_pair[1], device)[0]
        nll_BB = model.reinjection_s2_nll(p_ids, tB_ids, r_pair[1], device)[0]
        inter = 0.5 * ((nll_AB - nll_AA) + (nll_BA - nll_BB))
        interactions.append(inter)

        g_ids, _ = model.generate_batch_with_reinjection(
            [p_ids, p_ids], [r_pair[0], r_pair[1]], eos_id, device, max_new_tokens=48, batch_size=2
        )
        gA = tok.decode(g_ids[0], skip_special_tokens=True).strip()
        gB = tok.decode(g_ids[1], skip_special_tokens=True).strip()
        oA, oB = parse_json_dict(gA), parse_json_dict(gB)
        hitA = bool(oA and kA in oA)
        hitB = bool(oB and kB in oB)
        ident = (gA == gB)
        switched = hitA and hitB and not ident
        n_identical += int(ident)
        n_switched += int(switched)
        n_hit_target += int(hitA) + int(hitB)

        pair_details.append({
            "tool": name, "kA": kA, "kB": kB,
            "cos_e": ce, "cos_r": cr, "interaction_nats": inter,
            "identical": ident, "switched": switched,
            "genA": gA, "genB": gB,
        })
        print(
            f"  {name:16s} ({kA} vs {kB:14s}) cos_e={ce:.3f} cos_r={cr:.3f} int={inter:+.4f} "
            f"| ident={int(ident)} | A={gA} | B={gB}"
        )

    swap_summary = {
        "n_pairs": len(KEY_SWAP_PAIRS),
        "identical_pairs": f"{n_identical}/{len(KEY_SWAP_PAIRS)}",
        "switched_pairs": f"{n_switched}/{len(KEY_SWAP_PAIRS)}",
        "target_key_hits": f"{n_hit_target}/{2*len(KEY_SWAP_PAIRS)}",
        "mean_cos_e": float(np.mean(cos_es)),
        "mean_cos_r": float(np.mean(cos_rs)),
        "mean_interaction_nats": float(np.mean(interactions)),
        "pairs": pair_details,
    }
    print(
        f"\n[KEY-SWAP SUMMARY] identical={n_identical}/{len(KEY_SWAP_PAIRS)} | switched={n_switched}/{len(KEY_SWAP_PAIRS)} | "
        f"key_hits={n_hit_target}/{2*len(KEY_SWAP_PAIRS)} | mean_cos(e/R)={np.mean(cos_es):.4f}/{np.mean(cos_rs):.4f} | "
        f"2x2 interaction={np.mean(interactions):+.4f} nats/tok"
    )

    out = {
        "git": get_git_info(),
        "ckpt": args.ckpt,
        "test_a_slices": slice_results,
        "test_b_key_swap": swap_summary,
        "seconds": round(time.time() - t0, 1),
    }
    write_json(args.out, out)


if __name__ == "__main__":
    main()
