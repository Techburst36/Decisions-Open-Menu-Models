#!/usr/bin/env python3
"""Task 1.1 (12f Phase 1): multi-turn R_in eviction A/B on the frozen 12a Qwen2.5-0.5B checkpoint. NO TRAINING.

2-turn benchmark identical to the 12e post-hoc Turn-2 haunting check (50 neutral T1 prompts x 6 modes = 300 rollouts
per variant, Turn-2 prompts disjoint, sep = "\\n\\n", greedy, no Turn-2 injection) comparing Turn-2 variants:
  resident          : reference, R_in stays visible (12e Arm 1)
  reprefill         : 12e Arm-2 text-only re-prefill [T1_prompt, T1_gen, sep, T2_prompt] (positions compacted)
  splice            : reuse Turn-1 KV, delete the R_in K/V column (positions preserved)
  mask              : reuse Turn-1 KV, attention_mask=0 on the R_in column starting at Turn 2 (no KV copy, positions preserved)
  mask_single_pass  : diagnostic; one-pass prefill with R_in column masked for ALL tokens (T1_gen recomputed w/o R_in)
plus a Fresh-Neutral baseline (Arm 3) and a Turn-2-injection smoke test of the wrapper's default (real multi-turn).

Usage: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python experiments/12f_v1_1_fixes/multiturn_ab.py [--smoke]
"""
import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EXP12A_DIR, get_git_info, load_12a, load_data, load_mod, print, write_json  # noqa: E402
from multiturn import DEFAULT_EVICT_MODE, OMMMultiTurn, generate_single_pass  # noqa: E402

_v12a = load_mod("_v12a_12f_mt", EXP12A_DIR / "verifiers.py")
STEERING_MODES = _v12a.STEERING_MODES
verify_mode = _v12a.verify_mode

VARIANTS = ("resident", "reprefill", "splice", "mask", "mask_single_pass")
PARITY_PAIRS = [
    ("reprefill", "mask"), ("reprefill", "splice"), ("mask", "splice"),
    ("reprefill", "mask_single_pass"), ("mask", "mask_single_pass"),
    ("resident", "reprefill"), ("resident", "mask"),
]


def variant_stats(gens, txts, m_inj, fr_model):
    n = len(gens)
    hits = [bool(verify_mode(m_inj, t, fr_model)) for t in txts]
    empty = [len(g) == 0 for g in gens]
    ne = [i for i, e in enumerate(empty) if not e]
    off = [float(np.mean([verify_mode(mo, t, fr_model) for mo in STEERING_MODES if mo != m_inj])) for t in txts]
    return {
        "n": n,
        "t2_target_mode_fire": float(np.mean(hits)),
        "t2_target_mode_fire_nonempty": float(np.mean([hits[i] for i in ne])) if ne else 0.0,
        "empty_eos_rate": float(np.mean(empty)),
        "mean_len_tok": float(np.mean([len(g) for g in gens])),
        "off_mode_fire": float(np.mean(off)),
    }


def parity(gens_a, gens_b, diag_a, diag_b):
    n = len(gens_a)
    exact = float(np.mean([gens_a[i] == gens_b[i] for i in range(n)]))
    ft = float(np.mean([diag_a["first_tok"][i] == diag_b["first_tok"][i] for i in range(n)]))
    cos = F.cosine_similarity(diag_a["q0"], diag_b["q0"], dim=-1)
    both_empty = float(np.mean([(len(gens_a[i]) == 0) == (len(gens_b[i]) == 0) for i in range(n)]))
    return {
        "exact_token_match_rate": exact,
        "first_token_agreement": ft,
        "empty_flag_agreement": both_empty,
        "q0_cos_mean": float(cos.mean()),
        "q0_cos_min": float(cos.min()),
        "q0_max_abs_diff_mean": float((diag_a["q0"] - diag_b["q0"]).abs().amax(dim=-1).mean()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-prompts", type=int, default=50)
    ap.add_argument("--max-new", type=int, default=72)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="multiturn_ab.json")
    args = ap.parse_args()
    n_prompts = 4 if args.smoke else args.n_prompts
    modes_used = list(STEERING_MODES[:2]) if args.smoke else list(STEERING_MODES)

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok, eos_id, ck_meta = load_12a(device)
    gl, st, fr = load_data()
    mt = OMMMultiTurn(model, tok, eos_id, device, evict_mode=DEFAULT_EVICT_MODE, max_new_tokens=args.max_new)
    dec = lambda gs: [tok.decode(g, skip_special_tokens=True) for g in gs]

    test_prompts = st["test_prompts"]
    assert len(test_prompts) >= 2 * n_prompts
    t1_ids = [mt.encode(x["prompt"]) for x in test_prompts[:n_prompts]]
    t2_ids = [mt.encode(x["prompt"]) for x in test_prompts[n_prompts: 2 * n_prompts]]

    with torch.no_grad():
        r_by_mode = {}
        for m in STEERING_MODES:
            d_ids = [tok.encode(d, add_special_tokens=False)[:64] for d in st["desc_eval"][m]]
            r_by_mode[m] = model.reinject_vec(model.encode_option_texts_ids(d_ids, eos_id, device))  # (4, d)

    # Fresh-neutral baseline (Arm 3): Turn-2 prompt alone
    e_t2 = [mt._E(x) for x in t2_ids]
    g3, _, _ = generate_single_pass(model, e_t2, [torch.arange(int(s.shape[0])) for s in e_t2], [[] for _ in e_t2], eos_id, device, args.max_new)
    t3 = dec(g3)
    arm3 = {m: variant_stats(g3, t3, m, fr) for m in modes_used}

    per_mode = {v: {} for v in VARIANTS}
    parity_pm = {f"{a}__vs__{b}": {} for a, b in PARITY_PAIRS}
    samples = {}
    prefill_tokens = {v: [] for v in VARIANTS}
    timing = {v: 0.0 for v in VARIANTS}
    t1_pass_rates = {}

    for m_inj in modes_used:
        r_list = [r_by_mode[m_inj][i % 4].detach() for i in range(n_prompts)]
        t1_gen = mt.turn1(t1_ids, r_list)
        t1_txt = dec(t1_gen)
        t1_pass_rates[m_inj] = float(np.mean([bool(verify_mode(m_inj, t, fr)) for t in t1_txt]))
        gens_by, diag_by = {}, {}
        for v in VARIANTS:
            ts = time.time()
            g, dg = mt.turn2(t1_ids, r_list, t1_gen, t2_ids, evict_mode=v, return_diag=True)
            torch.cuda.synchronize() if device.type == "cuda" else None
            timing[v] += time.time() - ts
            gens_by[v], diag_by[v] = g, dg
            per_mode[v][m_inj] = variant_stats(g, dec(g), m_inj, fr)
            sep_len = len(mt.sep_ids)
            if v in ("mask", "splice"):
                prefill_tokens[v].extend([sep_len + len(t2_ids[i]) for i in range(n_prompts)])
            elif v == "reprefill":
                prefill_tokens[v].extend([len(t1_ids[i]) + len(t1_gen[i]) + sep_len + len(t2_ids[i]) for i in range(n_prompts)])
            else:
                prefill_tokens[v].extend([len(t1_ids[i]) + 1 + len(t1_gen[i]) + sep_len + len(t2_ids[i]) for i in range(n_prompts)])
        for a, b in PARITY_PAIRS:
            parity_pm[f"{a}__vs__{b}"][m_inj] = parity(gens_by[a], gens_by[b], diag_by[a], diag_by[b])
        samples[m_inj] = {
            "t1_prompt": test_prompts[0]["prompt"], "t1_gen": t1_txt[0],
            "t2_prompt": test_prompts[n_prompts]["prompt"],
            **{f"t2_gen_{v}": dec([gens_by[v][0]])[0] for v in VARIANTS},
        }
        print(f"[1.1] {m_inj}: " + " | ".join(
            f"{v} empty={per_mode[v][m_inj]['empty_eos_rate']:.2f} len={per_mode[v][m_inj]['mean_len_tok']:.1f}" for v in VARIANTS))

    def overall(d):
        keys = list(next(iter(d.values())).keys())
        return {k: float(np.mean([d[m][k] for m in d])) for k in keys if k != "n"}

    variants_out = {v: {"overall": overall(per_mode[v]), "per_mode": per_mode[v],
                        "mean_turn2_prefill_tokens": float(np.mean(prefill_tokens[v])),
                        "wall_seconds_total": round(timing[v], 2)} for v in VARIANTS}
    parity_out = {k: {"overall": overall(v), "per_mode": v} for k, v in parity_pm.items()}

    # Turn-2 injection smoke test of the wrapper's default (real multi-turn): T1 mode A (evicted), T2 mode B injected
    t2inj = {}
    if not args.smoke:
        for mode_ev in (DEFAULT_EVICT_MODE, "resident"):
            rows = []
            for k, m_a in enumerate(STEERING_MODES):
                m_b = STEERING_MODES[(k + 1) % len(STEERING_MODES)]
                ra = [r_by_mode[m_a][i % 4].detach() for i in range(n_prompts)]
                rb = [r_by_mode[m_b][i % 4].detach() for i in range(n_prompts)]
                t1g = mt.turn1(t1_ids, ra)
                g2 = mt.turn2(t1_ids, ra, t1g, t2_ids, evict_mode=mode_ev, r_vecs_t2=rb)
                tx2 = dec(g2)
                rows.append({
                    "t1_mode": m_a, "t2_mode": m_b,
                    "t2_new_mode_fire": float(np.mean([verify_mode(m_b, t, fr) for t in tx2])),
                    "t2_old_mode_fire": float(np.mean([verify_mode(m_a, t, fr) for t in tx2])),
                    "empty_eos_rate": float(np.mean([len(g) == 0 for g in g2])),
                })
            t2inj[mode_ev] = {"rows": rows, **{k: float(np.mean([r[k] for r in rows])) for k in ("t2_new_mode_fire", "t2_old_mode_fire", "empty_eos_rate")}}

    out = {
        "label": "12f Phase 1 Task 1.1: multi-turn R_in eviction A/B (zero-retrain, frozen 12a)",
        **get_git_info(),
        "ckpt": ck_meta,
        "config": {"n_prompts": n_prompts, "modes": modes_used, "n_rollouts_per_variant": n_prompts * len(modes_used),
                   "sep_text": "\\n\\n", "max_new_tokens": args.max_new, "default_evict_mode": DEFAULT_EVICT_MODE},
        "t1_target_pass_rate": t1_pass_rates,
        "arm3_fresh_neutral": {"per_mode": arm3, "overall": overall(arm3)},
        "variants": variants_out,
        "parity": parity_out,
        "turn2_injection_smoke": t2inj,
        "samples_prompt0": samples,
        "total_seconds": round(time.time() - t0, 1),
    }
    write_json("multiturn_ab_smoke.json" if args.smoke else args.out, out)

    print("\n=== 12f Task 1.1 SUMMARY (overall over modes) ===")
    for v in VARIANTS:
        o = variants_out[v]["overall"]
        print(f"{v:17s} empty_EOS={o['empty_eos_rate']*100:5.1f}%  len={o['mean_len_tok']:5.1f}  T2 target fire={o['t2_target_mode_fire']*100:4.1f}%  "
              f"prefill_tok={variants_out[v]['mean_turn2_prefill_tokens']:.1f}")
    print(f"{'fresh (arm3)':17s} empty_EOS={out['arm3_fresh_neutral']['overall']['empty_eos_rate']*100:5.1f}%  len={out['arm3_fresh_neutral']['overall']['mean_len_tok']:5.1f}")
    for k, v in parity_out.items():
        o = v["overall"]
        print(f"parity {k:34s} exact={o['exact_token_match_rate']*100:5.1f}%  q0cos={o['q0_cos_mean']:.6f}  first_tok={o['first_token_agreement']*100:5.1f}%")
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
