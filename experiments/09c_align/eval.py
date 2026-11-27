#!/usr/bin/env python3
"""Full evaluation for Experiment 09c_align (Arm B4 vs B0, B1, B3 and Arm A).

Uses the EXACT 09_disjoint_menu / 09b_disjoint_fix evaluation protocol:
  - Guardrails: V_base loss <= 1.02x Arm A, distractor-only FF < 1.0%, Post-TD <= 1.05x Arm A,
    permuted-gloss sanity control ~6.25% in-menu.
  - Fix 1: Seen top-1 >= 70.0% AND seen verb fire >= 65.0%.
  - Fix 2: Zero-shot top-1 >= 45.0% AND zero-shot verb fire >= 25.0%.
  - Fix 3: Post-zero-shot t+1 val loss <= 1.95.
  - Diagnostics: manifold alignment cos(E, W) and ||E||/||W|| by POS on BOTH the 300 train
    bridge words (memorization check) AND the 50 held-out zero_shot_dynamic words.
  - Rollout probe: exact 50-prompt TinyStories-33M probe + exact same 5 qualitative prompts
    from 09_disjoint_menu (frog, cat, girl, tree, ice).
"""
import argparse
import functools
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
EXP09_DIR = HERE.parent / "09_disjoint_menu"
EXP09B_DIR = HERE.parent / "09b_disjoint_fix"
DATA_DIR_DEFAULT = HERE.parent / "01_unified_menu" / "data" / "tinystories"
sys.path.insert(0, str(HERE.parent / "01_unified_menu"))
from menus import Vocab  # noqa: E402

print = functools.partial(print, flush=True)


def _load_mod(alias: str, path: Path, swap_model: Path | None = None):
    saved = sys.modules.get("model")
    if swap_model is not None:
        sm = importlib.util.spec_from_file_location(f"{alias}_m", swap_model)
        mm = importlib.util.module_from_spec(sm)
        sm.loader.exec_module(mm)
        sys.modules["model"] = mm
    try:
        spec = importlib.util.spec_from_file_location(alias, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if swap_model is not None:
            if saved is not None:
                sys.modules["model"] = saved
            else:
                sys.modules.pop("model", None)
    return mod


_m09b = _load_mod("exp09b_model_ev", EXP09B_DIR / "model.py")
DisjointMenuLMv2 = _m09b.DisjointMenuLMv2
load_stoch_spec = _m09b.load_stoch_spec

_e09 = _load_mod("exp09_eval_ev", EXP09_DIR / "eval.py", swap_model=EXP09_DIR / "model.py")
autocast = _e09.autocast
eval_arm_a = _e09.eval_arm_a
eval_arm_b_seen = _e09.eval_arm_b_seen
eval_arm_b_zero_shot = _e09.eval_arm_b_zero_shot
load_09_model = _e09.load_model_from_ckpt
run_runtime_deletion_probe = _e09.run_runtime_deletion_probe
rollout_arm_b = _e09.rollout_arm_b

_e09b = _load_mod("exp09b_eval_ev", EXP09B_DIR / "eval.py", swap_model=EXP09B_DIR / "model.py")
load_09b_model = _e09b.load_09b_model
eval_pure_vbase_excl_stoch = _e09b.eval_pure_vbase_excl_stoch
judge_arm = _e09b.judge_arm


@torch.no_grad()
def eval_alignment_both(model, gspec: dict, device: torch.device) -> dict:
    """Measure cos(E_opt(gloss_w), W_vocab[w]) and ||E||/||W|| by POS on BOTH:
      - 300 train bridge words (memorization check)
      - 50 held-out zero_shot_dynamic words (generalization check)
    """
    active_zs = gspec["active_zs_ids"]
    W_all = model.emb.weight.float()

    with autocast(device):
        E_td = model.encode_options(gspec["td_gids"], gspec["td_gmask"], gspec["active_seen_ids"])
        E_bridge = model.encode_options(gspec["p400_gids"][100:], gspec["p400_gmask"][100:], gspec["active_seen_ids"])
        E_zs = model.encode_options(gspec["zs_gids"], gspec["zs_gmask"], active_zs)

    def summarize(E_mat: torch.Tensor, tids: torch.Tensor, entries: list[dict]) -> dict:
        Ef = E_mat.float()
        Wf = W_all.index_select(0, tids)
        cos = F.cosine_similarity(Ef, Wf, dim=-1).cpu().numpy()
        sq_l2 = (Ef - Wf).pow(2).sum(dim=-1).cpu().numpy()
        wn = Wf.norm(dim=-1).cpu().numpy()
        en = Ef.norm(dim=-1).cpu().numpy()
        pos_list = [e["pos"] for e in entries]
        out = {}
        for p in ("all", "noun", "verb", "adj"):
            idx = [i for i, pos in enumerate(pos_list) if p == "all" or pos == p]
            out[p] = {
                "n": len(idx),
                "cos": float(cos[idx].mean()),
                "sq_l2": float(sq_l2[idx].mean()),
                "W_norm": float(wn[idx].mean()),
                "E_norm": float(en[idx].mean()),
                "E_over_W": float(en[idx].mean() / wn[idx].mean()),
            }
        return out

    return {
        "seen_e_norm_mean": float(E_td.float().norm(dim=-1).mean().item()),
        "bridge_300": summarize(E_bridge, gspec["stoch_token_ids"], gspec["stoch_entries"]),
        "zero_shot_50": summarize(E_zs, gspec["zs_token_ids"], gspec["zs_entries"]),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--b4", default=str(HERE / "runs" / "b4_align" / "model.pt"))
    ap.add_argument("--arm-a", default=str(EXP09_DIR / "runs" / "lm_base" / "model.pt"))
    ap.add_argument("--b0", default=str(EXP09_DIR / "runs" / "disjoint_menu" / "model.pt"))
    ap.add_argument("--b1", default=str(EXP09B_DIR / "runs" / "b1_order_enc" / "model.pt"))
    ap.add_argument("--b3", default=str(EXP09B_DIR / "runs" / "b3_combined" / "model.pt"))
    ap.add_argument("--data", default=str(DATA_DIR_DEFAULT))
    ap.add_argument("--glosses", default=str(EXP09_DIR / "glosses.json"))
    ap.add_argument("--stoch-glosses", default=str(EXP09B_DIR / "stoch_glosses.json"))
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--judge", default="roneneldan/TinyStories-33M")
    ap.add_argument("--skip-probe", action="store_true")
    ap.add_argument("--out", default=str(HERE / "runs" / "eval_09c_results.json"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device)
    data_dir = Path(args.data)
    vocab = Vocab.load(data_dir / "vocab.json")
    gspec = load_stoch_spec(Path(args.glosses), Path(args.stoch_glosses), device)
    z = np.load(data_dir / "data.npz")
    vchunks = torch.from_numpy(z["val_chunks"].astype(np.int64))
    val_stream = z["val_stream"]

    print(f"Loading Arm A: {args.arm_a}")
    model_a, _ = load_09_model(Path(args.arm_a), device)
    res_a = eval_arm_a(model_a, vchunks, gspec, device, batch=args.batch)
    res_a.update(eval_pure_vbase_excl_stoch(model_a, vchunks, gspec, device, is_arm_a=True, batch=args.batch))

    arm_specs = [
        ("B0_09_base", Path(args.b0), True),
        ("B1_order_enc", Path(args.b1), False),
        ("B3_combined", Path(args.b3), False),
        ("B4_align", Path(args.b4), False),
    ]

    arms_out = {}
    model_b4 = None
    for name, ckpt_path, is_09 in arm_specs:
        if not ckpt_path.exists():
            print(f"Skipping missing {name}: {ckpt_path}")
            continue
        print(f"--- Evaluating {name} ({ckpt_path}) ---")
        m, ckpt = load_09_model(ckpt_path, device) if is_09 else load_09b_model(ckpt_path, device)
        seen = eval_arm_b_seen(m, vchunks, gspec, device, k=args.k, batch=args.batch)
        zs = eval_arm_b_zero_shot(m, vchunks, gspec, device, k=args.k, batch=args.batch)
        pure = eval_pure_vbase_excl_stoch(m, vchunks, gspec, device, is_arm_a=False, k=args.k, batch=args.batch)
        align = eval_alignment_both(m, gspec, device)
        verdict = judge_arm(res_a, seen, zs)
        arms_out[name] = {
            "ckpt": str(ckpt_path),
            "steps": ckpt["args"]["steps"],
            "params": ckpt["params"],
            "opt_params": ckpt.get("opt_params", 0),
            "step0_stats": ckpt.get("step0_stats", {}),
            "verdict": verdict,
            "seen": seen,
            "zero_shot": zs,
            "v_base_excl_stoch": pure,
            "alignment": align,
        }
        if name == "B4_align":
            model_b4 = m

    # Print comparison table
    print("\n" + "=" * 110)
    print("EXPERIMENT 09c_align — B4 vs B0, B1, B3 (exact 09_disjoint_menu val protocol)")
    print("=" * 110)
    print(f"Arm A ref: V_base={res_a['v_base_loss']:.4f} (excl_bridge={res_a['v_base_excl_stoch_loss']:.4f}), "
          f"post_td={res_a['post_train_dyn_loss']:.4f}, post_zs={res_a['post_zs_dyn_loss']:.4f}")
    print("-" * 110)
    print(
        f"{'Arm':14s} | {'V_base(xA)':>12s} | {'FF%':>6s} | {'SeenT1':>6s} | {'SnVFire':>7s} | "
        f"{'ZST1':>6s} | {'ZSVFire':>7s} | {'ZSInM':>6s} | {'PostTD':>6s} | {'PostZS':>6s} | {'Pass(G/1/2/3)':>13s}"
    )
    print("-" * 110)
    for name, d in arms_out.items():
        v = d["verdict"]
        zs = d["zero_shot"]
        flags = "".join(
            ch if ok else "."
            for ch, ok in [
                ("G", v["admissible_guardrails"]),
                ("1", v["fix1_seen_recovery"]),
                ("2", v["fix2_zs_verb_cliff"]),
                ("3", v["fix3_zs_closed_loop"]),
            ]
        )
        print(
            f"{name:14s} | {d['seen']['v_base_loss']:.4f}({v['v_base_ratio']:.3f}) | "
            f"{v['false_fire_rate']*100:5.2f}% | {v['seen_top1']*100:5.2f}% | {v['seen_verb_fire']*100:6.2f}% | "
            f"{v['zs_top1']*100:5.2f}% | {v['zs_verb_fire']*100:6.2f}% | {zs['zs_in_menu_top1']*100:5.2f}% | "
            f"{d['seen']['post_train_dyn_loss']:6.4f} | {v['post_zs_loss']:6.4f} | {flags:>13s}"
        )

    # Detailed B4 breakdown + alignment comparison (bridge 300 vs zero-shot 50)
    if "B4_align" in arms_out:
        d = arms_out["B4_align"]
        s, zs, al, pu = d["seen"], d["zero_shot"], d["alignment"], d["v_base_excl_stoch"]
        print("\n--- B4_align Detailed Diagnostics ---")
        print(f"  V_base excl 300 bridge: loss={pu['v_base_excl_stoch_loss']:.4f} "
              f"({pu['v_base_excl_stoch_loss']/res_a['v_base_excl_stoch_loss']:.4f}x), ff={pu['v_base_excl_stoch_ff']:.3%}")
        print(f"  Window-menu FF diag   : {s['window_menu_false_fire_rate']:.3%}")
        print(f"  Seen by POS (T1/F/M)  : " + ", ".join(
            f"{p}={x['top1_exact']:.1%}/{x['dyn_fire_recall']:.1%}/{x['in_menu_top1']:.1%}"
            for p, x in s["seen_by_pos"].items()
        ))
        print(f"  ZS by POS (T1/F/M)    : " + ", ".join(
            f"{p}={x['top1_exact']:.1%}/{x['dyn_fire_recall']:.1%}/{x['in_menu_top1']:.1%}"
            for p, x in zs["zs_by_pos"].items()
        ))
        print(f"  ZS First vs Repeat    : first={zs['zs_first_occ_top1']:.2%} (n={zs['zs_first_occ_n']}), "
              f"repeat={zs['zs_repeat_occ_top1']:.2%} (n={zs['zs_repeat_occ_n']})")
        print(f"  Sanity (permuted)     : seen T1={s['sanity_seen_top1_exact']:.2%} inM={s['sanity_seen_in_menu_top1']:.2%} | "
              f"zs T1={zs['sanity_zs_top1_exact']:.2%} inM={zs['sanity_zs_in_menu_top1']:.2%}")
        print(f"  Seen ||E|| mean       : {al['seen_e_norm_mean']:.4f}")
        print("  Manifold Alignment (cos / sq_l2 / ||E||/||W||):")
        for split_label, split_key in [("Train Bridge 300", "bridge_300"), ("Zero-Shot 50", "zero_shot_50")]:
            print(f"    {split_label:18s}: " + " | ".join(
                f"{p}: cos={al[split_key][p]['cos']:+.3f} l2={al[split_key][p]['sq_l2']:.3f} norm={al[split_key][p]['E_over_W']:.3f}x"
                for p in ("all", "noun", "verb", "adj")
            ))
        # Per-word zero-shot verbs and top/bottom nouns
        zs_verbs = [(w, zs["zs_per_word"][w]) for w in [e["word"] for e in gspec["zs_entries"] if e["pos"] == "verb"]]
        print("  Zero-shot 10 verbs (T1 / fire / inM): " + ", ".join(
            f"{w}={st['top1_exact']:.0%}/{st['dyn_fire_recall']:.0%}/{st['in_menu_top1']:.0%}" for w, st in zs_verbs
        ))

    probe_res = None
    exact5_out = None
    if not args.skip_probe and model_b4 is not None:
        print(f"\n--- Running 50-prompt Rollout Probe on B4_align (judge={args.judge}) ---")
        probe_res = run_runtime_deletion_probe(
            model_a, model_b4, val_stream, vocab, gspec, device, judge_name=args.judge
        )
        for label, key in [
            ("Arm A normal", "arm_a_normal"),
            ("B4_align normal", "arm_b_normal"),
            ("B4_align hard-ban", "arm_b_hard_ban"),
            ("B4_align zs-swap (same 50)", "arm_b_zs_swap_same50"),
            ("B4_align zs-swap (50 zs)", "arm_b_zs_swap_targeted50"),
        ]:
            d = probe_res[key]
            extra = ""
            if "ban_compliance" in d:
                extra = f"  ban_compliance={d['ban_compliance']:.1%} (emitted={d['banned_tokens_emitted']})"
            elif "target_noun_emitted_total" in d:
                extra = f"  target_noun={d['target_noun_emitted_total']} ({d['target_noun_emitted_prompts']}/50)"
            elif "prompt_zs_word_emitted_total" in d:
                extra = f"  prompt_zs={d['prompt_zs_word_emitted_total']} ({d['prompt_zs_word_emitted_prompts']}/50), all_zs={d['zs_dyn_picks']}"
            elif "zs_dyn_picks" in d:
                extra = f"  all_zs={d['zs_dyn_picks']}"
            print(
                f"  {label:30s}: judge_ppl={d.get('judge_ppl', float('nan')):.2f}  "
                f"rep4={d['rep4']:.4f}  d2={d['distinct2']:.3f}  len={d['avg_len']:.1f}{extra}"
            )

        # Exact same 5 qualitative prompts from 09_disjoint_menu (frog, cat, girl, tree, ice)
        res09 = json.loads((EXP09_DIR / "runs" / "eval_results.json").read_text())
        exact5 = res09["runtime_deletion_probe"]["qualitative_samples"]
        prompts5 = [vocab.encode(q["prompt"]) for q in exact5]
        td_word_to_slot = {e["word"]: i for i, e in enumerate(gspec["td_entries"])}
        ban_slots5 = [td_word_to_slot[q["banned_noun"]] for q in exact5]
        active_seen = gspec["active_seen_ids"]
        active_zs = gspec["active_zs_ids"]
        td_tids = gspec["td_token_ids"].cpu().tolist()
        both_tids = gspec["both_token_ids"].cpu().tolist()
        with torch.no_grad(), autocast(device):
            E_td = model_b4.encode_options(gspec["td_gids"], gspec["td_gmask"], active_seen)
            E_both = model_b4.encode_options(gspec["both_gids"], gspec["both_gmask"], active_zs)
        s_norm, _ = rollout_arm_b(model_b4, prompts5, active_seen, td_tids, E_td, gspec["vocab_to_td"], E_td, device, None, 150, 0.8, 40, 101)
        s_ban, _ = rollout_arm_b(model_b4, prompts5, active_seen, td_tids, E_td, gspec["vocab_to_td"], E_td, device, ban_slots5, 150, 0.8, 40, 101)
        s_zs, _ = rollout_arm_b(model_b4, prompts5, active_zs, both_tids, E_both, gspec["vocab_to_both"], E_both, device, None, 150, 0.8, 40, 101)

        exact5_out = []
        lines = []
        print("\n--- Exact Same 5 Qualitative Prompts from 09_disjoint_menu (B4_align) ---")
        for i, q in enumerate(exact5):
            rec = {
                "prompt": q["prompt"],
                "banned_noun": q["banned_noun"],
                "b4_normal": vocab.decode(s_norm[i]),
                "b4_hard_ban": vocab.decode(s_ban[i]),
                "b4_zs_swap": vocab.decode(s_zs[i]),
            }
            exact5_out.append(rec)
            blk = (
                f"\n[Prompt {i+1}] banned={q['banned_noun']!r} | {q['prompt']!r}\n"
                f"  B4 NORM: {rec['b4_normal'][:320].replace(chr(10), ' ')}\n"
                f"  B4 BAN : {rec['b4_hard_ban'][:320].replace(chr(10), ' ')}\n"
                f"  B4 ZS  : {rec['b4_zs_swap'][:320].replace(chr(10), ' ')}\n"
            )
            print(blk, end="")
            lines.append(blk)
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        (out_path.parent / "probe_samples_09c.txt").write_text("".join(lines))

    out = {
        "arm_a": res_a,
        "arms": arms_out,
        "runtime_deletion_probe": probe_res,
        "exact_09_5_prompts": exact5_out,
        "eval_seconds": round(time.time() - t0, 1),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved full 09c results to {out_path} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
