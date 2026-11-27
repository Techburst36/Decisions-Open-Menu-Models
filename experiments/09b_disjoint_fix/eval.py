#!/usr/bin/env python3
"""Full 2x2 factorial evaluation for Experiment 09b: Disjoint Fix.

Evaluates Arm B1 (b1_order_enc), Arm B2 (b2_stoch_bridge), and Arm B3 (b3_combined)
alongside Cell (0,0) (09_disjoint_menu Arm B) and Arm A (09_disjoint_menu lm_base)
using the EXACT 09_disjoint_menu evaluation protocol:
  - Exact same 190,636 V_base positions (plus diagnostic V_base excluding the 300 stoch words)
  - Exact same 100 train_dynamic words & glosses (strict per-pos K=16, seed=12345)
  - Exact same 50 zero_shot_dynamic words & glosses (8,058 rows, strict per-pos K=16, seed=54321)
  - Permuted-gloss sanity controls (seen & zero-shot)
  - Manifold alignment diagnostics: cos(E_opt, W_vocab) & ||E||/||W|| by POS
  - Exact 50-prompt "no cat" + zero-shot swap rollout probe (TinyStories-33M judge) on
    the best admissible arm (or any specified arm).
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
DATA_DIR_DEFAULT = HERE.parent / "01_unified_menu" / "data" / "tinystories"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "01_unified_menu"))
from menus import Vocab  # noqa: E402
from model import DisjointMenuLMv2, load_stoch_spec  # noqa: E402


def _load_exp09(alias: str, path: Path):
    saved_model = sys.modules.get("model")
    spec_m = importlib.util.spec_from_file_location("exp09_model_tmp", EXP09_DIR / "model.py")
    mod_m = importlib.util.module_from_spec(spec_m)
    spec_m.loader.exec_module(mod_m)
    sys.modules["model"] = mod_m
    try:
        spec = importlib.util.spec_from_file_location(alias, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if saved_model is not None:
            sys.modules["model"] = saved_model
        else:
            sys.modules.pop("model", None)
    return mod


_exp09_eval = _load_exp09("exp09_eval", EXP09_DIR / "eval.py")
autocast = _exp09_eval.autocast
eval_arm_a = _exp09_eval.eval_arm_a
eval_arm_b_seen = _exp09_eval.eval_arm_b_seen
eval_arm_b_zero_shot = _exp09_eval.eval_arm_b_zero_shot
load_09_model = _exp09_eval.load_model_from_ckpt
run_runtime_deletion_probe = _exp09_eval.run_runtime_deletion_probe
sample_distractor_menus = _exp09_eval.sample_distractor_menus

print = functools.partial(print, flush=True)


def load_09b_model(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device)
    a = ckpt["args"]
    model = DisjointMenuLMv2(
        vocab=ckpt["vocab"],
        d=a["d"],
        layers=a["layers"],
        heads=a["heads"],
        ctx=ckpt["seq"],
        encoder_type=ckpt["encoder_type"],
        opt_dropout=a.get("opt_dropout", 0.1),
        detach_gloss_emb=True,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def eval_pure_vbase_excl_stoch(
    model,
    vchunks: torch.Tensor,
    gspec: dict,
    device: torch.device,
    is_arm_a: bool = False,
    k: int = 16,
    batch: int = 64,
    seed: int = 12345,
) -> dict:
    """Diagnostic: V_base val loss & false-fire strictly excluding the 300 stoch_dynamic words."""
    rng = np.random.default_rng(seed)
    V = gspec["V"]
    v2as = gspec["vocab_to_active_seen"]
    v2td = gspec["vocab_to_td"]
    v2zs = gspec["vocab_to_zs"]
    v2p400 = gspec["vocab_to_p400"]  # >=100 for stoch_dynamic
    active_seen = gspec["active_seen_ids"]
    n_active = len(active_seen)

    if not is_arm_a:
        with autocast(device):
            E_td = model.encode_options(gspec["td_gids"], gspec["td_gmask"], active_seen)
        E_td_f = E_td.float()
        W_active_f = model.emb.weight.index_select(0, active_seen).float()

    nll_sum, n_pos, ff = 0.0, 0, 0
    for i in range(0, len(vchunks), batch):
        c = vchunks[i : i + batch].to(device)
        x, y = c[:, :-1], c[:, 1:]
        y_pure_base = (v2td[y] < 0) & (v2zs[y] < 0) & (v2p400[y] < 0)
        if not y_pure_base.any():
            continue
        if is_arm_a:
            with autocast(device):
                lg = model.vocab_logits(model.hidden(x))
            nll = F.cross_entropy(lg.float().reshape(-1, V), y.reshape(-1), reduction="none").view_as(y)
            nll_sum += nll[y_pure_base].sum().item()
            n_pos += int(y_pure_base.sum().item())
        else:
            with autocast(device):
                tok_emb = model.build_closed_loop_inputs(x, v2td, E_td)
                q = model.hidden_from_embeds(tok_emb)
            qf = q.float()
            qb = qf[y_pure_base]
            sb = qb @ W_active_f.T
            yb = v2as[y[y_pure_base]]
            menus = sample_distractor_menus(qb.shape[0], 100, k, rng)
            db = torch.einsum("nd,nkd->nk", qb, E_td_f[torch.from_numpy(menus).to(device)])
            ub = torch.cat([sb, db], dim=-1)
            nll_sum += F.cross_entropy(ub, yb, reduction="sum").item()
            ff += int((ub.argmax(dim=-1) >= n_active).sum().item())
            n_pos += qb.shape[0]

    out = {"v_base_excl_stoch_loss": nll_sum / max(1, n_pos), "v_base_excl_stoch_n": n_pos}
    if not is_arm_a:
        out["v_base_excl_stoch_ff"] = ff / max(1, n_pos)
    return out


@torch.no_grad()
def eval_manifold_alignment(model, gspec: dict, device: torch.device) -> dict:
    """Measure cos(E_opt(gloss_w), W_vocab[w]) and ||E|| / ||W|| by POS on 50 zero_shot words."""
    active_zs = gspec["active_zs_ids"]
    W_all = model.emb.weight.float()
    with autocast(device):
        E_both = model.encode_options(gspec["both_gids"], gspec["both_gmask"], active_zs)
    E_td_f = E_both[:100].float()
    E_zs_f = E_both[100:].float()
    W_zs = W_all.index_select(0, gspec["zs_token_ids"])

    cos = F.cosine_similarity(E_zs_f, W_zs, dim=-1).cpu().numpy()
    w_norms = W_zs.norm(dim=-1).cpu().numpy()
    e_norms = E_zs_f.norm(dim=-1).cpu().numpy()
    pos_list = [e["pos"] for e in gspec["zs_entries"]]

    out = {"seen_e_norm_mean": float(E_td_f.norm(dim=-1).mean().item())}
    for p in ("all", "noun", "verb", "adj"):
        idx = [i for i, pos in enumerate(pos_list) if p == "all" or pos == p]
        out[p] = {
            "cos": float(cos[idx].mean()),
            "W_norm": float(w_norms[idx].mean()),
            "E_norm": float(e_norms[idx].mean()),
            "E_over_W": float(e_norms[idx].mean() / w_norms[idx].mean()),
        }
    return out


def judge_arm(res_a: dict, seen: dict, zs: dict) -> dict:
    v_ratio = seen["v_base_loss"] / res_a["v_base_loss"]
    post_td_ratio = seen["post_train_dyn_loss"] / res_a["post_train_dyn_loss"]
    san_ok = (seen["sanity_seen_in_menu_top1"] < 0.12) and (zs["sanity_zs_in_menu_top1"] < 0.12)
    guardrails_pass = (
        (v_ratio <= 1.02)
        and (seen["false_fire_rate"] < 0.01)
        and (post_td_ratio <= 1.05)
        and san_ok
    )
    fix1_pass = (seen["seen_top1_exact"] >= 0.70) and (seen["seen_by_pos"]["verb"]["dyn_fire_recall"] >= 0.65)
    fix2_pass = (zs["zs_top1_exact"] >= 0.45) and (zs["zs_by_pos"]["verb"]["dyn_fire_recall"] >= 0.25)
    fix3_pass = zs["post_zs_dyn_loss"] <= 1.95
    return {
        "admissible_guardrails": bool(guardrails_pass),
        "v_base_ratio": v_ratio,
        "false_fire_rate": seen["false_fire_rate"],
        "post_td_ratio": post_td_ratio,
        "sanity_ok": bool(san_ok),
        "fix1_seen_recovery": bool(fix1_pass),
        "seen_top1": seen["seen_top1_exact"],
        "seen_verb_fire": seen["seen_by_pos"]["verb"]["dyn_fire_recall"],
        "fix2_zs_verb_cliff": bool(fix2_pass),
        "zs_top1": zs["zs_top1_exact"],
        "zs_verb_fire": zs["zs_by_pos"]["verb"]["dyn_fire_recall"],
        "fix3_zs_closed_loop": bool(fix3_pass),
        "post_zs_loss": zs["post_zs_dyn_loss"],
        "all_pass": bool(guardrails_pass and fix1_pass and fix2_pass and fix3_pass),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm-a", default=str(EXP09_DIR / "runs" / "lm_base" / "model.pt"))
    ap.add_argument("--arm-b0", default=str(EXP09_DIR / "runs" / "disjoint_menu" / "model.pt"))
    ap.add_argument("--b1", default=str(HERE / "runs" / "b1_order_enc" / "model.pt"))
    ap.add_argument("--b2", default=str(HERE / "runs" / "b2_stoch_bridge" / "model.pt"))
    ap.add_argument("--b3", default=str(HERE / "runs" / "b3_combined" / "model.pt"))
    ap.add_argument("--data", default=str(DATA_DIR_DEFAULT))
    ap.add_argument("--glosses", default=str(EXP09_DIR / "glosses.json"))
    ap.add_argument("--stoch-glosses", default=str(HERE / "stoch_glosses.json"))
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--judge", default="roneneldan/TinyStories-33M")
    ap.add_argument("--skip-probe", action="store_true")
    ap.add_argument("--out", default=str(HERE / "runs" / "eval_09b_results.json"))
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

    print(f"Loading Arm A (lm_base): {args.arm_a}")
    model_a, _ = load_09_model(Path(args.arm_a), device)
    res_a = eval_arm_a(model_a, vchunks, gspec, device, batch=args.batch)
    res_a.update(eval_pure_vbase_excl_stoch(model_a, vchunks, gspec, device, is_arm_a=True, batch=args.batch))

    arm_specs = [
        ("B0_09_base", Path(args.arm_b0), True),
        ("B1_order_enc", Path(args.b1), False),
        ("B2_stoch_bridge", Path(args.b2), False),
        ("B3_combined", Path(args.b3), False),
    ]

    arms_out = {}
    loaded_models = {}
    for name, ckpt_path, is_09 in arm_specs:
        if not ckpt_path.exists():
            print(f"Skipping missing checkpoint {name}: {ckpt_path}")
            continue
        print(f"\n--- Evaluating {name} ({ckpt_path}) ---")
        m, ckpt = load_09_model(ckpt_path, device) if is_09 else load_09b_model(ckpt_path, device)
        seen = eval_arm_b_seen(m, vchunks, gspec, device, k=args.k, batch=args.batch)
        zs = eval_arm_b_zero_shot(m, vchunks, gspec, device, k=args.k, batch=args.batch)
        pure = eval_pure_vbase_excl_stoch(m, vchunks, gspec, device, is_arm_a=False, k=args.k, batch=args.batch)
        align = eval_manifold_alignment(m, gspec, device)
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
        loaded_models[name] = m

    # Print crisp 2x2 comparison table
    print("\n" + "=" * 108)
    print("EXPERIMENT 09b — 2x2 FACTORIAL COMPARISON (exact 09_disjoint_menu val protocol)")
    print("=" * 108)
    print(f"Arm A (lm_base) ref: V_base={res_a['v_base_loss']:.4f} (excl_stoch={res_a['v_base_excl_stoch_loss']:.4f}), "
          f"post_td={res_a['post_train_dyn_loss']:.4f}, post_zs={res_a['post_zs_dyn_loss']:.4f}")
    print("-" * 108)
    hdr = (
        f"{'Arm':16s} | {'V_base(xA)':>11s} | {'FF%':>6s} | {'SeenT1':>6s} | {'SnVFire':>7s} | "
        f"{'ZST1':>6s} | {'ZSVFire':>7s} | {'ZSInM':>6s} | {'PostTD':>6s} | {'PostZS':>6s} | {'Pass(G/1/2/3)':>13s}"
    )
    print(hdr)
    print("-" * 108)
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
            f"{name:16s} | {d['seen']['v_base_loss']:.4f}({v['v_base_ratio']:.3f}) | "
            f"{v['false_fire_rate']*100:5.2f}% | {v['seen_top1']*100:5.2f}% | {v['seen_verb_fire']*100:6.2f}% | "
            f"{v['zs_top1']*100:5.2f}% | {v['zs_verb_fire']*100:6.2f}% | {zs['zs_in_menu_top1']*100:5.2f}% | "
            f"{d['seen']['post_train_dyn_loss']:6.4f} | {v['post_zs_loss']:6.4f} | {flags:>13s}"
        )

    print("\n--- Detailed Breakdown by Arm (POS, First/Repeat, Alignment, Sanity, V_base excl. stoch) ---")
    for name, d in arms_out.items():
        s = d["seen"]
        zs = d["zero_shot"]
        al = d["alignment"]
        pu = d["v_base_excl_stoch"]
        print(f"\n[{name}]")
        print(f"  V_base excl 300 stoch : loss={pu['v_base_excl_stoch_loss']:.4f} "
              f"(ratio vs Arm A={pu['v_base_excl_stoch_loss']/res_a['v_base_excl_stoch_loss']:.4f}x), "
              f"ff={pu['v_base_excl_stoch_ff']:.3%}")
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
        print(f"  Alignment cos / ||E||/||W||: " + ", ".join(
            f"{p}={al[p]['cos']:+.3f} ({al[p]['E_over_W']:.3f}x)" for p in ("all", "noun", "verb", "adj")
        ) + f" | seen ||E||={al['seen_e_norm_mean']:.3f}")
        print(f"  Sanity (permuted)     : seen T1={s['sanity_seen_top1_exact']:.2%} inM={s['sanity_seen_in_menu_top1']:.2%} | "
              f"zs T1={zs['sanity_zs_top1_exact']:.2%} inM={zs['sanity_zs_in_menu_top1']:.2%}")

    # Pick best admissible new arm (B1/B2/B3) for Metric 5 rollout probe
    probe_arm_name = None
    probe_res = None
    if not args.skip_probe:
        new_arms = [n for n in ("B1_order_enc", "B2_stoch_bridge", "B3_combined") if n in arms_out]
        admissible = [n for n in new_arms if arms_out[n]["verdict"]["admissible_guardrails"]]
        pool = admissible if admissible else new_arms
        if pool:
            # Rank by number of fixes passed, then zs_top1 + seen_top1
            probe_arm_name = max(
                pool,
                key=lambda n: (
                    sum([
                        arms_out[n]["verdict"]["fix1_seen_recovery"],
                        arms_out[n]["verdict"]["fix2_zs_verb_cliff"],
                        arms_out[n]["verdict"]["fix3_zs_closed_loop"],
                    ]),
                    arms_out[n]["verdict"]["zs_top1"] + arms_out[n]["verdict"]["seen_top1"],
                ),
            )
            print(f"\n--- Running Metric 5 Rollout Probe on best arm: {probe_arm_name} (judge={args.judge}) ---")
            probe_res = run_runtime_deletion_probe(
                model_a, loaded_models[probe_arm_name], val_stream, vocab, gspec, device, judge_name=args.judge
            )
            for label, key in [
                ("Arm A normal", "arm_a_normal"),
                (f"{probe_arm_name} normal", "arm_b_normal"),
                (f"{probe_arm_name} hard-ban", "arm_b_hard_ban"),
                (f"{probe_arm_name} zs-swap (same 50)", "arm_b_zs_swap_same50"),
                (f"{probe_arm_name} zs-swap (50 zs)", "arm_b_zs_swap_targeted50"),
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
                    f"  {label:36s}: judge_ppl={d.get('judge_ppl', float('nan')):.2f}  "
                    f"rep4={d['rep4']:.4f}  d2={d['distinct2']:.3f}  len={d['avg_len']:.1f}{extra}"
                )
            sample_lines = []
            print(f"\n--- 5 Qualitative Samples ({probe_arm_name}) ---")
            for si, q in enumerate(probe_res["qualitative_samples"], 1):
                block = (
                    f"\n[Sample {si}] Banned noun: '{q['banned_noun']}'\n"
                    f"  PROMPT        : {q['prompt']!r}\n"
                    f"  Arm A normal  : {q['arm_a_normal'][:320].replace(chr(10), ' ')}\n"
                    f"  {probe_arm_name} norm: {q['arm_b_normal'][:320].replace(chr(10), ' ')}\n"
                    f"  {probe_arm_name} BAN : {q['arm_b_hard_ban'][:320].replace(chr(10), ' ')}\n"
                    f"  {probe_arm_name} ZS  : {q['arm_b_zs_swap'][:320].replace(chr(10), ' ')}\n"
                )
                print(block, end="")
                sample_lines.append(block)
            out_path = Path(args.out)
            (out_path.parent / "probe_samples_09b.txt").write_text("".join(sample_lines))

    out = {
        "arm_a": res_a,
        "arms": arms_out,
        "probe_arm": probe_arm_name,
        "runtime_deletion_probe": probe_res,
        "eval_seconds": round(time.time() - t0, 1),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved full 09b results to {out_path} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
