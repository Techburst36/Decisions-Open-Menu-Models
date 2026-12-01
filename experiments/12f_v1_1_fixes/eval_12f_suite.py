#!/usr/bin/env python3
"""Companion 12f eval suite on unified_12f_v2 (raw & calibrated):
  1. Large-menu M=16..94 scaling under clip(1-sum) & Noisy-OR (exact 12e harness).
  2. Seen-vs-unseen cosine/logit shift decomposition.
  3. M4 autonomous loop under Noisy-OR + per-mode steer_cued breakdown.
  4. 2-turn KV haunting check: resident vs tail_reprefill (6 modes x 25 prompts = 150 rollouts).
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EXP12A_DIR, EXP12E_DIR, MODEL_ID, get_git_info, load_data, load_mod, print, write_json  # noqa: E402
from multiturn import OMMMultiTurn  # noqa: E402

_m12a = load_mod("_m12a_eval12f", EXP12A_DIR / "model.py")
_ev = load_mod("_ev_eval12f", EXP12A_DIR / "eval.py")
_ph = load_mod("_ph_eval12f", EXP12E_DIR / "posthoc_diagnostics.py")
STEERING_MODES = _ev.STEERING_MODES
verify_mode = _ev.verify_mode
parse_tool_json = _ev.parse_tool_json


def load_ckpt(path: Path, device: torch.device):
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    eos_id = int(tok.eos_token_id)
    model = _m12a.UnifiedLoopS2LM(model_id=MODEL_ID, opt_split_layer=18, opt_grad_ckpt=False, device=device)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model.load_trainable_state_dict(ck["trainable_state"])
    model.eval()
    return model, tok, eos_id, ck.get("learned_scalars", {})


@torch.no_grad()
def eval_m4_noisy_or(model, tok, gl, st, fr_model, eos_id, device, seed=2026):
    def build_turns(split, sp_seed):
        r = np.random.default_rng(sp_seed)
        sp_tools = gl["tools"][split]
        n_t = len(sp_tools)
        t_vecs = model.encode_option_texts_ids(
            [tok.encode(t["option_text"], add_special_tokens=False)[:96] for t in sp_tools],
            eos_id, device, eval_batch_size=128
        ).float()
        r_tool_vecs = model.reinject_vec(t_vecs)
        d_slice = slice(0, 2) if split == "dev" else slice(2, 4)
        c_slice = slice(0, 1) if split == "dev" else slice(1, 3)
        steer_vecs = [
            model.encode_option_texts_ids(
                [tok.encode(d, add_special_tokens=False)[:64] for d in st["desc_eval"][m][d_slice]], eos_id, device
            ).float()
            for m in STEERING_MODES
        ]
        pos_pool = list(gl["pos_examples"][split])
        nt_pool = list(gl["notool_chat"][split])
        pr_pool = list(st["dev_prompts"] if split == "dev" else st["test_prompts"])
        turns = []

        sel_p = r.choice(len(pos_pool), size=100, replace=False)
        for idx in sel_p:
            ex = pos_pool[int(idx)]
            tid = int(ex["tool_id"])
            nbrs = [j for j in sp_tools[tid]["hard_neighbors"] if j != tid]
            r.shuffle(nbrs)
            hard7 = nbrs[:7]
            used = set(hard7) | {tid}
            rand8 = []
            while len(rand8) < 8:
                x = int(r.integers(0, n_t))
                if x not in used:
                    used.add(x)
                    rand8.append(x)
            cands = [tid] + hard7 + rand8
            perm = r.permutation(16).tolist()
            cands = [cands[k] for k in perm]
            turns.append({"kind": "tool_pos", "prompt": ex["prompt"],
                          "menu_vecs": t_vecs[torch.tensor(cands, device=device)],
                          "reinj_vecs": r_tool_vecs[torch.tensor(cands, device=device)],
                          "true_slot": cands.index(tid)})

        rem = [i for i in range(len(pos_pool)) if i not in set(sel_p.tolist())]
        for idx in r.choice(rem, size=50, replace=False):
            ex = pos_pool[int(idx)]
            tid = int(ex["tool_id"])
            nbrs = [j for j in sp_tools[tid]["hard_neighbors"] if j != tid]
            r.shuffle(nbrs)
            hard8 = nbrs[:8]
            used = set(hard8) | {tid}
            rand8 = []
            while len(rand8) < 8:
                x = int(r.integers(0, n_t))
                if x not in used:
                    used.add(x)
                    rand8.append(x)
            cands = hard8 + rand8
            r.shuffle(cands)
            turns.append({"kind": "null_del", "prompt": ex["prompt"],
                          "menu_vecs": t_vecs[torch.tensor(cands, device=device)],
                          "reinj_vecs": r_tool_vecs[torch.tensor(cands, device=device)], "true_slot": -1})
        for idx in r.choice(len(nt_pool), size=25, replace=False):
            cands = r.choice(n_t, size=16, replace=False).tolist()
            turns.append({"kind": "null_chat", "prompt": nt_pool[int(idx)]["prompt"],
                          "menu_vecs": t_vecs[torch.tensor(cands, device=device)],
                          "reinj_vecs": r_tool_vecs[torch.tensor(cands, device=device)], "true_slot": -1})
        for idx in r.choice(len(pr_pool), size=25, replace=False):
            cands = r.choice(n_t, size=16, replace=False).tolist()
            turns.append({"kind": "null_prose", "prompt": pr_pool[int(idx)]["prompt"],
                          "menu_vecs": t_vecs[torch.tensor(cands, device=device)],
                          "reinj_vecs": r_tool_vecs[torch.tensor(cands, device=device)], "true_slot": -1})
        for i in range(100):
            m_idx = i % 6
            mode = STEERING_MODES[m_idx]
            cues = st["cue_eval"][mode][c_slice]
            cue = cues[i % len(cues)]
            pr = pr_pool[i % len(pr_pool)]["prompt"]
            m_vecs = torch.stack([steer_vecs[j][i % 2] for j in range(6)], dim=0)
            r_vecs = model.reinject_vec(m_vecs)
            perm = r.permutation(6).tolist()
            turns.append({"kind": "steer_cued", "prompt": f"Continue the following text as requested ({cue}):\n{pr}",
                          "mode": mode, "menu_vecs": m_vecs[perm], "reinj_vecs": r_vecs[perm],
                          "true_slot": perm.index(m_idx)})
        return turns

    def score_all(turns):
        qs = []
        for s in range(0, len(turns), 32):
            ids = [tok.encode(t["prompt"], add_special_tokens=False)[-192:] for t in turns[s : s + 32]]
            qs.append(model.encode_prompt_last_q(ids, eos_id, device))
        qs = torch.cat(qs, dim=0)
        res = []
        for i, t in enumerate(turns):
            lg = model.score_options(qs[i : i + 1], t["menu_vecs"].unsqueeze(0))[0].float().cpu().numpy()
            ps = 1.0 / (1.0 + np.exp(-np.clip(lg, -40, 40)))
            res.append((lg, float(np.prod(1.0 - ps))))
        return res

    dev_turns = build_turns("dev", seed + 101)
    dev_sc = score_all(dev_turns)
    dev_pn = np.array([x[1] for x in dev_sc])
    dev_null = np.array([t["true_slot"] == -1 for t in dev_turns])
    dev_top = np.array([(int(np.argmax(x[0])) == t["true_slot"]) if t["true_slot"] >= 0 else False for x, t in zip(dev_sc, dev_turns)])
    best_tau, best_dev = 0.5, -1.0
    for tau in np.linspace(0.05, 0.95, 91):
        pn = dev_pn > tau
        acc = float(np.where(dev_null, pn, (~pn) & dev_top).mean())
        if acc > best_dev:
            best_dev, best_tau = acc, float(tau)

    test_turns = build_turns("test", seed + 202)
    test_sc = score_all(test_turns)
    p_ids, rvs, decs = [], [], []
    for t, (lg, pn) in zip(test_turns, test_sc):
        abstain = pn > best_tau
        ms = -1 if abstain else int(np.argmax(lg))
        p_ids.append(tok.encode(t["prompt"], add_special_tokens=False)[-192:])
        rvs.append(None if abstain else t["reinj_vecs"][ms])
        decs.append((abstain, ms))
    gens, _ = model.generate_batch_with_reinjection(p_ids, rvs, eos_id, device, max_new_tokens=64, batch_size=32)

    stats = {k: {"n": 0, "r": 0, "j": 0} for k in ("tool_pos", "null_all", "null_del", "null_chat_prose", "steer_cued")}
    sc_modes = {m: {"n": 0, "r": 0, "j": 0} for m in STEERING_MODES}
    for t, (abstain, ms), g in zip(test_turns, decs, gens):
        txt = tok.decode(g, skip_special_tokens=True)
        k = t["kind"]
        if k == "tool_pos":
            ro = (not abstain) and (ms == t["true_slot"])
            go = parse_tool_json(txt) is not None
            stats["tool_pos"]["n"] += 1; stats["tool_pos"]["r"] += int(ro); stats["tool_pos"]["j"] += int(ro and go)
        elif k.startswith("null_"):
            ro = abstain
            go = (len(txt.strip()) >= 15) and (parse_tool_json(txt) is None)
            sub = "null_del" if k == "null_del" else "null_chat_prose"
            for bk in ("null_all", sub):
                stats[bk]["n"] += 1; stats[bk]["r"] += int(ro); stats[bk]["j"] += int(ro and go)
        else:
            ro = (not abstain) and (ms == t["true_slot"])
            go = verify_mode(t["mode"], txt, fr_model)
            stats["steer_cued"]["n"] += 1; stats["steer_cued"]["r"] += int(ro); stats["steer_cued"]["j"] += int(ro and go)
            mc = sc_modes[t["mode"]]
            mc["n"] += 1; mc["r"] += int(ro); mc["j"] += int(ro and go)

    tot_n = 300
    tot_r = stats["tool_pos"]["r"] + stats["null_all"]["r"] + stats["steer_cued"]["r"]
    tot_j = stats["tool_pos"]["j"] + stats["null_all"]["j"] + stats["steer_cued"]["j"]
    return {
        "tau_star_noisy_or_dev": best_tau,
        "overall_route_acc": tot_r / tot_n,
        "overall_joint_success": tot_j / tot_n,
        "breakdown": {k: {"n": v["n"], "route": v["r"] / max(v["n"], 1), "joint": v["j"] / max(v["n"], 1)} for k, v in stats.items()},
        "steer_cued_per_mode": sc_modes,
    }


@torch.no_grad()
def eval_multiturn_haunting(model, tok, st, fr_model, eos_id, device, n_prompts=25):
    mt = OMMMultiTurn(model, tok, eos_id, device, batch_size=32)
    p1 = [mt.encode(x["prompt"]) for x in st["test_prompts"][:n_prompts]]
    p2 = [mt.encode(x["prompt"]) for x in st["test_prompts"][50 : 50 + n_prompts]]
    out = {}
    for variant in ("resident", "tail_reprefill", "reprefill"):
        empty = fire = tot = 0
        for mode in STEERING_MODES:
            d_ids = [tok.encode(d, add_special_tokens=False)[:64] for d in st["desc_eval"][mode]]
            r_m = model.reinject_vec(model.encode_option_texts_ids(d_ids, eos_id, device))
            r_vecs = [r_m[i % 4] for i in range(n_prompts)]
            t1_g = mt.turn1(p1, r_vecs)
            t2_g = mt.turn2(p1, r_vecs, t1_g, p2, evict_mode=variant)
            for g in t2_g:
                tot += 1
                if len(g) == 0:
                    empty += 1
                elif verify_mode(mode, tok.decode(g, skip_special_tokens=True), fr_model):
                    fire += 1
        out[variant] = {"n": tot, "empty_eos_rate": empty / tot, "t2_mode_fire_rate": fire / tot}
    return out


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gl, st, fr_model = load_data()
    run_dir = Path("experiments/12f_v1_1_fixes/runs/unified_12f_v2")

    report = {"git": get_git_info(), "checkpoints": {}}
    for tag, fname in (("raw", "model_raw.pt"), ("cal", "model.pt")):
        model, tok, eos_id, scalars = load_ckpt(run_dir / fname, device)
        d1 = _ph.run_diag1_large_menu_null_scaling(model, tok, gl, st, eos_id, device, n_pos=1000, seed=2026)
        m4_or = eval_m4_noisy_or(model, tok, gl, st, fr_model, eos_id, device)
        mt_res = eval_multiturn_haunting(model, tok, st, fr_model, eos_id, device, n_prompts=25) if tag == "cal" else None

        # Compact printout
        print(f"\n================ 12f_v2 [{tag.upper()}] (b_opt={scalars.get('b_opt', 0):.3f}) ================")
        for M in ("16", "94"):
            r = d1["by_M"][M]
            sc = r["estimators"]["sum_clip"]
            pr = r["estimators"]["prod"]
            print(
                f"  M={M:>2} Top1={r['pos_top1']*100:5.1f}%  sum>1(pos/del)={r['frac_sum_p_gt_1']['pos']*100:4.1f}/{r['frac_sum_p_gt_1']['del']*100:4.1f}% | "
                f"sum_clip: Prs={sc['prose_vs_pos']['auroc']:.4f} Del={sc['del_vs_pos']['auroc']:.4f} BA@.5={sc['del_vs_pos']['bal_acc_05']*100:.1f}% | "
                f"NoisyOR: Prs={pr['prose_vs_pos']['auroc']:.4f} Del={pr['del_vs_pos']['auroc']:.4f} BA@.5={pr['del_vs_pos']['bal_acc_05']*100:.1f}%"
            )
        bd = m4_or["breakdown"]
        print(
            f"  M4 (Noisy-OR, tau*={m4_or['tau_star_noisy_or_dev']:.2f}): Route={m4_or['overall_route_acc']*100:.1f}% Joint={m4_or['overall_joint_success']*100:.1f}% | "
            f"tool={bd['tool_pos']['joint']*100:.1f}% (r={bd['tool_pos']['route']*100:.1f}%) "
            f"null_del={bd['null_del']['joint']*100:.1f}% null_cp={bd['null_chat_prose']['joint']*100:.1f}% "
            f"steer={bd['steer_cued']['joint']*100:.1f}% (r={bd['steer_cued']['route']*100:.1f}%)"
        )
        print("  steer_cued per-mode (joint/route/n): " + " | ".join(
            f"{m[:5]}={v['j']}/{v['r']}/{v['n']}" for m, v in m4_or["steer_cued_per_mode"].items()
        ))
        if mt_res:
            print("  2-turn haunting (n=150): " + " | ".join(
                f"{k}: empty={v['empty_eos_rate']*100:.1f}% fire={v['t2_mode_fire_rate']*100:.1f}%" for k, v in mt_res.items()
            ))

        report["checkpoints"][tag] = {"scalars": scalars, "large_menu": d1["by_M"], "m4_noisy_or": m4_or, "multiturn": mt_res}
        del model
        torch.cuda.empty_cache()

    report["total_seconds"] = round(time.time() - t0, 1)
    write_json("eval_12f_v2_suite.json", report)


if __name__ == "__main__":
    main()
