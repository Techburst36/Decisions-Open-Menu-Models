#!/usr/bin/env python3
"""Pre-registered dev-only firing threshold calibration + mixed seen/unseen menu audit for unified_12f_v5_fork2."""
import argparse
import json
import subprocess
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

UnifiedLoopS2LM = t12f.UnifiedLoopS2LM


def check_clean_git() -> str:
    status = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    if status:
        raise RuntimeError(f"Refusing to run test eval on dirty git tree:\n{status}")
    return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()


@torch.no_grad()
def encode_split_routing_tensors(model: UnifiedLoopS2LM, gl_data: dict, st_data: dict, split: str, tok, eos_id: int, device: torch.device):
    tools = gl_data["tools"][split]
    ifaces = gl_data["interfaces"][split]
    pos_rows = gl_data["pos_examples"][split]
    notool_rows = gl_data["notool_chat"][split][:200]
    prose_rows = st_data.get("eval_prose", st_data["train_prose"][:200])[:200]

    tool_fam = [int(t["family_id"]) for t in tools]
    fam_to_def_tid: dict[int, int] = {}
    for tid, f in enumerate(tool_fam):
        fam_to_def_tid.setdefault(f, tid)
    all_fam_tids = list(fam_to_def_tid.values())

    def_iids = [int(t["default_interface_id"]) for t in tools]
    def_vecs = model.encode_option_texts_ids(
        [tok.encode(ifaces[i]["option_text"], add_special_tokens=False)[:96] for i in def_iids],
        eos_id, device, eval_batch_size=128,
    ).float()
    all_iface_vecs = model.encode_option_texts_ids(
        [tok.encode(it["option_text"], add_special_tokens=False)[:96] for it in ifaces],
        eos_id, device, eval_batch_size=128,
    ).float()

    def enc_prompts(rows):
        qs = []
        for s in range(0, len(rows), 32):
            ids = [tok.encode(r["prompt"], add_special_tokens=False)[-192:] for r in rows[s : s + 32]]
            qs.append(model.encode_prompt_last_q(ids, eos_id, device).float())
        return torch.cat(qs, dim=0)

    return {
        "tool_fam": tool_fam,
        "all_fam_tids": all_fam_tids,
        "def_vecs": def_vecs,
        "all_iface_vecs": all_iface_vecs,
        "pos_rows": pos_rows,
        "q_pos": enc_prompts(pos_rows),
        "q_nt": enc_prompts(notool_rows),
        "q_pr": enc_prompts(prose_rows),
    }


def collect_menu_logits(pack: dict, b_opt: float, M: int, seed: int, extra_seen_vecs: torch.Tensor | None = None):
    rng = np.random.default_rng(seed)
    all_fam_tids = pack["all_fam_tids"]
    tool_fam = pack["tool_fam"]
    def_vecs = pack["def_vecs"]
    all_iface_vecs = pack["all_iface_vecs"]
    device = def_vecs.device

    pos_true_l, pos_max_neg_l = [], []
    for k, ex in enumerate(pack["pos_rows"]):
        tid = int(ex["tool_id"])
        iid = int(ex["interface_id"])
        fam = tool_fam[tid]
        other_tids = [t for t in all_fam_tids if tool_fam[t] != fam]
        if extra_seen_vecs is not None:
            n_seen = (M - 1) // 2
            n_unseen = (M - 1) - n_seen
            u_dist = rng.choice(other_tids, size=n_unseen, replace=False).tolist()
            s_dist = rng.choice(len(extra_seen_vecs), size=n_seen, replace=False).tolist()
            d_vecs = torch.cat([
                def_vecs[torch.tensor(u_dist, device=device)],
                extra_seen_vecs[torch.tensor(s_dist, device=device)],
            ], dim=0)
        else:
            dist = rng.choice(other_tids, size=M - 1, replace=False).tolist() if M < len(all_fam_tids) else other_tids
            d_vecs = def_vecs[torch.tensor(dist, device=device)]

        l_p = float((all_iface_vecs[iid] @ pack["q_pos"][k]).item()) + b_opt
        l_n_max = float((d_vecs @ pack["q_pos"][k]).max().item()) + b_opt
        pos_true_l.append(l_p)
        pos_max_neg_l.append(l_n_max)

    nt_max_l, pr_max_l = [], []
    for q_list, out_list in ((pack["q_nt"], nt_max_l), (pack["q_pr"], pr_max_l)):
        for k in range(len(q_list)):
            sel = rng.choice(all_fam_tids, size=M, replace=False).tolist() if M < len(all_fam_tids) else all_fam_tids
            l_n_max = float((def_vecs[torch.tensor(sel, device=device)] @ q_list[k]).max().item()) + b_opt
            out_list.append(l_n_max)

    return (
        np.asarray(pos_true_l, dtype=np.float64),
        np.asarray(pos_max_neg_l, dtype=np.float64),
        np.asarray(nt_max_l, dtype=np.float64),
        np.asarray(pr_max_l, dtype=np.float64),
    )


def score_at_tau(pos_l: np.ndarray, neg_l: np.ndarray, nt_l: np.ndarray, pr_l: np.ndarray, tau: float) -> dict:
    top1 = float((pos_l > neg_l).mean())
    fire_top1 = float(((pos_l > tau) & (pos_l > neg_l)).mean())
    del_null = float((neg_l <= tau).mean())
    nt_null = float((nt_l <= tau).mean())
    pr_null = float((pr_l <= tau).mean())
    return {
        "pos_top1": round(top1, 4),
        "pos_fire_and_top1": round(fire_top1, 4),
        "del_tool_null": round(del_null, 4),
        "notool_chat_null": round(nt_null, 4),
        "prose_null": round(pr_null, 4),
        "bal_pos_del": round(0.5 * (fire_top1 + del_null), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="experiments/12f_v1_1_fixes/runs/unified_12f_v5_fork2/model.pt")
    args = ap.parse_args()

    git_sha = check_clean_git()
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
    b_opt = float(model.opt_head.b_opt.item())

    # 1) Fit tau_logit* strictly on DEV (M=16)
    dev_pack = encode_split_routing_tensors(model, gl_data, st_data, "dev", tok, eos_id, device)
    d_pos, d_neg, d_nt, d_pr = collect_menu_logits(dev_pack, b_opt, M=16, seed=1111)

    best_tau, best_bal, best_dev_metrics = 0.0, -1.0, {}
    for tau in np.linspace(-6.0, 2.0, 161):
        m = score_at_tau(d_pos, d_neg, d_nt, d_pr, float(tau))
        if m["notool_chat_null"] >= 0.95 and m["prose_null"] >= 0.95 and m["bal_pos_del"] > best_bal:
            best_bal = m["bal_pos_del"]
            best_tau = round(float(tau), 4)
            best_dev_metrics = m

    # 2) Freeze tau* and evaluate ONCE on TEST (M=16, M=80, and mixed seen/unseen M=16)
    test_pack = encode_split_routing_tensors(model, gl_data, st_data, "test", tok, eos_id, device)
    t16_pos, t16_neg, t16_nt, t16_pr = collect_menu_logits(test_pack, b_opt, M=16, seed=12345)
    t80_pos, t80_neg, t80_nt, t80_pr = collect_menu_logits(test_pack, b_opt, M=len(test_pack["all_fam_tids"]), seed=12345)

    # Encode seen train default tool vectors for Reviewer Sec 4 mixed-menu audit
    tr_tools = gl_data["tools"]["train"]
    tr_ifaces = gl_data["interfaces"]["train"]
    tr_def_iids = [int(t["default_interface_id"]) for t in tr_tools]
    with torch.no_grad():
        tr_def_vecs = model.encode_option_texts_ids(
            [tok.encode(tr_ifaces[i]["option_text"], add_special_tokens=False)[:96] for i in tr_def_iids],
            eos_id, device, eval_batch_size=128,
        ).float()
    tmix_pos, tmix_neg, tmix_nt, tmix_pr = collect_menu_logits(
        test_pack, b_opt, M=16, seed=12345, extra_seen_vecs=tr_def_vecs
    )

    m16_raw = score_at_tau(t16_pos, t16_neg, t16_nt, t16_pr, 0.0)
    m16_cal = score_at_tau(t16_pos, t16_neg, t16_nt, t16_pr, best_tau)
    m80_cal = score_at_tau(t80_pos, t80_neg, t80_nt, t80_pr, best_tau)
    mmix_cal = score_at_tau(tmix_pos, tmix_neg, tmix_nt, tmix_pr, best_tau)

    m16_pass = (
        m16_cal["pos_fire_and_top1"] >= 0.80
        and m16_cal["del_tool_null"] >= 0.80
        and m16_cal["notool_chat_null"] >= 0.95
        and m16_cal["prose_null"] >= 0.95
    )
    m80_pass = m80_cal["pos_fire_and_top1"] >= 0.75 and m80_cal["del_tool_null"] >= 0.70

    out = {
        "git_sha": git_sha,
        "ckpt": args.ckpt,
        "b_opt": round(b_opt, 4),
        "dev_fit": {"tau_logit_star": best_tau, "dev_M16": best_dev_metrics},
        "test_M16_raw_tau0": m16_raw,
        "test_M16_cal": m16_cal,
        "test_M80_cal": m80_cal,
        "test_M16_mixed_seen_unseen_cal": mmix_cal,
        "verdict": {"M16_pass": m16_pass, "M80_pass": m80_pass},
        "seconds": round(time.time() - t0, 1),
    }
    print("\n=== PRE-REGISTERED DEV CALIBRATION & MIXED-MENU AUDIT (v5_fork2) ===")
    print(json.dumps(out, indent=2))
    write_json("eval_12f_v5_dev_cal.json", out)


if __name__ == "__main__":
    main()
