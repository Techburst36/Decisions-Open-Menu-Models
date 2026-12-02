#!/usr/bin/env python3
"""Controlled A/B twin of train_12f.py (v3) on schema-aligned glaive_splits_aligned.json.

Only changes vs unified_12f_v3:
1. Positive rows condition on their exact row-level interface_id (100% T <= C) in both
   L_tool_menu and L_tool_reinj.
2. Menus are strictly family-disjoint (at most 1 tool per Union-Find family_id; deleted-tool
   NULL menus exclude the entire family), and distractor tools sample empirical interfaces
   (1 per distractor tid per batch to preserve v3's VRAM envelope).
3. Train-only 500-step probe adds a 6-pair synthetic key-swap monitor (zero dev/test access).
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
from common import EXP12A_DIR, get_git_info, print  # noqa: E402
import train_12f as t12f  # noqa: E402

UnifiedLoopS2LM = t12f.UnifiedLoopS2LM
chunked_s2_bce_loss = t12f.chunked_s2_bce_loss
STEERING_MODES = t12f.STEERING_MODES
EXTRA_NEG_CUES_TRAIN = t12f.EXTRA_NEG_CUES_TRAIN
MENU_SIZES = t12f.MENU_SIZES
MENU_PROBS = t12f.MENU_PROBS

SYNTH_SWAP_PROBES = [
    ("lookup_weather", "Get current weather forecast", "What is the weather in Bern?", "city", "location", "Bern"),
    ("compute_mortgage", "Compute monthly mortgage payment", "Compute a mortgage for 300000.", "principal", "loan_amount", "300000"),
    ("fx_convert", "Convert money between currencies", "Convert 200 CAD to JPY.", "amount", "value", "200"),
    ("quote_equity", "Fetch latest share price", "What is the share price for MSFT?", "ticker", "symbol", "MSFT"),
    ("dispatch_mail", "Send an email message", "Email bob@example.org right now.", "recipient", "to_address", "bob@example.org"),
    ("query_flights", "Search departing flights", "Find flights leaving from Quebec.", "origin", "departure_city", "Quebec"),
]


def pretokenize_aligned_pools(tok, gl_data: dict, st_data: dict, eos_id: int) -> dict:
    t0 = time.time()
    train_tools = gl_data["tools"]["train"]
    train_ifaces = gl_data["interfaces"]["train"]
    n_tools = len(train_tools)
    n_ifaces = len(train_ifaces)

    iface_opt_ids = [tok.encode(it["option_text"], add_special_tokens=False)[:96] for it in train_ifaces]
    iface_opt_parsed = [t12f.parse_option_text(it["option_text"]) for it in train_ifaces]

    tool_fam = [int(t["family_id"]) for t in train_tools]
    tool_default_iid = [int(t["default_interface_id"]) for t in train_tools]
    tool_iface_ids = [[int(i) for i in t["interface_ids"]] for t in train_tools]
    tool_iface_probs = []
    for iids in tool_iface_ids:
        cnts = np.array([max(1, int(train_ifaces[i]["count"])) for i in iids], dtype=np.float64)
        tool_iface_probs.append(cnts / cnts.sum())

    hard_nbrs = [
        [int(j) for j in t.get("hard_neighbors", []) if int(j) != tid and tool_fam[int(j)] != tool_fam[tid]]
        for tid, t in enumerate(train_tools)
    ]

    desc_train_ids = {
        m: [tok.encode(d, add_special_tokens=False)[:64] for d in st_data["desc_train"][m]]
        for m in STEERING_MODES
    }
    refusal_train_ids = [tok.encode(" " + r, add_special_tokens=False)[:48] + [eos_id] for r in st_data["refusal_train"]]

    cue_train_12f = {}
    for m in STEERING_MODES:
        merged = list(st_data["cue_train"][m]) + list(EXTRA_NEG_CUES_TRAIN[m])
        eval_set = {c.strip().lower() for c in st_data["cue_eval"][m]}
        train_set = {c.strip().lower() for c in merged}
        assert train_set.isdisjoint(eval_set), f"Cue overlap with cue_eval in {m}!"
        cue_train_12f[m] = merged

    print(
        f"[12f aligned pools] tools={n_tools} families={len(set(tool_fam))} interfaces={n_ifaces} "
        f"pos={len(gl_data['pos_examples']['train'])} | pretok in {time.time() - t0:.2f}s"
    )
    return {
        "train_tools": train_tools,
        "train_ifaces": train_ifaces,
        "n_tools": n_tools,
        "n_ifaces": n_ifaces,
        "tool_fam": tool_fam,
        "tool_default_iid": tool_default_iid,
        "tool_iface_ids": tool_iface_ids,
        "tool_iface_probs": tool_iface_probs,
        "hard_nbrs": hard_nbrs,
        "iface_opt_ids": iface_opt_ids,
        "iface_opt_parsed": iface_opt_parsed,
        "pos_train": gl_data["pos_examples"]["train"],
        "notool_train": gl_data["notool_chat"]["train"],
        "desc_train_ids": desc_train_ids,
        "cue_train_12f": cue_train_12f,
        "refusal_train_ids": refusal_train_ids,
        "train_prose": st_data["train_prose"],
        "train_fr_pairs": st_data["train_fr_pairs"],
    }


def make_variable_m_tool_batch_aligned(
    pools: dict,
    tok,
    py_rng: np.random.Generator,
    batch_size: int = 8,
    menu_size: int = 16,
) -> tuple[list[list[int]], list[list[int]], list[list[float]], list[int], list[dict | None]]:
    """Build variable-M family-disjoint menus returning exact interface_ids."""
    n_tools = pools["n_tools"]
    tool_fam = pools["tool_fam"]
    hard_nbrs = pools["hard_nbrs"]
    pos_ex = pools["pos_train"]
    notool = pools["notool_train"]
    prose = pools["train_prose"]

    # Sample a family-disjoint shared distractor pool for this batch
    perm_tools = py_rng.permutation(n_tools).tolist()
    pool_target = min(len(set(tool_fam)), menu_size + 24)
    shared_pool, seen_fams = [], set()
    for t in perm_tools:
        f = tool_fam[t]
        if f not in seen_fams:
            seen_fams.add(f)
            shared_pool.append(t)
            if len(shared_pool) >= pool_target:
                break

    # Assign 1 empirically-sampled interface_id per distractor tid for this batch (preserves v3 VRAM)
    batch_dist_iid: dict[int, int] = {}

    def get_dist_iid(tid: int) -> int:
        iid = batch_dist_iid.get(tid)
        if iid is None:
            iids = pools["tool_iface_ids"][tid]
            if len(iids) == 1:
                iid = iids[0]
            else:
                iid = int(py_rng.choice(iids, p=pools["tool_iface_probs"][tid]))
            batch_dist_iid[tid] = iid
        return iid

    def fill_distractors(need: int, used_fams: set[int]) -> list[int]:
        sel = []
        py_rng.shuffle(shared_pool)
        for t in shared_pool:
            if len(sel) >= need:
                break
            f = tool_fam[t]
            if f not in used_fams:
                used_fams.add(f)
                sel.append(t)
        while len(sel) < need:
            r = int(py_rng.integers(0, n_tools))
            f = tool_fam[r]
            if f not in used_fams:
                used_fams.add(f)
                sel.append(r)
        return sel

    n_hard_pos = 7 if menu_size == 16 else 12
    n_hard_del = 8 if menu_size == 16 else 14

    prompt_ids_list, menu_iids, labels, true_slots, pos_meta = [], [], [], [], []
    for _ in range(batch_size):
        is_pos = py_rng.random() < 0.60
        if is_pos:
            ex = pos_ex[int(py_rng.integers(0, len(pos_ex)))]
            tid = int(ex["tool_id"])
            pos_iid = int(ex["interface_id"])
            p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]

            used_fams = {tool_fam[tid]}
            nbrs = list(hard_nbrs[tid])
            py_rng.shuffle(nbrs)
            hard_sel = []
            for nb in nbrs:
                if len(hard_sel) >= n_hard_pos:
                    break
                f = tool_fam[nb]
                if f not in used_fams:
                    used_fams.add(f)
                    hard_sel.append(nb)
            rand_sel = fill_distractors(menu_size - 1 - len(hard_sel), used_fams)

            cands = [pos_iid] + [get_dist_iid(t) for t in (hard_sel + rand_sel)]
            lbl = [1.0] + [0.0] * (menu_size - 1)
            perm = py_rng.permutation(menu_size).tolist()
            cands = [cands[i] for i in perm]
            lbl = [lbl[i] for i in perm]
            t_slot = perm.index(0)
            meta = ex
        else:
            kind = int(py_rng.integers(0, 3))
            if kind == 0:
                ex = notool[int(py_rng.integers(0, len(notool)))]
                p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
                dist_tids = fill_distractors(menu_size, set())
            elif kind == 1:
                ex = prose[int(py_rng.integers(0, len(prose)))]
                p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
                dist_tids = fill_distractors(menu_size, set())
            else:
                ex = pos_ex[int(py_rng.integers(0, len(pos_ex)))]
                tid = int(ex["tool_id"])
                p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
                used_fams = {tool_fam[tid]}
                nbrs = list(hard_nbrs[tid])
                py_rng.shuffle(nbrs)
                hard_sel = []
                for nb in nbrs:
                    if len(hard_sel) >= n_hard_del:
                        break
                    f = tool_fam[nb]
                    if f not in used_fams:
                        used_fams.add(f)
                        hard_sel.append(nb)
                rand_sel = fill_distractors(menu_size - len(hard_sel), used_fams)
                dist_tids = hard_sel + rand_sel
                py_rng.shuffle(dist_tids)
            cands = [get_dist_iid(t) for t in dist_tids]
            lbl = [0.0] * menu_size
            t_slot = -1
            meta = None

        prompt_ids_list.append(p_ids)
        menu_iids.append(cands)
        labels.append(lbl)
        true_slots.append(t_slot)
        pos_meta.append(meta)

    return prompt_ids_list, menu_iids, labels, true_slots, pos_meta


def compute_tool_menu_loss_aligned(
    model: UnifiedLoopS2LM,
    pools: dict,
    tok,
    eos_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
    batch_size: int = 8,
    menu_size: int = 16,
    rank_weight: float = 0.15,
    null_hinge_weight: float = 0.02,
    augment: bool = True,
    detach_q: bool = False,
) -> tuple[torch.Tensor, int]:
    p_ids_list, menu_iids, lbls, true_slots, _ = make_variable_m_tool_batch_aligned(
        pools, tok, py_rng, batch_size=batch_size, menu_size=menu_size
    )
    q_cut = model.encode_prompt_last_q(p_ids_list, eos_id, device)
    if detach_q:
        q_cut = q_cut.detach()

    flat_iids = [i for row in menu_iids for i in row]
    uniq_iids = sorted(set(flat_iids))
    iid_to_u = {i: u for u, i in enumerate(uniq_iids)}

    if augment:
        uniq_opt_ids = [
            tok.encode(t12f.shuffle_params_only(pools["iface_opt_parsed"][i], py_rng), add_special_tokens=False)[:96]
            for i in uniq_iids
        ]
    else:
        uniq_opt_ids = [pools["iface_opt_ids"][i] for i in uniq_iids]

    uniq_vecs = model.encode_option_texts_ids(uniq_opt_ids, eos_id, device)
    inv = torch.tensor([iid_to_u[i] for i in flat_iids], dtype=torch.long, device=device)
    vecs = uniq_vecs[inv].view(batch_size, menu_size, model.d)
    lg = model.score_options(q_cut, vecs)

    y_lbl = torch.tensor(lbls, dtype=torch.float32, device=device)
    slot_bce = F.binary_cross_entropy_with_logits(lg, y_lbl, reduction="none")

    if menu_size <= 16:
        loss = slot_bce.mean()
    else:
        with torch.no_grad():
            rank_scores = lg.detach() + y_lbl * 1e6
            topk_idx = rank_scores.topk(16, dim=-1).indices
            hard_mask = torch.zeros_like(y_lbl, dtype=torch.bool)
            hard_mask.scatter_(1, topk_idx, True)
        hard_loss = slot_bce.masked_select(hard_mask).view(batch_size, 16).mean()
        easy_loss = slot_bce.masked_select(~hard_mask).view(batch_size, menu_size - 16).mean()
        loss = hard_loss + 0.20 * easy_loss

    pos_rows = [i for i, ts in enumerate(true_slots) if ts >= 0]
    if rank_weight > 0.0 and pos_rows:
        pos_idx = torch.tensor(pos_rows, dtype=torch.long, device=device)
        tgt = torch.tensor([true_slots[i] for i in pos_rows], dtype=torch.long, device=device)
        loss = loss + rank_weight * F.cross_entropy(lg[pos_idx], tgt)

    null_rows = [i for i, ts in enumerate(true_slots) if ts < 0]
    if null_hinge_weight > 0.0 and menu_size > 16 and null_rows:
        null_idx = torch.tensor(null_rows, dtype=torch.long, device=device)
        s_null = F.softplus(lg[null_idx]).sum(dim=-1)
        loss = loss + null_hinge_weight * F.relu(s_null - 0.35).mean()

    return loss, len(uniq_iids)


def compute_tool_reinj_loss_aligned(
    model: UnifiedLoopS2LM,
    pools: dict,
    tok,
    eos_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
    batch_size: int = 6,
    chunk_size: int = 128,
) -> torch.Tensor:
    pos_ex = pools["pos_train"]
    p_ids_list, t_ids_list, opt_ids_list = [], [], []
    for _ in range(batch_size):
        ex = pos_ex[int(py_rng.integers(0, len(pos_ex)))]
        p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
        t_ids = tok.encode(ex["target_json"], add_special_tokens=False)[:96] + [eos_id]
        p_ids_list.append(p_ids)
        t_ids_list.append(t_ids)
        opt_ids_list.append(pools["iface_opt_ids"][int(ex["interface_id"])])

    e_tools = model.encode_option_texts_ids(opt_ids_list, eos_id, device)
    r_vecs = model.reinject_vec(e_tools)
    return model.reinjection_s2_loss(
        p_ids_list, t_ids_list, [r_vecs[i] for i in range(batch_size)], device, chunk_size=chunk_size
    )


@torch.no_grad()
def eval_train_and_swap_probe(model: UnifiedLoopS2LM, pools: dict, tok, eos_id: int, device: torch.device, seed: int = 999) -> dict:
    """Strictly train-only + synthetic probe (zero dev/test access)."""
    was_train = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    n_t = pools["n_tools"]
    tool_fam = pools["tool_fam"]
    def_iids = pools["tool_default_iid"]
    def_vecs = model.encode_option_texts_ids(
        [pools["iface_opt_ids"][i] for i in def_iids], eos_id, device, eval_batch_size=128
    ).float()
    b_opt = float(model.opt_head.b_opt.item())

    pos_ex = pools["pos_train"]
    idxs = rng.choice(len(pos_ex), size=128, replace=False)
    pos_vecs = model.encode_option_texts_ids(
        [pools["iface_opt_ids"][int(pos_ex[int(i)]["interface_id"])] for i in idxs],
        eos_id, device, eval_batch_size=128,
    ).float()

    qs = []
    for s in range(0, len(idxs), 32):
        ids = [tok.encode(pos_ex[int(i)]["prompt"], add_special_tokens=False)[-192:] for i in idxs[s : s + 32]]
        qs.append(model.encode_prompt_last_q(ids, eos_id, device).float())
    qs = torch.cat(qs, dim=0)

    lg_pos, lg_max_neg, top1_16, top1_64, del64_pnull = [], [], 0, 0, []
    for k, i in enumerate(idxs):
        tid = int(pos_ex[int(i)]["tool_id"])
        nbrs = list(pools["hard_nbrs"][tid])
        rng.shuffle(nbrs)

        def pick_dist(n_hard, total_dist):
            used_f = {tool_fam[tid]}
            sel = []
            for nb in nbrs:
                if len(sel) >= n_hard:
                    break
                if tool_fam[nb] not in used_f:
                    used_f.add(tool_fam[nb])
                    sel.append(nb)
            for cand in rng.choice(n_t, size=min(n_t, total_dist * 3), replace=False).tolist():
                if len(sel) >= total_dist:
                    break
                if tool_fam[cand] not in used_f:
                    used_f.add(tool_fam[cand])
                    sel.append(cand)
            return sel

        d15 = pick_dist(7, 15)
        l_p = float((pos_vecs[k] @ qs[k]).item()) + b_opt
        l_n15 = (def_vecs[torch.tensor(d15, device=device)] @ qs[k]).cpu().numpy() + b_opt
        lg_pos.append(l_p)
        lg_max_neg.append(float(l_n15.max()))
        top1_16 += int(l_p > float(l_n15.max()))

        d63 = pick_dist(12, 63)
        l_n63 = (def_vecs[torch.tensor(d63, device=device)] @ qs[k]).cpu().numpy() + b_opt
        top1_64 += int(l_p > float(l_n63.max()))
        p_del63 = 1.0 / (1.0 + np.exp(-np.clip(l_n63, -40.0, 40.0)))
        del64_pnull.append(float(np.prod(1.0 - p_del63)))

    # Lightweight 6-pair synthetic key-swap monitor
    cos_es, cos_rs, inters = [], [], []
    for name, desc, q, kA, kB, val in SYNTH_SWAP_PROBES:
        oA = f"TOOL: {name} | {desc} | params: {kA}"
        oB = f"TOOL: {name} | {desc} | params: {kB}"
        ep = model.encode_option_texts_ids(
            [tok.encode(oA, add_special_tokens=False)[:96], tok.encode(oB, add_special_tokens=False)[:96]],
            eos_id, device, eval_batch_size=8,
        ).float()
        rp = model.reinject_vec(ep)
        cos_es.append(F.cosine_similarity(ep[0:1], ep[1:2]).item())
        cos_rs.append(F.cosine_similarity(rp[0:1], rp[1:2]).item())
        p_ids = tok.encode(f"USER: {q}\n\nASSISTANT:", add_special_tokens=False)[-192:]
        vj = int(val) if val.isdigit() else val
        tA = tok.encode(" " + json.dumps({kA: vj}), add_special_tokens=False)[:96] + [eos_id]
        tB = tok.encode(" " + json.dumps({kB: vj}), add_special_tokens=False)[:96] + [eos_id]
        nAA = model.reinjection_s2_nll(p_ids, tA, rp[0], device)[0]
        nAB = model.reinjection_s2_nll(p_ids, tB, rp[0], device)[0]
        nBA = model.reinjection_s2_nll(p_ids, tA, rp[1], device)[0]
        nBB = model.reinjection_s2_nll(p_ids, tB, rp[1], device)[0]
        inters.append(0.5 * ((nAB - nAA) + (nBA - nBB)))

    if was_train:
        model.train()
    return {
        "b_opt": b_opt,
        "train_lg_pos": float(np.mean(lg_pos)),
        "train_lg_max_neg": float(np.mean(lg_max_neg)),
        "train_margin": float(np.mean(lg_pos) - np.mean(lg_max_neg)),
        "train_top1_16": top1_16 / len(idxs),
        "train_top1_64": top1_64 / len(idxs),
        "train_del64_pnull_or": float(np.mean(del64_pnull)),
        "swap_cos_e": float(np.mean(cos_es)),
        "swap_cos_r": float(np.mean(cos_rs)),
        "swap_inter_nats": float(np.mean(inters)),
    }


def run_step0_assertions_aligned(model, pools, tok, eos_id, args, device) -> dict:
    model.train()
    py_rng = np.random.default_rng(777)

    def max_grad(pred) -> float:
        m = 0.0
        for n, p in model.named_parameters():
            if pred(n) and p.grad is not None:
                m = max(m, float(p.grad.detach().abs().max().item()))
        return m

    def norm_grad(pred) -> float:
        s = 0.0
        for n, p in model.named_parameters():
            if pred(n) and p.grad is not None:
                s += float(p.grad.detach().float().pow(2).sum().item())
        return math.sqrt(s)

    # Verify family-disjointness & 100% T <= C on a sampled M=96 batch
    _, menu_iids, _, true_slots, pos_meta = make_variable_m_tool_batch_aligned(
        pools, tok, py_rng, batch_size=args.tool_menu_batch, menu_size=96
    )
    ifaces = pools["train_ifaces"]
    for row_iids, ts, meta in zip(menu_iids, true_slots, pos_meta):
        fams = [ifaces[i]["family_id"] for i in row_iids]
        assert len(fams) == len(set(fams)), "Same-family collision inside a single menu!"
        if ts >= 0:
            t_keys = set(json.loads(meta["target_json"]).keys())
            c_keys = set(ifaces[row_iids[ts]]["param_keys"])
            assert t_keys <= c_keys, f"Positive slot alignment violation: {t_keys} not <= {c_keys}"

    with torch.no_grad():
        ex_ids = pools["iface_opt_ids"][:16]
        e_s = model.encode_option_texts_ids(ex_ids, eos_id, device)
        q_s = model.encode_prompt_last_q([tok.encode(pools["pos_train"][0]["prompt"], add_special_tokens=False)[-192:]], eos_id, device)
        s1 = model.score_options(q_s, e_s.unsqueeze(0))[0]
        s2 = model.score_options(q_s, e_s.flip(dims=[0]).unsqueeze(0))[0].flip(dims=[0])
        order_diff = float((s1 - s2).abs().max().item())
        assert order_diff < 1e-5, f"Order invariance violated: {order_diff}"

    model.zero_grad(set_to_none=True)
    l_tm, n_uniq = compute_tool_menu_loss_aligned(
        model, pools, tok, eos_id, py_rng, device, batch_size=args.tool_menu_batch, menu_size=96, detach_q=True
    )
    l_tm.backward()
    assert max_grad(lambda n: n == "base.lm_head.weight" or n.endswith("embed_tokens.weight")) == 0.0
    assert max_grad(lambda n: any(f".layers.{i}." in n for i in range(18))) == 0.0
    assert max_grad(lambda n: n.endswith(".lora_A") or n.endswith(".lora_B")) == 0.0

    model.zero_grad(set_to_none=True)
    l_tr = compute_tool_reinj_loss_aligned(model, pools, tok, eos_id, py_rng, device, batch_size=4, chunk_size=args.chunk_size)
    l_tr.backward()
    g_rin_tr = norm_grad(lambda n: n.startswith("reinj_adapter."))
    g_opt_tr = norm_grad(lambda n: "opt_lora_" in n)
    assert max_grad(lambda n: n == "base.lm_head.weight" or n.endswith("embed_tokens.weight")) == 0.0
    assert g_rin_tr > 0.0 and g_opt_tr > 0.0

    model.zero_grad(set_to_none=True)
    info = {
        "menu_order_diff": order_diff,
        "m96_step0_uniq_ifaces": n_uniq,
        "tool_reinj_grad_rin": g_rin_tr,
        "tool_reinj_grad_opt_lora": g_opt_tr,
        "family_disjoint_verified": True,
        "t_subset_c_verified": True,
    }
    print(
        f"[STEP-0 PASS] order_diff={order_diff:.1e} m96_uniq_ifaces={n_uniq} "
        f"| tr_grad(R_in={g_rin_tr:.2e}, opt_lora={g_opt_tr:.2e}) | family_disjoint=OK T<=C=OK"
    )
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="unified_12f_v4_aligned")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--p1-multi-ckpt", default=str(EXP12A_DIR / "runs" / "p1_multi" / "model.pt"))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--grad-accum-tok", type=int, default=2)
    ap.add_argument("--tool-menu-batch", type=int, default=8)
    ap.add_argument("--tool-reinj-batch", type=int, default=6)
    ap.add_argument("--trunk-lr", type=float, default=5e-5)
    ap.add_argument("--opt-lr", type=float, default=1.5e-4)
    ap.add_argument("--scalar-lr", type=float, default=5e-3)
    ap.add_argument("--opt-lora-dropout", type=float, default=0.08)
    ap.add_argument("--opt-head-dropout", type=float, default=0.12)
    ap.add_argument("--opt-wd", type=float, default=0.015)
    ap.add_argument("--rank-weight", type=float, default=0.15)
    ap.add_argument("--null-hinge-weight", type=float, default=0.02)
    ap.add_argument("--cued-reinj-prob", type=float, default=0.50)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--chunk-size", type=int, default=128)
    ap.add_argument("--probe-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    git_info = get_git_info()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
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
    pools = pretokenize_aligned_pools(tok, gl_data, st_data, eos_id)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = UnifiedLoopS2LM(
        model_id=args.model,
        opt_split_layer=18,
        ctx_lora_r=16,
        ctx_lora_alpha=32.0,
        opt_lora_r=8,
        opt_lora_alpha=16.0,
        lora_dropout=0.05,
        head_dropout=0.10,
        opt_grad_ckpt=True,
        device=device,
    )
    n_loaded = model.load_p1_warmstart(args.p1_multi_ckpt)
    cat_calib = torch.cat([d[:2048] for d in domains], dim=0)
    h_stats = model.calibrate_frozen_h_stats(cat_calib, device, n_batches=128, batch_size=4, seed=42)

    opt_groups, pcounts = t12f.configure_v3_regularization_and_optim(
        model,
        trunk_lr=args.trunk_lr,
        opt_lr=args.opt_lr,
        scalar_lr=args.scalar_lr,
        opt_lora_dropout=args.opt_lora_dropout,
        opt_head_dropout=args.opt_head_dropout,
        opt_wd=args.opt_wd,
    )
    all_trainable = [p for g in opt_groups for p in g["params"]]
    print(
        f"[12f_v4_aligned] name={args.name} git={git_info['git_sha'][:7]} warmstart={n_loaded} "
        f"trainable={pcounts['total_trainable']/1e6:.3f}M | split=glaive_splits_aligned.json"
    )

    step0_info = run_step0_assertions_aligned(model, pools, tok, eos_id, args, device)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    warmup_steps = max(1, int(round(args.steps * args.warmup_frac)))
    opt = torch.optim.AdamW(opt_groups, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warmup_steps) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / max(1, args.steps)))),
    )

    data_rng = torch.Generator().manual_seed(args.seed + 100)
    py_rng = np.random.default_rng(args.seed + 2026)

    run_dir = HERE / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    resume_path = run_dir / "ckpt_resume.pt"
    start_step = 0
    elapsed_prior = 0.0
    probe_history = []

    if args.resume and resume_path.exists():
        rck = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(rck["trainable_state"])
        opt.load_state_dict(rck["opt_state"])
        sched.load_state_dict(rck["sched_state"])
        data_rng.set_state(rck["data_rng_state"])
        py_rng.bit_generator.state = rck["py_rng_state"]
        start_step = int(rck["next_step"])
        elapsed_prior = float(rck["elapsed_s"])
        probe_history = rck.get("probe_history", [])
        print(f"[RESUME] Loaded {resume_path} at step {start_step}/{args.steps}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()

    for step in range(start_step, args.steps):
        opt.zero_grad(set_to_none=True)

        # 1) 1.0 * L_tok
        l_tok_val = 0.0
        for _ in range(args.grad_accum_tok):
            c = t12f.sample_4domain_micro(domains, data_rng, device)
            x, y = c[:, :-1], c[:, 1:]
            with model.use_adapter_mode("ctx"):
                q = model.hidden(x)
                b_q = model.context_bias(q)
                lt = chunked_s2_bce_loss(q, b_q, y, model.w_vocab, chunk_size=args.chunk_size)
            assert torch.isfinite(lt), f"Non-finite L_tok at step {step}"
            l_tok_val += float(lt.item()) / args.grad_accum_tok
            (1.0 * lt / args.grad_accum_tok).backward()

        # 2) 1.0 * L_tool_menu (aligned exact interface_id + family-disjoint menus)
        menu_m = int(py_rng.choice(MENU_SIZES, p=MENU_PROBS))
        l_tm, n_uniq = compute_tool_menu_loss_aligned(
            model, pools, tok, eos_id, py_rng, device,
            batch_size=args.tool_menu_batch, menu_size=menu_m,
            rank_weight=args.rank_weight, null_hinge_weight=args.null_hinge_weight, augment=True,
        )
        assert torch.isfinite(l_tm), f"Non-finite L_tool_menu at step {step}"
        (1.0 * l_tm).backward()

        # 3) 0.5 * L_tool_reinj (aligned exact interface_id)
        l_tr = compute_tool_reinj_loss_aligned(
            model, pools, tok, eos_id, py_rng, device, batch_size=args.tool_reinj_batch, chunk_size=args.chunk_size
        )
        assert torch.isfinite(l_tr), f"Non-finite L_tool_reinj at step {step}"
        (0.5 * l_tr).backward()

        # 4) 1.0 * L_steer_reinj
        l_sr = t12f.compute_steer_reinj_loss_v3(
            model, pools, tok, eos_id, py_rng, device, cued_prob=args.cued_reinj_prob, chunk_size=args.chunk_size
        )
        assert torch.isfinite(l_sr), f"Non-finite L_steer_reinj at step {step}"
        (1.0 * l_sr).backward()

        # 5) 0.5 * L_steer_menu
        l_sm = t12f.compute_steer_menu_loss_v3(model, pools, tok, eos_id, py_rng, device)
        assert torch.isfinite(l_sm), f"Non-finite L_steer_menu at step {step}"
        (0.5 * l_sm).backward()

        assert model.w_vocab.grad is None, "Frozen W_vocab received a gradient!"
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt.step()
        sched.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            el = elapsed_prior + (time.time() - t0)
            vram = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
            print(
                f"step {step:>4}/{args.steps}  M={menu_m:>2}(u={n_uniq:>3})  tok={l_tok_val:.3f}  t_menu={l_tm.item():.3f}  "
                f"t_reinj={l_tr.item():.3f}  s_reinj={l_sr.item():.3f}  s_menu={l_sm.item():.3f}  "
                f"b_opt={model.opt_head.b_opt.item():.2f}  vram={vram:.0f}MiB  ({el:.0f}s)"
            )

        if args.probe_every > 0 and (step + 1) % args.probe_every == 0 and (step + 1) < args.steps:
            pr = eval_train_and_swap_probe(model, pools, tok, eos_id, device)
            pr["step"] = step + 1
            probe_history.append(pr)
            print(
                f"  [PROBE @{step+1}] margin={pr['train_margin']:+.2f} top1(16/64)={pr['train_top1_16']*100:.1f}/{pr['train_top1_64']*100:.1f}% "
                f"del64_pnull={pr['train_del64_pnull_or']:.3f} | swap cos(e/R)={pr['swap_cos_e']:.4f}/{pr['swap_cos_r']:.4f} "
                f"2x2_int={pr['swap_inter_nats']:+.4f}"
            )

        if (step + 1) % args.save_every == 0 and (step + 1) < args.steps:
            torch.save(
                {
                    "next_step": step + 1,
                    "elapsed_s": elapsed_prior + (time.time() - t0),
                    "trainable_state": model.trainable_state_dict(),
                    "opt_state": opt.state_dict(),
                    "sched_state": sched.state_dict(),
                    "data_rng_state": data_rng.get_state(),
                    "py_rng_state": py_rng.bit_generator.state,
                    "probe_history": probe_history,
                },
                resume_path,
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()

    total_s = elapsed_prior + (time.time() - t0)
    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    assert peak_vram <= 7680.0, f"Peak VRAM {peak_vram:.0f} MiB exceeded 7.5 GiB ceiling!"
    if resume_path.exists():
        resume_path.unlink()

    final_pr = eval_train_and_swap_probe(model, pools, tok, eos_id, device)
    final_pr["step"] = args.steps
    probe_history.append(final_pr)

    learned_scalars = {
        "b0": float(model.b_head.bias.item()),
        "wb_l2_norm": float(model.b_head.weight.detach().float().norm().item()),
        "b_opt": float(model.opt_head.b_opt.item()),
        "opt_out_gain_rms": float(model.opt_head.out_gain.detach().float().pow(2).mean().sqrt().item()),
        "rin_out_gain_rms": float(model.reinj_adapter.out_gain.detach().float().pow(2).mean().sqrt().item()),
        "embed_tokens_rms": model.embed_elem_rms,
    }
    ckpt = {
        "trainable_state": model.trainable_state_dict(),
        "git_info": git_info,
        "args": vars(args),
        "param_counts": pcounts,
        "h_stats": h_stats,
        "step0_info": step0_info,
        "learned_scalars": learned_scalars,
        "probe_history": probe_history,
        "train_seconds": total_s,
        "peak_vram_mb": peak_vram,
    }
    torch.save(ckpt, run_dir / "model.pt")
    (run_dir / "train_summary.json").write_text(
        json.dumps({k: v for k, v in ckpt.items() if k != "trainable_state"}, indent=2) + "\n"
    )
    print(f"Done {args.name} in {total_s:.1f}s (peak VRAM {peak_vram:.0f} MiB). Final swap 2x2_int={final_pr['swap_inter_nats']:+.4f}. Saved {run_dir / 'model.pt'}")


if __name__ == "__main__":
    main()
