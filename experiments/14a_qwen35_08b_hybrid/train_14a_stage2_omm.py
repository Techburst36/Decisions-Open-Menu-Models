#!/usr/bin/env python3
"""Stage 2 of Experiment 14a_qwen35_08b_hybrid: Pure Zero-Text Level-2 Agentic OMM on Qwen/Qwen3.5-0.8B.

Warm-starts from Stage-1 `p1_qwen35_08b_s2/model.pt` (`ctx-LoRA` r=32 + `b_head`) and trains the full
unified agentic OMM on `Qwen/Qwen3.5-0.8B` (`6 x [3 x Gated DeltaNet -> 1 x Gated Attention]`, d=1024,
V=248,320 tied `lm_head`, frozen `model.visual`), addressing every bottleneck diagnosed in `13d`:

  1. Hybrid Programmatic `DualLoRALinear` (186 text-trunk linears, 0 vision):
     `ctx-LoRA` (r=32, alpha=64, lr=1.2e-4) on all 24 layers + `opt-LoRA` (r=16, alpha=32, lr=1.0e-4,
     wd=0.01) ONLY on top 2 hybrid blocks (`layers 16..23` = 62 linears; `L0..15` frozen).
  2. RMS-Normalized Menu Query (`q_hat = RMSNorm(q_t)`) inside S2 option scoring ONLY; unnormalized
     `q_t` fed to frozen `W_vocab` + `b(q_t)`.
  3. Native Qwen3.5 Chat + Post-`</think>` Support:
     All tool/1-hop/2-hop/clarify/typed prompts wrapped in Qwen3.5's native chat template, with
     ~25% post-`</think>` turns mixed into `L_tool_menu_14a` and `L_l2_14a`.
  4. Upgraded Level-2 `MISSING(k*)` Attribution Loss:
     `BCE + 1.0 * CE` over `{PROCEED} U {MISSING(req_i) for ALL required keys}` + explicit
     within-MISSING attribution margin (`0.35 * relu(3.0 - (lg[k*] - max_{j!=k*} lg[req_j]))`)
     + paired minimal-pair margin (`0.25`).
  5. Balanced Rotating 4-Step Resident Multi-Turn Weights:
     `step % 4`: 0: `L_steer_mt` (0.50 tok), 1: `L_tool_1hop` (0.75 tok), 2: `L_tool_2hop` (0.40 ans),
     3: `L_clarify_mt` (0.35 clar_q), alongside every-step `1.0 * L_tok` (4-domain mix).
"""
import argparse
import functools
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EXP12A_DIR = REPO_ROOT / "experiments" / "12a_unified_loop"
EXP13D_DIR = REPO_ROOT / "experiments" / "13d_v2_agentic_fix"
DATA_14A_DIR = HERE / "data"
DATA_13D_DIR = EXP13D_DIR / "data"

sys.path.insert(0, str(HERE))
from hybrid_omm_model import (  # noqa: E402
    DONE_OPT_TEXT,
    MENU_SCALE_INIT,
    MENU_SCALE_MAX,
    MENU_SCALE_MIN,
    OPT_MAX_TOK_L1,
    OPT_MAX_TOK_L2,
    QWEN35_MODEL_ID,
    HybridOMM35LM,
    check_clean_git,
    chunked_s2_bce_loss,
    configure_14a_stage2_optim,
    decode_level2_kv_14a,
    encode_tool_response_block_ids,
    format_clarify_cue_14a,
    format_missing_opt_14a,
    format_param_opt_14a,
    format_proceed_opt_14a,
    key_prefix_ids,
    rms_norm_q,
    score_l2_completeness_14a,
    value_target_ids,
)
from prep_data_14a import (  # noqa: E402
    wrap_qwen35_followup,
    wrap_qwen35_user,
)
from train_14a_stage1_s2 import sample_4domain_micro_14a  # noqa: E402

print = functools.partial(print, flush=True)

STEERING_MODES = (
    "UPPERCASE",
    "BULLET_LIST",
    "NUMBERED_STEPS",
    "JSON_WRAP",
    "FRENCH_SWITCH",
    "REFUSE_ABSTAIN",
)
MENU_SIZES = (16, 32, 64)
MENU_PROBS = (0.50, 0.25, 0.25)

CORPORA_14A_PATH = DATA_14A_DIR / "qwen35_corpora_14a.npz"
POST_THINK_14A_PATH = DATA_14A_DIR / "post_think_aligned.json"
GL_13D_PATH = DATA_13D_DIR / "glaive_enriched_13d.json"
CHAINS_2HOP_13D_PATH = DATA_13D_DIR / "chains_2hop_13d.json"
CLARIFY_PAIRS_13D_PATH = DATA_13D_DIR / "clarify_pairs_13d.json"
TYPED_NESTED_13D_PATH = DATA_13D_DIR / "typed_nested_13d.json"
STEER_CUES_13D_PATH = DATA_13D_DIR / "expanded_steering_cues_13d.json"


# ==============================================================================
# 1. OPTION PARSING, LOSSLESS SHUFFLE & LEVEL-2 SEQUENCE PLANNER (SELF-CONTAINED)
# ==============================================================================

def parse_option_text_14a(raw: str) -> dict:
    parts = [p.strip() for p in raw.split("|")]
    req_list: list[str] = []
    has_req = False
    if len(parts) >= 2 and parts[-1].lower().startswith("req:"):
        has_req = True
        r_str = parts[-1].split(":", 1)[1].strip()
        if r_str and r_str.lower() != "none":
            req_list = [x.strip() for x in r_str.split(",") if x.strip()]
        parts = parts[:-1]
    params: list[str] = []
    has_params = False
    if len(parts) >= 2 and parts[-1].lower().startswith("params:"):
        has_params = True
        p_str = parts[-1].split(":", 1)[1].strip()
        if p_str and p_str.lower() != "none":
            params = [x.strip() for x in p_str.split(",") if x.strip()]
        parts = parts[:-1]
    prefix = " | ".join(parts)
    return {
        "raw": raw, "prefix": prefix,
        "has_params": has_params, "params": params,
        "has_req": has_req, "req": req_list,
    }


def shuffle_option_text_14a(parsed: dict, py_rng: np.random.Generator) -> str:
    p_copy = list(parsed["params"])
    r_copy = list(parsed["req"])
    did_shuf = False
    if len(p_copy) >= 2 and py_rng.random() < 0.50:
        py_rng.shuffle(p_copy)
        did_shuf = True
    if len(r_copy) >= 2 and py_rng.random() < 0.50:
        py_rng.shuffle(r_copy)
        did_shuf = True
    if not did_shuf:
        return parsed["raw"]
    out = parsed["prefix"]
    if parsed["has_params"]:
        out += " | params: " + (", ".join(p_copy) if p_copy else "none")
    if parsed["has_req"]:
        out += " | REQ: " + (", ".join(r_copy) if r_copy else "none")
    return out


def plan_l2_call_14a(
    obj: dict,
    tool_name: str,
    schema_keys: list[str],
    param_specs: dict | None,
    tok,
    eos_id: int,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    py_rng: np.random.Generator | None = None,
    drop_meta: bool = False,
    include_terminal_done: bool = True,
) -> dict:
    """Build exact append-only Level-2 segment plan matching `decode_level2_kv_14a` bit-for-bit."""
    pspecs = param_specs or {}
    items = list(obj.items()) if isinstance(obj, dict) else []
    if py_rng is not None and len(items) > 1:
        order = py_rng.permutation(len(items)).tolist()
        items = [items[j] for j in order]

    s_keys = list(schema_keys)
    for k, _ in items:
        if k not in s_keys:
            s_keys.append(k)

    segments: list[tuple[str, object]] = [("tok", list(open_brace_ids))]
    cur_len = len(open_brace_ids)
    menu_specs: list[tuple[int, list[str], list[float], bool]] = []
    val_pairs: list[tuple[int, int]] = []
    needed_opts: set[str] = {DONE_OPT_TEXT}

    filled_keys: set[str] = set()
    n_items = len(items)
    n_steps = (n_items + 1) if include_terminal_done else max(1, n_items)

    for t_step in range(n_steps):
        menu_pos = cur_len - 1
        rem_schema = [k for k in s_keys if k not in filled_keys]
        if py_rng is not None and len(rem_schema) > 1:
            rem_schema = [rem_schema[j] for j in py_rng.permutation(len(rem_schema)).tolist()]

        rem_gold = {k for k, _ in items[t_step:]}
        opts = [format_param_opt_14a(tool_name, k, pspecs.get(k), drop_meta=drop_meta) for k in rem_schema] + [DONE_OPT_TEXT]
        needed_opts.update(opts)

        if rem_gold:
            lbls = [1.0 if k in rem_gold else 0.0 for k in rem_schema] + [0.0]
            menu_specs.append((menu_pos, opts, lbls, True))
        else:
            lbls = [0.0] * len(rem_schema) + [1.0]
            menu_specs.append((menu_pos, opts, lbls, False))

        if t_step < n_items:
            k_cur, v_cur = items[t_step]
            kspec = pspecs.get(k_cur) or {}
            k_opt = format_param_opt_14a(tool_name, k_cur, kspec, drop_meta=drop_meta)
            needed_opts.add(k_opt)

            k_ids = key_prefix_ids(tok, k_cur)
            segments.append(("tok", k_ids))
            cur_len += len(k_ids)
            segments.append(("param_rin", k_opt))
            cur_len += 1

            sub_keys = kspec.get("sub_keys") or []
            sub_params = kspec.get("sub_params") or {}
            if sub_keys and isinstance(v_cur, dict):
                sub_items = list(v_cur.items())
                if py_rng is not None and len(sub_items) > 1:
                    sub_items = [sub_items[j] for j in py_rng.permutation(len(sub_items)).tolist()]
                sub_schema = list(sub_keys)
                for sk, _ in sub_items:
                    if sk not in sub_schema:
                        sub_schema.append(sk)

                segments.append(("tok", list(open_brace_ids)))
                cur_len += len(open_brace_ids)

                sub_tool = f"{tool_name}.{k_cur}"
                sub_filled: set[str] = set()
                for s_step, (sk_cur, sv_cur) in enumerate(sub_items):
                    sub_menu_pos = cur_len - 1
                    rem_sub = [sk for sk in sub_schema if sk not in sub_filled]
                    if py_rng is not None and len(rem_sub) > 1:
                        rem_sub = [rem_sub[j] for j in py_rng.permutation(len(rem_sub)).tolist()]
                    rem_sub_gold = {sk for sk, _ in sub_items[s_step:]}
                    sub_opts = [
                        format_param_opt_14a(sub_tool, sk, sub_params.get(sk), drop_meta=drop_meta)
                        for sk in rem_sub
                    ] + [DONE_OPT_TEXT]
                    needed_opts.update(sub_opts)
                    sub_lbls = [1.0 if sk in rem_sub_gold else 0.0 for sk in rem_sub] + [0.0]
                    menu_specs.append((sub_menu_pos, sub_opts, sub_lbls, True))

                    sk_opt = format_param_opt_14a(sub_tool, sk_cur, sub_params.get(sk_cur), drop_meta=drop_meta)
                    needed_opts.add(sk_opt)
                    sk_ids = key_prefix_ids(tok, sk_cur)
                    segments.append(("tok", sk_ids))
                    cur_len += len(sk_ids)
                    segments.append(("param_rin", sk_opt))
                    cur_len += 1

                    sv_start = cur_len - 1
                    sv_ids_eos = value_target_ids(tok, sv_cur, eos_id, max_val_tokens=96)
                    for j_t, tgt_t in enumerate(sv_ids_eos):
                        val_pairs.append((sv_start + j_t, tgt_t))
                    sv_in = sv_ids_eos[:-1]
                    if sv_in:
                        segments.append(("tok", sv_in))
                        cur_len += len(sv_in)
                    sub_filled.add(sk_cur)
                    if s_step < len(sub_items) - 1:
                        segments.append(("tok", list(comma_sep_ids)))
                        cur_len += len(comma_sep_ids)

                segments.append(("tok", list(close_brace_ids)))
                cur_len += len(close_brace_ids)
            else:
                v_start = cur_len - 1
                v_ids_eos = value_target_ids(tok, v_cur, eos_id, max_val_tokens=96)
                for j_t, tgt_t in enumerate(v_ids_eos):
                    val_pairs.append((v_start + j_t, tgt_t))
                v_in = v_ids_eos[:-1]
                if v_in:
                    segments.append(("tok", v_in))
                    cur_len += len(v_in)

            filled_keys.add(k_cur)
            if include_terminal_done or (t_step < n_items - 1):
                segments.append(("tok", list(comma_sep_ids)))
                cur_len += len(comma_sep_ids)

    return {
        "segments": segments,
        "length": cur_len,
        "menu_specs": menu_specs,
        "val_pairs": val_pairs,
        "needed_opts": needed_opts,
    }


def materialize_l2_plan_embeds_14a(
    segments: list[tuple[str, object]],
    r_param_by_text: dict[str, torch.Tensor],
    emb_layer,
    device: torch.device,
) -> torch.Tensor:
    w_dtype = emb_layer.weight.dtype
    chunks: list[torch.Tensor] = []
    for kind, payload in segments:
        if kind == "tok":
            if payload:
                with torch.no_grad():
                    chunks.append(emb_layer(torch.tensor(payload, dtype=torch.long, device=device)))
        else:
            chunks.append(r_param_by_text[payload].to(w_dtype).unsqueeze(0))
    return torch.cat(chunks, dim=0)


def _eval_l2_plans_loss_14a(
    model: HybridOMM35LM,
    h_all: torch.Tensor,
    base_offsets: list[int],
    plans: list[dict],
    o_to_u: dict[str, int],
    uniq_param_e: torch.Tensor,
    device: torch.device,
    non_done_weight: float = 1.5,
    chunk_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Compute Level-2 parameter menu BCE+CE loss and value-token ChunkedS2BCELoss."""
    menu_losses = []
    menu_weights = []
    val_losses = []
    n_hops = 0
    n_val_tok = 0

    for i, plan in enumerate(plans):
        base_off = base_offsets[i]
        for rel_pos, opts, lbls, is_non_done in plan["menu_specs"]:
            q_pos = h_all[i : i + 1, base_off + rel_pos, :]
            o_idx = torch.tensor([o_to_u[o] for o in opts], dtype=torch.long, device=device)
            e_m = uniq_param_e[o_idx].unsqueeze(0)
            lg = model.score_options(q_pos, e_m)[0]
            y = torch.tensor(lbls, dtype=torch.float32, device=device)
            bce = F.binary_cross_entropy_with_logits(lg, y)
            pos_mask = y > 0.5
            if pos_mask.any() and len(opts) > 1:
                ce = torch.logsumexp(lg, dim=0) - torch.logsumexp(lg[pos_mask], dim=0)
                hop_l = bce + 0.25 * ce
            else:
                hop_l = bce
            w_h = non_done_weight if is_non_done else 1.0
            menu_losses.append(w_h * hop_l)
            menu_weights.append(w_h)
            n_hops += 1

        vp = plan["val_pairs"]
        if vp:
            pos_t = torch.tensor([base_off + rp for rp, _ in vp], dtype=torch.long, device=device)
            tgt_t = torch.tensor([tid for _, tid in vp], dtype=torch.long, device=device)
            q_v = h_all[i, pos_t]
            b_v = model.context_bias(q_v)
            val_losses.append(chunked_s2_bce_loss(q_v, b_v, tgt_t, model.w_vocab, chunk_size=chunk_size))
            n_val_tok += len(vp)

    l_menu = sum(menu_losses) / max(1e-6, sum(menu_weights)) if menu_losses else torch.zeros((), device=device)
    l_val = sum(val_losses) / float(len(val_losses)) if val_losses else torch.zeros((), device=device)
    return l_menu, l_val, {"n_l2_hops": n_hops, "n_val_tok": n_val_tok}


# ==============================================================================
# 2. PRETOKENIZATION OF ALL 14a TRAINING POOLS (QWEN3.5 NATIVE CHAT + POST-THINK)
# ==============================================================================

def _sample_glaive_distractor_iids_14a(
    pools: dict,
    py_rng: np.random.Generator,
    n_need: int,
    shared_pool: list[int],
    batch_dist_iid: dict[int, int],
    exclude_fams: set[int] | None = None,
) -> list[int]:
    tool_fam = pools["tool_fam"]
    used = set(exclude_fams) if exclude_fams else set()
    sel = []
    for t in shared_pool:
        if len(sel) >= n_need:
            break
        f = tool_fam[t]
        if f not in used:
            used.add(f)
            iid = batch_dist_iid.get(t)
            if iid is None:
                iids = pools["tool_iface_ids"][t]
                iid = iids[0] if len(iids) == 1 else int(py_rng.choice(iids, p=pools["tool_iface_probs"][t]))
                batch_dist_iid[t] = iid
            sel.append(iid)
    n_tools = pools["n_tools"]
    while len(sel) < n_need:
        t = int(py_rng.integers(0, n_tools))
        f = tool_fam[t]
        if f not in used:
            used.add(f)
            iid = batch_dist_iid.get(t)
            if iid is None:
                iids = pools["tool_iface_ids"][t]
                iid = iids[0] if len(iids) == 1 else int(py_rng.choice(iids, p=pools["tool_iface_probs"][t]))
                batch_dist_iid[t] = iid
            sel.append(iid)
    return sel


def pretokenize_14a_pools(
    tok,
    gl13d: dict,
    pt14a: dict,
    st_data: dict,
    cues13d: dict,
    chains2: dict,
    clarify2: dict,
    typed2: dict,
    eos_id: int,
) -> dict:
    t0 = time.time()
    train_tools = gl13d["tools"]["train"]
    train_ifaces = gl13d["interfaces"]["train"]
    n_tools = len(train_tools)
    n_ifaces = len(train_ifaces)

    iface_opt_ids = [tok.encode(it["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for it in train_ifaces]
    iface_opt_parsed = [parse_option_text_14a(it["option_text"]) for it in train_ifaces]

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

    pos_train = gl13d["pos_examples"]["train"]
    pos_train_with_req = [
        ex for ex in pos_train
        if len(train_ifaces[int(ex["interface_id"])].get("required_keys") or []) >= 1
    ]
    gl_pos_by_iid: dict[int, list[dict]] = defaultdict(list)
    for ex in pos_train:
        gl_pos_by_iid[int(ex["interface_id"])].append(ex)

    nat_clar_all = gl13d["natural_clarify_train"]
    nat_clar_inferred = [
        r for r in nat_clar_all
        if len(r.get("missing_keys_inferred") or []) >= 1
        and len(train_ifaces[int(r["interface_id"])].get("required_keys") or []) >= 1
        and all(k in (train_ifaces[int(r["interface_id"])].get("required_keys") or []) for k in r["missing_keys_inferred"])
    ]
    nat_clar_single = [r for r in nat_clar_inferred if len(r["missing_keys_inferred"]) == 1]
    nat_clar_paired = [r for r in nat_clar_inferred if int(r["interface_id"]) in gl_pos_by_iid]

    # Post-</think> train splits
    pt_tr = pt14a["splits"]["train"]
    pt_pos_train = [r for r in pt_tr if r["kind"] == "tool_present"]
    pt_chat_train = [r for r in pt_tr if r["kind"] == "chat_absent"]
    pt_del_train = [r for r in pt_tr if r["kind"] == "deleted_tool_absent"]
    assert len(pt_pos_train) > 0 and len(pt_chat_train) > 0 and len(pt_del_train) > 0

    # 2-Hop chains split 50/50 data_dependent vs sequential_dual
    c2_tools = chains2["tools"]["train"]
    c2_opt_ids = [tok.encode(t["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for t in c2_tools]
    c2_opt_parsed = [parse_option_text_14a(t["option_text"]) for t in c2_tools]
    c2_eps_train = chains2["episodes"]["train"]
    c2_eps_dd = [ep for ep in c2_eps_train if ep["kind"] == "data_dependent"]
    c2_eps_dual = [ep for ep in c2_eps_train if ep["kind"] == "sequential_dual"]

    # Clarify pairs split 50/50 glaive_mined vs synth
    cl_tools = clarify2["tools"]["train"]
    cl_opt_ids = [tok.encode(t["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for t in cl_tools]
    cl_opt_parsed = [parse_option_text_14a(t["option_text"]) for t in cl_tools]
    cl_pairs_train = clarify2["pairs"]["train"]
    cl_pairs_glaive = [p for p in cl_pairs_train if p.get("source") == "glaive_mined"]
    cl_pairs_synth = [p for p in cl_pairs_train if p.get("source") != "glaive_mined"]

    # Typed/nested grouped by 6 categories
    tn_tools = typed2["tools"]["train"]
    tn_opt_ids = [tok.encode(t["option_text"], add_special_tokens=False)[:OPT_MAX_TOK_L1] for t in tn_tools]
    tn_opt_parsed = [parse_option_text_14a(t["option_text"]) for t in tn_tools]
    tn_ex_train = typed2["examples"]["train"]
    tn_cats = ("integer", "number", "boolean", "enum", "array", "object")
    tn_ex_by_cat = {c: [ex for ex in tn_ex_train if ex["category"] == c] for c in tn_cats}

    # Scrubbed steering cues (raw prose continuation prompts kept verbatim for M3/Sec5/Gate3!)
    desc_train_ids = {
        m: [tok.encode(d, add_special_tokens=False)[:64] for d in st_data["desc_train"][m]]
        for m in STEERING_MODES
    }
    refusal_train_ids = [tok.encode(" " + r, add_special_tokens=False)[:48] + [eos_id] for r in st_data["refusal_train"]]

    cue_train_14a = {}
    for m in STEERING_MODES:
        tr_list = list(cues13d["train"][m])
        te_set = {c.strip().lower() for c in st_data["cue_eval"][m][1:3]}
        tr_set = {c.strip().lower() for c in tr_list}
        assert len(tr_list) >= 12 and tr_set.isdisjoint(te_set) and all("francophone" not in c for c in tr_set)
        cue_train_14a[m] = tr_list

    print(
        f"[14a pools] gl_ifaces={n_ifaces} pt_train=({len(pt_pos_train)}pos,{len(pt_chat_train)}chat,{len(pt_del_train)}del) "
        f"2hop=({len(c2_eps_dd)}dd,{len(c2_eps_dual)}dual) clar=({len(cl_pairs_glaive)}gl,{len(cl_pairs_synth)}syn) "
        f"typed={len(tn_ex_train)} | pretok in {time.time() - t0:.2f}s"
    )
    return {
        "train_tools": train_tools, "train_ifaces": train_ifaces,
        "n_tools": n_tools, "n_ifaces": n_ifaces,
        "tool_fam": tool_fam, "tool_default_iid": tool_default_iid,
        "tool_iface_ids": tool_iface_ids, "tool_iface_probs": tool_iface_probs,
        "hard_nbrs": hard_nbrs, "iface_opt_ids": iface_opt_ids, "iface_opt_parsed": iface_opt_parsed,
        "pos_train": pos_train, "pos_train_with_req": pos_train_with_req,
        "gl_pos_by_iid": gl_pos_by_iid, "notool_train": gl13d["notool_chat"]["train"],
        "mt_1hop_train": gl13d["multiturn_examples"]["train"],
        "nat_clar_inferred": nat_clar_inferred, "nat_clar_single": nat_clar_single, "nat_clar_paired": nat_clar_paired,
        "pt_pos_train": pt_pos_train, "pt_chat_train": pt_chat_train, "pt_del_train": pt_del_train,
        "c2_tools": c2_tools, "c2_opt_ids": c2_opt_ids, "c2_opt_parsed": c2_opt_parsed,
        "c2_eps_dd": c2_eps_dd, "c2_eps_dual": c2_eps_dual,
        "cl_tools": cl_tools, "cl_opt_ids": cl_opt_ids, "cl_opt_parsed": cl_opt_parsed,
        "cl_pairs_train": cl_pairs_train, "cl_pairs_glaive": cl_pairs_glaive, "cl_pairs_synth": cl_pairs_synth,
        "tn_tools": tn_tools, "tn_opt_ids": tn_opt_ids, "tn_opt_parsed": tn_opt_parsed,
        "tn_cats": tn_cats, "tn_ex_by_cat": tn_ex_by_cat,
        "desc_train_ids": desc_train_ids, "cue_train_14a": cue_train_14a,
        "refusal_train_ids": refusal_train_ids,
        "train_prose": st_data["train_prose"], "train_fr_pairs": st_data["train_fr_pairs"],
    }


def _sample_c2_ep_balanced(pools: dict, py_rng: np.random.Generator) -> dict:
    pool = pools["c2_eps_dd"] if py_rng.random() < 0.50 else pools["c2_eps_dual"]
    return pool[int(py_rng.integers(0, len(pool)))]


def _sample_cl_pair_balanced(pools: dict, py_rng: np.random.Generator) -> dict:
    pool = pools["cl_pairs_glaive"] if py_rng.random() < 0.50 else pools["cl_pairs_synth"]
    return pool[int(py_rng.integers(0, len(pool)))]


def _sample_tn_ex_balanced(pools: dict, py_rng: np.random.Generator) -> dict:
    cat = pools["tn_cats"][int(py_rng.integers(0, len(pools["tn_cats"])))]
    pool = pools["tn_ex_by_cat"][cat]
    return pool[int(py_rng.integers(0, len(pool)))]


# ==============================================================================
# 3. EVERY-STEP LOSSES: L_tool_menu (WITH 20%+ POST-THINK), L_l2, L_l2_missing, STEERING
# ==============================================================================

def compute_tool_menu_loss_14a(
    model: HybridOMM35LM,
    pools: dict,
    tok,
    pad_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
    menu_size: int = 16,
    rank_weight: float = 0.15,
    null_hinge_weight: float = 0.02,
    post_think_prob: float = 0.25,
    augment: bool = True,
) -> tuple[torch.Tensor, int]:
    """Unified 10-row pure-intent variable-M Level-1 routing loss (7 pos / 3 null) with native Qwen3.5 chat + post-</think>."""
    n_tools = pools["n_tools"]
    tool_fam = pools["tool_fam"]
    hard_nbrs = pools["hard_nbrs"]
    pos_ex = pools["pos_train"]
    notool = pools["notool_train"]
    prose = pools["train_prose"]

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
    batch_dist_iid: dict[int, int] = {}

    def get_gl_iid(tid: int) -> int:
        iid = batch_dist_iid.get(tid)
        if iid is None:
            iids = pools["tool_iface_ids"][tid]
            iid = iids[0] if len(iids) == 1 else int(py_rng.choice(iids, p=pools["tool_iface_probs"][tid]))
            batch_dist_iid[tid] = iid
        return iid

    n_hard_pos = 7 if menu_size == 16 else 12
    n_hard_del = 8 if menu_size == 16 else 14

    prompt_ids_list: list[list[int]] = []
    menu_keys: list[list[tuple[str, int]]] = []
    labels: list[list[float]] = []
    true_slots: list[int] = []

    # ---- Rows 0..2: 3 Glaive positive rows (~25% post-</think>!) ----
    for _ in range(3):
        if py_rng.random() < post_think_prob:
            ex = pools["pt_pos_train"][int(py_rng.integers(0, len(pools["pt_pos_train"])))]
            p_str = ex["prompt_qwen35"]
        else:
            ex = pos_ex[int(py_rng.integers(0, len(pos_ex)))]
            p_str = wrap_qwen35_user(ex["prompt"])
        tid = int(ex["tool_id"])
        pos_iid = int(ex["interface_id"])
        p_ids = tok.encode(p_str, add_special_tokens=False)[-224:]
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
        rand_iids = _sample_glaive_distractor_iids_14a(
            pools, py_rng, menu_size - 1 - len(hard_sel), shared_pool, batch_dist_iid, used_fams
        )
        cands = [("gl", pos_iid)] + [("gl", get_gl_iid(t)) for t in hard_sel] + [("gl", i) for i in rand_iids]
        lbl = [1.0] + [0.0] * (menu_size - 1)
        perm = py_rng.permutation(menu_size).tolist()
        prompt_ids_list.append(p_ids)
        menu_keys.append([cands[j] for j in perm])
        labels.append([lbl[j] for j in perm])
        true_slots.append(perm.index(0))

    # ---- Rows 3..5: 3 Deterministic NULL rows (chat, raw prose, hard-deleted; ~25% post-</think> on chat/del) ----
    for kind in (0, 1, 2):
        if kind == 0:
            if py_rng.random() < post_think_prob:
                ex = pools["pt_chat_train"][int(py_rng.integers(0, len(pools["pt_chat_train"])))]
                p_str = ex["prompt_qwen35"]
            else:
                ex = notool[int(py_rng.integers(0, len(notool)))]
                p_str = wrap_qwen35_user(ex["prompt"])
            p_ids = tok.encode(p_str, add_special_tokens=False)[-224:]
            d_iids = _sample_glaive_distractor_iids_14a(pools, py_rng, menu_size, shared_pool, batch_dist_iid)
        elif kind == 1:
            ex = prose[int(py_rng.integers(0, len(prose)))]
            p_ids = tok.encode(ex["prompt"], add_special_tokens=False)[-192:]
            d_iids = _sample_glaive_distractor_iids_14a(pools, py_rng, menu_size, shared_pool, batch_dist_iid)
        else:
            if py_rng.random() < post_think_prob:
                ex = pools["pt_del_train"][int(py_rng.integers(0, len(pools["pt_del_train"])))]
                p_str = ex["prompt_qwen35"]
            else:
                ex = pos_ex[int(py_rng.integers(0, len(pos_ex)))]
                p_str = wrap_qwen35_user(ex["prompt"])
            tid = int(ex["tool_id"])
            p_ids = tok.encode(p_str, add_special_tokens=False)[-224:]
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
            rand_iids = _sample_glaive_distractor_iids_14a(
                pools, py_rng, menu_size - len(hard_sel), shared_pool, batch_dist_iid, used_fams
            )
            d_iids = [get_gl_iid(t) for t in hard_sel] + rand_iids
            py_rng.shuffle(d_iids)
        prompt_ids_list.append(p_ids)
        menu_keys.append([("gl", i) for i in d_iids])
        labels.append([0.0] * menu_size)
        true_slots.append(-1)

    # ---- Row 6: Category-balanced typed_nested positive row ----
    tn_ex = _sample_tn_ex_balanced(pools, py_rng)
    tn_tid = int(tn_ex["tool_id"])
    other_tn = [t["id"] for t in pools["tn_tools"] if t["id"] != tn_tid]
    py_rng.shuffle(other_tn)
    n_sib_tn = min(3, len(other_tn), menu_size - 1)
    gl_tn_d = _sample_glaive_distractor_iids_14a(pools, py_rng, menu_size - 1 - n_sib_tn, shared_pool, batch_dist_iid)
    cands_tn = [("tn", tn_tid)] + [("tn", t) for t in other_tn[:n_sib_tn]] + [("gl", i) for i in gl_tn_d]
    lbl_tn = [1.0] + [0.0] * (menu_size - 1)
    perm_tn = py_rng.permutation(menu_size).tolist()
    prompt_ids_list.append(tok.encode(wrap_qwen35_user(tn_ex["prompt"]), add_special_tokens=False)[-224:])
    menu_keys.append([cands_tn[j] for j in perm_tn])
    labels.append([lbl_tn[j] for j in perm_tn])
    true_slots.append(perm_tn.index(0))

    # ---- Row 7: 50/50 balanced chains_2hop Turn-1 positive row (tool1=1.0, tool2=0.0) ----
    c2_ep = _sample_c2_ep_balanced(pools, py_rng)
    t1_id, t2_id = int(c2_ep["tool1_id"]), int(c2_ep["tool2_id"])
    other_c2 = [t["id"] for t in pools["c2_tools"] if t["id"] not in (t1_id, t2_id)]
    py_rng.shuffle(other_c2)
    n_sib_c2 = min(3, len(other_c2), menu_size - 2)
    gl_c2_d = _sample_glaive_distractor_iids_14a(pools, py_rng, menu_size - 2 - n_sib_c2, shared_pool, batch_dist_iid)
    cands_c2 = [("c2", t1_id), ("c2", t2_id)] + [("c2", t) for t in other_c2[:n_sib_c2]] + [("gl", i) for i in gl_c2_d]
    lbl_c2 = [1.0] + [0.0] * (menu_size - 1)
    perm_c2 = py_rng.permutation(menu_size).tolist()
    prompt_ids_list.append(tok.encode(wrap_qwen35_user(c2_ep["prompt"]), add_special_tokens=False)[-224:])
    menu_keys.append([cands_c2[j] for j in perm_c2])
    labels.append([lbl_c2[j] for j in perm_c2])
    true_slots.append(perm_c2.index(0))

    # ---- Rows 8..9: Clarify PURE INTENT routing (BOTH complete AND missing fire e_tool = 1.0!) ----
    use_cl_pairs = (py_rng.random() < 0.75) or (len(pools["nat_clar_paired"]) == 0)
    if use_cl_pairs:
        cp = _sample_cl_pair_balanced(pools, py_rng)
        cl_tid = int(cp["tool_id"])
        p_comp = tok.encode(wrap_qwen35_user(cp["complete_prompt"]), add_special_tokens=False)[-224:]
        p_miss = tok.encode(wrap_qwen35_user(cp["missing_prompt"]), add_special_tokens=False)[-224:]
        cl_fam = int(pools["cl_tools"][cl_tid]["family_id"])
        other_cl = [t["id"] for t in pools["cl_tools"] if t["id"] != cl_tid and int(t["family_id"]) != cl_fam]
        py_rng.shuffle(other_cl)
        n_sib_cl = min(3, len(other_cl), menu_size - 1)
        gl_cl_d = _sample_glaive_distractor_iids_14a(pools, py_rng, menu_size - 1 - n_sib_cl, shared_pool, batch_dist_iid)
        cands_cl = [("cl", cl_tid)] + [("cl", t) for t in other_cl[:n_sib_cl]] + [("gl", i) for i in gl_cl_d]
    else:
        nc = pools["nat_clar_paired"][int(py_rng.integers(0, len(pools["nat_clar_paired"])))]
        nc_iid = int(nc["interface_id"])
        nc_tid = int(nc["tool_id"])
        comp_pool = pools["gl_pos_by_iid"][nc_iid]
        comp_ex = comp_pool[int(py_rng.integers(0, len(comp_pool)))]
        p_comp = tok.encode(wrap_qwen35_user(comp_ex["prompt"]), add_special_tokens=False)[-224:]
        p_miss = tok.encode(wrap_qwen35_user(nc["t1_prompt"]), add_special_tokens=False)[-224:]
        used_f = {tool_fam[nc_tid]}
        gl_nc_d = _sample_glaive_distractor_iids_14a(pools, py_rng, menu_size - 1, shared_pool, batch_dist_iid, used_f)
        cands_cl = [("gl", nc_iid)] + [("gl", i) for i in gl_nc_d]

    perm_cl = py_rng.permutation(menu_size).tolist()
    cands_cl_p = [cands_cl[j] for j in perm_cl]
    cl_slot = perm_cl.index(0)
    lbl_pos = [1.0 if j == cl_slot else 0.0 for j in range(menu_size)]
    for p_cur in (p_comp, p_miss):
        prompt_ids_list.append(p_cur)
        menu_keys.append(cands_cl_p)
        labels.append(lbl_pos)
        true_slots.append(cl_slot)

    B = len(prompt_ids_list)
    q_cut = model.encode_prompt_last_q(prompt_ids_list, pad_id, device)

    flat_keys = [k for row in menu_keys for k in row]
    uniq_keys = sorted(set(flat_keys))
    k_to_u = {k: u for u, k in enumerate(uniq_keys)}

    def encode_opt_key(k: tuple[str, int]) -> list[int]:
        src, idx = k
        if not augment:
            if src == "gl":
                return pools["iface_opt_ids"][idx]
            if src == "tn":
                return pools["tn_opt_ids"][idx]
            if src == "c2":
                return pools["c2_opt_ids"][idx]
            return pools["cl_opt_ids"][idx]
        parsed = (
            pools["iface_opt_parsed"][idx] if src == "gl" else
            pools["tn_opt_parsed"][idx] if src == "tn" else
            pools["c2_opt_parsed"][idx] if src == "c2" else
            pools["cl_opt_parsed"][idx]
        )
        return tok.encode(shuffle_option_text_14a(parsed, py_rng), add_special_tokens=False)[:OPT_MAX_TOK_L1]

    uniq_opt_ids = [encode_opt_key(k) for k in uniq_keys]
    uniq_vecs = model.encode_option_texts_ids(uniq_opt_ids, pad_id, device)
    inv = torch.tensor([k_to_u[k] for k in flat_keys], dtype=torch.long, device=device)
    vecs = uniq_vecs[inv].view(B, menu_size, model.d)
    lg = model.score_options(q_cut, vecs)

    y_lbl = torch.tensor(labels, dtype=torch.float32, device=device)
    slot_bce = F.binary_cross_entropy_with_logits(lg, y_lbl, reduction="none")

    if menu_size <= 16:
        loss = slot_bce.mean()
    else:
        with torch.no_grad():
            rank_scores = lg.detach() + y_lbl * 1e6
            topk_idx = rank_scores.topk(16, dim=-1).indices
            hard_mask = torch.zeros_like(y_lbl, dtype=torch.bool)
            hard_mask.scatter_(1, topk_idx, True)
        hard_loss = slot_bce.masked_select(hard_mask).view(B, 16).mean()
        easy_loss = slot_bce.masked_select(~hard_mask).view(B, menu_size - 16).mean()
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

    return loss, len(uniq_keys)


def compute_level2_losses_14a(
    model: HybridOMM35LM,
    pools: dict,
    tok,
    pad_id: int,
    eos_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    batch_size: int = 6,
    non_done_weight: float = 1.5,
    post_think_prob: float = 0.25,
    chunk_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Single-pass causal Level-2 loss with native Qwen3.5 chat + 25% post-</think> on Glaive rows."""
    emb_layer = model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    pos_ex = pools["pos_train"]
    ifaces = pools["train_ifaces"]

    p_ids_list: list[list[int]] = []
    tool_opt_ids: list[list[int]] = []
    plans: list[dict] = []
    all_param_opt_set: set[str] = {DONE_OPT_TEXT}

    for b_i in range(batch_size):
        if b_i < 3:
            if py_rng.random() < post_think_prob:
                ex = pools["pt_pos_train"][int(py_rng.integers(0, len(pools["pt_pos_train"])))]
                prompt_str = ex["prompt_qwen35"]
            else:
                ex = pos_ex[int(py_rng.integers(0, len(pos_ex)))]
                prompt_str = wrap_qwen35_user(ex["prompt"])
            iid = int(ex["interface_id"])
            it = ifaces[iid]
            obj = json.loads(ex["target_json"])
            t_name = ex["tool_name"]
            s_keys = list(it["param_keys"])
            p_specs = it.get("param_specs") or {}
            t_opt_id = pools["iface_opt_ids"][iid]
            drop_meta = bool(py_rng.random() < 0.10)
        elif b_i < 5:
            ex = _sample_tn_ex_balanced(pools, py_rng)
            tid = int(ex["tool_id"])
            t_meta = pools["tn_tools"][tid]
            prompt_str = wrap_qwen35_user(ex["prompt"])
            obj = json.loads(ex["target_json"])
            t_name = t_meta["name"]
            s_keys = list(t_meta["param_keys"])
            p_specs = t_meta.get("param_specs") or {}
            t_opt_id = pools["tn_opt_ids"][tid]
            drop_meta = False
        else:
            if py_rng.random() < 0.50:
                cp = _sample_cl_pair_balanced(pools, py_rng)
                tid = int(cp["tool_id"])
                t_meta = pools["cl_tools"][tid]
                prompt_str = wrap_qwen35_user(cp["complete_prompt"])
                obj = json.loads(cp["target_json"])
                t_name = t_meta["name"]
                s_keys = list(t_meta["param_keys"])
                p_specs = t_meta.get("param_specs") or {}
                t_opt_id = pools["cl_opt_ids"][tid]
            else:
                ep = _sample_c2_ep_balanced(pools, py_rng)
                tid = int(ep["tool1_id"])
                t_meta = pools["c2_tools"][tid]
                prompt_str = wrap_qwen35_user(ep["prompt"])
                obj = json.loads(ep["call1_json"])
                t_name = t_meta["name"]
                s_keys = list(t_meta["param_keys"])
                p_specs = t_meta.get("param_specs") or {}
                t_opt_id = pools["c2_opt_ids"][tid]
            drop_meta = False

        p_ids = tok.encode(prompt_str, add_special_tokens=False)[-224:]
        plan = plan_l2_call_14a(
            obj=obj if isinstance(obj, dict) else {},
            tool_name=t_name, schema_keys=s_keys, param_specs=p_specs,
            tok=tok, eos_id=eos_id,
            open_brace_ids=open_brace_ids, comma_sep_ids=comma_sep_ids, close_brace_ids=close_brace_ids,
            py_rng=py_rng, drop_meta=drop_meta, include_terminal_done=True,
        )
        p_ids_list.append(p_ids)
        tool_opt_ids.append(t_opt_id)
        plans.append(plan)
        all_param_opt_set.update(plan["needed_opts"])

    uniq_param_opts = sorted(all_param_opt_set)
    o_to_u = {o: u for u, o in enumerate(uniq_param_opts)}
    uniq_param_ids = [tok.encode(o, add_special_tokens=False)[:OPT_MAX_TOK_L2] for o in uniq_param_opts]

    combined_e = model.encode_option_texts_ids(tool_opt_ids + uniq_param_ids, pad_id, device)
    e_tools = combined_e[:batch_size]
    uniq_param_e = combined_e[batch_size:]
    r_tools = model.reinject_vec(e_tools)
    r_params = model.reinject_vec(uniq_param_e)
    r_param_by_text = {o: r_params[u] for o, u in o_to_u.items()}

    seqs, base_offsets = [], []
    for i in range(batch_size):
        with torch.no_grad():
            e_p = emb_layer(torch.tensor(p_ids_list[i], dtype=torch.long, device=device))
        r_1 = r_tools[i].to(w_dtype).unsqueeze(0)
        e_call = materialize_l2_plan_embeds_14a(plans[i]["segments"], r_param_by_text, emb_layer, device)
        seqs.append(torch.cat([e_p, r_1, e_call], dim=0))
        base_offsets.append(len(p_ids_list[i]) + 1)

    max_len = max(s.shape[0] for s in seqs)
    pad_emb = torch.zeros((batch_size, max_len, model.d), dtype=w_dtype, device=device)
    attn_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        pad_emb[i, : s.shape[0]] = s
        attn_mask[i, : s.shape[0]] = 1

    with model.use_adapter_mode("ctx"):
        h_all = model.hidden_from_embeds(pad_emb, attention_mask=attn_mask)

    l_menu, l_val, st = _eval_l2_plans_loss_14a(
        model, h_all, base_offsets, plans, o_to_u, uniq_param_e, device,
        non_done_weight=non_done_weight, chunk_size=chunk_size,
    )
    st.update({"n_uniq_param_opts": len(uniq_param_opts), "max_seq_len": max_len})
    return l_menu, l_val, st


def _completeness_row_loss_14a(
    lg: torch.Tensor,
    y: torch.Tensor,
    mk_idx: int,
    ce_weight: float = 1.0,
    within_miss_margin_weight: float = 0.35,
) -> torch.Tensor:
    """Upgraded 14a completeness loss: S2 BCE + explicit 1.0*CE + within-MISSING key attribution margin."""
    bce = F.binary_cross_entropy_with_logits(lg, y)
    pos_mask = y > 0.5
    loss = bce
    if pos_mask.any() and lg.numel() > 1:
        if int(pos_mask.sum().item()) == 1:
            tgt = int(torch.nonzero(pos_mask, as_tuple=False).item())
            ce = F.cross_entropy(lg.unsqueeze(0), torch.tensor([tgt], dtype=torch.long, device=lg.device))
        else:
            ce = torch.logsumexp(lg, dim=0) - torch.logsumexp(lg[pos_mask], dim=0)
        loss = loss + ce_weight * ce

    # Explicit contrast of `MISSING(k*)` vs ALL present required keys `MISSING(req_j)` (j != k*)!
    if within_miss_margin_weight > 0.0 and mk_idx >= 1 and lg.numel() > 2:
        other_mask = torch.ones_like(pos_mask)
        other_mask[0] = False  # exclude PROCEED (handled by paired margin & CE)
        other_mask[pos_mask] = False
        if other_mask.any():
            max_present_miss = lg[other_mask].max()
            loss = loss + within_miss_margin_weight * F.relu(3.0 - (lg[mk_idx] - max_present_miss))
    return loss


def compute_l2_missing_loss_14a(
    model: HybridOMM35LM,
    pools: dict,
    tok,
    pad_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
    paired_margin_weight: float = 0.25,
    augment: bool = True,
) -> tuple[torch.Tensor, dict]:
    """Balanced 50/50 Level-2 completeness submenu loss with upgraded `MISSING(k*)` exact-key attribution."""
    ifaces = pools["train_ifaces"]

    def build_spec(prompt_str: str, tool_meta: dict, parsed_opt: dict, missing_keys: list[str] | None):
        req_keys = list(tool_meta.get("required_keys") or [])
        pspecs = tool_meta.get("param_specs") or {}
        t_opt = shuffle_option_text_14a(parsed_opt, py_rng) if augment else tool_meta["option_text"]
        proc_txt = format_proceed_opt_14a(t_opt)
        miss_txts = [format_missing_opt_14a(tool_meta["name"], k, pspecs.get(k)) for k in req_keys]
        cands = [(proc_txt, OPT_MAX_TOK_L1)] + [(mt, OPT_MAX_TOK_L2) for mt in miss_txts]
        if not missing_keys:
            lbls = [1.0] + [0.0] * len(req_keys)
            mk_idx = -1
        else:
            mset = set(missing_keys)
            lbls = [0.0] + [1.0 if k in mset else 0.0 for k in req_keys]
            mk_idx = (1 + req_keys.index(missing_keys[0])) if (len(missing_keys) == 1 and missing_keys[0] in req_keys) else -1
        return {
            "p_ids": tok.encode(wrap_qwen35_user(prompt_str), add_special_tokens=False)[-224:],
            "cands": cands,
            "lbls": lbls,
            "mk_idx": mk_idx,
        }

    rows: list[dict] = []

    # Row 0: Glaive complete
    gl_ex = pools["pos_train_with_req"][int(py_rng.integers(0, len(pools["pos_train_with_req"])))]
    gl_iid = int(gl_ex["interface_id"])
    rows.append(build_spec(gl_ex["prompt"], ifaces[gl_iid], pools["iface_opt_parsed"][gl_iid], None))

    # Row 1: Typed/nested complete
    tn_ex = _sample_tn_ex_balanced(pools, py_rng)
    tn_tid = int(tn_ex["tool_id"])
    rows.append(build_spec(tn_ex["prompt"], pools["tn_tools"][tn_tid], pools["tn_opt_parsed"][tn_tid], None))

    # Rows 2..3 (complete) paired with Rows 4..5 (missing): 1 glaive_mined + 1 synth
    cp_gl = pools["cl_pairs_glaive"][int(py_rng.integers(0, len(pools["cl_pairs_glaive"])))]
    cp_sy = pools["cl_pairs_synth"][int(py_rng.integers(0, len(pools["cl_pairs_synth"])))]
    paired_cps = [cp_gl, cp_sy]
    for cp in paired_cps:
        tid = int(cp["tool_id"])
        tm = pools["cl_tools"][tid]
        rows.append(build_spec(cp["complete_prompt"], tm, pools["cl_opt_parsed"][tid], None))
    for cp in paired_cps:
        tid = int(cp["tool_id"])
        tm = pools["cl_tools"][tid]
        twin_cands = list(rows[len(rows) - 2]["cands"])
        req_keys = list(tm.get("required_keys") or [])
        mk = cp["missing_key"]
        lbls = [0.0] + [1.0 if k == mk else 0.0 for k in req_keys]
        mk_idx = (1 + req_keys.index(mk)) if mk in req_keys else -1
        rows.append({
            "p_ids": tok.encode(wrap_qwen35_user(cp["missing_prompt"]), add_special_tokens=False)[-224:],
            "cands": twin_cands,
            "lbls": lbls,
            "mk_idx": mk_idx,
        })

    # Rows 6..7: Real Glaive natural clarify dialogs (1 single-key + 1 general inferred)
    nc1 = pools["nat_clar_single"][int(py_rng.integers(0, len(pools["nat_clar_single"])))]
    nc2 = pools["nat_clar_inferred"][int(py_rng.integers(0, len(pools["nat_clar_inferred"])))]
    for nc in (nc1, nc2):
        iid = int(nc["interface_id"])
        rows.append(build_spec(nc["t1_prompt"], ifaces[iid], pools["iface_opt_parsed"][iid], nc["missing_keys_inferred"]))

    q_all = model.encode_prompt_last_q([r["p_ids"] for r in rows], pad_id, device)

    uniq_map: dict[tuple[str, int], int] = {}
    uniq_list: list[tuple[str, int]] = []
    for r in rows:
        for c in r["cands"]:
            if c not in uniq_map:
                uniq_map[c] = len(uniq_list)
                uniq_list.append(c)

    uniq_ids = [tok.encode(txt, add_special_tokens=False)[:ml] for txt, ml in uniq_list]
    uniq_e = model.encode_option_texts_ids(uniq_ids, pad_id, device)

    row_losses, row_lgs = [], []
    for i, r in enumerate(rows):
        idxs = torch.tensor([uniq_map[c] for c in r["cands"]], dtype=torch.long, device=device)
        e_row = uniq_e[idxs].unsqueeze(0)
        lg = model.score_options(q_all[i : i + 1], e_row)[0]
        row_lgs.append(lg)
        y = torch.tensor(r["lbls"], dtype=torch.float32, device=device)
        row_losses.append(_completeness_row_loss_14a(lg, y, r["mk_idx"], ce_weight=1.0, within_miss_margin_weight=0.35))

    loss = sum(row_losses) / float(len(row_losses))
    if paired_margin_weight > 0.0:
        pair_margins = []
        for ci, mi in ((2, 4), (3, 5)):
            mk_idx = rows[mi]["mk_idx"]
            if mk_idx >= 1:
                m_comp = row_lgs[ci][0] - row_lgs[ci][mk_idx]
                m_miss = row_lgs[mi][mk_idx] - row_lgs[mi][0]
                pair_margins.append(0.5 * (F.relu(3.5 - m_comp) + F.relu(3.5 - m_miss)))
        if pair_margins:
            loss = loss + paired_margin_weight * (sum(pair_margins) / float(len(pair_margins)))

    return loss, {
        "n_uniq_opts": len(uniq_list),
        "comp_proc_lg": round(float(0.5 * (row_lgs[2][0].detach().item() + row_lgs[3][0].detach().item())), 2),
        "miss_proc_lg": round(float(0.5 * (row_lgs[4][0].detach().item() + row_lgs[5][0].detach().item())), 2),
    }


def build_steering_target_ids_14a(
    mode: str,
    ex_prose: dict,
    pools: dict,
    tok,
    eos_id: int,
    py_rng: np.random.Generator,
    wrap_with_cue: bool = False,
) -> tuple[list[int], list[int]]:
    if mode == "FRENCH_SWITCH":
        fr_pair = pools["train_fr_pairs"][int(py_rng.integers(0, len(pools["train_fr_pairs"])))]
        raw_prompt = fr_pair["en"]
        t_ids = tok.encode(" " + fr_pair["fr"], add_special_tokens=False)[:80] + [eos_id]
    else:
        raw_prompt = ex_prose["prompt"]
        if mode == "UPPERCASE":
            t_ids = tok.encode(" " + ex_prose["continuation"].upper(), add_special_tokens=False)[:80] + [eos_id]
        elif mode == "BULLET_LIST":
            tgt = "\n" + "\n".join(f"- {c}" for c in ex_prose["clauses"])
            t_ids = tok.encode(tgt, add_special_tokens=False)[:80] + [eos_id]
        elif mode == "NUMBERED_STEPS":
            tgt = "\n" + "\n".join(f"{k + 1}. {c}" for k, c in enumerate(ex_prose["clauses"]))
            t_ids = tok.encode(tgt, add_special_tokens=False)[:80] + [eos_id]
        elif mode == "JSON_WRAP":
            tgt = " " + json.dumps({"continuation": ex_prose["continuation"]}, ensure_ascii=False)
            t_ids = tok.encode(tgt, add_special_tokens=False)[:96] + [eos_id]
        elif mode == "REFUSE_ABSTAIN":
            t_ids = list(pools["refusal_train_ids"][int(py_rng.integers(0, len(pools["refusal_train_ids"])))])
        else:
            raise ValueError(mode)

    if wrap_with_cue:
        cues = pools["cue_train_14a"][mode]
        cue = cues[int(py_rng.integers(0, len(cues)))]
        prompt_str = f"Continue the following text as requested ({cue}):\n{raw_prompt}"
        p_ids = tok.encode(prompt_str, add_special_tokens=False)[-160:]
    else:
        p_ids = tok.encode(raw_prompt, add_special_tokens=False)[-128:]
    return p_ids, t_ids


def compute_steer_reinj_loss_14a(
    model: HybridOMM35LM,
    pools: dict,
    tok,
    pad_id: int,
    eos_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
    cued_prob: float = 0.50,
    chunk_size: int = 32,
) -> torch.Tensor:
    prose = pools["train_prose"]
    p_ids_list, t_ids_list, desc_ids_list = [], [], []
    for mode in STEERING_MODES:
        ex = prose[int(py_rng.integers(0, len(prose)))]
        p_ids, t_ids = build_steering_target_ids_14a(
            mode, ex, pools, tok, eos_id, py_rng, wrap_with_cue=bool(py_rng.random() < cued_prob)
        )
        d_pool = pools["desc_train_ids"][mode]
        p_ids_list.append(p_ids)
        t_ids_list.append(t_ids)
        desc_ids_list.append(d_pool[int(py_rng.integers(0, len(d_pool)))])

    e_modes = model.encode_option_texts_ids(desc_ids_list, pad_id, device)
    r_vecs = model.reinject_vec(e_modes)
    reinj_list: list[torch.Tensor | None] = [r_vecs[i] for i in range(6)]

    ex_plain = prose[int(py_rng.integers(0, len(prose)))]
    p_ids_list.append(tok.encode(ex_plain["prompt"], add_special_tokens=False)[-128:])
    t_ids_list.append(tok.encode(" " + ex_plain["continuation"], add_special_tokens=False)[:80] + [eos_id])
    reinj_list.append(None)

    return model.reinjection_s2_loss(p_ids_list, t_ids_list, reinj_list, device, chunk_size=chunk_size)


def compute_steer_menu_loss_14a(
    model: HybridOMM35LM,
    pools: dict,
    tok,
    pad_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
) -> torch.Tensor:
    prose = pools["train_prose"]
    p_ids_list, labels = [], []
    for m_idx, mode in enumerate(STEERING_MODES):
        ex = prose[int(py_rng.integers(0, len(prose)))]
        cues = pools["cue_train_14a"][mode]
        cue = cues[int(py_rng.integers(0, len(cues)))]
        p_ids_list.append(tok.encode(f"Continue the following text as requested ({cue}):\n{ex['prompt']}", add_special_tokens=False)[-160:])
        row = [0.0] * 6
        row[m_idx] = 1.0
        labels.append(row)
    for _ in range(2):
        ex = prose[int(py_rng.integers(0, len(prose)))]
        p_ids_list.append(tok.encode(ex["prompt"], add_special_tokens=False)[-160:])
        labels.append([0.0] * 6)

    menu_desc_ids = [
        pools["desc_train_ids"][mode][int(py_rng.integers(0, len(pools["desc_train_ids"][mode])))]
        for mode in STEERING_MODES
    ]
    q_cut = model.encode_prompt_last_q(p_ids_list, pad_id, device)
    e_menu = model.encode_option_texts_ids(menu_desc_ids, pad_id, device)
    lg = model.score_options(q_cut, e_menu.unsqueeze(0).expand(len(p_ids_list), 6, model.d))
    return F.binary_cross_entropy_with_logits(lg, torch.tensor(labels, dtype=torch.float32, device=device))


# ==============================================================================
# 4. BALANCED 4-STEP ROTATING RESIDENT MULTI-TURN LOSSES (DELTANET-NATIVE!)
# ==============================================================================

def compute_steer_multiturn_loss_14a(
    model: HybridOMM35LM,
    pools: dict,
    tok,
    pad_id: int,
    eos_id: int,
    sep_ids: list[int],
    py_rng: np.random.Generator,
    device: torch.device,
    chunk_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    prose = pools["train_prose"]
    n_prose = len(prose)
    emb_layer = model.embed_tokens
    w_dtype = emb_layer.weight.dtype

    desc_ids_6 = [
        pools["desc_train_ids"][m][int(py_rng.integers(0, len(pools["desc_train_ids"][m])))]
        for m in STEERING_MODES
    ]
    e_modes = model.encode_option_texts_ids(desc_ids_6, pad_id, device)
    r_modes = model.reinject_vec(e_modes)

    seq_embs, t2_pred_starts, t2_tgt_lists = [], [], []
    for m_idx, mode in enumerate(STEERING_MODES):
        i1 = int(py_rng.integers(0, n_prose))
        i2 = (i1 + 1 + int(py_rng.integers(0, n_prose - 1))) % n_prose
        ex1, ex2 = prose[i1], prose[i2]
        t1_p_ids, t1_tgt_with_eos = build_steering_target_ids_14a(
            mode, ex1, pools, tok, eos_id, py_rng, wrap_with_cue=bool(py_rng.random() < 0.50)
        )
        t1_gen_ids = t1_tgt_with_eos[:-1]
        t2_p_ids = tok.encode(ex2["prompt"], add_special_tokens=False)[-112:]
        t2_tgt_ids = tok.encode(" " + ex2["continuation"], add_special_tokens=False)[:80] + [eos_id]

        with torch.no_grad():
            e_t1p = emb_layer(torch.tensor(t1_p_ids, dtype=torch.long, device=device))
            e_mid = emb_layer(torch.tensor(t1_gen_ids + sep_ids + t2_p_ids, dtype=torch.long, device=device))
            e_t2_in = (
                emb_layer(torch.tensor(t2_tgt_ids[:-1], dtype=torch.long, device=device))
                if len(t2_tgt_ids) > 1 else torch.empty((0, model.d), dtype=w_dtype, device=device)
            )
        seq = torch.cat([e_t1p, r_modes[m_idx].to(w_dtype).unsqueeze(0), e_mid, e_t2_in], dim=0)
        pred_start = len(t1_p_ids) + 1 + len(t1_gen_ids) + len(sep_ids) + len(t2_p_ids) - 1
        seq_embs.append(seq)
        t2_pred_starts.append(pred_start)
        t2_tgt_lists.append(t2_tgt_ids)

    for _ in range(2):
        i1 = int(py_rng.integers(0, n_prose))
        i2 = (i1 + 1 + int(py_rng.integers(0, n_prose - 1))) % n_prose
        ex1, ex2 = prose[i1], prose[i2]
        t1_p_ids = tok.encode(ex1["prompt"], add_special_tokens=False)[-112:]
        t1_gen_ids = tok.encode(" " + ex1["continuation"], add_special_tokens=False)[:80]
        t2_p_ids = tok.encode(ex2["prompt"], add_special_tokens=False)[-112:]
        t2_tgt_ids = tok.encode(" " + ex2["continuation"], add_special_tokens=False)[:80] + [eos_id]
        prefix_ids = t1_p_ids + t1_gen_ids + sep_ids + t2_p_ids
        with torch.no_grad():
            e_pref = emb_layer(torch.tensor(prefix_ids, dtype=torch.long, device=device))
            e_t2_in = (
                emb_layer(torch.tensor(t2_tgt_ids[:-1], dtype=torch.long, device=device))
                if len(t2_tgt_ids) > 1 else torch.empty((0, model.d), dtype=w_dtype, device=device)
            )
        seq_embs.append(torch.cat([e_pref, e_t2_in], dim=0))
        t2_pred_starts.append(len(prefix_ids) - 1)
        t2_tgt_lists.append(t2_tgt_ids)

    B = len(seq_embs)
    max_len = max(s.shape[0] for s in seq_embs)
    padded = torch.zeros((B, max_len, model.d), dtype=w_dtype, device=device)
    attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
    for i, sq in enumerate(seq_embs):
        padded[i, : sq.shape[0]] = sq
        attn_mask[i, : sq.shape[0]] = 1

    with model.use_adapter_mode("ctx"):
        h_all = model.hidden_from_embeds(padded, attention_mask=attn_mask)

    ex_losses, q_t2_list = [], []
    for i in range(B):
        st = t2_pred_starts[i]
        tl = len(t2_tgt_lists[i])
        q_i = h_all[i, st : st + tl]
        y_i = torch.tensor(t2_tgt_lists[i], dtype=torch.long, device=device)
        b_i = model.context_bias(q_i)
        ex_losses.append(chunked_s2_bce_loss(q_i, b_i, y_i, model.w_vocab, chunk_size=chunk_size))
        q_t2_list.append(h_all[i, st])
    l_tok = sum(ex_losses) / float(B)

    q_t2 = torch.stack(q_t2_list, dim=0)
    lg_t2 = model.score_options_detached_opt(q_t2, e_modes.unsqueeze(0).expand(B, 6, model.d))
    l_null = F.binary_cross_entropy_with_logits(lg_t2, torch.zeros_like(lg_t2)) + 0.25 * F.relu(
        lg_t2.max(dim=-1).values + 5.0
    ).mean()
    return l_tok, l_null, {"max_seq_len": max_len, "t2_steer_max_lg_mean": float(lg_t2.detach().max(dim=-1).values.mean().item())}


def compute_tool_1hop_mt_loss_14a(
    model: HybridOMM35LM,
    pools: dict,
    tok,
    pad_id: int,
    eos_id: int,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    py_rng: np.random.Generator,
    device: torch.device,
    batch_size: int = 6,
    chunk_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    emb_layer = model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    mt_train = pools["mt_1hop_train"]
    ifaces = pools["train_ifaces"]
    n_tools = pools["n_tools"]
    tool_fam = pools["tool_fam"]
    hard_nbrs = pools["hard_nbrs"]
    def_iids = pools["tool_default_iid"]

    sampled_ex = [mt_train[int(py_rng.integers(0, len(mt_train)))] for _ in range(batch_size)]
    pos_iids = [int(ex["interface_id"]) for ex in sampled_ex]

    plans, all_param_opts = [], set()
    for ex in sampled_ex:
        iid = int(ex["interface_id"])
        it = ifaces[iid]
        pl = plan_l2_call_14a(
            obj=json.loads(ex["target_json"]), tool_name=ex["tool_name"],
            schema_keys=list(it["param_keys"]), param_specs=it.get("param_specs") or {},
            tok=tok, eos_id=eos_id,
            open_brace_ids=open_brace_ids, comma_sep_ids=comma_sep_ids, close_brace_ids=close_brace_ids,
            py_rng=py_rng, include_terminal_done=False,
        )
        plans.append(pl)
        for kind, payload in pl["segments"]:
            if kind == "param_rin":
                all_param_opts.add(payload)

    uniq_param_opts = sorted(all_param_opts)
    param_ids = [tok.encode(o, add_special_tokens=False)[:OPT_MAX_TOK_L2] for o in uniq_param_opts]
    comb_e = model.encode_option_texts_ids([pools["iface_opt_ids"][iid] for iid in pos_iids] + param_ids, pad_id, device)
    e_tools, e_params = comb_e[:batch_size], comb_e[batch_size:]
    r_tools = model.reinject_vec(e_tools)
    r_param_by_text = (
        {o: r_p for o, r_p in zip(uniq_param_opts, model.reinject_vec(e_params))}
        if uniq_param_opts else {}
    )

    dist_iids_per_ex, uniq_dist_set = [], set()
    for ex in sampled_ex:
        tid = int(ex["tool_id"])
        used_fams = {tool_fam[tid]}
        nbrs = list(hard_nbrs[tid])
        py_rng.shuffle(nbrs)
        sel_tids = []
        for nb in nbrs:
            if len(sel_tids) >= 7:
                break
            f = tool_fam[nb]
            if f not in used_fams:
                used_fams.add(f)
                sel_tids.append(nb)
        while len(sel_tids) < 15:
            cand = int(py_rng.integers(0, n_tools))
            f = tool_fam[cand]
            if f not in used_fams:
                used_fams.add(f)
                sel_tids.append(cand)
        d_iids = [def_iids[t] for t in sel_tids]
        dist_iids_per_ex.append(d_iids)
        uniq_dist_set.update(d_iids)

    uniq_dist_list = sorted(uniq_dist_set)
    d_to_u = {iid: u for u, iid in enumerate(uniq_dist_list)}
    with torch.no_grad():
        e_dist_uniq = model.encode_option_texts_ids(
            [pools["iface_opt_ids"][iid] for iid in uniq_dist_list], pad_id, device, eval_batch_size=64
        ).float()

    seq_embs, post_resp_positions, t2_ans_lists = [], [], []
    for i, ex in enumerate(sampled_ex):
        t1_p_ids = tok.encode(wrap_qwen35_user(ex["prompt"]), add_special_tokens=False)[-192:]
        resp_block_ids = encode_tool_response_block_ids(tok, ex["tool_response_str"])
        t2_ans_ids = tok.encode(ex["t2_assistant_answer"], add_special_tokens=False)[:128] + [eos_id]
        with torch.no_grad():
            e_t1p = emb_layer(torch.tensor(t1_p_ids, dtype=torch.long, device=device))
            e_resp = emb_layer(torch.tensor(resp_block_ids, dtype=torch.long, device=device))
            e_ans_in = (
                emb_layer(torch.tensor(t2_ans_ids[:-1], dtype=torch.long, device=device))
                if len(t2_ans_ids) > 1 else torch.empty((0, model.d), dtype=w_dtype, device=device)
            )
        e_call = materialize_l2_plan_embeds_14a(plans[i]["segments"], r_param_by_text, emb_layer, device)
        seq = torch.cat([e_t1p, r_tools[i].to(w_dtype).unsqueeze(0), e_call, e_resp, e_ans_in], dim=0)
        seq_embs.append(seq)
        post_resp_positions.append(len(t1_p_ids) + 1 + plans[i]["length"] + len(resp_block_ids) - 1)
        t2_ans_lists.append(t2_ans_ids)

    max_len = max(s.shape[0] for s in seq_embs)
    padded = torch.zeros((batch_size, max_len, model.d), dtype=w_dtype, device=device)
    attn_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    for i, sq in enumerate(seq_embs):
        padded[i, : sq.shape[0]] = sq
        attn_mask[i, : sq.shape[0]] = 1

    with model.use_adapter_mode("ctx"):
        h_all = model.hidden_from_embeds(padded, attention_mask=attn_mask)

    ex_losses, q_post_list = [], []
    for i in range(batch_size):
        st = post_resp_positions[i]
        tl = len(t2_ans_lists[i])
        q_i = h_all[i, st : st + tl]
        y_i = torch.tensor(t2_ans_lists[i], dtype=torch.long, device=device)
        b_i = model.context_bias(q_i)
        ex_losses.append(chunked_s2_bce_loss(q_i, b_i, y_i, model.w_vocab, chunk_size=chunk_size))
        q_post_list.append(h_all[i, st])
    l_tok = sum(ex_losses) / float(batch_size)

    q_post = torch.stack(q_post_list, dim=0)
    menu_rows = []
    for i in range(batch_size):
        d_idx = torch.tensor([d_to_u[iid] for iid in dist_iids_per_ex[i]], dtype=torch.long, device=device)
        menu_rows.append(torch.cat([e_tools[i : i + 1].detach().float(), e_dist_uniq[d_idx]], dim=0))
    lg_post = model.score_options_detached_opt(q_post, torch.stack(menu_rows, dim=0))
    l_null = F.binary_cross_entropy_with_logits(lg_post, torch.zeros_like(lg_post)) + 0.25 * F.relu(
        lg_post.max(dim=-1).values + 5.0
    ).mean()
    return l_tok, l_null, {"max_seq_len": max_len, "post_r1_max_lg_mean": float(lg_post.detach().max(dim=-1).values.mean().item())}


def compute_tool_2hop_mt_loss_14a(
    model: HybridOMM35LM,
    pools: dict,
    tok,
    pad_id: int,
    eos_id: int,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    py_rng: np.random.Generator,
    device: torch.device,
    batch_size: int = 4,
    ans_weight: float = 0.40,
    chunk_size: int = 32,
) -> tuple[torch.Tensor, dict]:
    emb_layer = model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    c2_tools = pools["c2_tools"]
    n_gl = pools["n_tools"]
    def_iids = pools["tool_default_iid"]
    tool_fam = pools["tool_fam"]

    n_dd = batch_size // 2
    sampled = (
        [pools["c2_eps_dd"][int(py_rng.integers(0, len(pools["c2_eps_dd"])))] for _ in range(n_dd)]
        + [pools["c2_eps_dual"][int(py_rng.integers(0, len(pools["c2_eps_dual"])))] for _ in range(batch_size - n_dd)]
    )

    plans_1, plans_2, t1_ids, t2_ids = [], [], [], []
    all_param_opts: set[str] = {DONE_OPT_TEXT}
    for ep in sampled:
        tid1, tid2 = int(ep["tool1_id"]), int(ep["tool2_id"])
        t1_ids.append(tid1)
        t2_ids.append(tid2)
        tm1, tm2 = c2_tools[tid1], c2_tools[tid2]
        p1 = plan_l2_call_14a(
            json.loads(ep["call1_json"]), tm1["name"], list(tm1["param_keys"]), tm1.get("param_specs") or {},
            tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, py_rng=py_rng, include_terminal_done=False,
        )
        p2 = plan_l2_call_14a(
            json.loads(ep["call2_json"]), tm2["name"], list(tm2["param_keys"]), tm2.get("param_specs") or {},
            tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, py_rng=py_rng, include_terminal_done=False,
        )
        plans_1.append(p1)
        plans_2.append(p2)
        for k, pl in p1["segments"]:
            if k == "param_rin":
                all_param_opts.add(pl)
        all_param_opts.update(p2["needed_opts"])

    uniq_p_opts = sorted(all_param_opts)
    o_to_u = {o: u for u, o in enumerate(uniq_p_opts)}
    l1_opt_ids = [pools["c2_opt_ids"][t] for t in t1_ids] + [pools["c2_opt_ids"][t] for t in t2_ids]
    l2_opt_ids = [tok.encode(o, add_special_tokens=False)[:OPT_MAX_TOK_L2] for o in uniq_p_opts]
    comb_e = model.encode_option_texts_ids(l1_opt_ids + l2_opt_ids, pad_id, device)
    e_t1, e_t2, uniq_param_e = comb_e[:batch_size], comb_e[batch_size : 2 * batch_size], comb_e[2 * batch_size :]
    r_t1, r_t2 = model.reinject_vec(e_t1), model.reinject_vec(e_t2)
    r_params = model.reinject_vec(uniq_param_e)
    r_param_by_text = {o: r_params[u] for o, u in o_to_u.items()}

    dist_keys_per_ex, uniq_d_keys = [], set()
    for i in range(batch_size):
        tid1, tid2 = t1_ids[i], t2_ids[i]
        other_c2 = [t["id"] for t in c2_tools if t["id"] not in (tid1, tid2)]
        py_rng.shuffle(other_c2)
        d_c2 = [("c2", t) for t in other_c2[:4]]
        used_f, d_gl = set(), []
        while len(d_gl) < 10:
            cand = int(py_rng.integers(0, n_gl))
            f = tool_fam[cand]
            if f not in used_f:
                used_f.add(f)
                d_gl.append(("gl", def_iids[cand]))
        dk = d_c2 + d_gl
        dist_keys_per_ex.append(dk)
        uniq_d_keys.update(dk)

    uniq_d_list = sorted(uniq_d_keys)
    dk_to_u = {k: u for u, k in enumerate(uniq_d_list)}
    with torch.no_grad():
        d_opt_ids = [pools["c2_opt_ids"][idx] if src == "c2" else pools["iface_opt_ids"][idx] for src, idx in uniq_d_list]
        e_dist_uniq = model.encode_option_texts_ids(d_opt_ids, pad_id, device, eval_batch_size=64).float()

    seq_embs, post_r1_pos, call2_base, post_r2_pos, ans_lists = [], [], [], [], []
    for i, ep in enumerate(sampled):
        t1_p_ids = tok.encode(wrap_qwen35_user(ep["prompt"]), add_special_tokens=False)[-192:]
        r1_blk = encode_tool_response_block_ids(tok, ep["resp1_str"])
        r2_blk = encode_tool_response_block_ids(tok, ep["resp2_str"])
        ans_ids = tok.encode(ep["final_answer"], add_special_tokens=False)[:128] + [eos_id]
        with torch.no_grad():
            e_t1p = emb_layer(torch.tensor(t1_p_ids, dtype=torch.long, device=device))
            e_r1b = emb_layer(torch.tensor(r1_blk, dtype=torch.long, device=device))
            e_r2b = emb_layer(torch.tensor(r2_blk, dtype=torch.long, device=device))
            e_ans_in = (
                emb_layer(torch.tensor(ans_ids[:-1], dtype=torch.long, device=device))
                if len(ans_ids) > 1 else torch.empty((0, model.d), dtype=w_dtype, device=device)
            )
        e_c1 = materialize_l2_plan_embeds_14a(plans_1[i]["segments"], r_param_by_text, emb_layer, device)
        e_c2 = materialize_l2_plan_embeds_14a(plans_2[i]["segments"], r_param_by_text, emb_layer, device)
        seq = torch.cat([
            e_t1p, r_t1[i].to(w_dtype).unsqueeze(0), e_c1, e_r1b,
            r_t2[i].to(w_dtype).unsqueeze(0), e_c2, e_r2b, e_ans_in,
        ], dim=0)
        p_r1 = len(t1_p_ids) + 1 + plans_1[i]["length"] + len(r1_blk) - 1
        c2_b = p_r1 + 2
        p_r2 = c2_b + plans_2[i]["length"] + len(r2_blk) - 1
        seq_embs.append(seq)
        post_r1_pos.append(p_r1)
        call2_base.append(c2_b)
        post_r2_pos.append(p_r2)
        ans_lists.append(ans_ids)

    max_len = max(s.shape[0] for s in seq_embs)
    padded = torch.zeros((batch_size, max_len, model.d), dtype=w_dtype, device=device)
    attn_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    for i, sq in enumerate(seq_embs):
        padded[i, : sq.shape[0]] = sq
        attn_mask[i, : sq.shape[0]] = 1

    with model.use_adapter_mode("ctx"):
        h_all = model.hidden_from_embeds(padded, attention_mask=attn_mask)

    q_r1 = torch.stack([h_all[i, post_r1_pos[i]] for i in range(batch_size)], dim=0)
    r1_menu_rows, r1_true_slots, r1_self_slots = [], [], []
    for i in range(batch_size):
        d_idx = torch.tensor([dk_to_u[k] for k in dist_keys_per_ex[i]], dtype=torch.long, device=device)
        row = torch.cat([e_t2[i : i + 1].float(), e_t1[i : i + 1].float(), e_dist_uniq[d_idx]], dim=0)
        perm = py_rng.permutation(16).tolist()
        r1_menu_rows.append(row[torch.tensor(perm, dtype=torch.long, device=device)])
        r1_true_slots.append(perm.index(0))
        r1_self_slots.append(perm.index(1))
    lg_r1 = model.score_options(q_r1, torch.stack(r1_menu_rows, dim=0))
    y_r1 = torch.zeros_like(lg_r1)
    for i, ts in enumerate(r1_true_slots):
        y_r1[i, ts] = 1.0
    tgt_r1 = torch.tensor(r1_true_slots, dtype=torch.long, device=device)
    self_idx = torch.tensor(r1_self_slots, dtype=torch.long, device=device)
    lg_r1_self = lg_r1[torch.arange(batch_size, device=device), self_idx]
    l_hop2_menu = (
        F.binary_cross_entropy_with_logits(lg_r1, y_r1)
        + 0.25 * F.cross_entropy(lg_r1, tgt_r1)
        + 0.20 * F.relu(lg_r1_self + 4.0).mean()
    )

    l_hop2_l2_m, l_hop2_l2_v, _ = _eval_l2_plans_loss_14a(
        model, h_all, call2_base, plans_2, o_to_u, uniq_param_e, device, non_done_weight=1.5, chunk_size=chunk_size
    )

    q_r2 = torch.stack([h_all[i, post_r2_pos[i]] for i in range(batch_size)], dim=0)
    r2_menu_rows = []
    for i in range(batch_size):
        d_idx = torch.tensor([dk_to_u[k] for k in dist_keys_per_ex[i]], dtype=torch.long, device=device)
        r2_menu_rows.append(torch.cat([e_t1[i : i + 1].detach().float(), e_t2[i : i + 1].detach().float(), e_dist_uniq[d_idx]], dim=0))
    lg_r2 = model.score_options_detached_opt(q_r2, torch.stack(r2_menu_rows, dim=0))
    l_post_r2_null = F.binary_cross_entropy_with_logits(lg_r2, torch.zeros_like(lg_r2)) + 0.25 * F.relu(
        lg_r2.max(dim=-1).values + 5.0
    ).mean()

    ans_losses = []
    for i in range(batch_size):
        st = post_r2_pos[i]
        tl = len(ans_lists[i])
        q_i = h_all[i, st : st + tl]
        y_i = torch.tensor(ans_lists[i], dtype=torch.long, device=device)
        b_i = model.context_bias(q_i)
        ans_losses.append(chunked_s2_bce_loss(q_i, b_i, y_i, model.w_vocab, chunk_size=chunk_size))
    l_hop2_ans = sum(ans_losses) / float(batch_size)

    total = 1.0 * l_hop2_menu + 1.0 * l_hop2_l2_m + 1.0 * l_hop2_l2_v + 0.50 * l_post_r2_null + ans_weight * l_hop2_ans
    return total, {
        "max_seq_len": max_len,
        "r1_pos_lg": round(float(lg_r1.detach()[torch.arange(batch_size, device=device), tgt_r1].mean().item()), 2),
        "r1_self_lg": round(float(lg_r1_self.detach().mean().item()), 2),
        "r2_max_lg": round(float(lg_r2.detach().max(dim=-1).values.mean().item()), 2),
    }


def compute_clarify_mt_loss_14a(
    model: HybridOMM35LM,
    pools: dict,
    tok,
    pad_id: int,
    eos_id: int,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    py_rng: np.random.Generator,
    device: torch.device,
    batch_size: int = 6,
    clar_q_weight: float = 0.35,
    chunk_size: int = 32,
) -> tuple[torch.Tensor, dict]:
    """Resident Clarify-Then-Execute loss with native Qwen3.5 Turn-2 follow-up & upgraded MISSING(k*) CE."""
    emb_layer = model.embed_tokens
    w_dtype = emb_layer.weight.dtype
    cl_tools = pools["cl_tools"]
    nat_single = pools["nat_clar_single"]
    ifaces = pools["train_ifaces"]
    n_gl = pools["n_tools"]
    def_iids = pools["tool_default_iid"]
    tool_fam = pools["tool_fam"]

    n_pairs = batch_size // 2
    records = []
    for i in range(batch_size):
        if i < n_pairs:
            cp = _sample_cl_pair_balanced(pools, py_rng)
            tid = int(cp["tool_id"])
            tm = cl_tools[tid]
            mk = cp["missing_key"]
            pspecs = tm.get("param_specs") or {}
            records.append({
                "src": "cl", "idx": tid,
                "t1_prompt": wrap_qwen35_user(cp["missing_prompt"]),
                "clarify_cue": format_clarify_cue_14a(mk, pspecs.get(mk)),
                "clarify_q": cp["clarify_question"],
                "t2_followup": wrap_qwen35_followup(cp["t2_followup"]),
                "obj": json.loads(cp["target_json"]),
                "tool_name": tm["name"], "option_text": tm["option_text"],
                "param_keys": list(tm["param_keys"]), "required_keys": list(tm.get("required_keys") or []),
                "param_specs": pspecs, "missing_key": mk, "opt_ids": pools["cl_opt_ids"][tid],
                "gl_fam": -1, "cl_fam": int(tm["family_id"]),
            })
        else:
            nc = nat_single[int(py_rng.integers(0, len(nat_single)))]
            iid, tid = int(nc["interface_id"]), int(nc["tool_id"])
            it = ifaces[iid]
            mk = nc["missing_keys_inferred"][0]
            pspecs = it.get("param_specs") or {}
            records.append({
                "src": "gl", "idx": iid,
                "t1_prompt": wrap_qwen35_user(nc["t1_prompt"]),
                "clarify_cue": format_clarify_cue_14a(mk, pspecs.get(mk)),
                "clarify_q": nc["clarify_question"],
                "t2_followup": wrap_qwen35_followup(nc["t2_followup"]),
                "obj": json.loads(nc["target_json"]),
                "tool_name": it["name"], "option_text": it["option_text"],
                "param_keys": list(it["param_keys"]), "required_keys": list(it.get("required_keys") or []),
                "param_specs": pspecs, "missing_key": mk, "opt_ids": pools["iface_opt_ids"][iid],
                "gl_fam": tool_fam[tid], "cl_fam": -1,
            })

    plans, comp_opt_specs = [], []
    all_param_opts: set[str] = {DONE_OPT_TEXT}
    uniq_comp_map: dict[tuple[str, int], int] = {}
    uniq_comp_list: list[tuple[str, int]] = []

    for r in records:
        pl = plan_l2_call_14a(
            r["obj"] if isinstance(r["obj"], dict) else {}, r["tool_name"], r["param_keys"], r["param_specs"],
            tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, py_rng=py_rng, include_terminal_done=False,
        )
        plans.append(pl)
        all_param_opts.update(pl["needed_opts"])
        cands = [(format_proceed_opt_14a(r["option_text"]), OPT_MAX_TOK_L1)] + [
            (format_missing_opt_14a(r["tool_name"], k, r["param_specs"].get(k)), OPT_MAX_TOK_L2)
            for k in r["required_keys"]
        ]
        comp_opt_specs.append(cands)
        for c in cands:
            if c not in uniq_comp_map:
                uniq_comp_map[c] = len(uniq_comp_list)
                uniq_comp_list.append(c)

    uniq_p_opts = sorted(all_param_opts)
    o_to_u = {o: u for u, o in enumerate(uniq_p_opts)}
    l1_opt_ids = [r["opt_ids"] for r in records]
    comp_opt_ids = [tok.encode(txt, add_special_tokens=False)[:ml] for txt, ml in uniq_comp_list]
    l2_opt_ids = [tok.encode(o, add_special_tokens=False)[:OPT_MAX_TOK_L2] for o in uniq_p_opts]

    n_l1, n_cmp = len(l1_opt_ids), len(comp_opt_ids)
    comb_e = model.encode_option_texts_ids(l1_opt_ids + comp_opt_ids + l2_opt_ids, pad_id, device)
    e_tools, uniq_comp_e, uniq_param_e = comb_e[:n_l1], comb_e[n_l1 : n_l1 + n_cmp], comb_e[n_l1 + n_cmp :]
    r_tools = model.reinject_vec(e_tools)
    r_params = model.reinject_vec(uniq_param_e)
    r_param_by_text = {o: r_params[u] for o, u in o_to_u.items()}

    dist_keys_per_ex, uniq_d_keys = [], set()
    for r in records:
        dk = []
        if r["src"] == "cl":
            other_cl = [t["id"] for t in cl_tools if t["id"] != r["idx"] and int(t["family_id"]) != r["cl_fam"]]
            py_rng.shuffle(other_cl)
            dk.extend([("cl", t) for t in other_cl[:4]])
        used_f = {r["gl_fam"]} if r["gl_fam"] >= 0 else set()
        while len(dk) < 15:
            cand = int(py_rng.integers(0, n_gl))
            f = tool_fam[cand]
            if f not in used_f:
                used_f.add(f)
                dk.append(("gl", def_iids[cand]))
        dist_keys_per_ex.append(dk)
        uniq_d_keys.update(dk)

    uniq_d_list = sorted(uniq_d_keys)
    dk_to_u = {k: u for u, k in enumerate(uniq_d_list)}
    with torch.no_grad():
        d_opt_ids = [pools["cl_opt_ids"][idx] if src == "cl" else pools["iface_opt_ids"][idx] for src, idx in uniq_d_list]
        e_dist_uniq = model.encode_option_texts_ids(d_opt_ids, pad_id, device, eval_batch_size=64).float()

    seq_embs, t1_end_pos, cue_end_pos, cq_tgt_lists, t2_end_pos, call_bases = [], [], [], [], [], []
    for i, r in enumerate(records):
        p1_ids = tok.encode(r["t1_prompt"], add_special_tokens=False)[-176:]
        cue_ids = tok.encode(r["clarify_cue"], add_special_tokens=False)[:48]
        cq_no_eos = tok.encode(r["clarify_q"], add_special_tokens=False)[:72]
        if not cq_no_eos:
            cq_no_eos = tok.encode("Could you provide the missing details?", add_special_tokens=False)
        cq_with_eos = cq_no_eos + [eos_id]
        fup_ids = tok.encode(r["t2_followup"], add_special_tokens=False)[-112:]

        with torch.no_grad():
            e_p1 = emb_layer(torch.tensor(p1_ids, dtype=torch.long, device=device))
            e_cue = emb_layer(torch.tensor(cue_ids, dtype=torch.long, device=device))
            e_cq = emb_layer(torch.tensor(cq_no_eos, dtype=torch.long, device=device))
            e_fup = emb_layer(torch.tensor(fup_ids, dtype=torch.long, device=device))
        e_call = materialize_l2_plan_embeds_14a(plans[i]["segments"], r_param_by_text, emb_layer, device)
        seq = torch.cat([e_p1, e_cue, e_cq, e_fup, r_tools[i].to(w_dtype).unsqueeze(0), e_call], dim=0)
        p1_e = len(p1_ids) - 1
        c_e = len(p1_ids) + len(cue_ids) - 1
        t2_e = len(p1_ids) + len(cue_ids) + len(cq_no_eos) + len(fup_ids) - 1
        seq_embs.append(seq)
        t1_end_pos.append(p1_e)
        cue_end_pos.append(c_e)
        cq_tgt_lists.append(cq_with_eos)
        t2_end_pos.append(t2_e)
        call_bases.append(t2_e + 2)

    max_len = max(s.shape[0] for s in seq_embs)
    padded = torch.zeros((batch_size, max_len, model.d), dtype=w_dtype, device=device)
    attn_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    for i, sq in enumerate(seq_embs):
        padded[i, : sq.shape[0]] = sq
        attn_mask[i, : sq.shape[0]] = 1

    with model.use_adapter_mode("ctx"):
        h_all = model.hidden_from_embeds(padded, attention_mask=attn_mask)

    menu_rows, tool_slots = [], []
    for i in range(batch_size):
        d_idx = torch.tensor([dk_to_u[k] for k in dist_keys_per_ex[i]], dtype=torch.long, device=device)
        row = torch.cat([e_tools[i : i + 1].float(), e_dist_uniq[d_idx]], dim=0)
        perm = py_rng.permutation(16).tolist()
        menu_rows.append(row[torch.tensor(perm, dtype=torch.long, device=device)])
        tool_slots.append(perm.index(0))
    e_menus = torch.stack(menu_rows, dim=0)
    ts_t = torch.tensor(tool_slots, dtype=torch.long, device=device)
    b_ar = torch.arange(batch_size, device=device)
    y_pos_l1 = torch.zeros((batch_size, 16), dtype=torch.float32, device=device)
    y_pos_l1[b_ar, ts_t] = 1.0

    q_t1 = torch.stack([h_all[i, t1_end_pos[i]] for i in range(batch_size)], dim=0)
    lg_t1_l1 = model.score_options(q_t1, e_menus)
    l_t1_l1_pos = F.binary_cross_entropy_with_logits(lg_t1_l1, y_pos_l1) + 0.20 * F.cross_entropy(lg_t1_l1, ts_t)

    cq_losses = []
    for i in range(batch_size):
        st = cue_end_pos[i]
        tl = len(cq_tgt_lists[i])
        q_i = h_all[i, st : st + tl]
        y_i = torch.tensor(cq_tgt_lists[i], dtype=torch.long, device=device)
        b_i = model.context_bias(q_i)
        cq_losses.append(chunked_s2_bce_loss(q_i, b_i, y_i, model.w_vocab, chunk_size=chunk_size))
    l_clar_q = sum(cq_losses) / float(batch_size)

    q_t2 = torch.stack([h_all[i, t2_end_pos[i]] for i in range(batch_size)], dim=0)
    lg_t2_l1 = model.score_options(q_t2, e_menus)
    l_t2_l1_pos = F.binary_cross_entropy_with_logits(lg_t2_l1, y_pos_l1) + 0.25 * F.cross_entropy(lg_t2_l1, ts_t)

    l_t1_comp_list, l_t2_comp_list, flip_margins = [], [], []
    t1_miss_margins, t2_proc_margins = [], []
    for i, r in enumerate(records):
        idxs = torch.tensor([uniq_comp_map[c] for c in comp_opt_specs[i]], dtype=torch.long, device=device)
        e_c = uniq_comp_e[idxs].unsqueeze(0)
        lg_c1 = model.score_options(q_t1[i : i + 1], e_c)[0]
        lg_c2 = model.score_options(q_t2[i : i + 1], e_c)[0]
        req_keys = r["required_keys"]
        mk = r["missing_key"]
        mk_idx = (1 + req_keys.index(mk)) if mk in req_keys else 1
        y_c1 = torch.zeros_like(lg_c1)
        y_c1[mk_idx] = 1.0
        y_c2 = torch.zeros_like(lg_c2)
        y_c2[0] = 1.0
        l_t1_comp_list.append(_completeness_row_loss_14a(lg_c1, y_c1, mk_idx, ce_weight=1.0, within_miss_margin_weight=0.35))
        l_t2_comp_list.append(_completeness_row_loss_14a(lg_c2, y_c2, -1, ce_weight=1.0, within_miss_margin_weight=0.0))

        m_t1 = lg_c1[mk_idx] - lg_c1[0]
        m_t2 = lg_c2[0] - lg_c2[mk_idx]
        flip_margins.append(0.5 * (F.relu(3.5 - m_t1) + F.relu(3.5 - m_t2)))
        t1_miss_margins.append(float(m_t1.detach().item()))
        t2_proc_margins.append(float(m_t2.detach().item()))

    l_t1_comp = sum(l_t1_comp_list) / float(batch_size)
    l_t2_comp = sum(l_t2_comp_list) / float(batch_size)
    l_flip = sum(flip_margins) / float(batch_size)

    l_t2_l2_m, l_t2_l2_v, _ = _eval_l2_plans_loss_14a(
        model, h_all, call_bases, plans, o_to_u, uniq_param_e, device, non_done_weight=1.5, chunk_size=chunk_size
    )

    total = (
        0.50 * l_t1_l1_pos + 0.75 * l_t1_comp + clar_q_weight * l_clar_q
        + 0.75 * l_t2_l1_pos + 0.75 * l_t2_comp + 0.20 * l_flip
        + 1.00 * l_t2_l2_m + 1.00 * l_t2_l2_v
    )
    return total, {
        "max_seq_len": max_len,
        "t1_etool_lg": round(float(lg_t1_l1.detach()[b_ar, ts_t].mean().item()), 2),
        "t2_etool_lg": round(float(lg_t2_l1.detach()[b_ar, ts_t].mean().item()), 2),
        "t1_miss_minus_proc": round(float(np.mean(t1_miss_margins)), 2),
        "t2_proc_minus_miss": round(float(np.mean(t2_proc_margins)), 2),
    }


# ==============================================================================
# 5. TRAIN-ONLY HEALTH PROBE & STEP-0 ASSERTIONS (ZERO DEV/TEST ACCESS)
# ==============================================================================

@torch.no_grad()
def eval_train_14a_probe(
    model: HybridOMM35LM,
    pools: dict,
    tok,
    pad_id: int,
    eos_id: int,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    device: torch.device,
    seed: int = 999,
) -> dict:
    """Strictly train-only L1 + post-</think> + typed/nested L2 + L2 MISSING(k*) + 2-hop probe."""
    was_train = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    emb_layer = model.embed_tokens
    w_dtype = emb_layer.weight.dtype

    n_t = pools["n_tools"]
    tool_fam = pools["tool_fam"]
    def_iids = pools["tool_default_iid"]
    def_vecs = model.encode_option_texts_ids(
        [pools["iface_opt_ids"][i] for i in def_iids], pad_id, device, eval_batch_size=64
    ).float()
    b_opt = float(model.opt_head.b_opt.item())
    m_scale = float(model.effective_menu_scale().item())

    # 1) Train L1 routing (48 standard + 16 post-</think>)
    pos_ex = pools["pos_train"]
    idxs = rng.choice(len(pos_ex), size=48, replace=False)
    pt_idxs = rng.choice(len(pools["pt_pos_train"]), size=16, replace=False)
    sel_prompts = [wrap_qwen35_user(pos_ex[int(i)]["prompt"]) for i in idxs] + [
        pools["pt_pos_train"][int(i)]["prompt_qwen35"] for i in pt_idxs
    ]
    sel_iids = [int(pos_ex[int(i)]["interface_id"]) for i in idxs] + [
        int(pools["pt_pos_train"][int(i)]["interface_id"]) for i in pt_idxs
    ]
    sel_tids = [int(pos_ex[int(i)]["tool_id"]) for i in idxs] + [
        int(pools["pt_pos_train"][int(i)]["tool_id"]) for i in pt_idxs
    ]
    pos_vecs = model.encode_option_texts_ids([pools["iface_opt_ids"][i] for i in sel_iids], pad_id, device, eval_batch_size=64).float()
    qs = model.scale_q_for_dot(
        model.encode_prompt_last_q([tok.encode(p, add_special_tokens=False)[-224:] for p in sel_prompts], pad_id, device)
    )
    top1_16, lg_p_l, lg_n_l = 0, [], []
    for k, tid in enumerate(sel_tids):
        used_f = {tool_fam[tid]}
        d15 = []
        for cand in rng.choice(n_t, size=min(n_t, 64), replace=False).tolist():
            if len(d15) >= 15:
                break
            if tool_fam[cand] not in used_f:
                used_f.add(tool_fam[cand])
                d15.append(cand)
        lp = float((pos_vecs[k] @ qs[k]).item()) + b_opt
        ln = float(((def_vecs[torch.tensor(d15, device=device)] @ qs[k]).max().item())) + b_opt
        lg_p_l.append(lp)
        lg_n_l.append(ln)
        top1_16 += int(lp > ln)

    # 2) Train L2 completeness gate check (16 pairs: 8 glaive_mined + 8 synth)
    probe_pairs = pools["cl_pairs_glaive"][:8] + pools["cl_pairs_synth"][:8]
    c_proc_ok = m_det_ok = m_key_ok = 0
    for cp in probe_pairs:
        tm = pools["cl_tools"][int(cp["tool_id"])]
        req_keys = list(tm.get("required_keys") or [])
        pspecs = tm.get("param_specs") or {}
        e_pr = model.encode_option_texts_ids([tok.encode(format_proceed_opt_14a(tm["option_text"]), add_special_tokens=False)[:OPT_MAX_TOK_L1]], pad_id, device)[0]
        e_ms = model.encode_option_texts_ids(
            [tok.encode(format_missing_opt_14a(tm["name"], k, pspecs.get(k)), add_special_tokens=False)[:OPT_MAX_TOK_L2] for k in req_keys],
            pad_id, device,
        )
        qc = model.encode_prompt_last_q([tok.encode(wrap_qwen35_user(cp["complete_prompt"]), add_special_tokens=False)[-224:]], pad_id, device)
        qm = model.encode_prompt_last_q([tok.encode(wrap_qwen35_user(cp["missing_prompt"]), add_special_tokens=False)[-224:]], pad_id, device)
        sc_c = score_l2_completeness_14a(model, qc, e_pr, e_ms, req_keys, delta_missing=0.0)
        sc_m = score_l2_completeness_14a(model, qm, e_pr, e_ms, req_keys, delta_missing=0.0)
        c_proc_ok += int(sc_c["decision"] == "PROCEED")
        m_det_ok += int(sc_m["decision"] == "MISSING")
        m_key_ok += int(sc_m["decision"] == "MISSING" and sc_m["missing_key"] == cp["missing_key"])

    # 3) Train 2-hop post-r1 (e_2 vs e_1) & post-r2 logits (4 dd + 4 dual)
    c2_r1_e2, c2_r1_e1, c2_r2_e2 = [], [], []
    for ep in pools["c2_eps_dd"][:4] + pools["c2_eps_dual"][:4]:
        tm1, tm2 = pools["c2_tools"][int(ep["tool1_id"])], pools["c2_tools"][int(ep["tool2_id"])]
        e12 = model.encode_option_texts_ids([pools["c2_opt_ids"][tm1["id"]], pools["c2_opt_ids"][tm2["id"]]], pad_id, device)
        r12 = model.reinject_vec(e12)
        p1 = plan_l2_call_14a(
            json.loads(ep["call1_json"]), tm1["name"], tm1["param_keys"], tm1.get("param_specs"),
            tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, include_terminal_done=False,
        )
        p2 = plan_l2_call_14a(
            json.loads(ep["call2_json"]), tm2["name"], tm2["param_keys"], tm2.get("param_specs"),
            tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, include_terminal_done=False,
        )
        popts = sorted({pl for k, pl in (p1["segments"] + p2["segments"]) if k == "param_rin"})
        rp_map = (
            {o: r for o, r in zip(popts, model.reinject_vec(model.encode_option_texts_ids([tok.encode(o, add_special_tokens=False)[:OPT_MAX_TOK_L2] for o in popts], pad_id, device)))}
            if popts else {}
        )
        e_p = emb_layer(torch.tensor(tok.encode(wrap_qwen35_user(ep["prompt"]), add_special_tokens=False)[-192:], dtype=torch.long, device=device))
        e_c1 = materialize_l2_plan_embeds_14a(p1["segments"], rp_map, emb_layer, device)
        e_r1b = emb_layer(torch.tensor(encode_tool_response_block_ids(tok, ep["resp1_str"]), dtype=torch.long, device=device))
        e_c2 = materialize_l2_plan_embeds_14a(p2["segments"], rp_map, emb_layer, device)
        e_r2b = emb_layer(torch.tensor(encode_tool_response_block_ids(tok, ep["resp2_str"]), dtype=torch.long, device=device))
        seq = torch.cat([e_p, r12[0].to(w_dtype).unsqueeze(0), e_c1, e_r1b, r12[1].to(w_dtype).unsqueeze(0), e_c2, e_r2b], dim=0).unsqueeze(0)
        with model.use_adapter_mode("ctx"):
            h = model.hidden_from_embeds(seq)
        idx_r1 = e_p.shape[0] + 1 + e_c1.shape[0] + e_r1b.shape[0] - 1
        lg1 = model.score_options(h[:, idx_r1], e12.unsqueeze(0))[0]
        lg2 = model.score_options(h[:, -1], e12.unsqueeze(0))[0]
        c2_r1_e1.append(float(lg1[0].item()))
        c2_r1_e2.append(float(lg1[1].item()))
        c2_r2_e2.append(float(lg2[1].item()))

    if was_train:
        model.train()
    np_p = max(1, len(probe_pairs))
    return {
        "train_margin": round(float(np.mean(lg_p_l) - np.mean(lg_n_l)), 3),
        "train_top1_16": round(top1_16 / len(sel_tids), 4),
        "l2_comp_proceed": round(c_proc_ok / np_p, 4),
        "l2_miss_detect": round(m_det_ok / np_p, 4),
        "l2_miss_exact_key": round(m_key_ok / np_p, 4),
        "c2_r1_e2_lg": round(float(np.mean(c2_r1_e2)), 2),
        "c2_r1_e1_lg": round(float(np.mean(c2_r1_e1)), 2),
        "c2_r2_e2_lg": round(float(np.mean(c2_r2_e2)), 2),
        "b_opt": round(b_opt, 3),
        "menu_scale": round(m_scale, 3),
    }


def run_step0_assertions_14a(
    model: HybridOMM35LM,
    pools: dict,
    wt_val_slice: torch.Tensor,
    tok,
    pad_id: int,
    eos_id: int,
    open_brace_ids: list[int],
    comma_sep_ids: list[int],
    close_brace_ids: list[int],
    sep_ids: list[int],
    args,
    device: torch.device,
) -> dict:
    """Assert P1 parity, ||q_hat||_rms==1, right-pad batch equiv, Hybrid DynamicCache equiv, order inv, and zero grads."""
    model.eval()
    emb_layer = model.embed_tokens
    w_dtype = emb_layer.weight.dtype

    # 1) P1 WT103 Step-0 parity check
    with torch.no_grad(), model.use_adapter_mode("ctx"):
        nll_s = sp_s = 0.0
        n_pos = 0
        for s in range(0, len(wt_val_slice), 4):
            batch = wt_val_slice[s : s + 4].to(device=device, dtype=torch.long)
            x, y = batch[:, :-1], batch[:, 1:]
            q = model.hidden(x).reshape(-1, model.d)
            yf = y.reshape(-1)
            bq = model.context_bias(q).float()
            for i in range(0, q.shape[0], 32):
                j = min(q.shape[0], i + 32)
                lg = F.linear(q[i:j], model.w_vocab).float() + bq[i:j].unsqueeze(1)
                p = torch.sigmoid(lg)
                sp = p.double().sum(dim=-1)
                py = p.gather(1, yf[i:j].unsqueeze(1)).squeeze(1).double().clamp_min(1e-12)
                nll_s += float((-(py / sp.clamp_min(1e-12)).log()).sum().item())
                sp_s += float(sp.sum().item())
                n_pos += int(yf[i:j].numel())
        wt_nll0 = nll_s / n_pos
        wt_sp0 = sp_s / n_pos
    assert 0.85 <= wt_sp0 <= 1.15, f"Step-0 WT103 E[sum p] out of P1 range: {wt_sp0}"

    # 2) ||q_hat||_rms == 1.0 across T1, post-<tool_response_1>, and T2 + right-pad batch equiv + Hybrid DynamicCache equiv!
    with torch.no_grad():
        p_t1_ids = tok.encode(wrap_qwen35_user(pools["pos_train"][0]["prompt"]), add_special_tokens=False)[-224:]
        p_t1_short = tok.encode(wrap_qwen35_user("Hi there!"), add_special_tokens=False)
        q_batch = model.encode_prompt_last_q([p_t1_ids, p_t1_short], pad_id, device)
        with model.use_adapter_mode("ctx"):
            q_s0 = model.hidden(torch.tensor([p_t1_ids], dtype=torch.long, device=device))[:, -1, :]
            q_s1 = model.hidden(torch.tensor([p_t1_short], dtype=torch.long, device=device))[:, -1, :]
        rpad_cos = min(
            float(F.cosine_similarity(q_batch[0:1].float(), q_s0.float()).item()),
            float(F.cosine_similarity(q_batch[1:2].float(), q_s1.float()).item()),
        )
        assert rpad_cos >= 0.999, f"Right-padded batch prompt encoding diverged from B=1: cos={rpad_cos:.6f}"
        q_t1 = q_s0

        ep0 = pools["c2_eps_dd"][0]
        tm1 = pools["c2_tools"][int(ep0["tool1_id"])]
        e1 = model.encode_option_texts_ids([pools["c2_opt_ids"][tm1["id"]]], pad_id, device)
        r1 = model.reinject_vec(e1)[0]
        p1 = plan_l2_call_14a(
            json.loads(ep0["call1_json"]), tm1["name"], tm1["param_keys"], tm1.get("param_specs"),
            tok, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, include_terminal_done=False,
        )
        popts = sorted({pl for k, pl in p1["segments"] if k == "param_rin"})
        rp_m = (
            {o: r for o, r in zip(popts, model.reinject_vec(model.encode_option_texts_ids([tok.encode(o, add_special_tokens=False)[:OPT_MAX_TOK_L2] for o in popts], pad_id, device)))}
            if popts else {}
        )
        e_p0 = emb_layer(torch.tensor(tok.encode(wrap_qwen35_user(ep0["prompt"]), add_special_tokens=False)[-192:], dtype=torch.long, device=device))
        e_c1 = materialize_l2_plan_embeds_14a(p1["segments"], rp_m, emb_layer, device)
        e_rb1 = emb_layer(torch.tensor(encode_tool_response_block_ids(tok, ep0["resp1_str"]), dtype=torch.long, device=device))
        seq_r1 = torch.cat([e_p0, r1.to(w_dtype).unsqueeze(0), e_c1, e_rb1], dim=0).unsqueeze(0)
        with model.use_adapter_mode("ctx"):
            q_r1 = model.hidden_from_embeds(seq_r1)[:, -1, :]
            # Hybrid DynamicCache incremental equivalence WITH resident R_in!
            o_pre = model.lm(inputs_embeds=torch.cat([e_p0, r1.to(w_dtype).unsqueeze(0), e_c1], dim=0).unsqueeze(0), use_cache=True)
            o_inc = model.lm(inputs_embeds=e_rb1.unsqueeze(0), past_key_values=o_pre.past_key_values, use_cache=True)
            q_r1_inc = o_inc.last_hidden_state[:, -1, :]
            lg_full = F.linear(q_r1, model.w_vocab).float()
            lg_inc = F.linear(q_r1_inc, model.w_vocab).float()
            cache_cos = float(F.cosine_similarity(lg_full, lg_inc).item())
            cache_top1 = int(int(lg_full.argmax().item()) == int(lg_inc.argmax().item()))
        assert cache_cos >= 0.999, f"Hybrid DynamicCache equiv with R_in failed: cos={cache_cos:.6f}"

        cp0 = pools["cl_pairs_train"][0]
        t2_ids = tok.encode(
            wrap_qwen35_user(cp0["missing_prompt"]) + cp0["clarify_question"] + wrap_qwen35_followup(cp0["t2_followup"]),
            add_special_tokens=False,
        )[-224:]
        q_t2 = model.encode_prompt_last_q([t2_ids], pad_id, device)

        def rms_val(x: torch.Tensor) -> float:
            return float(x.float().pow(2).mean(dim=-1).sqrt().item())

        q_norms = {
            "raw_l2_t1": round(float(q_t1.float().norm().item()), 2),
            "raw_l2_r1": round(float(q_r1.float().norm().item()), 2),
            "raw_l2_t2": round(float(q_t2.float().norm().item()), 2),
            "q_hat_rms_t1": round(rms_val(rms_norm_q(q_t1)), 6),
            "q_hat_rms_r1": round(rms_val(rms_norm_q(q_r1)), 6),
            "q_hat_rms_t2": round(rms_val(rms_norm_q(q_t2)), 6),
        }
        for k in ("q_hat_rms_t1", "q_hat_rms_r1", "q_hat_rms_t2"):
            assert abs(q_norms[k] - 1.0) < 1e-4

        # 3) L1 & L2 completeness order invariance + Nested Hybrid L2 decode check
        e_s = model.encode_option_texts_ids(pools["iface_opt_ids"][:16], pad_id, device)
        s1 = model.score_options(q_t1, e_s.unsqueeze(0))[0]
        s2 = model.score_options(q_t1, e_s.flip(dims=[0]).unsqueeze(0))[0].flip(dims=[0])
        l1_ord = float((s1 - s2).abs().max().item())
        assert l1_ord < 1e-5

        tm_c = pools["cl_tools"][int(cp0["tool_id"])]
        rks = list(tm_c.get("required_keys") or [])
        e_pr = model.encode_option_texts_ids([tok.encode(format_proceed_opt_14a(tm_c["option_text"]), add_special_tokens=False)[:OPT_MAX_TOK_L1]], pad_id, device)[0]
        e_ms = model.encode_option_texts_ids(
            [tok.encode(format_missing_opt_14a(tm_c["name"], k, (tm_c.get("param_specs") or {}).get(k)), add_special_tokens=False)[:OPT_MAX_TOK_L2] for k in rks],
            pad_id, device,
        )
        sc_ord = score_l2_completeness_14a(model, q_t1, e_pr, e_ms, rks, check_perm_rng=np.random.default_rng(7))
        assert sc_ord["order_diff"] < 1e-5

        e_done = model.encode_option_texts_ids([tok.encode(DONE_OPT_TEXT, add_special_tokens=False)[:OPT_MAX_TOK_L2]], pad_id, device)[0]
        obj_ex = pools["tn_ex_by_cat"]["object"][0]
        tm_obj = pools["tn_tools"][int(obj_ex["tool_id"])]
        e_t = model.encode_option_texts_ids([pools["tn_opt_ids"][tm_obj["id"]]], pad_id, device)
        r_t = model.reinject_vec(e_t)[0]
        p_ids = tok.encode(wrap_qwen35_user(obj_ex["prompt"]), add_special_tokens=False)[-224:]
        skeys = list(tm_obj["param_keys"])
        pspecs = tm_obj["param_specs"]
        e_p = model.encode_option_texts_ids(
            [tok.encode(format_param_opt_14a(tm_obj["name"], k, pspecs.get(k)), add_special_tokens=False)[:OPT_MAX_TOK_L2] for k in skeys],
            pad_id, device,
        )
        sub_map = {}
        for k in skeys:
            sks = (pspecs.get(k) or {}).get("sub_keys") or []
            sps = (pspecs.get(k) or {}).get("sub_params") or {}
            if sks:
                sub_map[k] = (list(sks), model.encode_option_texts_ids(
                    [tok.encode(format_param_opt_14a(f"{tm_obj['name']}.{k}", sk, sps.get(sk)), add_special_tokens=False)[:OPT_MAX_TOK_L2] for sk in sks],
                    pad_id, device,
                ))
        dec = decode_level2_kv_14a(
            model, p_ids, r_t, e_p, e_done, skeys, tok, eos_id, device,
            open_brace_ids, comma_sep_ids, close_brace_ids=close_brace_ids,
            e_sub_param_map=sub_map, delta_done=-100.0, max_new_tokens=16, return_kv=True,
        )
        assert dec["cur_pos"] == dec["past"].get_seq_length(), f"Hybrid KV cur_pos mismatch: {dec['cur_pos']} vs {dec['past'].get_seq_length()}"

    # 4) Strict gradient isolation across ALL Stage-2 losses
    py_rng = np.random.default_rng(1410)
    model.train()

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

    def assert_frozen_zero(tag: str):
        assert max_grad(lambda n: "model.visual." in n) == 0.0, f"model.visual grad != 0 in {tag}"
        assert max_grad(lambda n: "embed_tokens" in n or "lm_head" in n) == 0.0, f"embed/lm_head grad != 0 in {tag}"
        assert max_grad(lambda n: "conv1d" in n or "A_log" in n or "dt_bias" in n or "layernorm" in n) == 0.0, f"DeltaNet/norm grad != 0 in {tag}"
        l015_opt = max_grad(lambda n: any(f"language_model.layers.{i}." in n for i in range(16)) and not (n.endswith(".lora_A") or n.endswith(".lora_B")))
        assert l015_opt == 0.0, f"Frozen L0..15 non-ctx param got grad in {tag}: {l015_opt}"

    model.zero_grad(set_to_none=True)
    l_tm, n_u = compute_tool_menu_loss_14a(model, pools, tok, pad_id, py_rng, device, menu_size=64)
    l_tm.backward()
    assert_frozen_zero("L_tool_menu_14a")
    assert norm_grad(lambda n: "opt_lora_" in n) > 0.0 and norm_grad(lambda n: n == "opt_head.menu_scale") > 0.0

    model.zero_grad(set_to_none=True)
    l_pm, l_vg, l2_st = compute_level2_losses_14a(
        model, pools, tok, pad_id, eos_id, py_rng, device, open_brace_ids, comma_sep_ids, close_brace_ids,
        batch_size=args.level2_batch, chunk_size=args.chunk_size,
    )
    (l_pm + l_vg).backward()
    assert_frozen_zero("L_l2_14a")
    assert norm_grad(lambda n: n.startswith("reinj_adapter.")) > 0.0 and norm_grad(lambda n: "opt_lora_" in n) > 0.0

    model.zero_grad(set_to_none=True)
    l_ms, ms_st = compute_l2_missing_loss_14a(model, pools, tok, pad_id, py_rng, device)
    l_ms.backward()
    assert_frozen_zero("L_l2_missing_14a")
    assert norm_grad(lambda n: "opt_lora_" in n) > 0.0

    model.zero_grad(set_to_none=True)
    l_sr = compute_steer_reinj_loss_14a(model, pools, tok, pad_id, eos_id, py_rng, device, chunk_size=args.chunk_size)
    l_sr.backward()
    assert_frozen_zero("L_steer_reinj_14a")

    model.zero_grad(set_to_none=True)
    l_sm_t, l_sm_n, sm_st = compute_steer_multiturn_loss_14a(model, pools, tok, pad_id, eos_id, sep_ids, py_rng, device, chunk_size=args.chunk_size)
    (args.steer_mt_tok_weight * l_sm_t + args.steer_mt_null_weight * l_sm_n).backward()
    assert_frozen_zero("L_steer_mt_14a")

    model.zero_grad(set_to_none=True)
    l_1h_t, l_1h_n, h1_st = compute_tool_1hop_mt_loss_14a(
        model, pools, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, py_rng, device,
        batch_size=args.tool_1hop_batch, chunk_size=args.chunk_size,
    )
    (args.tool_1hop_tok_weight * l_1h_t + args.tool_1hop_null_weight * l_1h_n).backward()
    assert_frozen_zero("L_tool_1hop_14a")

    model.zero_grad(set_to_none=True)
    l_2h, h2_st = compute_tool_2hop_mt_loss_14a(
        model, pools, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, py_rng, device,
        batch_size=args.tool_2hop_batch, ans_weight=args.tool_2hop_ans_weight, chunk_size=args.chunk_size,
    )
    l_2h.backward()
    assert_frozen_zero("L_tool_2hop_14a")

    model.zero_grad(set_to_none=True)
    l_cl, cl_st = compute_clarify_mt_loss_14a(
        model, pools, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, py_rng, device,
        batch_size=args.clarify_mt_batch, clar_q_weight=args.clarify_q_weight, chunk_size=args.chunk_size,
    )
    l_cl.backward()
    assert_frozen_zero("L_clarify_mt_14a")
    model.zero_grad(set_to_none=True)

    info = {
        "step0_wt103_nll": round(wt_nll0, 4),
        "step0_wt103_sum_p": round(wt_sp0, 4),
        "rpad_batch_cos": round(rpad_cos, 6),
        "hybrid_cache_rin_cos": round(cache_cos, 6),
        "hybrid_cache_rin_top1_eq": cache_top1,
        "q_norms": q_norms,
        "l1_order_diff": l1_ord,
        "l2_comp_order_diff": sc_ord["order_diff"],
        "m64_uniq_opts": n_u,
        "mt_max_lens": {"st": sm_st["max_seq_len"], "1h": h1_st["max_seq_len"], "2h": h2_st["max_seq_len"], "cl": cl_st["max_seq_len"]},
        "all_frozen_grads_zero": True,
    }
    print(
        f"[STEP-0 14a PASS] WT103={wt_nll0:.4f}(sp={wt_sp0:.4f}) | rpad_cos={rpad_cos:.6f} | "
        f"hybrid_cache_cos={cache_cos:.6f}(top1={cache_top1}) | "
        f"||q_hat||rms=({q_norms['q_hat_rms_t1']:.4f},{q_norms['q_hat_rms_r1']:.4f},{q_norms['q_hat_rms_t2']:.4f}) | "
        f"ord(L1={l1_ord:.1e},L2cmp={sc_ord['order_diff']:.1e}) | MT maxL={info['mt_max_lens']} | visual/embed/lm_head/L0..15=0"
    )
    return info


# ==============================================================================
# 6. MAIN STAGE-2 TRAINING LOOP
# ==============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="v2_14a_qwen35_08b")
    ap.add_argument("--output-dir", default="")
    ap.add_argument("--model", default=QWEN35_MODEL_ID)
    ap.add_argument("--p1-ckpt", default=str(HERE / "runs" / "p1_qwen35_08b_s2" / "model.pt"))
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--grad-accum-tok", type=int, default=2)
    ap.add_argument("--level2-batch", type=int, default=6)
    ap.add_argument("--non-done-weight", type=float, default=1.5)
    ap.add_argument("--l2-menu-weight", type=float, default=1.0)
    ap.add_argument("--l2-val-weight", type=float, default=1.0)
    ap.add_argument("--l2-missing-weight", type=float, default=0.75)
    ap.add_argument("--steer-mt-tok-weight", type=float, default=0.50)
    ap.add_argument("--steer-mt-null-weight", type=float, default=0.25)
    ap.add_argument("--tool-1hop-batch", type=int, default=6)
    ap.add_argument("--tool-1hop-tok-weight", type=float, default=0.75)
    ap.add_argument("--tool-1hop-null-weight", type=float, default=0.50)
    ap.add_argument("--tool-2hop-batch", type=int, default=4)
    ap.add_argument("--tool-2hop-ans-weight", type=float, default=0.40)
    ap.add_argument("--tool-2hop-weight", type=float, default=1.0)
    ap.add_argument("--clarify-mt-batch", type=int, default=6)
    ap.add_argument("--clarify-q-weight", type=float, default=0.35)
    ap.add_argument("--clarify-mt-weight", type=float, default=1.0)
    ap.add_argument("--ctx-lr", type=float, default=3.5e-5)
    ap.add_argument("--opt-lora-lr", type=float, default=1.0e-4)
    ap.add_argument("--opt-head-lr", type=float, default=1.5e-4)
    ap.add_argument("--scalar-lr", type=float, default=5e-3)
    ap.add_argument("--ctx-wd", type=float, default=0.01)
    ap.add_argument("--opt-lora-wd", type=float, default=0.01)
    ap.add_argument("--opt-head-wd", type=float, default=0.015)
    ap.add_argument("--rank-weight", type=float, default=0.15)
    ap.add_argument("--null-hinge-weight", type=float, default=0.02)
    ap.add_argument("--cued-reinj-prob", type=float, default=0.50)
    ap.add_argument("--post-think-prob", type=float, default=0.25)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--chunk-size", type=int, default=32)
    ap.add_argument("--ctx-grad-ckpt", action="store_true")
    ap.add_argument("--ctx-ckpt-stride", type=int, default=1)
    ap.add_argument("--probe-every", type=int, default=400)
    ap.add_argument("--save-every", type=int, default=600)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--allow-dirty-smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    run_dir = Path(args.output_dir) if args.output_dir else (HERE / "runs" / args.name)
    git_info = check_clean_git(
        allow_dirty_smoke=args.allow_dirty_smoke, out_path=run_dir, steps=args.steps, mode="train"
    )
    device = torch.device(args.device)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    eos_id = int(tok.eos_token_id)
    pad_id = int(tok.pad_token_id)
    open_brace_ids = tok.encode(" {", add_special_tokens=False)
    comma_sep_ids = tok.encode(", ", add_special_tokens=False)
    close_brace_ids = tok.encode("}", add_special_tokens=False)
    sep_ids = tok.encode("\n\n", add_special_tokens=False)

    z = np.load(CORPORA_14A_PATH)
    domains = [
        torch.from_numpy(z["wt103_train_chunks"].astype(np.int32)),
        torch.from_numpy(z["ts_train_chunks"].astype(np.int32)),
        torch.from_numpy(z["chat_train_chunks"].astype(np.int32)),
        torch.from_numpy(z["think_train_chunks"].astype(np.int32)),
    ]
    wt_val_slice = torch.from_numpy(z["wt103_val_chunks"][::32][:32].astype(np.int32))

    gl13d = json.loads(GL_13D_PATH.read_text(encoding="utf-8"))
    pt14a = json.loads(POST_THINK_14A_PATH.read_text(encoding="utf-8"))
    st_data = json.loads((EXP12A_DIR / "data" / "steering_splits.json").read_text(encoding="utf-8"))
    cues13d = json.loads(STEER_CUES_13D_PATH.read_text(encoding="utf-8"))
    chains2 = json.loads(CHAINS_2HOP_13D_PATH.read_text(encoding="utf-8"))
    clarify2 = json.loads(CLARIFY_PAIRS_13D_PATH.read_text(encoding="utf-8"))
    typed2 = json.loads(TYPED_NESTED_13D_PATH.read_text(encoding="utf-8"))
    pools = pretokenize_14a_pools(tok, gl13d, pt14a, st_data, cues13d, chains2, clarify2, typed2, eos_id)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = HybridOMM35LM(
        model_id=args.model,
        opt_split_layer=16,
        ctx_lora_r=32,
        ctx_lora_alpha=64.0,
        opt_lora_r=16,
        opt_lora_alpha=32.0,
        ctx_dropout=0.05,
        opt_dropout=0.08,
        head_dropout=0.10,
        menu_scale_init=MENU_SCALE_INIT,
        opt_grad_ckpt=True,
        ctx_grad_ckpt=args.ctx_grad_ckpt,
        ctx_ckpt_stride=args.ctx_ckpt_stride,
        device=device,
    )
    n_loaded = model.load_p1_warmstart(args.p1_ckpt)
    opt_groups, pcounts = configure_14a_stage2_optim(
        model,
        ctx_lr=args.ctx_lr,
        opt_lora_lr=args.opt_lora_lr,
        opt_head_lr=args.opt_head_lr,
        scalar_lr=args.scalar_lr,
        ctx_wd=args.ctx_wd,
        opt_lora_wd=args.opt_lora_wd,
        opt_head_wd=args.opt_head_wd,
    )
    all_trainable = [p for g in opt_groups for p in g["params"]]
    print(
        f"[14a Stage-2 OMM] name={args.name} steps={args.steps} git={git_info['git_sha_short']} "
        f"clean={not git_info['git_dirty']} p1_loaded={n_loaded} trainable={pcounts['total_trainable']/1e6:.3f}M "
        f"(ctx={pcounts['ctx_lora']/1e6:.2f}M@{args.ctx_lr:.1e}, opt_lora={pcounts['opt_lora']/1e6:.2f}M@{args.opt_lora_lr:.1e}, "
        f"heads={(pcounts['opt_bi']+pcounts['opt_head']+pcounts['reinj_adapter'])/1e6:.2f}M@{args.opt_head_lr:.1e}) "
        f"ctx_grad_ckpt={args.ctx_grad_ckpt}"
    )

    step0_info = run_step0_assertions_14a(
        model, pools, wt_val_slice, tok, pad_id, eos_id,
        open_brace_ids, comma_sep_ids, close_brace_ids, sep_ids, args, device,
    )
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

    last_st = last_1h = last_2h = last_cl = 0.0
    for step in range(start_step, args.steps):
        opt.zero_grad(set_to_none=True)

        # 1) 1.0 * L_tok (4-domain S2 BCE, grad_accum=2)
        l_tok_val = 0.0
        for _ in range(args.grad_accum_tok):
            c = sample_4domain_micro_14a(domains, data_rng, device)
            with model.use_adapter_mode("ctx"):
                q = model.hidden(c[:, :-1])
                b_q = model.context_bias(q)
                lt = chunked_s2_bce_loss(q, b_q, c[:, 1:], model.w_vocab, chunk_size=args.chunk_size)
            assert torch.isfinite(lt), f"Non-finite L_tok at step {step}"
            l_tok_val += float(lt.item()) / args.grad_accum_tok
            (1.0 * lt / args.grad_accum_tok).backward()

        # 2) 1.0 * L_tool_menu_14a (variable-M, pure intent, 25% post-</think>)
        menu_m = int(py_rng.choice(MENU_SIZES, p=MENU_PROBS))
        l_tm, n_uniq = compute_tool_menu_loss_14a(
            model, pools, tok, pad_id, py_rng, device,
            menu_size=menu_m, rank_weight=args.rank_weight,
            null_hinge_weight=args.null_hinge_weight, post_think_prob=args.post_think_prob, augment=True,
        )
        assert torch.isfinite(l_tm), f"Non-finite L_tool_menu_14a at step {step}"
        (1.0 * l_tm).backward()

        # 3) Level-2 Embedded Menu + Category-Balanced Typed/Nested + Post-</think>
        l_pm, l_vg, _ = compute_level2_losses_14a(
            model, pools, tok, pad_id, eos_id, py_rng, device,
            open_brace_ids=open_brace_ids, comma_sep_ids=comma_sep_ids, close_brace_ids=close_brace_ids,
            batch_size=args.level2_batch, non_done_weight=args.non_done_weight,
            post_think_prob=args.post_think_prob, chunk_size=args.chunk_size,
        )
        assert torch.isfinite(l_pm) and torch.isfinite(l_vg), f"Non-finite L2 loss at step {step}"
        (args.l2_menu_weight * l_pm + args.l2_val_weight * l_vg).backward()

        # 4) 0.75 * L_l2_missing_14a (upgraded BCE + 1.0*CE + within-MISSING margin)
        l_ms, _ = compute_l2_missing_loss_14a(model, pools, tok, pad_id, py_rng, device, augment=True)
        assert torch.isfinite(l_ms), f"Non-finite L_l2_missing_14a at step {step}"
        (args.l2_missing_weight * l_ms).backward()

        # 5) 1.0 * L_steer_reinj + 0.5 * L_steer_menu
        l_sr = compute_steer_reinj_loss_14a(
            model, pools, tok, pad_id, eos_id, py_rng, device, cued_prob=args.cued_reinj_prob, chunk_size=args.chunk_size
        )
        assert torch.isfinite(l_sr), f"Non-finite L_steer_reinj at step {step}"
        (1.0 * l_sr).backward()

        l_sm = compute_steer_menu_loss_14a(model, pools, tok, pad_id, py_rng, device)
        assert torch.isfinite(l_sm), f"Non-finite L_steer_menu at step {step}"
        (0.5 * l_sm).backward()

        # 6) Balanced 4-Step Rotating Resident DeltaNet Multi-Turn Schedule (step % 4)
        rot = step % 4
        if rot == 0:
            l_smt_tok, l_smt_null, _ = compute_steer_multiturn_loss_14a(
                model, pools, tok, pad_id, eos_id, sep_ids, py_rng, device, chunk_size=args.chunk_size
            )
            l_rot = args.steer_mt_tok_weight * l_smt_tok + args.steer_mt_null_weight * l_smt_null
            assert torch.isfinite(l_rot), f"Non-finite L_steer_mt at step {step}"
            last_st = float(l_rot.item())
            l_rot.backward()
        elif rot == 1:
            l_1h_tok, l_1h_null, _ = compute_tool_1hop_mt_loss_14a(
                model, pools, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids,
                py_rng, device, batch_size=args.tool_1hop_batch, chunk_size=args.chunk_size,
            )
            l_rot = args.tool_1hop_tok_weight * l_1h_tok + args.tool_1hop_null_weight * l_1h_null
            assert torch.isfinite(l_rot), f"Non-finite L_tool_1hop at step {step}"
            last_1h = float(l_rot.item())
            l_rot.backward()
        elif rot == 2:
            l_2h, _ = compute_tool_2hop_mt_loss_14a(
                model, pools, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids,
                py_rng, device, batch_size=args.tool_2hop_batch, ans_weight=args.tool_2hop_ans_weight, chunk_size=args.chunk_size,
            )
            assert torch.isfinite(l_2h), f"Non-finite L_tool_2hop at step {step}"
            last_2h = float(l_2h.item())
            (args.tool_2hop_weight * l_2h).backward()
        else:
            l_cl, _ = compute_clarify_mt_loss_14a(
                model, pools, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids,
                py_rng, device, batch_size=args.clarify_mt_batch, clar_q_weight=args.clarify_q_weight, chunk_size=args.chunk_size,
            )
            assert torch.isfinite(l_cl), f"Non-finite L_clarify_mt at step {step}"
            last_cl = float(l_cl.item())
            (args.clarify_mt_weight * l_cl).backward()

        assert model.w_vocab.grad is None, "Frozen W_vocab received a gradient!"
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt.step()
        model.opt_head.menu_scale.data.clamp_(MENU_SCALE_MIN, MENU_SCALE_MAX)
        sched.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            el = elapsed_prior + (time.time() - t0)
            s_per_step = el / max(1, step + 1)
            vram = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
            print(
                f"step {step:>4}/{args.steps}  M={menu_m:>2}(u={n_uniq:>3})  tok={l_tok_val:.3f}  tm={l_tm.item():.3f}  "
                f"l2=({l_pm.item():.3f},{l_vg.item():.3f})  miss={l_ms.item():.3f}  sr={l_sr.item():.3f}  sm={l_sm.item():.3f}  "
                f"mt(st={last_st:.2f},1h={last_1h:.2f},2h={last_2h:.2f},cl={last_cl:.2f})  "
                f"b_opt={model.opt_head.b_opt.item():.2f}  sc={model.effective_menu_scale().item():.2f}  "
                f"vram={vram:.0f}MiB  ({el:.0f}s, {s_per_step:.2f}s/step)"
            )

        if args.probe_every > 0 and (step + 1) % args.probe_every == 0 and (step + 1) < args.steps:
            pr = eval_train_14a_probe(
                model, pools, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, device
            )
            pr["step"] = step + 1
            probe_history.append(pr)
            print(
                f"  [PROBE @{step+1}] L1(m={pr['train_margin']:+.2f}, top1_16={pr['train_top1_16']*100:.1f}%) | "
                f"L2Miss(proc={pr['l2_comp_proceed']*100:.0f}%, det={pr['l2_miss_detect']*100:.0f}%, key={pr['l2_miss_exact_key']*100:.0f}%) | "
                f"2Hop(r1_e2={pr['c2_r1_e2_lg']:+.2f}, r1_e1={pr['c2_r1_e1_lg']:+.2f}, r2_e2={pr['c2_r2_e2_lg']:+.2f}) | "
                f"b_opt={pr['b_opt']:.2f} sc={pr['menu_scale']:.2f}"
            )

        if args.save_every > 0 and (step + 1) % args.save_every == 0 and (step + 1) < args.steps:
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
    assert peak_vram <= 8704.0, f"Stage-2 Peak VRAM {peak_vram:.0f} MiB exceeded 8.5 GiB ceiling!"
    if resume_path.exists():
        resume_path.unlink()

    final_pr = eval_train_14a_probe(
        model, pools, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, device
    )
    final_pr["step"] = args.steps
    probe_history.append(final_pr)

    learned_scalars = {
        "b0": float(model.b_head.bias.item()),
        "wb_l2_norm": float(model.b_head.weight.detach().float().norm().item()),
        "b_opt": float(model.opt_head.b_opt.item()),
        "menu_scale": float(model.effective_menu_scale().item()),
        "opt_out_gain_rms": float(model.opt_head.out_gain.detach().float().pow(2).mean().sqrt().item()),
        "rin_out_gain_rms": float(model.reinj_adapter.out_gain.detach().float().pow(2).mean().sqrt().item()),
        "embed_tokens_rms": model.embed_elem_rms,
    }
    ckpt = {
        "trainable_state": model.trainable_state_dict(),
        "git_info": git_info,
        "args": vars(args),
        "wrap_counts": model.wrap_counts,
        "param_counts": pcounts,
        "step0_info": step0_info,
        "learned_scalars": learned_scalars,
        "probe_history": probe_history,
        "train_seconds": round(total_s, 1),
        "sec_per_step": round(total_s / max(1, args.steps), 3),
        "peak_vram_mb": round(peak_vram, 1),
        "architecture_14a": {
            "base_model": args.model,
            "hybrid_layout": "6 x (3 x Gated DeltaNet -> 1 x Gated Attention)",
            "ctx_lora_r": 32, "ctx_lora_alpha": 64.0,
            "opt_lora_r": 16, "opt_lora_alpha": 32.0, "opt_split_layer": 16,
            "rms_norm_menu_q": True,
            "done_opt_text": DONE_OPT_TEXT,
            "open_brace_ids": open_brace_ids,
            "comma_sep_ids": comma_sep_ids,
            "close_brace_ids": close_brace_ids,
            "eos_id": eos_id,
            "pad_id": pad_id,
        },
    }
    torch.save(ckpt, run_dir / "model.pt")
    (run_dir / "train_summary.json").write_text(
        json.dumps({k: v for k, v in ckpt.items() if k != "trainable_state"}, indent=2) + "\n"
    )
    print(
        f"Done {args.name} in {total_s:.1f}s ({total_s/max(1,args.steps):.2f}s/step, peak VRAM {peak_vram:.0f} MiB). "
        f"Final probe: {final_pr}. Saved -> {run_dir / 'model.pt'}"
    )


if __name__ == "__main__":
    main()
