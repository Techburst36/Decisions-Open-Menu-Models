#!/usr/bin/env python3
"""Stage 2 of Experiment 14c_qwen35_08b_final on Qwen/Qwen3.5-0.8B.

Warm-starts directly from verified Stage-1 `p1_qwen35_08b_s2/model.pt` and closes all remaining
`14b` gaps without moving any pre-registered threshold:
  1. Bottlenecked 1-layer `opt_bi` (d=512, ffn=1024, drop=0.20) + bottlenecked `opt_head`/`reinj`
     (`opt_bi+opt_head ~ 3.54M`, total heads `<= 5.7M` vs 14b's `22.58M`), regularized at
     `lr=3.5e-5, wd=0.05` to eliminate seen-tool memorization.
  2. Exact chunked `P1` S2-Bernoulli KL anchor (`0.08 * kl_p1_ct`) on Chat/Think + mild `P1` L2
     weight anchor (`2e-3`) on `ctx-LoRA` to lock Gate 1 C/T <= 1.02x P1 & Gate 7B p1_top100_cos >= 0.96.
  3. Decoupled conditional `MISSING(k*)` key-ID CE (`0.60 * CE(lg[1:], k*)`) + `l2_missing_weight=1.0`.
  4. `2,200` steps (100 warmup + cosine to 15% floor), boosted steering (`1.25x` reinj / `0.65` menu),
     and `2-Hop` English final synthesis (`ans_weight=0.75`, `tool_2hop_weight=1.15`).
"""
import argparse
import functools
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
REPO_ROOT = HERE.parents[1]
EXP14A_DIR = REPO_ROOT / "experiments" / "14a_qwen35_08b_hybrid"
EXP14B_DIR = REPO_ROOT / "experiments" / "14b_qwen35_08b_fix"
EXP12A_DIR = REPO_ROOT / "experiments" / "12a_unified_loop"

for _p in (str(HERE), str(EXP14B_DIR), str(EXP14A_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hybrid_omm_model import (  # noqa: E402
    DONE_OPT_TEXT,
    MENU_SCALE_INIT,
    MENU_SCALE_MAX,
    MENU_SCALE_MIN,
    OPT_MAX_TOK_L1,
    OPT_MAX_TOK_L2,
    QWEN35_MODEL_ID,
    check_clean_git,
    chunked_s2_bce_loss,
    format_missing_opt_14a,
    format_proceed_opt_14a,
    rms_norm_q,
)
from hybrid_omm_model_14c import (  # noqa: E402
    HybridOMM35LM14c,
    capture_p1_snapshot,
    chunked_s2_bce_and_bernoulli_kl,
    compute_p1_ctx_l2_anchor,
    configure_14c_stage2_optim,
    using_p1_ctx_weights,
)
from prep_data_14a import wrap_qwen35_user  # noqa: E402
from train_14a_stage2_omm import (  # noqa: E402
    CHAINS_2HOP_13D_PATH,
    CLARIFY_PAIRS_13D_PATH,
    CORPORA_14A_PATH,
    GL_13D_PATH,
    MENU_PROBS,
    MENU_SIZES,
    POST_THINK_14A_PATH,
    STEER_CUES_13D_PATH,
    TYPED_NESTED_13D_PATH,
    _completeness_row_loss_14a,
    _sample_tn_ex_balanced,
    compute_clarify_mt_loss_14a,
    compute_level2_losses_14a,
    compute_steer_menu_loss_14a,
    compute_steer_reinj_loss_14a,
    compute_tool_1hop_mt_loss_14a,
    eval_train_14a_probe,
    pretokenize_14a_pools,
    shuffle_option_text_14a,
)
from train_14b_stage2_omm import (  # noqa: E402
    compute_steer_multiturn_loss_14b,
    compute_tool_2hop_mt_loss_14b,
    compute_tool_menu_loss_14b,
)

print = functools.partial(print, flush=True)


def compute_weighted_4domain_tok_loss_14c(
    model: HybridOMM35LM14c,
    p1_snapshot: dict[str, torch.Tensor],
    domains: list[torch.Tensor],
    gen: torch.Generator,
    device: torch.device,
    chat_think_weight: float = 1.5,
    p1_kl_weight: float = 0.08,
    chunk_size: int = 32,
) -> tuple[torch.Tensor, float]:
    """4-domain S2 BCE `[WT103, TS, Chat, Think]` + exact chunked S2 Bernoulli KL against P1 on Chat/Think."""
    rows = [d[int(torch.randint(0, len(d), (1,), generator=gen).item())] for d in domains]
    c = torch.stack(rows, dim=0).to(device=device, dtype=torch.long)
    weights = [1.0, 1.0, float(chat_think_weight), float(chat_think_weight)]
    w_sum = sum(weights)

    # 1) Frozen P1 teacher forward on Chat & Think (rows 2, 3) strictly under eval + no_grad
    was_train = model.training
    model.eval()
    with torch.no_grad(), using_p1_ctx_weights(model, p1_snapshot), model.use_adapter_mode("ctx"):
        q_p1_ct = model.hidden(c[2:4, :-1]).detach()
        b_p1_ct = model.context_bias(q_p1_ct).detach()
    if was_train:
        model.train()

    # 2) Live student forward across all 4 rows
    with model.use_adapter_mode("ctx"):
        q = model.hidden(c[:, :-1])
        b = model.context_bias(q)
        y = c[:, 1:]
        tok_loss = torch.zeros((), dtype=torch.float32, device=device)
        kl_ct_sum = torch.zeros((), dtype=torch.float32, device=device)
        for i, wi in enumerate(weights):
            if i < 2:
                li = chunked_s2_bce_loss(q[i : i + 1], b[i : i + 1], y[i : i + 1], model.w_vocab, chunk_size=chunk_size)
                tok_loss = tok_loss + (wi / w_sum) * li
            else:
                li, kli = chunked_s2_bce_and_bernoulli_kl(
                    q[i : i + 1], b[i : i + 1], y[i : i + 1],
                    q_p1_ct[i - 2 : i - 1], b_p1_ct[i - 2 : i - 1],
                    model.w_vocab, chunk_size=chunk_size,
                )
                tok_loss = tok_loss + (wi / w_sum) * li
                kl_ct_sum = kl_ct_sum + 0.5 * kli

    total = tok_loss + float(p1_kl_weight) * kl_ct_sum
    return total, float(kl_ct_sum.detach().item())


def compute_l2_missing_loss_14c(
    model: HybridOMM35LM14c,
    pools: dict,
    tok,
    pad_id: int,
    py_rng: np.random.Generator,
    device: torch.device,
    paired_margin_weight: float = 0.25,
    missing_margin_weight: float = 0.35,
    missing_margin_target: float = 1.0,
    cond_key_ce_weight: float = 0.60,
    augment: bool = True,
) -> tuple[torch.Tensor, dict]:
    """50/50 completeness loss + explicit +1.0 MISSING>PROCEED margin + decoupled conditional MISSING(k*) key-ID CE."""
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
            "is_missing": bool(missing_keys),
        }

    rows: list[dict] = []
    gl_ex = pools["pos_train_with_req"][int(py_rng.integers(0, len(pools["pos_train_with_req"])))]
    gl_iid = int(gl_ex["interface_id"])
    rows.append(build_spec(gl_ex["prompt"], ifaces[gl_iid], pools["iface_opt_parsed"][gl_iid], None))

    tn_ex = _sample_tn_ex_balanced(pools, py_rng)
    tn_tid = int(tn_ex["tool_id"])
    rows.append(build_spec(tn_ex["prompt"], pools["tn_tools"][tn_tid], pools["tn_opt_parsed"][tn_tid], None))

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
            "is_missing": True,
        })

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
        rl = _completeness_row_loss_14a(lg, y, r["mk_idx"], ce_weight=1.0, within_miss_margin_weight=0.35)
        if r["is_missing"] and missing_margin_weight > 0.0 and lg.numel() > 1:
            pos_mask = y > 0.5
            if pos_mask.any():
                miss_score = lg[r["mk_idx"]] if r["mk_idx"] >= 1 else lg[pos_mask].max()
                rl = rl + missing_margin_weight * F.relu(float(missing_margin_target) - (miss_score - lg[0]))
        # Fix #4: Decoupled conditional CE strictly over {MISSING(req_i)} targeting absent key k*
        if r["is_missing"] and cond_key_ce_weight > 0.0 and r["mk_idx"] >= 1 and lg.numel() >= 3:
            tgt_k = torch.tensor([r["mk_idx"] - 1], dtype=torch.long, device=device)
            rl = rl + float(cond_key_ce_weight) * F.cross_entropy(lg[1:].unsqueeze(0), tgt_k)
        row_losses.append(rl)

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


def run_step0_assertions_14c(
    model: HybridOMM35LM14c,
    p1_snapshot: dict[str, torch.Tensor],
    pcounts: dict,
    pools: dict,
    domains: list[torch.Tensor],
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
    model.eval()
    opt_mods = [m for m in model.lora_modules if m.has_opt_lora]
    assert len(opt_mods) == 62, f"Expected 62 opt-LoRA linears, got {len(opt_mods)}"
    for m in opt_mods:
        assert m.opt_lora_A.shape[0] == 8 and abs(m.opt_scale - 2.0) < 1e-6
        assert abs(m.opt_drop.p - 0.15) < 1e-6
    assert model.wrap_counts["total_wrapped"] == 186 and model.wrap_counts["visual_wrapped"] == 0

    opt_enc_params = pcounts["opt_bi"] + pcounts["opt_head"]
    all_head_params = opt_enc_params + pcounts["reinj_adapter"]
    assert opt_enc_params <= 4_000_000, f"opt_bi + opt_head too large: {opt_enc_params}"
    assert all_head_params <= 6_000_000, f"opt_bi + opt_head + reinj too large: {all_head_params}"

    sample_prose_wrapped = wrap_qwen35_user(pools["train_prose"][0]["prompt"])
    assert "<|im_start|>user\n" in sample_prose_wrapped and "<|im_start|>assistant\n<think>\n\n</think>\n\n" in sample_prose_wrapped

    # Exact Step-0 P1 KL & L2 sanity checks (both must be ~0.0 in eval mode before step 1!)
    with torch.no_grad():
        d_rng0 = torch.Generator().manual_seed(1414)
        _, kl0 = compute_weighted_4domain_tok_loss_14c(
            model, p1_snapshot, domains, d_rng0, device,
            chat_think_weight=args.chat_think_weight, p1_kl_weight=args.p1_kl_weight, chunk_size=args.chunk_size,
        )
        l2_0 = float(compute_p1_ctx_l2_anchor(model, p1_snapshot).item())
        c_ct = torch.stack([domains[2][0], domains[3][0]], dim=0).to(device=device, dtype=torch.long)
        with using_p1_ctx_weights(model, p1_snapshot), model.use_adapter_mode("ctx"):
            q_ref = model.hidden(c_ct[:, :-1])
            b_ref = model.context_bias(q_ref)
        with model.use_adapter_mode("ctx"):
            q_live = model.hidden(c_ct[:, :-1])
            b_live = model.context_bias(q_live)
            _, kl_exact = chunked_s2_bce_and_bernoulli_kl(q_live, b_live, c_ct[:, 1:], q_ref, b_ref, model.w_vocab, chunk_size=args.chunk_size)
        assert abs(float(kl_exact.item())) < 1e-6, f"Step-0 same-batch P1 KL expected < 1e-6, got {kl_exact.item()}"
        assert abs(kl0) < 2e-3, f"Step-0 eval P1 KL expected < 2e-3 (BF16 B=2 vs B=4), got {kl0}" 
        assert l2_0 == 0.0, f"Step-0 P1 L2 expected 0.0, got {l2_0}"

        with model.use_adapter_mode("ctx"):
            s2_sum = sp_sum = 0.0
            n_pos = 0
            for s in range(0, len(wt_val_slice), 4):
                b_c = wt_val_slice[s : s + 4].to(device=device, dtype=torch.long)
                q = model.hidden(b_c[:, :-1])
                b_q = model.context_bias(q)
                qf, bf, yf = q.reshape(-1, model.d), b_q.reshape(-1), b_c[:, 1:].reshape(-1)
                for c0 in range(0, qf.shape[0], 32):
                    c1 = min(qf.shape[0], c0 + 32)
                    lg = F.linear(qf[c0:c1], model.w_vocab).float() + bf[c0:c1].unsqueeze(1)
                    p = torch.sigmoid(lg)
                    ps = p.double().sum(dim=-1)
                    sp_sum += float(ps.sum().item())
                    py = p.gather(1, yf[c0:c1].unsqueeze(1)).squeeze(1).double().clamp_min(1e-12)
                    s2_sum += float((-torch.log(py / ps.clamp_min(1e-12))).sum().item())
                    n_pos += int(c1 - c0)
            wt_nll0 = s2_sum / n_pos
            wt_sp0 = sp_sum / n_pos
            assert 0.85 <= wt_sp0 <= 1.15, f"Step-0 P1 E[sum p]={wt_sp0}"

        rng0 = np.random.default_rng(1414)
        p_t1 = tok.encode(wrap_qwen35_user(pools["pos_train"][0]["prompt"]), add_special_tokens=False)[-224:]
        q_t1 = model.encode_prompt_last_q([p_t1], pad_id, device)
        assert abs(float(rms_norm_q(q_t1).pow(2).mean().sqrt().item()) - 1.0) < 1e-4
        e16 = model.encode_option_texts_ids(pools["iface_opt_ids"][:16], pad_id, device)
        lg1 = model.score_options(q_t1, e16.unsqueeze(0))[0]
        perm = rng0.permutation(16).tolist()
        lg1_p = model.score_options(q_t1, e16[perm].unsqueeze(0))[0]
        l1_ord = float((lg1_p - lg1[perm]).abs().max().item())
        assert l1_ord == 0.0, f"Eval L1 order invariance violated: {l1_ord}"

        emb = model.embed_tokens
        w_dtype = emb.weight.dtype
        r_test = model.reinject_vec(e16[0:1])[0].to(w_dtype).unsqueeze(0)
        e_p = emb(torch.tensor(p_t1[:48], dtype=torch.long, device=device))
        e_tail = emb(torch.tensor(tok.encode(" {\"test\": 1}\n<tool_response>\n{\"ok\": true}\n</tool_response>\n", add_special_tokens=False), dtype=torch.long, device=device))
        with model.use_adapter_mode("ctx"):
            o1 = model.lm(inputs_embeds=torch.cat([e_p, r_test], dim=0).unsqueeze(0), use_cache=True)
            o2 = model.lm(inputs_embeds=e_tail.unsqueeze(0), past_key_values=o1.past_key_values, use_cache=True)
            o_full = model.lm(inputs_embeds=torch.cat([e_p, r_test, e_tail], dim=0).unsqueeze(0), use_cache=False)
            lg_inc = F.linear(o2.last_hidden_state[:, -1, :], model.w_vocab).float()
            lg_full = F.linear(o_full.last_hidden_state[:, -1, :], model.w_vocab).float()
            cache_cos = float(F.cosine_similarity(lg_inc, lg_full).item())
            cache_top1 = int(lg_inc.argmax().item() == lg_full.argmax().item())
        assert cache_cos >= 0.995, f"Hybrid DynamicCache cos too low: {cache_cos}"

    py_rng = np.random.default_rng(1414)
    d_rng = torch.Generator().manual_seed(1414)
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

    with torch.no_grad():
        d_noise = float((model.score_options(q_t1, e16.unsqueeze(0)) - model.score_options(q_t1, e16.unsqueeze(0))).abs().max().item())
        assert d_noise > 0.0

    model.zero_grad(set_to_none=True)
    lt0, _ = compute_weighted_4domain_tok_loss_14c(model, p1_snapshot, domains, d_rng, device, chat_think_weight=args.chat_think_weight, p1_kl_weight=args.p1_kl_weight, chunk_size=args.chunk_size)
    (lt0 + args.p1_l2_weight * compute_p1_ctx_l2_anchor(model, p1_snapshot)).backward()
    assert_frozen_zero("L_tok_14c")

    model.zero_grad(set_to_none=True)
    l_tm, n_u = compute_tool_menu_loss_14b(model, pools, tok, pad_id, py_rng, device, menu_size=64, rank_weight=args.rank_weight)
    l_tm.backward()
    assert_frozen_zero("L_tool_menu_14c")
    assert norm_grad(lambda n: "opt_lora_" in n) > 0.0
    assert norm_grad(lambda n: n.startswith("opt_bi.")) > 0.0

    model.zero_grad(set_to_none=True)
    l_pm, l_vg, _ = compute_level2_losses_14a(model, pools, tok, pad_id, eos_id, py_rng, device, open_brace_ids, comma_sep_ids, close_brace_ids, batch_size=args.level2_batch, chunk_size=args.chunk_size)
    (l_pm + l_vg).backward()
    assert_frozen_zero("L_l2_14c")

    model.zero_grad(set_to_none=True)
    l_ms, _ = compute_l2_missing_loss_14c(model, pools, tok, pad_id, py_rng, device, cond_key_ce_weight=args.cond_key_ce_weight)
    l_ms.backward()
    assert_frozen_zero("L_l2_missing_14c")

    model.zero_grad(set_to_none=True)
    l_sr = compute_steer_reinj_loss_14a(model, pools, tok, pad_id, eos_id, py_rng, device, chunk_size=args.chunk_size)
    l_sr.backward()
    assert_frozen_zero("L_steer_reinj_14c")

    model.zero_grad(set_to_none=True)
    l_sm_t, l_sm_n, sm_st = compute_steer_multiturn_loss_14b(model, pools, tok, pad_id, eos_id, sep_ids, py_rng, device, eos_hinge_weight=args.steer_eos_hinge_weight, chunk_size=args.chunk_size)
    (args.steer_mt_tok_weight * l_sm_t + args.steer_mt_null_weight * l_sm_n).backward()
    assert_frozen_zero("L_steer_mt_14c")

    model.zero_grad(set_to_none=True)
    l_1h_t, l_1h_n, h1_st = compute_tool_1hop_mt_loss_14a(model, pools, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, py_rng, device, batch_size=args.tool_1hop_batch, chunk_size=args.chunk_size)
    (args.tool_1hop_tok_weight * l_1h_t + args.tool_1hop_null_weight * l_1h_n).backward()
    assert_frozen_zero("L_tool_1hop_14c")

    model.zero_grad(set_to_none=True)
    l_2h, h2_st = compute_tool_2hop_mt_loss_14b(model, pools, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, py_rng, device, batch_size=args.tool_2hop_batch, ans_weight=args.tool_2hop_ans_weight, hop2_ce_weight=args.hop2_ce_weight, chunk_size=args.chunk_size)
    l_2h.backward()
    assert_frozen_zero("L_tool_2hop_14c")

    model.zero_grad(set_to_none=True)
    l_cl, cl_st = compute_clarify_mt_loss_14a(model, pools, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids, py_rng, device, batch_size=args.clarify_mt_batch, clar_q_weight=args.clarify_q_weight, chunk_size=args.chunk_size)
    l_cl.backward()
    assert_frozen_zero("L_clarify_mt_14c")
    model.zero_grad(set_to_none=True)

    info = {
        "step0_wt103_nll": round(wt_nll0, 4),
        "step0_wt103_sum_p": round(wt_sp0, 4),
        "step0_eval_p1_kl_ct": round(kl0, 7),
        "step0_p1_l2": l2_0,
        "opt_bi_plus_head_params": opt_enc_params,
        "all_head_params": all_head_params,
        "opt_lora_r": 8,
        "opt_lora_dropout": 0.15,
        "opt_noise_std_unit_rms": args.opt_noise_std,
        "train_noise_active_diff": round(d_noise, 5),
        "eval_l1_order_diff": l1_ord,
        "hybrid_cache_rin_cos": round(cache_cos, 6),
        "hybrid_cache_rin_top1_eq": cache_top1,
        "m64_uniq_opts": n_u,
        "mt_max_lens": {"st": sm_st["max_seq_len"], "1h": h1_st["max_seq_len"], "2h": h2_st["max_seq_len"], "cl": cl_st["max_seq_len"]},
        "all_frozen_grads_zero": True,
    }
    print(
        f"[STEP-0 14c PASS] WT103={wt_nll0:.4f}(sp={wt_sp0:.4f}) | P1_KL0={kl0:.2e} L2_0={l2_0:.1f} | "
        f"heads(bi+head={opt_enc_params/1e6:.2f}M, all={all_head_params/1e6:.2f}M vs 14b 22.58M) | "
        f"hybrid_cache_cos={cache_cos:.6f}(top1={cache_top1}) | eval_ord={l1_ord:.1e} | frozen_grads=0"
    )
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="v2_14c_qwen35_08b_final")
    ap.add_argument("--output-dir", default="")
    ap.add_argument("--model", default=QWEN35_MODEL_ID)
    ap.add_argument("--p1-ckpt", default=str(EXP14A_DIR / "runs" / "p1_qwen35_08b_s2" / "model.pt"))
    ap.add_argument("--steps", type=int, default=2200)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--eta-min-frac", type=float, default=0.15)
    ap.add_argument("--grad-accum-tok", type=int, default=2)
    ap.add_argument("--chat-think-weight", type=float, default=1.5)
    ap.add_argument("--p1-kl-weight", type=float, default=0.08)
    ap.add_argument("--p1-l2-weight", type=float, default=2e-3)
    ap.add_argument("--level2-batch", type=int, default=6)
    ap.add_argument("--non-done-weight", type=float, default=1.5)
    ap.add_argument("--l2-menu-weight", type=float, default=1.0)
    ap.add_argument("--l2-val-weight", type=float, default=1.0)
    ap.add_argument("--l2-missing-weight", type=float, default=1.0)
    ap.add_argument("--missing-margin-weight", type=float, default=0.35)
    ap.add_argument("--missing-margin-target", type=float, default=1.0)
    ap.add_argument("--cond-key-ce-weight", type=float, default=0.60)
    ap.add_argument("--steer-reinj-weight", type=float, default=1.25)
    ap.add_argument("--steer-menu-weight", type=float, default=0.65)
    ap.add_argument("--steer-mt-tok-weight", type=float, default=0.50)
    ap.add_argument("--steer-mt-null-weight", type=float, default=0.25)
    ap.add_argument("--steer-eos-hinge-weight", type=float, default=0.25)
    ap.add_argument("--tool-1hop-batch", type=int, default=6)
    ap.add_argument("--tool-1hop-tok-weight", type=float, default=0.75)
    ap.add_argument("--tool-1hop-null-weight", type=float, default=0.50)
    ap.add_argument("--tool-2hop-batch", type=int, default=4)
    ap.add_argument("--tool-2hop-ans-weight", type=float, default=0.75)
    ap.add_argument("--hop2-ce-weight", type=float, default=0.50)
    ap.add_argument("--tool-2hop-weight", type=float, default=1.15)
    ap.add_argument("--clarify-mt-batch", type=int, default=6)
    ap.add_argument("--clarify-q-weight", type=float, default=0.35)
    ap.add_argument("--clarify-mt-weight", type=float, default=1.0)
    ap.add_argument("--ctx-lr", type=float, default=3.5e-5)
    ap.add_argument("--b-head-lr", type=float, default=2.0e-4)
    ap.add_argument("--opt-lora-lr", type=float, default=5.0e-5)
    ap.add_argument("--opt-head-lr", type=float, default=3.5e-5)
    ap.add_argument("--reinj-lr", type=float, default=8.0e-5)
    ap.add_argument("--scalar-lr", type=float, default=5.0e-3)
    ap.add_argument("--ctx-wd", type=float, default=0.01)
    ap.add_argument("--opt-lora-wd", type=float, default=0.03)
    ap.add_argument("--opt-head-wd", type=float, default=0.05)
    ap.add_argument("--reinj-wd", type=float, default=0.01)
    ap.add_argument("--opt-dropout", type=float, default=0.15)
    ap.add_argument("--head-dropout", type=float, default=0.15)
    ap.add_argument("--opt-bi-dim", type=int, default=512)
    ap.add_argument("--opt-bi-ffn", type=int, default=1024)
    ap.add_argument("--opt-bi-dropout", type=float, default=0.20)
    ap.add_argument("--opt-noise-std", type=float, default=0.015)
    ap.add_argument("--rank-weight", type=float, default=0.35)
    ap.add_argument("--null-hinge-weight", type=float, default=0.02)
    ap.add_argument("--prose-wrap-prob", type=float, default=0.75)
    ap.add_argument("--cued-reinj-prob", type=float, default=0.50)
    ap.add_argument("--post-think-prob", type=float, default=0.25)
    ap.add_argument("--chunk-size", type=int, default=32)
    ap.add_argument("--ctx-grad-ckpt", action="store_true")
    ap.add_argument("--ctx-ckpt-stride", type=int, default=1)
    ap.add_argument("--probe-every", type=int, default=400)
    ap.add_argument("--save-every", type=int, default=400)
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
    model = HybridOMM35LM14c(
        model_id=args.model,
        opt_split_layer=16,
        ctx_lora_r=32,
        ctx_lora_alpha=64.0,
        opt_lora_r=8,
        opt_lora_alpha=16.0,
        ctx_dropout=0.05,
        opt_dropout=args.opt_dropout,
        head_dropout=args.head_dropout,
        opt_bi_dim=args.opt_bi_dim,
        opt_bi_ffn=args.opt_bi_ffn,
        opt_bi_dropout=args.opt_bi_dropout,
        opt_noise_std=args.opt_noise_std,
        menu_scale_init=MENU_SCALE_INIT,
        opt_grad_ckpt=True,
        ctx_grad_ckpt=args.ctx_grad_ckpt,
        ctx_ckpt_stride=args.ctx_ckpt_stride,
        device=device,
    )
    n_loaded = model.load_p1_warmstart(args.p1_ckpt)
    assert n_loaded == 374, f"Expected 374 Stage-1 warm-start tensors, got {n_loaded}"
    p1_snapshot = capture_p1_snapshot(model)

    opt_groups, pcounts = configure_14c_stage2_optim(
        model,
        ctx_lr=args.ctx_lr,
        b_head_lr=args.b_head_lr,
        opt_lora_lr=args.opt_lora_lr,
        opt_head_lr=args.opt_head_lr,
        reinj_lr=args.reinj_lr,
        scalar_lr=args.scalar_lr,
        ctx_wd=args.ctx_wd,
        opt_lora_wd=args.opt_lora_wd,
        opt_head_wd=args.opt_head_wd,
        reinj_wd=args.reinj_wd,
    )
    all_trainable = [p for g in opt_groups for p in g["params"]]
    print(
        f"[14c Stage-2 OMM] name={args.name} steps={args.steps} git={git_info['git_sha_short']} "
        f"clean={not git_info['git_dirty']} p1_loaded={n_loaded} trainable={pcounts['total_trainable']/1e6:.3f}M "
        f"(ctx={pcounts['ctx_lora']/1e6:.2f}M@{args.ctx_lr:.1e}, opt_lora={pcounts['opt_lora']/1e6:.2f}M@{args.opt_lora_lr:.1e}, "
        f"opt_bi+head={(pcounts['opt_bi']+pcounts['opt_head'])/1e6:.2f}M@{args.opt_head_lr:.1e}[wd={args.opt_head_wd}], "
        f"reinj={pcounts['reinj_adapter']/1e6:.2f}M@{args.reinj_lr:.1e}) "
        f"p1_kl={args.p1_kl_weight} p1_l2={args.p1_l2_weight} ctx_grad_ckpt={args.ctx_grad_ckpt}(stride={args.ctx_ckpt_stride})"
    )

    step0_info = run_step0_assertions_14c(
        model, p1_snapshot, pcounts, pools, domains, wt_val_slice, tok, pad_id, eos_id,
        open_brace_ids, comma_sep_ids, close_brace_ids, sep_ids, args, device,
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()

    warmup_steps = min(max(1, args.warmup_steps), max(1, args.steps // 2))
    eta_min = float(args.eta_min_frac)

    def lr_lambda(s: int) -> float:
        if s < warmup_steps:
            return float(s + 1) / float(warmup_steps)
        prog = min(1.0, float(s - warmup_steps) / float(max(1, args.steps - warmup_steps)))
        return eta_min + (1.0 - eta_min) * 0.5 * (1.0 + math.cos(math.pi * prog))

    opt = torch.optim.AdamW(opt_groups, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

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
        model.train()
        opt.zero_grad(set_to_none=True)

        # 1) 1.0 * L_tok + 0.08 * P1_S2_KL(Chat/Think) + P1 L2 ctx-LoRA anchor
        l_tok_val = 0.0
        kl_ct_val = 0.0
        for _ in range(args.grad_accum_tok):
            lt, kl_i = compute_weighted_4domain_tok_loss_14c(
                model, p1_snapshot, domains, data_rng, device,
                chat_think_weight=args.chat_think_weight, p1_kl_weight=args.p1_kl_weight, chunk_size=args.chunk_size,
            )
            assert torch.isfinite(lt), f"Non-finite L_tok at step {step}"
            l_tok_val += float(lt.item()) / args.grad_accum_tok
            kl_ct_val += kl_i / args.grad_accum_tok
            (1.0 * lt / args.grad_accum_tok).backward()

        p1_l2_val = 0.0
        if args.p1_l2_weight > 0.0:
            l_p1_l2 = compute_p1_ctx_l2_anchor(model, p1_snapshot)
            p1_l2_val = float(l_p1_l2.detach().item())
            (args.p1_l2_weight * l_p1_l2).backward()

        # 2) 1.0 * L_tool_menu_14b
        menu_m = int(py_rng.choice(MENU_SIZES, p=MENU_PROBS))
        l_tm, n_uniq = compute_tool_menu_loss_14b(
            model, pools, tok, pad_id, py_rng, device,
            menu_size=menu_m, rank_weight=args.rank_weight,
            null_hinge_weight=args.null_hinge_weight, post_think_prob=args.post_think_prob,
            prose_wrap_prob=args.prose_wrap_prob, augment=True,
        )
        assert torch.isfinite(l_tm), f"Non-finite L_tool_menu at step {step}"
        (1.0 * l_tm).backward()

        # 3) Level-2 Embedded Menu + Typed/Nested + Post-</think>
        l_pm, l_vg, _ = compute_level2_losses_14a(
            model, pools, tok, pad_id, eos_id, py_rng, device,
            open_brace_ids=open_brace_ids, comma_sep_ids=comma_sep_ids, close_brace_ids=close_brace_ids,
            batch_size=args.level2_batch, non_done_weight=args.non_done_weight,
            post_think_prob=args.post_think_prob, chunk_size=args.chunk_size,
        )
        assert torch.isfinite(l_pm) and torch.isfinite(l_vg), f"Non-finite L2 loss at step {step}"
        (args.l2_menu_weight * l_pm + args.l2_val_weight * l_vg).backward()

        # 4) 1.0 * L_l2_missing_14c (with decoupled conditional MISSING(k*) key-ID CE)
        l_ms, _ = compute_l2_missing_loss_14c(
            model, pools, tok, pad_id, py_rng, device,
            missing_margin_weight=args.missing_margin_weight,
            missing_margin_target=args.missing_margin_target,
            cond_key_ce_weight=args.cond_key_ce_weight, augment=True,
        )
        assert torch.isfinite(l_ms), f"Non-finite L_l2_missing_14c at step {step}"
        (args.l2_missing_weight * l_ms).backward()

        # 5) Boosted L_steer_reinj + L_steer_menu
        l_sr = compute_steer_reinj_loss_14a(
            model, pools, tok, pad_id, eos_id, py_rng, device, cued_prob=args.cued_reinj_prob, chunk_size=args.chunk_size
        )
        assert torch.isfinite(l_sr), f"Non-finite L_steer_reinj at step {step}"
        (args.steer_reinj_weight * l_sr).backward()

        l_sm = compute_steer_menu_loss_14a(model, pools, tok, pad_id, py_rng, device)
        assert torch.isfinite(l_sm), f"Non-finite L_steer_menu at step {step}"
        (args.steer_menu_weight * l_sm).backward()

        # 6) 4-Step Rotating Resident DeltaNet Multi-Turn Schedule
        rot = step % 4
        if rot == 0:
            l_smt_tok, l_smt_null, _ = compute_steer_multiturn_loss_14b(
                model, pools, tok, pad_id, eos_id, sep_ids, py_rng, device,
                eos_hinge_weight=args.steer_eos_hinge_weight, chunk_size=args.chunk_size,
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
            l_2h, _ = compute_tool_2hop_mt_loss_14b(
                model, pools, tok, pad_id, eos_id, open_brace_ids, comma_sep_ids, close_brace_ids,
                py_rng, device, batch_size=args.tool_2hop_batch, ans_weight=args.tool_2hop_ans_weight,
                hop2_ce_weight=args.hop2_ce_weight, chunk_size=args.chunk_size,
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
                f"step {step:>4}/{args.steps}  M={menu_m:>2}(u={n_uniq:>3})  tok={l_tok_val:.3f}(kl={kl_ct_val:.3f},l2w={p1_l2_val:.2f})  "
                f"tm={l_tm.item():.3f}  l2=({l_pm.item():.3f},{l_vg.item():.3f})  miss={l_ms.item():.3f}  sr={l_sr.item():.3f}  sm={l_sm.item():.3f}  "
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
    assert peak_vram <= 8192.0, f"Stage-2 Peak VRAM {peak_vram:.0f} MiB exceeded 8.0 GiB ceiling!"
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
        "architecture_14c": {
            "base_model": args.model,
            "hybrid_layout": "6 x (3 x Gated DeltaNet -> 1 x Gated Attention)",
            "ctx_lora_r": 32, "ctx_lora_alpha": 64.0,
            "opt_lora_r": 8, "opt_lora_alpha": 16.0, "opt_dropout": args.opt_dropout,
            "opt_split_layer": 16,
            "opt_bi_dim": args.opt_bi_dim, "opt_bi_ffn": args.opt_bi_ffn, "opt_bi_layers": 1,
            "opt_noise_std_unit_rms": args.opt_noise_std,
            "p1_kl_weight": args.p1_kl_weight, "p1_l2_weight": args.p1_l2_weight,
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
