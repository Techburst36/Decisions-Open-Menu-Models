#!/usr/bin/env python3
"""Prepare exact 12a_unified_loop 4-domain train & 3-corpus eval splits tokenized with SmolLM3-3B-Base.

Zero eval overlap asserted (identical split boundaries to 11b, 12c, and 12a_unified_loop):
  Train (seq=256, stride=257):
    - wt103_chunks (wt103_train.txt)
    - ts_chunks (TinyStories train, strictly excluding OOD-1 & 600 reserved steering-eval stories)
    - code_chunks (the-stack-smol-xl code_train.txt)
    - math_sci_chunks (gsm8k_train.json + sciq_train.json)
  Eval (seq=256, stride=257):
    - wt103_val (wt103_val.txt)
    - ood1_tinystories (ood1_tinystories.txt, 196 chunks)
    - ood2_hs_arc (ood2_hellaswag_ctx.json + ood2_arc_q.json, 196 balanced chunks)

Usage:
  .venv/bin/python experiments/12e_hardening/h3_prep_smollm3.py
"""
import json
import re
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EXP01_TS = REPO_ROOT / "experiments" / "01_unified_menu" / "data" / "tinystories" / "raw.txt"
EXP11B_DATA = REPO_ROOT / "experiments" / "11b_pretrained_s2" / "data"
EXP12C_DATA = REPO_ROOT / "experiments" / "12c_hardening" / "data"
EXP12A_RAW = REPO_ROOT / "experiments" / "12a_unified_loop" / "data" / "raw_hf"
OUT_DIR = HERE / "data"

MODEL_ID = "HuggingFaceTB/SmolLM3-3B-Base"


def tokenize_blocks(tok, text: str, block_chars: int = 200_000) -> np.ndarray:
    ids = []
    for i in range(0, len(text), block_chars):
        ids.extend(tok.encode(text[i : i + block_chars], add_special_tokens=False))
    return np.asarray(ids, dtype=np.int32)


def make_chunks(ids: np.ndarray, stride: int = 257, max_chunks: int | None = None) -> np.ndarray:
    n = len(ids) // stride
    if max_chunks is not None:
        n = min(n, max_chunks)
    return ids[: n * stride].reshape(n, stride)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    seq_len = 256
    stride = seq_len + 1
    print(f"Loaded tokenizer {MODEL_ID}: vocab_size={len(tok)}, eos_id={tok.eos_token_id}")

    # 1) WikiText-103 train & val
    wt_train_txt = (EXP11B_DATA / "wt103_train.txt").read_text(encoding="utf-8")
    wt_val_txt = (EXP11B_DATA / "wt103_val.txt").read_text(encoding="utf-8")
    wt103_chunks = make_chunks(tokenize_blocks(tok, wt_train_txt), stride)
    wt103_val = make_chunks(tokenize_blocks(tok, wt_val_txt), stride)
    print(f"  WT103 train={wt103_chunks.shape}, val={wt103_val.shape} ({time.time() - t0:.1f}s)")

    # 2) TinyStories train (EXACT 12a split boundaries & zero-overlap assertions) + OOD-1 val
    ood1_txt = (EXP12C_DATA / "ood1_tinystories.txt").read_text(encoding="utf-8")
    ood1_stories = [s.strip() for s in ood1_txt.split("\n\n") if s.strip()]
    ood1_sigs = {re.sub(r"\s+", " ", s)[:80].lower() for s in ood1_stories}
    assert len(ood1_sigs) >= 900

    ts_raw = EXP01_TS.read_text(encoding="utf-8")
    all_ts = [s.strip() for s in ts_raw.split("<|endoftext|>") if len(s.strip()) >= 200]
    clean_ts = []
    n_excl = 0
    for s in all_ts:
        if re.sub(r"\s+", " ", s)[:80].lower() in ood1_sigs:
            n_excl += 1
            continue
        clean_ts.append(s)

    rng_ts = np.random.default_rng(2026)
    perm_ts = rng_ts.permutation(len(clean_ts))
    ts_steer_eval = [clean_ts[i] for i in perm_ts[:600]]
    ts_train_stories = [clean_ts[i] for i in perm_ts[600:]]

    sig_eval = {re.sub(r"\s+", " ", s)[:80].lower() for s in ts_steer_eval}
    ts_train_stories = [s for s in ts_train_stories if re.sub(r"\s+", " ", s)[:80].lower() not in sig_eval]
    sig_train_chk = {re.sub(r"\s+", " ", s)[:80].lower() for s in ts_train_stories[:40_000]}
    assert len(ood1_sigs & sig_train_chk) == 0, "TinyStories train overlaps OOD-1!"
    assert len(sig_eval & sig_train_chk) == 0, "TinyStories train overlaps steer_eval!"

    ts_join, tot_c = [], 0
    for s in ts_train_stories:
        ts_join.append(s)
        tot_c += len(s)
        if tot_c >= 25_000_000:
            break
    ts_chunks = make_chunks(tokenize_blocks(tok, "\n\n".join(ts_join)), stride)
    ood1_tinystories = make_chunks(tokenize_blocks(tok, ood1_txt, block_chars=100_000), stride, max_chunks=196)
    print(f"  TinyStories train={ts_chunks.shape} (excl_ood1={n_excl}), OOD1 val={ood1_tinystories.shape} ({time.time() - t0:.1f}s)")

    # 3) Code train
    code_txt = (EXP12A_RAW / "code_train.txt").read_text(encoding="utf-8")
    code_docs = [d.strip() for d in code_txt.split("\n\n<|code_sep|>\n\n") if d.strip()]
    np.random.default_rng(2026).shuffle(code_docs)
    code_chunks = make_chunks(tokenize_blocks(tok, "\n\n".join(code_docs)), stride)
    print(f"  Code train={code_chunks.shape} ({time.time() - t0:.1f}s)")

    # 4) Math/Science train
    gsm_rows = json.loads((EXP12A_RAW / "gsm8k_train.json").read_text(encoding="utf-8"))
    sciq_rows = json.loads((EXP12A_RAW / "sciq_train.json").read_text(encoding="utf-8"))
    ms_docs = [f"Question: {r['question'].strip()}\nAnswer: {r['answer'].strip()}" for r in gsm_rows]
    for r in sciq_rows:
        sup = (r.get("support") or "").strip()
        if sup:
            ms_docs.append(f"Context: {sup}\nQuestion: {r['question'].strip()}\nAnswer: {r['correct_answer'].strip()}")
        else:
            ms_docs.append(f"Question: {r['question'].strip()}\nAnswer: {r['correct_answer'].strip()}")
    np.random.default_rng(2026).shuffle(ms_docs)
    math_sci_chunks = make_chunks(tokenize_blocks(tok, "\n\n".join(ms_docs)), stride)
    print(f"  Math/Sci train={math_sci_chunks.shape} ({time.time() - t0:.1f}s)")

    # 5) OOD-2 HellaSwag + ARC-Easy val/test (196 balanced chunks)
    hs_texts = json.loads((EXP12C_DATA / "ood2_hellaswag_ctx.json").read_text(encoding="utf-8"))
    arc_texts = json.loads((EXP12C_DATA / "ood2_arc_q.json").read_text(encoding="utf-8"))
    hs_ids = np.asarray(tok.encode("\n\n".join(hs_texts), add_special_tokens=False), dtype=np.int32)
    arc_ids = np.asarray(tok.encode("\n\n".join(arc_texts), add_special_tokens=False), dtype=np.int32)
    target_chunks = 196
    n_hs = min(target_chunks // 2, len(hs_ids) // stride)
    n_arc = min(target_chunks - n_hs, len(arc_ids) // stride)
    if n_hs + n_arc < target_chunks:
        n_hs = min(target_chunks - n_arc, len(hs_ids) // stride)
    ood2_hs_arc = np.concatenate([make_chunks(hs_ids, stride, n_hs), make_chunks(arc_ids, stride, n_arc)], axis=0)
    print(f"  OOD2 HS+ARC val={ood2_hs_arc.shape} (hs={n_hs}, arc={n_arc}) ({time.time() - t0:.1f}s)")

    out_npz = OUT_DIR / "smollm3_data.npz"
    np.savez(
        out_npz,
        wt103_chunks=wt103_chunks,
        ts_chunks=ts_chunks,
        code_chunks=code_chunks,
        math_sci_chunks=math_sci_chunks,
        wt103_val=wt103_val,
        ood1_tinystories=ood1_tinystories,
        ood2_hs_arc=ood2_hs_arc,
    )
    meta = {
        "model_id": MODEL_ID,
        "seq_len": seq_len,
        "vocab_size": len(tok),
        "eos_id": int(tok.eos_token_id),
        "wt103_chunks": int(wt103_chunks.shape[0]),
        "ts_chunks": int(ts_chunks.shape[0]),
        "ts_excluded_ood1": int(n_excl),
        "code_chunks": int(code_chunks.shape[0]),
        "math_sci_chunks": int(math_sci_chunks.shape[0]),
        "wt103_val_chunks": int(wt103_val.shape[0]),
        "ood1_val_chunks": int(ood1_tinystories.shape[0]),
        "ood2_val_chunks": int(ood2_hs_arc.shape[0]),
        "ood2_hs_chunks": int(n_hs),
        "ood2_arc_chunks": int(n_arc),
        "seconds": round(time.time() - t0, 1),
    }
    (OUT_DIR / "smollm3_data_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_npz} cleanly in {meta['seconds']}s.")


if __name__ == "__main__":
    main()
