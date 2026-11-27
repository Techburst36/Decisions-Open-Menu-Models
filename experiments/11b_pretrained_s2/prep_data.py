#!/usr/bin/env python3
"""Prepare offline public datasets for Experiment 11b (Qwen2.5-0.5B):
  1. Salesforce/wikitext (wikitext-103-raw-v1): train (~25M tokens) + full validation split
  2. Rowan/hellaswag (validation): 500 fixed deterministic 4-way examples (seed=2026)
  3. allenai/ai2_arc (ARC-Easy, test): 500 fixed deterministic 4-way examples (seed=2026)

Two stages so it works with system python3 (has pyarrow/datasets) + .venv/bin/python (has transformers/torch):
  Stage 1 (/usr/bin/python3):   python3 prep_data.py --stage export
  Stage 2 (.venv/bin/python):   .venv/bin/python prep_data.py --stage tokenize
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"


def stage_export(max_train_chars: int = 120_000_000):
    """Export offline HF datasets to plain text / JSON using system datasets/pyarrow."""
    from datasets import load_dataset

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1) wikitext-103-raw-v1 (offline from local HF cache)
    wt_train = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    wt_val = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")

    train_lines = []
    tot_chars = 0
    for row in wt_train:
        txt = row["text"]
        if not txt or not txt.strip():
            continue
        train_lines.append(txt)
        tot_chars += len(txt)
        if tot_chars >= max_train_chars:
            break
    (DATA_DIR / "wt103_train.txt").write_text("".join(train_lines), encoding="utf-8")

    val_lines = [row["text"] for row in wt_val if row["text"] and row["text"].strip()]
    (DATA_DIR / "wt103_val.txt").write_text("".join(val_lines), encoding="utf-8")
    print(
        f"Exported wikitext-103: train {len(train_lines):,} lines ({tot_chars/1e6:.1f}M chars), "
        f"val {len(val_lines):,} lines ({sum(len(s) for s in val_lines)/1e6:.2f}M chars)"
    )

    # 2) HellaSwag validation: 500 fixed deterministic examples (seed=2026)
    hs_val = load_dataset("Rowan/hellaswag", split="validation")
    valid_hs = [
        r for r in hs_val
        if len(r["endings"]) == 4 and str(r["label"]) in ("0", "1", "2", "3") and r["ctx"].strip()
    ]
    rng = np.random.default_rng(2026)
    sel_hs = rng.choice(len(valid_hs), size=500, replace=False)
    hs_out = []
    for idx in sel_hs.tolist():
        r = valid_hs[idx]
        hs_out.append({
            "ind": int(r["ind"]),
            "activity_label": r["activity_label"],
            "ctx": r["ctx"].strip(),
            "endings": [e.strip() for e in r["endings"]],
            "label": int(r["label"]),
        })
    (DATA_DIR / "hellaswag_500.json").write_text(json.dumps(hs_out, indent=2), encoding="utf-8")
    print(f"Exported HellaSwag val: 500 / {len(valid_hs):,} valid 4-way items")

    # 3) ARC-Easy test: 500 fixed deterministic 4-way examples (seed=2026)
    arc_test = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    valid_arc = []
    for r in arc_test:
        labels = r["choices"]["label"]
        texts = r["choices"]["text"]
        ak = str(r["answerKey"]).strip()
        if len(texts) == 4 and ak in labels:
            valid_arc.append({
                "id": r["id"],
                "question": r["question"].strip(),
                "choices": [t.strip() for t in texts],
                "label": int(labels.index(ak)),
            })
    rng_arc = np.random.default_rng(2026)
    sel_arc = rng_arc.choice(len(valid_arc), size=500, replace=False)
    arc_out = [valid_arc[idx] for idx in sel_arc.tolist()]
    (DATA_DIR / "arc_easy_500.json").write_text(json.dumps(arc_out, indent=2), encoding="utf-8")
    print(f"Exported ARC-Easy test: 500 / {len(valid_arc):,} valid 4-way items ({time.time() - t0:.1f}s)")


def stage_tokenize(model_id: str = "Qwen/Qwen2.5-0.5B", seq_len: int = 256):
    """Tokenize wikitext-103 train & val into non-overlapping (seq_len + 1) int32 chunks."""
    from transformers import AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)

    def encode_in_blocks(text: str, block_chars: int = 200_000) -> np.ndarray:
        ids = []
        for i in range(0, len(text), block_chars):
            ids.extend(tok.encode(text[i : i + block_chars], add_special_tokens=False))
        return np.asarray(ids, dtype=np.int32)

    train_txt = (DATA_DIR / "wt103_train.txt").read_text(encoding="utf-8")
    val_txt = (DATA_DIR / "wt103_val.txt").read_text(encoding="utf-8")

    train_ids = encode_in_blocks(train_txt)
    val_ids = encode_in_blocks(val_txt)

    stride = seq_len + 1
    n_tr = len(train_ids) // stride
    n_va = len(val_ids) // stride
    train_chunks = train_ids[: n_tr * stride].reshape(n_tr, stride)
    val_chunks = val_ids[: n_va * stride].reshape(n_va, stride)

    # Extract 20 clean wikitext-103 val prompts (non-heading prose paragraphs >= 40 tokens) for Metric 5
    val_paras = [
        p.strip() for p in val_txt.splitlines()
        if p.strip() and not p.strip().startswith("=") and len(p.strip()) >= 160
    ]
    rng = np.random.default_rng(2026)
    sel_p = rng.choice(len(val_paras), size=20, replace=False)
    prompts_20 = []
    for idx in sel_p.tolist():
        pids = tok.encode(val_paras[idx], add_special_tokens=False)[:32]
        prompts_20.append({"text": tok.decode(pids), "token_ids": pids})
    (DATA_DIR / "wt103_val_prompts_20.json").write_text(json.dumps(prompts_20, indent=2), encoding="utf-8")

    np.savez(
        DATA_DIR / "wikitext103_qwen25.npz",
        train_chunks=train_chunks,
        val_chunks=val_chunks,
    )
    meta = {
        "model_id": model_id,
        "seq_len": seq_len,
        "train_tokens": int(train_chunks.size),
        "train_chunks": int(n_tr),
        "val_tokens": int(val_chunks.size),
        "val_eval_positions": int(n_va * seq_len),
        "val_chunks": int(n_va),
        "vocab_size_model": 151936,
        "vocab_size_tok": len(tok),
        "eos_token_id": int(tok.eos_token_id),
    }
    (DATA_DIR / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Tokenized wikitext-103 in {time.time() - t0:.1f}s: {meta}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["export", "tokenize"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--max-train-chars", type=int, default=120_000_000)
    args = ap.parse_args()
    if args.stage == "export":
        stage_export(args.max_train_chars)
    else:
        stage_tokenize(args.model, args.seq)


if __name__ == "__main__":
    main()
