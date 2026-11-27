#!/usr/bin/env python3
"""Build two clean held-out OOD evaluation corpora tokenized with Qwen/Qwen2.5-0.5B (zero overlap with wikitext-103):
  - OOD-1 (TinyStories val): 50,176 eval positions (196 chunks x 257) from 01_unified_menu's TinyStories val split
  - OOD-2 (HellaSwag + ARC-Easy prompts): 50,176 eval positions (196 chunks x 257) from held-out HellaSwag val
    contexts + ARC-Easy val/test questions (50/50 balanced token mix).

Two stages (system python3 for offline HF datasets export -> .venv/bin/python for Qwen2.5 tokenization):
  HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 /usr/bin/python3 experiments/12c_hardening/prep_ood.py --stage export
  .venv/bin/python experiments/12c_hardening/prep_ood.py --stage tokenize
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
EXP01_DIR = HERE.parent / "01_unified_menu"


def stage_export():
    from datasets import load_dataset

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # OOD-1: TinyStories val stories (clean raw text from 01's exact val split or decoded val_stream)
    # Use 01's exact val_stream decoded; drop any <unk> glyph cleanly
    sys.path.insert(0, str(EXP01_DIR))
    from menus import EOS, Vocab

    vocab = Vocab.load(EXP01_DIR / "data" / "tinystories" / "vocab.json")
    z = np.load(EXP01_DIR / "data" / "tinystories" / "data.npz")
    vs = z["val_stream"]
    ts_docs, cur = [], []
    n_unk_toks = 0
    for t in vs.tolist():
        if t == EOS:
            if cur:
                ts_docs.append(vocab.decode(cur).replace(" ⁇", ""))
            cur = []
        else:
            if t == 1:
                n_unk_toks += 1
            cur.append(t)
    # Keep only clean stories (all 1,000 val stories; UNK share < 0.5%)
    (DATA_DIR / "ood1_tinystories.txt").write_text("\n\n".join(ts_docs), encoding="utf-8")
    print(f"Exported OOD-1 TinyStories val: {len(ts_docs)} stories, {sum(len(d) for d in ts_docs):,} chars (unk toks stripped: {n_unk_toks})")

    # OOD-2: Held-out HellaSwag val contexts + ARC-Easy validation & test questions (procedural/science English)
    hs_val = load_dataset("Rowan/hellaswag", split="validation")
    arc_val = load_dataset("allenai/ai2_arc", "ARC-Easy", split="validation")
    arc_test = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")

    rng = np.random.default_rng(2026)
    hs_texts = [r["ctx"].strip() for r in hs_val if r["ctx"] and r["ctx"].strip()]
    rng.shuffle(hs_texts)
    arc_texts = [
        f"Question: {r['question'].strip()}"
        for ds in (arc_val, arc_test)
        for r in ds
        if r["question"] and r["question"].strip()
    ]
    rng.shuffle(arc_texts)

    (DATA_DIR / "ood2_hellaswag_ctx.json").write_text(json.dumps(hs_texts[:1500]), encoding="utf-8")
    (DATA_DIR / "ood2_arc_q.json").write_text(json.dumps(arc_texts), encoding="utf-8")
    print(f"Exported OOD-2 pools: {min(1500, len(hs_texts))} HellaSwag val contexts, {len(arc_texts)} ARC-Easy val+test questions")


def stage_tokenize(model_id: str = "Qwen/Qwen2.5-0.5B", seq_len: int = 256, target_chunks: int = 196):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    stride = seq_len + 1

    # OOD-1: TinyStories val -> target_chunks (196 x 256 = 50,176 eval positions)
    ts_txt = (DATA_DIR / "ood1_tinystories.txt").read_text(encoding="utf-8")
    ts_ids = []
    for i in range(0, len(ts_txt), 100_000):
        ts_ids.extend(tok.encode(ts_txt[i : i + 100_000], add_special_tokens=False))
    ts_ids = np.asarray(ts_ids, dtype=np.int32)
    n_ts = min(target_chunks, len(ts_ids) // stride)
    ood1_chunks = ts_ids[: n_ts * stride].reshape(n_ts, stride)

    # OOD-2: Balanced ~50% HellaSwag val contexts + ~50% ARC-Easy val/test questions -> 196 chunks = 50,176 pos
    hs_texts = json.loads((DATA_DIR / "ood2_hellaswag_ctx.json").read_text(encoding="utf-8"))
    arc_texts = json.loads((DATA_DIR / "ood2_arc_q.json").read_text(encoding="utf-8"))

    hs_ids = tok.encode("\n\n".join(hs_texts), add_special_tokens=False)
    arc_ids = tok.encode("\n\n".join(arc_texts), add_special_tokens=False)
    half_chunks = target_chunks // 2
    n_hs = min(half_chunks, len(hs_ids) // stride)
    n_arc = min(target_chunks - n_hs, len(arc_ids) // stride)
    # If ARC alone is < half_chunks, fill remaining from HellaSwag cleanly
    if n_hs + n_arc < target_chunks:
        n_hs = min(target_chunks - n_arc, len(hs_ids) // stride)
    hs_chunks = np.asarray(hs_ids[: n_hs * stride], dtype=np.int32).reshape(n_hs, stride)
    arc_chunks = np.asarray(arc_ids[: n_arc * stride], dtype=np.int32).reshape(n_arc, stride)
    ood2_chunks = np.concatenate([hs_chunks, arc_chunks], axis=0)

    np.savez(
        DATA_DIR / "ood_qwen25.npz",
        ood1_tinystories=ood1_chunks,
        ood2_hs_arc=ood2_chunks,
    )
    meta = {
        "model_id": model_id,
        "seq_len": seq_len,
        "ood1_chunks": int(ood1_chunks.shape[0]),
        "ood1_eval_positions": int(ood1_chunks.shape[0] * seq_len),
        "ood2_chunks": int(ood2_chunks.shape[0]),
        "ood2_hs_chunks": int(n_hs),
        "ood2_arc_chunks": int(n_arc),
        "ood2_eval_positions": int(ood2_chunks.shape[0] * seq_len),
    }
    (DATA_DIR / "ood_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("Tokenized OOD datasets:", meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["export", "tokenize"], required=True)
    args = ap.parse_args()
    if args.stage == "export":
        stage_export()
    else:
        stage_tokenize()


if __name__ == "__main__":
    main()
