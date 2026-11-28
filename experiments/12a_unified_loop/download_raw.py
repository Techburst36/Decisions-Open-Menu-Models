#!/usr/bin/env python3
"""Download & cache ungated public HuggingFace datasets for Experiment 12a_unified_loop.

Run ONCE with system /usr/bin/python3 (which has datasets/huggingface_hub/pyarrow):
  /usr/bin/python3 experiments/12a_unified_loop/download_raw.py

All subsequent processing, split construction, tokenization, training, and evaluation
run 100% offline from experiments/12a_unified_loop/data/.
"""
import json
import time
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / "data" / "raw_hf"


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    revisions = {}
    t0 = time.time()

    # 1) allenai/sciq (train)
    print("[1/5] Fetching allenai/sciq (train) ...")
    sciq_sha = api.dataset_info("allenai/sciq").sha
    sciq_tr = load_dataset("allenai/sciq", split="train")
    sciq_rows = [
        {
            "question": r["question"],
            "correct_answer": r["correct_answer"],
            "support": r.get("support", ""),
        }
        for r in sciq_tr
    ]
    (RAW_DIR / "sciq_train.json").write_text(json.dumps(sciq_rows), encoding="utf-8")
    revisions["allenai/sciq"] = {"sha": sciq_sha, "split": "train", "n_rows": len(sciq_rows)}
    print(f"  saved {len(sciq_rows):,} sciq train rows (sha={sciq_sha[:12]})")

    # 2) openai/gsm8k (train, already locally cached)
    print("[2/5] Exporting openai/gsm8k (main, train) ...")
    gsm_sha = api.dataset_info("openai/gsm8k").sha
    gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    gsm_rows = [{"question": r["question"], "answer": r["answer"]} for r in gsm_tr]
    (RAW_DIR / "gsm8k_train.json").write_text(json.dumps(gsm_rows), encoding="utf-8")
    revisions["openai/gsm8k"] = {"sha": gsm_sha, "config": "main", "split": "train", "n_rows": len(gsm_rows)}
    print(f"  saved {len(gsm_rows):,} gsm8k train rows (sha={gsm_sha[:12]})")

    # 3) Public code train: bigcode/the-stack-smol-xl (ungated: python, javascript, c++)
    print("[3/5] Streaming public code train (bigcode/the-stack-smol-xl: python + javascript + c++) ...")
    code_ds_name = "bigcode/the-stack-smol-xl"
    code_sha = api.dataset_info(code_ds_name).sha
    langs = ("data/python", "data/javascript", "data/c++")

    code_docs = []
    lang_counts = {}
    target_chars_per_lang = 6_000_000  # ~18M chars total (~4.5M Qwen tokens -> plenty for 25% of 2000+3000 steps)
    for lang_dir in langs:
        stream = load_dataset(code_ds_name, data_dir=lang_dir, split="train", streaming=True)
        n_lang = 0
        c_lang = 0
        for row in stream:
            txt = row.get("content", "")
            if not txt or len(txt) < 120 or len(txt) > 25_000:
                continue
            code_docs.append(txt)
            n_lang += 1
            c_lang += len(txt)
            if c_lang >= target_chars_per_lang:
                break
        lang_counts[lang_dir] = {"n_files": n_lang, "chars": c_lang}
        print(f"  {code_ds_name} [{lang_dir}]: {n_lang:,} files ({c_lang/1e6:.2f}M chars)")

    (RAW_DIR / "code_train.txt").write_text("\n\n<|code_sep|>\n\n".join(code_docs), encoding="utf-8")
    revisions[code_ds_name] = {
        "sha": code_sha,
        "langs": lang_counts,
        "total_files": len(code_docs),
        "total_chars": sum(len(s) for s in code_docs),
    }

    # 4) glaiveai/glaive-function-calling-v2 (ungated)
    print("[4/5] Fetching glaiveai/glaive-function-calling-v2 (train) ...")
    gl_sha = api.dataset_info("glaiveai/glaive-function-calling-v2").sha
    gl_ds = load_dataset("glaiveai/glaive-function-calling-v2", split="train")
    gl_path = RAW_DIR / "glaive_v2.jsonl"
    with gl_path.open("w", encoding="utf-8") as f:
        for r in gl_ds:
            f.write(json.dumps({"system": r.get("system", ""), "chat": r.get("chat", "")}) + "\n")
    revisions["glaiveai/glaive-function-calling-v2"] = {
        "sha": gl_sha,
        "split": "train",
        "n_rows": len(gl_ds),
    }
    print(f"  saved {len(gl_ds):,} glaive-v2 rows (sha={gl_sha[:12]})")

    # 5) Helsinki-NLP/opus-100 (en-fr: train slice + full validation + full test)
    print("[5/5] Fetching Helsinki-NLP/opus-100 (en-fr) ...")
    opus_sha = api.dataset_info("Helsinki-NLP/opus-100").sha
    opus_val = load_dataset("Helsinki-NLP/opus-100", "en-fr", split="validation")
    opus_test = load_dataset("Helsinki-NLP/opus-100", "en-fr", split="test")
    opus_tr_stream = load_dataset("Helsinki-NLP/opus-100", "en-fr", split="train", streaming=True)

    def _clean_pair(r):
        tr = r["translation"]
        en = (tr.get("en") or "").strip()
        fr = (tr.get("fr") or "").strip()
        return en, fr

    tr_pairs = []
    for r in opus_tr_stream:
        en, fr = _clean_pair(r)
        if 40 <= len(en) <= 400 and 40 <= len(fr) <= 450:
            tr_pairs.append({"en": en, "fr": fr})
            if len(tr_pairs) >= 40_000:
                break

    val_pairs = [{"en": en, "fr": fr} for r in opus_val for en, fr in [_clean_pair(r)] if en and fr]
    test_pairs = [{"en": en, "fr": fr} for r in opus_test for en, fr in [_clean_pair(r)] if en and fr]
    (RAW_DIR / "opus100_en_fr.json").write_text(
        json.dumps({"train": tr_pairs, "validation": val_pairs, "test": test_pairs}),
        encoding="utf-8",
    )
    revisions["Helsinki-NLP/opus-100"] = {
        "sha": opus_sha,
        "config": "en-fr",
        "train_sampled": len(tr_pairs),
        "validation": len(val_pairs),
        "test": len(test_pairs),
    }
    print(
        f"  saved opus-100 en-fr: train={len(tr_pairs):,}, val={len(val_pairs):,}, test={len(test_pairs):,} (sha={opus_sha[:12]})"
    )

    # Also record exact SHAs of locally cached datasets used in 12a
    revisions["Salesforce/wikitext"] = {
        "sha": "b08601e04326c79dfdd32d625aee71d232d685c3",
        "config": "wikitext-103-raw-v1",
        "source": "experiments/11b_pretrained_s2/data/wikitext103_qwen25.npz",
    }
    revisions["roneneldan/TinyStories"] = {
        "sha": "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64",
        "source": "experiments/01_unified_menu/data/tinystories/raw.txt (excluding OOD-1 val stories)",
    }

    (RAW_DIR / "hf_revisions.json").write_text(json.dumps(revisions, indent=2) + "\n", encoding="utf-8")
    print(f"\nAll raw public datasets downloaded in {time.time() - t0:.1f}s -> {RAW_DIR / 'hf_revisions.json'}")


if __name__ == "__main__":
    main()
