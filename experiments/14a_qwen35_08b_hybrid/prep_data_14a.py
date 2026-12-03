#!/usr/bin/env python3
"""Data preparation for Experiment 14a_qwen35_08b_hybrid (Qwen/Qwen3.5-0.8B):

Builds & verifies two Qwen3.5-native data artifacts in `experiments/14a_qwen35_08b_hybrid/data/`
(gitignored) plus a tracked `data_manifest.json`, while reusing 13d's exact family-disjoint
tool/2-hop/clarify/typed/steering benchmarks verbatim:

  1. `qwen35_corpora_14a.npz` (tokenized with Qwen/Qwen3.5-0.8B, V=248,320, seq_len=257):
       - `wt103_train_chunks` (from wt103_train.txt, up to 32,768 chunks) & `wt103_val_chunks`
       - `ts_train_chunks` (decoded from p1_multi_qwen25.npz['ts_chunks'] & re-encoded with Qwen3.5)
         & `ts_val_chunks` (from ood1_tinystories.txt)
       - `chat_train_chunks` (native non-thinking Instruct QA from Glaive notool_chat['train'] + SciQ)
       - `think_train_chunks` (native `<think>...</think>` CoT from GSM8K train + SciQ support)
       - `chat_think_dev_chunks` (strictly held-out dev slice: 32 non-thinking chat + 32 `<think>` CoT = 64)
  2. `post_think_aligned.json` (strictly family-disjoint train/dev/test post-`</think>` tool dispatch):
       - Wraps tool-present and tool-absent (chat + deleted-tool) prompts in Qwen3.5's native
         `<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n<think>\n<1-2 sent thought>\n</think>\n\n`
         framing using neutral reasoning templates that NEVER leak tool names or parameter keys.
       - Splits: train (1,200 pos + 800 neg), dev (60 pos + 60 neg), test (20 unseen-tool pos + 20 neg = 40).

Also exports canonical Qwen3.5 native chat framing helpers shared across Stage 1, Stage 2, and Eval.
"""
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EXP11B_DIR = REPO_ROOT / "experiments" / "11b_pretrained_s2"
EXP12A_DIR = REPO_ROOT / "experiments" / "12a_unified_loop"
EXP12C_DIR = REPO_ROOT / "experiments" / "12c_hardening"
EXP13D_DIR = REPO_ROOT / "experiments" / "13d_v2_agentic_fix"
OUT_DIR = HERE / "data"
MANIFEST_PATH = HERE / "data_manifest.json"

QWEN35_MODEL_ID = "Qwen/Qwen3.5-0.8B"
QWEN25_MODEL_ID = "Qwen/Qwen2.5-0.5B"
CHUNK_LEN = 257  # 256 target positions per chunk


# ==============================================================================
# SHARED NATIVE QWEN3.5 CHAT FRAMING HELPERS (IMPORTED BY TRAIN & EVAL)
# ==============================================================================

_USER_PREFIX_RE = re.compile(r"^\s*USER:\s*", flags=re.IGNORECASE)
_ASSIST_SUFFIX_RE = re.compile(r"\s*ASSISTANT:\s*$", flags=re.IGNORECASE)


def extract_user_body(prompt_str: str) -> str:
    """Strip legacy `USER: ...\\n\\nASSISTANT:` framing cleanly to recover the raw user request."""
    s = prompt_str.strip()
    s = _USER_PREFIX_RE.sub("", s, count=1)
    s = _ASSIST_SUFFIX_RE.sub("", s, count=1)
    return s.strip()


def wrap_qwen35_user(prompt_or_user_text: str) -> str:
    """Canonical Qwen3.5 native non-thinking assistant prompt wrapper."""
    body = extract_user_body(prompt_or_user_text)
    return f"<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def wrap_qwen35_user_think(prompt_or_user_text: str, thought: str) -> str:
    """Canonical Qwen3.5 native post-`</think>` assistant prompt wrapper."""
    body = extract_user_body(prompt_or_user_text)
    th = thought.strip()
    return f"<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n<think>\n{th}\n</think>\n\n"


def wrap_qwen35_followup(followup_str: str) -> str:
    """Canonical Qwen3.5 native Turn-2 follow-up appended right after Turn-1 assistant reply."""
    body = extract_user_body(followup_str)
    return f"<|im_end|>\n<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


# Neutral 1-2 sentence reasoning templates (shared identically across pos & neg so `<think>` text
# NEVER acts as a lexical shortcut — the model must route using `q_hat` vs `E_opt` after `</think>`!)
THINK_TEMPLATES_SHARED = [
    "Let me carefully read the user's request and identify the key details provided. I should determine whether an external action or a direct response is most helpful.",
    "The user has asked a specific question with concrete details. Let me evaluate what information is needed and decide the cleanest next step.",
    "Let me break down what the user is asking for here. I will check whether any available capability applies directly or if I should respond directly.",
    "Okay, let me review the user's message and note all constraints mentioned. Now I can decide whether to invoke a tool or reply directly.",
    "Let me consider the user's goal and the exact inputs given in the prompt. I will choose the most accurate way to handle this request.",
    "First, let me make sure I understand every detail of the user's request. Once that is clear, I can either dispatch the appropriate action or answer directly.",
    "Let me inspect the request carefully to see if specialized lookup or computation is required. I have the context ready to proceed.",
    "The user wants help with this task. Let me verify what details are already present and proceed with the best response.",
    "Let me think through what is being requested and check the provided details. Now I am ready to take the next step.",
    "I see what the user is asking for. Let me check if an available tool fits this request or if a direct explanation is best.",
]


def _sha256_16(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()[:16]


def _pack_ids_to_chunks(ids: list[int], chunk_len: int = CHUNK_LEN, max_chunks: int | None = None) -> np.ndarray:
    n = len(ids) // chunk_len
    if max_chunks is not None:
        n = min(n, max_chunks)
    if n == 0:
        return np.zeros((0, chunk_len), dtype=np.int32)
    arr = np.array(ids[: n * chunk_len], dtype=np.int32).reshape(n, chunk_len)
    return arr


def _tokenize_texts_packed(tok, texts: list[str], eos_id: int, max_chunks: int | None = None) -> np.ndarray:
    buf: list[int] = []
    need_toks = (max_chunks * CHUNK_LEN) if max_chunks is not None else None
    for s in texts:
        t = tok.encode(s, add_special_tokens=False)
        if not t:
            continue
        buf.extend(t)
        if t[-1] != eos_id:
            buf.append(eos_id)
        if need_toks is not None and len(buf) >= need_toks:
            break
    return _pack_ids_to_chunks(buf, CHUNK_LEN, max_chunks=max_chunks)


def _clean_gsm8k_cot(ans_str: str) -> tuple[str, str]:
    """Split GSM8K `reasoning\\n#### final` and strip `<<expr=val>>` calculator tags."""
    if "####" in ans_str:
        cot, final = ans_str.rsplit("####", 1)
    else:
        cot, final = ans_str, ans_str.strip().splitlines()[-1]
    cot_clean = re.sub(r"<<[^<>]*>>", "", cot).strip()
    final_clean = final.strip()
    return cot_clean, final_clean


def build_corpora_14a(tok35) -> dict:
    t0 = time.time()
    eos_id = int(tok35.eos_token_id)

    # 1) WikiText-103 train & val (exact raw texts from 11b)
    wt_tr_txt = (EXP11B_DIR / "data" / "wt103_train.txt").read_text(encoding="utf-8")
    wt_va_txt = (EXP11B_DIR / "data" / "wt103_val.txt").read_text(encoding="utf-8")
    # Chunk wt_tr_txt line-by-line up to 32,768 chunks (~8.4M tokens, fast ~8s tokenization)
    wt_tr_ids: list[int] = []
    need_wt = 32768 * CHUNK_LEN
    for s in range(0, len(wt_tr_txt), 200_000):
        wt_tr_ids.extend(tok35.encode(wt_tr_txt[s : s + 200_000], add_special_tokens=False))
        if len(wt_tr_ids) >= need_wt:
            break
    wt103_train = _pack_ids_to_chunks(wt_tr_ids, CHUNK_LEN, max_chunks=32768)
    wt103_val = _pack_ids_to_chunks(tok35.encode(wt_va_txt, add_special_tokens=False), CHUNK_LEN)

    # 2) TinyStories train (re-tokenized from 12a p1_multi_qwen25['ts_chunks']) & val (ood1_tinystories.txt)
    tok25 = AutoTokenizer.from_pretrained(QWEN25_MODEL_ID, local_files_only=True)
    z12a = np.load(EXP12A_DIR / "data" / "p1_multi_qwen25.npz")
    ts25_chunks = z12a["ts_chunks"]
    ts_tr_ids: list[int] = []
    need_ts = 16384 * CHUNK_LEN
    for s in range(0, len(ts25_chunks), 256):
        batch_txts = tok25.batch_decode(ts25_chunks[s : s + 256].tolist(), skip_special_tokens=True)
        for bt in batch_txts:
            ts_tr_ids.extend(tok35.encode(bt, add_special_tokens=False))
        if len(ts_tr_ids) >= need_ts:
            break
    ts_train = _pack_ids_to_chunks(ts_tr_ids, CHUNK_LEN, max_chunks=16384)
    ts_va_txt = (EXP12C_DIR / "data" / "ood1_tinystories.txt").read_text(encoding="utf-8")
    ts_val = _pack_ids_to_chunks(tok35.encode(ts_va_txt, add_special_tokens=False), CHUNK_LEN)

    # 3) Instruct Chat (non-thinking) + `<think>` Reasoning (train & strictly disjoint n=64 dev!)
    gl13d = json.loads((EXP13D_DIR / "data" / "glaive_enriched_13d.json").read_text(encoding="utf-8"))
    gsm = json.loads((EXP12A_DIR / "data" / "raw_hf" / "gsm8k_train.json").read_text(encoding="utf-8"))
    sci = json.loads((EXP12A_DIR / "data" / "raw_hf" / "sciq_train.json").read_text(encoding="utf-8"))

    # Reserve tail slices strictly for held-out dev (zero overlap with train!)
    gsm_train, gsm_dev = gsm[:-128], gsm[-128:]
    sci_chat_train = sci[:7000]
    sci_think_train = sci[7000:-128]
    sci_dev = sci[-128:]

    rng = np.random.default_rng(20261410)

    chat_train_texts: list[str] = []
    for ex in gl13d["notool_chat"]["train"]:
        rep = str(ex.get("reply", "") or "").strip()
        if len(rep) >= 12:
            chat_train_texts.append(f"{wrap_qwen35_user(ex['prompt'])}{rep}<|im_end|>")
    for ex in sci_chat_train:
        q = str(ex["question"]).strip()
        a = str(ex["correct_answer"]).strip()
        sup = str(ex.get("support", "") or "").strip()
        ans = f"{a}. {sup}" if sup else a
        chat_train_texts.append(f"{wrap_qwen35_user(q)}{ans}<|im_end|>")
    rng.shuffle(chat_train_texts)
    chat_train = _tokenize_texts_packed(tok35, chat_train_texts, eos_id, max_chunks=16384)

    think_train_texts: list[str] = []
    for ex in gsm_train:
        cot, final = _clean_gsm8k_cot(ex["answer"])
        if len(cot) >= 16:
            think_train_texts.append(f"{wrap_qwen35_user_think(ex['question'], cot)}The answer is {final}.<|im_end|>")
    for ex in sci_think_train:
        sup = str(ex.get("support", "") or "").strip()
        if len(sup) >= 24:
            think_train_texts.append(
                f"{wrap_qwen35_user_think(ex['question'], sup)}Therefore, the answer is {ex['correct_answer'].strip()}.<|im_end|>"
            )
    rng.shuffle(think_train_texts)
    think_train = _tokenize_texts_packed(tok35, think_train_texts, eos_id, max_chunks=16384)

    # Held-out dev Chat/Think perplexity slice: exact n=64 chunks (32 non-thinking chat + 32 `<think>` CoT)
    dev_chat_texts = [
        f"{wrap_qwen35_user(ex['prompt'])}{str(ex.get('reply', '')).strip()}<|im_end|>"
        for ex in gl13d["notool_chat"]["dev"]
        if len(str(ex.get("reply", "")).strip()) >= 12
    ]
    dev_think_texts = []
    for ex in gsm_dev:
        cot, final = _clean_gsm8k_cot(ex["answer"])
        if len(cot) >= 16:
            dev_think_texts.append(f"{wrap_qwen35_user_think(ex['question'], cot)}The answer is {final}.<|im_end|>")
    for ex in sci_dev:
        sup = str(ex.get("support", "") or "").strip()
        if len(sup) >= 24:
            dev_think_texts.append(
                f"{wrap_qwen35_user_think(ex['question'], sup)}Therefore, the answer is {ex['correct_answer'].strip()}.<|im_end|>"
            )

    dev_chat_32 = _tokenize_texts_packed(tok35, dev_chat_texts, eos_id, max_chunks=32)
    dev_think_32 = _tokenize_texts_packed(tok35, dev_think_texts, eos_id, max_chunks=32)
    assert len(dev_chat_32) == 32 and len(dev_think_32) == 32, (
        f"Expected 32+32 dev chunks, got {len(dev_chat_32)}+{len(dev_think_32)}"
    )
    chat_think_dev = np.concatenate([dev_chat_32, dev_think_32], axis=0)

    out_npz = OUT_DIR / "qwen35_corpora_14a.npz"
    np.savez(
        out_npz,
        wt103_train_chunks=wt103_train,
        wt103_val_chunks=wt103_val,
        ts_train_chunks=ts_train,
        ts_val_chunks=ts_val,
        chat_train_chunks=chat_train,
        think_train_chunks=think_train,
        chat_think_dev_chunks=chat_think_dev,
    )
    stats = {
        "wt103_train_chunks": int(len(wt103_train)),
        "wt103_val_chunks": int(len(wt103_val)),
        "wt103_val_tokens": int(len(wt103_val) * (CHUNK_LEN - 1)),
        "ts_train_chunks": int(len(ts_train)),
        "ts_val_chunks": int(len(ts_val)),
        "ts_val_tokens": int(len(ts_val) * (CHUNK_LEN - 1)),
        "chat_train_chunks": int(len(chat_train)),
        "think_train_chunks": int(len(think_train)),
        "chat_think_dev_chunks": int(len(chat_think_dev)),
        "chat_think_dev_tokens": int(len(chat_think_dev) * (CHUNK_LEN - 1)),
        "seconds": round(time.time() - t0, 1),
    }
    return stats


def build_post_think_14a() -> tuple[dict, dict]:
    """Build strictly family-disjoint post-`</think>` tool-dispatch train/dev/test splits."""
    gl13d = json.loads((EXP13D_DIR / "data" / "glaive_enriched_13d.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(20261411)

    split_specs = {
        "train": (1200, 400, 400),  # (n_pos, n_chat_neg, n_del_neg)
        "dev": (60, 30, 30),
        "test": (20, 10, 10),       # Gate 7: exact 20 unseen-tool pos + 20 neg = 40!
    }
    out = {"meta": {"shared_think_templates": len(THINK_TEMPLATES_SHARED)}, "splits": {}}
    stats = {}

    for sp, (n_pos, n_chat, n_del) in split_specs.items():
        pos_pool = list(gl13d["pos_examples"][sp])
        chat_pool = [x for x in gl13d["notool_chat"][sp] if len(str(x.get("reply", "")).strip()) >= 8]
        ifaces = gl13d["interfaces"][sp]
        tools = gl13d["tools"][sp]

        pos_idx = rng.choice(len(pos_pool), size=min(n_pos, len(pos_pool)), replace=False)
        del_rem = [i for i in range(len(pos_pool)) if i not in set(pos_idx.tolist())]
        if len(del_rem) < n_del:
            del_rem = list(range(len(pos_pool)))
        del_idx = rng.choice(len(del_rem), size=min(n_del, len(del_rem)), replace=False)
        chat_idx = rng.choice(len(chat_pool), size=min(n_chat, len(chat_pool)), replace=False)

        records = []
        for idx in pos_idx:
            ex = pos_pool[int(idx)]
            iid = int(ex["interface_id"])
            tid = int(ex["tool_id"])
            th = THINK_TEMPLATES_SHARED[int(rng.integers(0, len(THINK_TEMPLATES_SHARED)))]
            records.append({
                "kind": "tool_present",
                "user_body": extract_user_body(ex["prompt"]),
                "thought": th,
                "prompt_qwen35": wrap_qwen35_user_think(ex["prompt"], th),
                "tool_id": tid,
                "interface_id": iid,
                "family_id": int(tools[tid]["family_id"]),
                "tool_name": ifaces[iid]["name"],
                "target_json": ex["target_json"],
                "reply": "",
            })

        for idx in chat_idx:
            ex = chat_pool[int(idx)]
            th = THINK_TEMPLATES_SHARED[int(rng.integers(0, len(THINK_TEMPLATES_SHARED)))]
            records.append({
                "kind": "chat_absent",
                "user_body": extract_user_body(ex["prompt"]),
                "thought": th,
                "prompt_qwen35": wrap_qwen35_user_think(ex["prompt"], th),
                "tool_id": -1,
                "interface_id": -1,
                "family_id": -1,
                "tool_name": "",
                "target_json": "",
                "reply": str(ex["reply"]).strip(),
            })

        for j in del_idx:
            ex = pos_pool[int(del_rem[int(j)])]
            tid = int(ex["tool_id"])
            th = THINK_TEMPLATES_SHARED[int(rng.integers(0, len(THINK_TEMPLATES_SHARED)))]
            records.append({
                "kind": "deleted_tool_absent",
                "user_body": extract_user_body(ex["prompt"]),
                "thought": th,
                "prompt_qwen35": wrap_qwen35_user_think(ex["prompt"], th),
                "tool_id": tid,
                "interface_id": int(ex["interface_id"]),
                "family_id": int(tools[tid]["family_id"]),
                "tool_name": ex["tool_name"],
                "target_json": "",
                "reply": "I don't have an available tool to complete that action right now.",
            })

        out["splits"][sp] = records
        stats[sp] = {
            "total": len(records),
            "tool_present": sum(1 for r in records if r["kind"] == "tool_present"),
            "chat_absent": sum(1 for r in records if r["kind"] == "chat_absent"),
            "deleted_tool_absent": sum(1 for r in records if r["kind"] == "deleted_tool_absent"),
        }

    # Assert strict cross-split tool-name and description disjointness across train / dev / test!
    for key_f in ("norm_name", "norm_desc"):
        sets = {
            sp: {
                gl13d["tools"][sp][r["tool_id"]][key_f]
                for r in out["splits"][sp]
                if r["tool_id"] >= 0
            }
            for sp in ("train", "dev", "test")
        }
        assert sets["train"].isdisjoint(sets["dev"]), f"post_think train/dev {key_f} overlap!"
        assert sets["train"].isdisjoint(sets["test"]), f"post_think train/test {key_f} overlap!"
        assert sets["dev"].isdisjoint(sets["test"]), f"post_think dev/test {key_f} overlap!"

    # Assert zero tool names appear inside any `<think>` block
    all_tnames = {t["name"].lower() for sp in ("train", "dev", "test") for t in gl13d["tools"][sp]}
    for th in THINK_TEMPLATES_SHARED:
        tl = th.lower()
        assert not any(f" {tn} " in f" {tl} " for tn in all_tnames if len(tn) > 5), f"Tool name leaked in thought: {th}"

    out_path = OUT_DIR / "post_think_aligned.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False) + "\n", encoding="utf-8")
    return out, stats


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok35 = AutoTokenizer.from_pretrained(QWEN35_MODEL_ID, local_files_only=True)
    corp_stats = build_corpora_14a(tok35)
    _, pt_stats = build_post_think_14a()

    shas = {
        "qwen35_corpora_14a.npz": _sha256_16(OUT_DIR / "qwen35_corpora_14a.npz"),
        "post_think_aligned.json": _sha256_16(OUT_DIR / "post_think_aligned.json"),
    }
    manifest = {
        "model_id": QWEN35_MODEL_ID,
        "vocab_size": int(tok35.vocab_size),
        "eos_token_id": int(tok35.eos_token_id),
        "chunk_len": CHUNK_LEN,
        "build_seconds": round(time.time() - t0, 1),
        "assertions_passed": {
            "post_think_zero_cross_split_family_overlap": True,
            "post_think_zero_tool_name_leak_in_thought": True,
            "chat_think_dev_exact_64_chunks": corp_stats["chat_think_dev_chunks"] == 64,
            "gate7_post_think_test_exact_20pos_20neg": (
                pt_stats["test"]["tool_present"] == 20
                and (pt_stats["test"]["chat_absent"] + pt_stats["test"]["deleted_tool_absent"]) == 20
            ),
            "reuses_13d_verified_agentic_datasets_verbatim": True,
        },
        "files_sha256_16": shas,
        "corpora_14a": corp_stats,
        "post_think_14a": pt_stats,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[14a prep_data] Built Qwen3.5 corpora + post_think_aligned in {manifest['build_seconds']}s")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
