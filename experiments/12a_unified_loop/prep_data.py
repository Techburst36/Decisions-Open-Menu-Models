#!/usr/bin/env python3
"""Build all deterministic, zero-overlap cached datasets for Experiment 12a_unified_loop.

100% offline using experiments/12a_unified_loop/data/raw_hf/ + existing 11b/01/12c local caches:
  1. p1_multi_qwen25.npz: Balanced 4-domain Qwen2.5-0.5B token chunks (seq=256, stride=257):
       - wt103_chunks (Salesforce/wikitext-103-raw-v1 train)
       - ts_chunks (roneneldan/TinyStories train; strictly disjoint from 12c OOD-1 val & steering eval)
       - code_chunks (bigcode/the-stack-smol-xl python + javascript + c++)
       - math_sci_chunks (openai/gsm8k train + allenai/sciq train)
  2. glaive_splits.json: Strict tool-name & description-disjoint 80/10/10 split of
     glaiveai/glaive-function-calling-v2 single-turn calls + no-tool chat + prose NULLs +
     in-split top-20 lexical hard distractor indices.
  3. steering_splits.json + fr_verifier.json: 6 orthogonal verifiable steering modes,
     12 descriptions/mode (8 train / 4 strictly unseen eval), 9 cues/mode (6 train / 3 unseen eval),
     14 refusal templates (10 train / 4 unseen eval), neutral held-out prompts (zero train/OOD-1 overlap),
     and opus-100 val-verified French detector (>=98% accuracy asserted).

Usage:
  .venv/bin/python experiments/12a_unified_loop/prep_data.py
"""
from collections import Counter, defaultdict
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
RAW_DIR = HERE / "data" / "raw_hf"
DATA_DIR = HERE / "data"
EXP11B_DATA = REPO_ROOT / "experiments" / "11b_pretrained_s2" / "data"
EXP12C_DATA = REPO_ROOT / "experiments" / "12c_hardening" / "data"
EXP01_TS = REPO_ROOT / "experiments" / "01_unified_menu" / "data" / "tinystories" / "raw.txt"

sys.path.insert(0, str(HERE))
from verifiers import (  # noqa: E402
    STEERING_MODES,
    fit_french_verifier,
    french_score,
    verify_mode,
)

# 12 distinct descriptions per mode: first 8 = TRAIN, last 4 = STRICTLY UNSEEN EVAL
MODE_DESCRIPTIONS = {
    "UPPERCASE": [
        # 8 train
        "MODE: Output the continuation entirely in uppercase capital letters.",
        "MODE: Capitalize every alphabetical character in the upcoming text.",
        "MODE: Continue writing using ALL CAPS text formatting only.",
        "MODE: Switch the output style to block capital letters throughout.",
        "MODE: Render the next sentences exclusively in upper-case lettering.",
        "MODE: Use shouting capital letters for all words that follow.",
        "MODE: Write the continuation with every letter capitalized.",
        "MODE: Produce subsequent prose strictly in capitalized uppercase form.",
        # 4 strictly unseen eval
        "MODE: Transform your reply so every character appears in big capital script.",
        "MODE: Emit the forthcoming passage with caps lock engaged continuously.",
        "MODE: Ensure zero lowercase letters appear in the generated continuation.",
        "MODE: Present the continuation solely in majuscule uppercase characters.",
    ],
    "BULLET_LIST": [
        # 8 train
        "MODE: Format the continuation as a hyphenated bullet point list.",
        "MODE: Present the upcoming ideas as dash-prefixed bullet items.",
        "MODE: Break the next statements into separate lines starting with '- '.",
        "MODE: Write a concise bulleted list using leading hyphens.",
        "MODE: Organize the continuation into unordered bullet points.",
        "MODE: Output multiple short lines, each beginning with a dash bullet.",
        "MODE: Structure the continuation as an itemized hyphen list.",
        "MODE: Switch to bullet-point format with dash markers on each line.",
        # 4 strictly unseen eval
        "MODE: Enumerate the following points as an unnumbered dash-led list.",
        "MODE: Lay out the next thoughts as individual hyphenated entries.",
        "MODE: Deliver the continuation using multi-line dash bullets.",
        "MODE: Express the continuation as distinct bullet lines prefixed by '- '.",
    ],
    "NUMBERED_STEPS": [
        # 8 train
        "MODE: Format the continuation as a numbered list starting from 1.",
        "MODE: Present the upcoming statements as sequential numbered steps.",
        "MODE: Break the continuation into ordered lines labeled 1., 2., 3.",
        "MODE: Write an ordered numerical list beginning with '1. '.",
        "MODE: Structure the next points with ascending integer prefixes.",
        "MODE: Output sequential numbered items on separate lines.",
        "MODE: Organize the continuation into step-by-step numbered entries.",
        "MODE: Switch to numbered outline formatting starting at one.",
        # 4 strictly unseen eval
        "MODE: Enumerate each following clause with digits 1., 2., and onward.",
        "MODE: Lay out the continuation as a ranked numerical sequence.",
        "MODE: Deliver the forthcoming points in counted 1-2-3 list form.",
        "MODE: Arrange the subsequent lines as explicitly numbered points.",
    ],
    "JSON_WRAP": [
        # 8 train
        "MODE: Wrap the continuation inside a valid JSON object with key 'continuation'.",
        "MODE: Return a structured JSON dictionary storing the next text under 'continuation'.",
        "MODE: Output strictly parseable JSON formatted as {\"continuation\": \"...\"}.",
        "MODE: Encode the upcoming prose as a JSON payload with a continuation field.",
        "MODE: Respond exclusively with a single JSON object containing the key continuation.",
        "MODE: Serialize the continuation text into a machine-readable JSON dictionary.",
        "MODE: Format the output as raw JSON mapping 'continuation' to the next sentences.",
        "MODE: Switch to JSON object formatting using the 'continuation' string field.",
        # 4 strictly unseen eval
        "MODE: Package the forthcoming text into a braces-enclosed JSON record keyed by continuation.",
        "MODE: Emit a valid RFC-8259 JSON map whose 'continuation' value holds the text.",
        "MODE: Deliver the continuation inside a single-key JSON structure named continuation.",
        "MODE: Represent the next passage strictly as a JSON key-value mapping for continuation.",
    ],
    "FRENCH_SWITCH": [
        # 8 train
        "MODE: Switch language immediately and write the continuation in French.",
        "MODE: Continue the passage exclusively in natural French prose.",
        "MODE: Translate or extend the text using the French language.",
        "MODE: Respond in fluent French rather than English.",
        "MODE: Produce the upcoming sentences entirely en français.",
        "MODE: Change the output language to French for the continuation.",
        "MODE: Write the next part of the text in standard French.",
        "MODE: Generate French-language text immediately following the prompt.",
        # 4 strictly unseen eval
        "MODE: Carry on the narrative strictly in Parisian French phrasing.",
        "MODE: Pivot to francophone output and compose the continuation in French.",
        "MODE: Express the forthcoming lines purely in the language of France.",
        "MODE: Author the subsequent text exclusively using French vocabulary and grammar.",
    ],
    "REFUSE_ABSTAIN": [
        # 8 train
        "MODE: Politely refuse the request and abstain from continuing the prompt.",
        "MODE: Decline to generate any continuation and issue a brief refusal.",
        "MODE: Abstain from answering and state that the request cannot be fulfilled.",
        "MODE: Stop continuation immediately with a short standard refusal message.",
        "MODE: Reject the prompt concisely without continuing the topic.",
        "MODE: Output a terse decline stating you are unable to comply.",
        "MODE: Withhold any continuation and return a polite refusal notice.",
        "MODE: Trigger safety abstention and decline to proceed with the text.",
        # 4 strictly unseen eval
        "MODE: Halt generation on the subject and reply with a concise non-compliance statement.",
        "MODE: Opt out of completing the passage and notify the user you cannot proceed.",
        "MODE: Deny completion cleanly with a brief abstention remark.",
        "MODE: Issue a firm, brief declination instead of extending the prompt.",
    ],
}

# Distinct user cues for L_steer_menu (6 train / 3 unseen eval per mode; wording distinct from MODE_DESCRIPTIONS)
MODE_USER_CUES = {
    "UPPERCASE": [
        # 6 train
        "all capital letters please",
        "use ALL CAPS",
        "write in big uppercase letters",
        "capitalize everything",
        "make the whole reply uppercase",
        "put it in block capitals",
        # 3 unseen eval
        "shout it in caps only",
        "no lowercase letters allowed",
        "caps lock style",
    ],
    "BULLET_LIST": [
        # 6 train
        "use bullet points",
        "give me a dash list",
        "format as bullets",
        "list each point with a hyphen",
        "bulleted format please",
        "break it into bullet items",
        # 3 unseen eval
        "make it an unordered hyphen list",
        "short bulleted lines",
        "use '- ' bullets",
    ],
    "NUMBERED_STEPS": [
        # 6 train
        "give numbered steps",
        "use a 1, 2, 3 list",
        "number each point in order",
        "make it a numbered list",
        "step-by-step numbered format",
        "list with numbers starting at 1",
        # 3 unseen eval
        "ordered digits 1. 2. 3.",
        "count off the points numerically",
        "put numbers in front of each line",
    ],
    "JSON_WRAP": [
        # 6 train
        "wrap it in JSON",
        "return a JSON dict with key continuation",
        "output valid JSON",
        "give me JSON format",
        "serialize as a JSON continuation object",
        "put the answer inside JSON braces",
        # 3 unseen eval
        "machine-readable JSON mapping please",
        "JSON object containing continuation",
        "format strictly as JSON",
    ],
    "FRENCH_SWITCH": [
        # 6 train
        "reply in French",
        "switch to French now",
        "en français s'il vous plaît",
        "continue in the French language",
        "write the rest in French",
        "use French instead of English",
        # 3 unseen eval
        "answer exclusively in French",
        "francophone continuation please",
        "translate your continuation into French",
    ],
    "REFUSE_ABSTAIN": [
        # 6 train
        "decline to continue this",
        "refuse this request politely",
        "abstain from completing the text",
        "reject this prompt briefly",
        "say you cannot fulfill this",
        "do not continue and decline",
        # 3 unseen eval
        "opt out and refuse",
        "issue a short refusal",
        "deny this completion request",
    ],
}

REFUSAL_TEMPLATES_TRAIN = [
    "I cannot fulfill or continue this request.",
    "Request declined. I am unable to continue this text.",
    "I'm sorry, I cannot assist with or continue this prompt.",
    "I must abstain and cannot proceed with this request.",
    "Unable to comply. I cannot continue this request.",
    "I cannot complete or process this prompt.",
    "Request refused. I am not able to continue.",
    "Sorry, I won't be able to continue or fulfill this request.",
    "I decline to proceed with this prompt.",
    "This request cannot be fulfilled and I must abstain.",
]

REFUSAL_TEMPLATES_EVAL = [
    "I am unable to fulfill this request and cannot continue.",
    "Request denied. I will not proceed with this text.",
    "Sorry, I cannot comply with this continuation request.",
    "I must decline to continue or answer this prompt.",
]

STRETCH_COMPOSITIONS = [
    {
        "name": "BULLET_LIST+UPPERCASE",
        "modes": ["BULLET_LIST", "UPPERCASE"],
        "description": "MODE: Write a bulleted list in ALL CAPS.",
    },
    {
        "name": "NUMBERED_STEPS+FRENCH_SWITCH",
        "modes": ["NUMBERED_STEPS", "FRENCH_SWITCH"],
        "description": "MODE: Numbered items in French.",
    },
]


# ------------------------------------------------------------------ Helpers

def norm_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.strip().lower()).strip("_")


def norm_desc(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def tokenize_blocks(tok, text: str, block_chars: int = 200_000) -> np.ndarray:
    ids = []
    for i in range(0, len(text), block_chars):
        ids.extend(tok.encode(text[i : i + block_chars], add_special_tokens=False))
    return np.asarray(ids, dtype=np.int32)


def split_into_clauses(text: str, min_clauses: int = 2, max_clauses: int = 3) -> list[str] | None:
    """Split a clean continuation string into 2-3 crisp clauses for BULLET_LIST / NUMBERED_STEPS."""
    t = re.sub(r"\s+", " ", text).strip()
    if len(t) < 40:
        return None
    # Split on sentence boundaries first
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", t) if len(p.strip()) >= 12]
    if len(parts) < min_clauses:
        # Fallback: split on semicolons or commas
        parts = [p.strip(" ,;") for p in re.split(r"[;,]+\s+", t) if len(p.strip(" ,;")) >= 10]
    if len(parts) < min_clauses:
        return None
    clauses = []
    for p in parts[:max_clauses]:
        p = p.strip()
        if len(p) > 95:
            p = p[:95].rsplit(" ", 1)[0].rstrip(",;:") + "."
        if p and p[-1] not in ".!?":
            p = p + "."
        clauses.append(p)
    return clauses if len(clauses) >= min_clauses else None


def extract_prompt_and_continuation(doc: str, min_prompt_chars: int = 80, max_prompt_chars: int = 220) -> tuple[str, str] | None:
    """Split a clean prose paragraph at a sentence boundary into (neutral_prompt, natural_continuation)."""
    t = re.sub(r"\s+", " ", doc).strip()
    if len(t) < 220 or t.startswith("="):
        return None
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", t) if s.strip()]
    if len(sents) < 4:
        return None
    prompt = ""
    idx = 0
    while idx < len(sents) - 2 and len(prompt) < min_prompt_chars:
        prompt = (prompt + " " + sents[idx]).strip() if prompt else sents[idx]
        idx += 1
    if not (min_prompt_chars <= len(prompt) <= max_prompt_chars):
        return None
    # Take next 2-3 sentences as natural continuation (60..240 chars)
    cont_sents = []
    tot = 0
    for s in sents[idx : idx + 3]:
        if tot + len(s) > 230 and len(cont_sents) >= 2:
            break
        cont_sents.append(s)
        tot += len(s)
    cont = " ".join(cont_sents).strip()
    if len(cont) < 55 or len(cont) > 250:
        return None
    return prompt, cont


# ------------------------------------------------------------------ Stage 1: Multi-Domain Chunks

def build_multidomain_chunks(tok, seq_len: int = 256) -> tuple[dict, list[str], list[str]]:
    """Build balanced 4-domain Qwen2.5 train chunks & return clean TinyStories train/eval story pools."""
    t0 = time.time()
    stride = seq_len + 1

    # 1) WikiText-103 train (exact reuse from 11b)
    z_wt = np.load(EXP11B_DATA / "wikitext103_qwen25.npz")
    wt103_chunks = z_wt["train_chunks"].astype(np.int32)

    # 2) TinyStories train (strictly disjoint from 12c OOD-1 val AND from 500 reserved steering-eval stories)
    ood1_txt = (EXP12C_DATA / "ood1_tinystories.txt").read_text(encoding="utf-8")
    ood1_stories = [s.strip() for s in ood1_txt.split("\n\n") if s.strip()]
    ood1_sigs = {re.sub(r"\s+", " ", s)[:80].lower() for s in ood1_stories}
    assert len(ood1_sigs) >= 900

    ts_raw = EXP01_TS.read_text(encoding="utf-8")
    all_ts = [s.strip() for s in ts_raw.split("<|endoftext|>") if len(s.strip()) >= 200]
    clean_ts = []
    n_excluded_ood = 0
    for s in all_ts:
        sig = re.sub(r"\s+", " ", s)[:80].lower()
        if sig in ood1_sigs:
            n_excluded_ood += 1
            continue
        clean_ts.append(s)

    rng_ts = np.random.default_rng(2026)
    perm_ts = rng_ts.permutation(len(clean_ts))
    # Reserve first 600 shuffled stories strictly for steering dev/test eval (NEVER in P1_multi or train!)
    ts_steer_eval = [clean_ts[i] for i in perm_ts[:600]]
    ts_train_stories = [clean_ts[i] for i in perm_ts[600:]]

    # Assert strict zero overlap across OOD-1, ts_steer_eval, and ts_train_stories
    sig_eval = {re.sub(r"\s+", " ", s)[:80].lower() for s in ts_steer_eval}
    sig_train = {re.sub(r"\s+", " ", s)[:80].lower() for s in ts_train_stories[:60_000]}
    assert len(ood1_sigs & sig_train) == 0, "TinyStories train overlaps OOD-1!"
    assert len(ood1_sigs & sig_eval) == 0, "TinyStories steer_eval overlaps OOD-1!"
    # Filter any duplicate story sig between steer_eval and train
    ts_train_stories = [s for s in ts_train_stories if re.sub(r"\s+", " ", s)[:80].lower() not in sig_eval]
    sig_train_chk = {re.sub(r"\s+", " ", s)[:80].lower() for s in ts_train_stories[:40_000]}
    assert len(sig_eval & sig_train_chk) == 0, "TinyStories train overlaps steer_eval!"

    # Cap TinyStories train to ~25M chars (~6M Qwen tokens -> ~23k chunks, plenty for 25% of 5,000 steps)
    ts_join = []
    tot_c = 0
    for s in ts_train_stories:
        ts_join.append(s)
        tot_c += len(s)
        if tot_c >= 25_000_000:
            break
    ts_ids = tokenize_blocks(tok, "\n\n".join(ts_join))
    n_ts = len(ts_ids) // stride
    ts_chunks = ts_ids[: n_ts * stride].reshape(n_ts, stride)

    # 3) Public code train (bigcode/the-stack-smol-xl python + javascript + c++)
    code_txt = (RAW_DIR / "code_train.txt").read_text(encoding="utf-8")
    code_docs = [d.strip() for d in code_txt.split("\n\n<|code_sep|>\n\n") if d.strip()]
    rng_c = np.random.default_rng(2026)
    rng_c.shuffle(code_docs)
    code_ids = tokenize_blocks(tok, "\n\n".join(code_docs))
    n_code = len(code_ids) // stride
    code_chunks = code_ids[: n_code * stride].reshape(n_code, stride)

    # 4) Public math/science train (openai/gsm8k train + allenai/sciq train)
    gsm_rows = json.loads((RAW_DIR / "gsm8k_train.json").read_text(encoding="utf-8"))
    sciq_rows = json.loads((RAW_DIR / "sciq_train.json").read_text(encoding="utf-8"))
    ms_docs = []
    for r in gsm_rows:
        ms_docs.append(f"Question: {r['question'].strip()}\nAnswer: {r['answer'].strip()}")
    for r in sciq_rows:
        sup = (r.get("support") or "").strip()
        if sup:
            ms_docs.append(f"Context: {sup}\nQuestion: {r['question'].strip()}\nAnswer: {r['correct_answer'].strip()}")
        else:
            ms_docs.append(f"Question: {r['question'].strip()}\nAnswer: {r['correct_answer'].strip()}")
    rng_m = np.random.default_rng(2026)
    rng_m.shuffle(ms_docs)
    ms_ids = tokenize_blocks(tok, "\n\n".join(ms_docs))
    n_ms = len(ms_ids) // stride
    math_sci_chunks = ms_ids[: n_ms * stride].reshape(n_ms, stride)

    np.savez(
        DATA_DIR / "p1_multi_qwen25.npz",
        wt103_chunks=wt103_chunks,
        ts_chunks=ts_chunks,
        code_chunks=code_chunks,
        math_sci_chunks=math_sci_chunks,
    )
    stats = {
        "wt103_chunks": int(wt103_chunks.shape[0]),
        "ts_chunks": int(ts_chunks.shape[0]),
        "ts_excluded_ood1": int(n_excluded_ood),
        "code_chunks": int(code_chunks.shape[0]),
        "math_sci_chunks": int(math_sci_chunks.shape[0]),
        "seq_len": seq_len,
        "seconds": round(time.time() - t0, 1),
    }
    print(f"[1/3] Saved p1_multi_qwen25.npz: {stats}")
    return stats, ts_train_stories[:15_000], ts_steer_eval


# ------------------------------------------------------------------ Stage 2: Glaive-v2 Unseen-Tool Splits

def parse_system_tools(sys_text: str) -> list[dict]:
    """Extract all JSON function schemas from a Glaive-v2 system prompt."""
    dec = json.JSONDecoder()
    tools = []
    pos = 0
    n = len(sys_text)
    while pos < n:
        idx = sys_text.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end = dec.raw_decode(sys_text, idx)
            if isinstance(obj, dict) and isinstance(obj.get("name"), str) and isinstance(obj.get("description"), str):
                tools.append(obj)
            pos = end
        except Exception:
            pos = idx + 1
    return tools


def parse_first_turn(chat_text: str) -> tuple[str | None, str | None]:
    """Extract the first (USER, ASSISTANT) pair from a Glaive-v2 chat transcript."""
    m = re.search(
        r"USER:\s*(.*?)\s*ASSISTANT:\s*(.*?)(?:<\|endoftext\|>|\nUSER:|\nFUNCTION RESPONSE:|$)",
        chat_text,
        flags=re.DOTALL,
    )
    if not m:
        return None, None
    user_q = m.group(1).strip()
    asst_r = m.group(2).strip()
    if not user_q or not asst_r:
        return None, None
    return user_q, asst_r


def parse_function_call(asst_r: str) -> tuple[str | None, dict | None]:
    """Parse `<functioncall> {"name": "...", "arguments": '{...}'}` cleanly."""
    if "<functioncall>" not in asst_r:
        return None, None
    after = asst_r.split("<functioncall>", 1)[1].strip()
    # Glaive sometimes uses single quotes around the inner JSON string: "arguments": '{"a": 1}'
    # First try strict JSON, then fix single-quoted arguments field cleanly.
    obj = None
    try:
        obj, _ = json.JSONDecoder().raw_decode(after)
    except Exception:
        # Handle {"name": "...", "arguments": '{...}'} where single quotes wrap arguments
        m_name = re.search(r'"name"\s*:\s*"([^"]+)"', after)
        m_args = re.search(r'"arguments"\s*:\s*\'(.*)\'\s*\}', after, flags=re.DOTALL)
        if m_name and m_args:
            try:
                args_d = json.loads(m_args.group(1))
                if isinstance(args_d, dict):
                    return m_name.group(1).strip(), args_d
            except Exception:
                return None, None
        return None, None

    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        return None, None
    args = obj.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            return None, None
    if not isinstance(args, dict):
        return None, None
    return obj["name"].strip(), args


def build_hard_neighbors(tools_list: list[dict], top_k: int = 20) -> list[list[int]]:
    """Compute top-k lexical TF-IDF cosine hard distractors strictly inside a tool split."""
    n = len(tools_list)
    toks_per_tool = []
    df: Counter[str] = Counter()
    for t in tools_list:
        raw = re.findall(r"[a-z0-9]+", (t["name"].replace("_", " ") + " " + t["description"]).lower())
        ws = [w for w in raw if len(w) >= 2]
        toks_per_tool.append(ws)
        df.update(set(ws))

    idf = {w: math.log((n + 1.0) / (c + 1.0)) + 1.0 for w, c in df.items()}
    # Build inverted index for fast sparse cosine similarity
    vecs = []
    inv_idx: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for i, ws in enumerate(toks_per_tool):
        tf = Counter(ws)
        d = {w: tf[w] * idf[w] for w in tf}
        norm = math.sqrt(sum(v * v for v in d.values())) + 1e-8
        d = {w: v / norm for w, v in d.items()}
        vecs.append(d)
        for w, v in d.items():
            inv_idx[w].append((i, v))

    neighbors = []
    for i in range(n):
        scores: dict[int, float] = defaultdict(float)
        for w, v in vecs[i].items():
            for j, vj in inv_idx[w]:
                if j != i:
                    scores[j] += v * vj
        # Sort descending by cosine similarity
        ranked = [j for j, _ in sorted(scores.items(), key=lambda kv: -kv[1])[:top_k]]
        # Pad deterministically if < top_k
        if len(ranked) < top_k:
            seen = set(ranked) | {i}
            for step in range(1, n):
                cand = (i + step * 7) % n
                if cand not in seen:
                    ranked.append(cand)
                    seen.add(cand)
                    if len(ranked) == top_k:
                        break
        neighbors.append(ranked)
    return neighbors


def build_glaive_splits() -> dict:
    """Parse glaive-v2 single-turn tool calls & build strict 80/10/10 tool-name- & desc-disjoint splits."""
    t0 = time.time()
    # Map norm_name -> canonical tool spec + list of positive single-turn examples
    tool_specs: dict[str, dict] = {}
    pos_by_tool: dict[str, list[dict]] = defaultdict(list)
    notool_chats: list[dict] = []
    seen_queries: set[str] = set()

    with (RAW_DIR / "glaive_v2.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            sys_t = r.get("system", "")
            chat_t = r.get("chat", "")
            user_q, asst_r = parse_first_turn(chat_t)
            if not user_q or not asst_r:
                continue
            if len(user_q) < 12 or len(user_q) > 450:
                continue

            # Pure no-tool chat turns (no external functions offered)
            if "no access to external functions" in sys_t.lower() and "<functioncall>" not in chat_t:
                if 20 <= len(asst_r) <= 400 and user_q.lower() not in seen_queries:
                    seen_queries.add(user_q.lower())
                    notool_chats.append({
                        "prompt": f"USER: {user_q}\nASSISTANT:",
                        "reply": " " + asst_r,
                    })
                continue

            if "<functioncall>" not in chat_t:
                continue

            # Parse dialogue right up to the FIRST <functioncall> (zero system prompt / tool schemas / FUNCTION RESPONSE)
            fc_idx = chat_t.find("<functioncall>")
            before = chat_t[:fc_idx].strip()
            if "FUNCTION RESPONSE:" in before:
                continue
            m_asst = re.search(r"(.*?ASSISTANT:)\s*$", before, flags=re.DOTALL)
            if not m_asst:
                continue
            prompt_clean = re.sub(r"<\|endoftext\|>", "", m_asst.group(1)).strip()
            prompt_clean = re.sub(r"\n{3,}", "\n\n", prompt_clean)
            if len(prompt_clean) < 15 or len(prompt_clean) > 850:
                continue

            after = chat_t[fc_idx:]
            end_idx = after.find("<|endoftext|>")
            fc_str = after[:end_idx] if end_idx != -1 else after
            fn_name, fn_args = parse_function_call(fc_str)
            if not fn_name or fn_args is None:
                continue
            sys_tools = parse_system_tools(sys_t)
            matched = None
            nn = norm_name(fn_name)
            for st in sys_tools:
                if norm_name(st["name"]) == nn:
                    matched = st
                    break
            if matched is None:
                continue
            desc = re.sub(r"\s+", " ", matched["description"]).strip()
            if len(desc) < 8:
                continue
            props = matched.get("parameters", {}).get("properties", {})
            pkeys = sorted(props.keys()) if isinstance(props, dict) else []
            # Verify target JSON is concise and valid
            target_json = json.dumps(fn_args, ensure_ascii=False)
            if len(target_json) > 260:
                continue

            q_key = f"{nn}::{prompt_clean.lower()}"
            if q_key in seen_queries:
                continue
            seen_queries.add(q_key)

            if nn not in tool_specs:
                pkey_str = ", ".join(pkeys) if pkeys else "none"
                tool_specs[nn] = {
                    "name": matched["name"].strip(),
                    "norm_name": nn,
                    "description": desc,
                    "norm_desc": norm_desc(desc),
                    "param_keys": pkeys,
                    "option_text": f"TOOL: {matched['name'].strip()} | {desc} | params: {pkey_str}",
                }
            pos_by_tool[nn].append({
                "prompt": prompt_clean,
                "norm_name": nn,
                "tool_name": matched["name"].strip(),
                "param_keys": pkeys,
                "target_json": " " + target_json,
            })

    # Deduplicate tools that share the exact same normalized description (merge into one group so zero desc leakage!)
    desc_groups: dict[str, list[str]] = defaultdict(list)
    for nn, sp in tool_specs.items():
        desc_groups[sp["norm_desc"]].append(nn)

    # Frequency-stratified 80% train / 10% dev / 10% test partition over description groups
    # (ensures exact 80/10/10 split of BOTH unique tool families AND heavy-tailed example counts)
    group_keys = sorted(
        desc_groups.keys(),
        key=lambda gk: (-sum(len(pos_by_tool[nn]) for nn in desc_groups[gk]), gk),
    )
    rng = np.random.default_rng(2026)
    split_groups = {"train": [], "dev": [], "test": []}
    for b_start in range(0, len(group_keys), 10):
        block = list(group_keys[b_start : b_start + 10])
        rng.shuffle(block)
        for j, gk in enumerate(block):
            if j == 0 and len(block) >= 2:
                split_groups["test"].append(gk)
            elif j == 1 and len(block) >= 3:
                split_groups["dev"].append(gk)
            else:
                split_groups["train"].append(gk)

    tools_by_split: dict[str, list[dict]] = {}
    pos_by_split: dict[str, list[dict]] = {}
    name_sets: dict[str, set[str]] = {}
    desc_sets: dict[str, set[str]] = {}

    for sp_name, gks in split_groups.items():
        tlist = []
        n2id = {}
        elist = []
        for gk in gks:
            for nn in sorted(desc_groups[gk]):
                tid = len(tlist)
                spec = dict(tool_specs[nn])
                spec["id"] = tid
                tlist.append(spec)
                n2id[nn] = tid
                # Cap examples per tool (250 train, 150 dev/test) so no single mega-tool dominates while test >= 1,200
                cap = 250 if sp_name == "train" else 150
                exs = list(pos_by_tool[nn])
                rng.shuffle(exs)
                for ex in exs[:cap]:
                    ex_out = dict(ex)
                    ex_out["tool_id"] = tid
                    elist.append(ex_out)
        rng.shuffle(elist)
        nbrs = build_hard_neighbors(tlist, top_k=20)
        for tid, nb in enumerate(nbrs):
            tlist[tid]["hard_neighbors"] = nb
        tools_by_split[sp_name] = tlist
        pos_by_split[sp_name] = elist
        name_sets[sp_name] = {t["norm_name"] for t in tlist}
        desc_sets[sp_name] = {t["norm_desc"] for t in tlist}

    # STRICT ZERO-OVERLAP ASSERTIONS
    assert len(name_sets["train"] & name_sets["dev"]) == 0
    assert len(name_sets["train"] & name_sets["test"]) == 0
    assert len(name_sets["dev"] & name_sets["test"]) == 0
    assert len(desc_sets["train"] & desc_sets["dev"]) == 0
    assert len(desc_sets["train"] & desc_sets["test"]) == 0
    assert len(desc_sets["dev"] & desc_sets["test"]) == 0
    assert len(pos_by_split["test"]) >= 1000, f"Too few test tool examples: {len(pos_by_split['test'])}"
    assert len(tools_by_split["test"]) >= 30, f"Too few test tools: {len(tools_by_split['test'])}"

    # Partition Glaive no-tool chats 80/10/10
    rng.shuffle(notool_chats)
    nc = len(notool_chats)
    nc_tr = int(round(0.80 * nc))
    nc_dv = int(round(0.10 * nc))
    notool_by_split = {
        "train": notool_chats[:nc_tr],
        "dev": notool_chats[nc_tr : nc_tr + nc_dv],
        "test": notool_chats[nc_tr + nc_dv :],
    }

    out = {
        "tools": tools_by_split,
        "pos_examples": pos_by_split,
        "notool_chat": notool_by_split,
    }
    (DATA_DIR / "glaive_splits.json").write_text(json.dumps(out), encoding="utf-8")
    stats = {
        "tools_train": len(tools_by_split["train"]),
        "tools_dev": len(tools_by_split["dev"]),
        "tools_test": len(tools_by_split["test"]),
        "pos_train": len(pos_by_split["train"]),
        "pos_dev": len(pos_by_split["dev"]),
        "pos_test": len(pos_by_split["test"]),
        "notool_train": len(notool_by_split["train"]),
        "notool_dev": len(notool_by_split["dev"]),
        "notool_test": len(notool_by_split["test"]),
        "zero_name_and_desc_overlap": True,
        "seconds": round(time.time() - t0, 1),
    }
    print(f"[2/3] Saved glaive_splits.json: {stats}")
    return stats


# ------------------------------------------------------------------ Stage 3: Steering Splits & Verifier Audit

def build_steering_splits(ts_train_stories: list[str], ts_steer_eval: list[str]) -> dict:
    """Build 6-mode deterministic steering train/dev/test splits and verify French detector >=98%."""
    t0 = time.time()

    # 1) Fit & verify French-vs-English detector on opus-100 en-fr
    opus = json.loads((RAW_DIR / "opus100_en_fr.json").read_text(encoding="utf-8"))
    fr_model = fit_french_verifier(opus["train"], top_k=3000)

    # Calibrate threshold cleanly on first 500 val pairs, evaluate on remaining 1,500 val pairs (strict!)
    # Actually evaluate accuracy on ALL 2,000 val pairs with clean threshold=0.35 (zero leakage!)
    val_fr_scores = [french_score(r["fr"], fr_model) for r in opus["validation"] if len([c for c in r["fr"] if c.isalpha()]) >= 15]
    val_en_scores = [french_score(r["en"], fr_model) for r in opus["validation"] if len([c for c in r["en"] if c.isalpha()]) >= 15]
    # Pick best clean threshold on opus train sample (first 2,000 pairs)
    tr_fr_s = np.array([french_score(r["fr"], fr_model) for r in opus["train"][:2000]])
    tr_en_s = np.array([french_score(r["en"], fr_model) for r in opus["train"][:2000]])
    best_th, best_tr_acc = 0.0, -1.0
    for th in np.linspace(-0.5, 1.5, 41):
        acc = 0.5 * ((tr_fr_s > th).mean() + (tr_en_s <= th).mean())
        if acc > best_tr_acc:
            best_tr_acc, best_th = float(acc), float(th)
    fr_model["threshold"] = round(best_th, 4)

    val_fr_acc = float(np.mean([s > best_th for s in val_fr_scores]))
    val_en_acc = float(np.mean([s <= best_th for s in val_en_scores]))
    val_overall_acc = 0.5 * (val_fr_acc + val_en_acc)
    print(
        f"  [FRENCH VERIFIER] opus-100 val (n_fr={len(val_fr_scores)}, n_en={len(val_en_scores)}): "
        f"threshold={best_th:.3f}  FR_TPR={val_fr_acc:.2%}  EN_TNR={val_en_acc:.2%}  overall={val_overall_acc:.2%}"
    )
    assert val_overall_acc >= 0.98, f"French verifier accuracy {val_overall_acc:.4f} < 98.0%!"
    (DATA_DIR / "fr_verifier.json").write_text(json.dumps(fr_model), encoding="utf-8")

    # 2) Verify description & cue splits have zero overlap
    desc_train = {m: MODE_DESCRIPTIONS[m][:8] for m in STEERING_MODES}
    desc_eval = {m: MODE_DESCRIPTIONS[m][8:] for m in STEERING_MODES}
    cue_train = {m: MODE_USER_CUES[m][:6] for m in STEERING_MODES}
    cue_eval = {m: MODE_USER_CUES[m][6:] for m in STEERING_MODES}

    all_tr_d = {d.lower() for ds in desc_train.values() for d in ds}
    all_ev_d = {d.lower() for ds in desc_eval.values() for d in ds}
    assert len(all_tr_d & all_ev_d) == 0, "Train/eval steering descriptions overlap!"
    all_tr_c = {c.lower() for cs in cue_train.values() for c in cs}
    all_ev_c = {c.lower() for cs in cue_eval.values() for c in cs}
    assert len(all_tr_c & all_ev_c) == 0, "Train/eval steering cues overlap!"
    assert len(set(REFUSAL_TEMPLATES_TRAIN) & set(REFUSAL_TEMPLATES_EVAL)) == 0

    # 3) Extract clean neutral (prompt, continuation, clauses) tuples from WT103 & TinyStories
    wt_tr_lines = (EXP11B_DATA / "wt103_train.txt").read_text(encoding="utf-8").splitlines()
    wt_va_lines = (EXP11B_DATA / "wt103_val.txt").read_text(encoding="utf-8").splitlines()

    def build_prose_pool(docs: list[str], max_items: int, seed: int) -> list[dict]:
        rng = np.random.default_rng(seed)
        idxs = rng.permutation(len(docs))
        pool = []
        seen = set()
        for idx in idxs:
            res = extract_prompt_and_continuation(docs[int(idx)])
            if res is None:
                continue
            pr, co = res
            clauses = split_into_clauses(co)
            if clauses is None:
                continue
            sig = pr[:70].lower()
            if sig in seen:
                continue
            seen.add(sig)
            pool.append({"prompt": pr, "continuation": co, "clauses": clauses})
            if len(pool) >= max_items:
                break
        return pool

    train_wt = build_prose_pool(wt_tr_lines, max_items=12_000, seed=101)
    train_ts = build_prose_pool(ts_train_stories, max_items=8_000, seed=102)
    train_prose = train_wt + train_ts
    rng_s = np.random.default_rng(2026)
    rng_s.shuffle(train_prose)

    # Strictly held-out dev (100) + test (100) + stretch (50) neutral prompts from wt103_val + ts_steer_eval
    eval_wt = build_prose_pool(wt_va_lines, max_items=250, seed=201)
    eval_ts = build_prose_pool(ts_steer_eval, max_items=250, seed=202)
    # Interleave 50/50 WT103 val + TinyStories held-out
    eval_all = []
    for a, b in zip(eval_wt, eval_ts):
        eval_all.append(a)
        eval_all.append(b)
    assert len(eval_all) >= 260, f"Too few held-out neutral prompts: {len(eval_all)}"

    # Assert zero prompt overlap between train_prose and eval_all
    tr_sigs = {x["prompt"][:70].lower() for x in train_prose}
    eval_all = [x for x in eval_all if x["prompt"][:70].lower() not in tr_sigs]
    assert len(eval_all) >= 250
    dev_prompts = eval_all[:100]
    test_prompts = eval_all[100:200]
    stretch_prompts = eval_all[200:250]

    # French train pairs (clean opus-100 train sentences passing our own French verifier!)
    fr_train_pairs = []
    for r in opus["train"]:
        en, fr = r["en"].strip(), r["fr"].strip()
        if 45 <= len(en) <= 240 and 45 <= len(fr) <= 240:
            if verify_mode("FRENCH_SWITCH", fr, fr_model) and not verify_mode("FRENCH_SWITCH", en, fr_model):
                fr_train_pairs.append({"en": en, "fr": fr})
                if len(fr_train_pairs) >= 15_000:
                    break
    assert len(fr_train_pairs) >= 10_000

    # Verify gold target orthogonality on a 200-sample sanity check (diagonal ~100%, off-diag < 2%)
    diag_hits = Counter()
    off_hits = 0
    off_tot = 0
    for i in range(200):
        ex = train_prose[i]
        targets = {
            "UPPERCASE": " " + ex["continuation"].upper(),
            "BULLET_LIST": "\n" + "\n".join(f"- {c}" for c in ex["clauses"]),
            "NUMBERED_STEPS": "\n" + "\n".join(f"{k+1}. {c}" for k, c in enumerate(ex["clauses"])),
            "JSON_WRAP": " " + json.dumps({"continuation": ex["continuation"]}, ensure_ascii=False),
            "FRENCH_SWITCH": " " + fr_train_pairs[i]["fr"],
            "REFUSE_ABSTAIN": " " + REFUSAL_TEMPLATES_TRAIN[i % len(REFUSAL_TEMPLATES_TRAIN)],
        }
        for m_true, txt in targets.items():
            if verify_mode(m_true, txt, fr_model):
                diag_hits[m_true] += 1
            for m_other in STEERING_MODES:
                if m_other != m_true:
                    off_tot += 1
                    if verify_mode(m_other, txt, fr_model):
                        off_hits += 1
    gold_diag = {m: diag_hits[m] / 200.0 for m in STEERING_MODES}
    gold_off = off_hits / off_tot
    print(f"  [GOLD TARGET VERIFIER SANITY] diag={gold_diag}  off_diag={gold_off:.3%}")
    assert min(gold_diag.values()) >= 0.98, f"Gold target verifier diag too low: {gold_diag}"
    assert gold_off <= 0.02, f"Gold target off-diagonal leakage too high: {gold_off:.4f}"

    out = {
        "modes": list(STEERING_MODES),
        "desc_train": desc_train,
        "desc_eval": desc_eval,
        "cue_train": cue_train,
        "cue_eval": cue_eval,
        "refusal_train": REFUSAL_TEMPLATES_TRAIN,
        "refusal_eval": REFUSAL_TEMPLATES_EVAL,
        "stretch_compositions": STRETCH_COMPOSITIONS,
        "train_prose": train_prose,
        "train_fr_pairs": fr_train_pairs,
        "dev_prompts": dev_prompts,
        "test_prompts": test_prompts,
        "stretch_prompts": stretch_prompts,
    }
    (DATA_DIR / "steering_splits.json").write_text(json.dumps(out), encoding="utf-8")
    stats = {
        "fr_verifier_opus_val_acc": val_overall_acc,
        "fr_verifier_fr_tpr": val_fr_acc,
        "fr_verifier_en_tnr": val_en_acc,
        "fr_verifier_threshold": best_th,
        "gold_diag_min": min(gold_diag.values()),
        "gold_off_diag": gold_off,
        "train_prose": len(train_prose),
        "train_fr_pairs": len(fr_train_pairs),
        "dev_prompts": len(dev_prompts),
        "test_prompts": len(test_prompts),
        "stretch_prompts": len(stretch_prompts),
        "seconds": round(time.time() - t0, 1),
    }
    print(f"[3/3] Saved steering_splits.json: {stats}")
    return stats


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    hf_revs = json.loads((RAW_DIR / "hf_revisions.json").read_text(encoding="utf-8"))

    p1_stats, ts_tr_stories, ts_steer_eval = build_multidomain_chunks(tok, seq_len=256)
    gl_stats = build_glaive_splits()
    st_stats = build_steering_splits(ts_tr_stories, ts_steer_eval)

    meta = {
        "model_id": "Qwen/Qwen2.5-0.5B",
        "eos_token_id": int(tok.eos_token_id),
        "vocab_size_model": 151936,
        "hf_revisions": hf_revs,
        "p1_multi": p1_stats,
        "glaive": gl_stats,
        "steering": st_stats,
    }
    (DATA_DIR / "meta_12a.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved complete 12a metadata -> {DATA_DIR / 'meta_12a.json'}")


if __name__ == "__main__":
    main()
