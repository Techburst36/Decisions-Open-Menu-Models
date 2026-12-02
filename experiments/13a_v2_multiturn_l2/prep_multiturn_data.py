#!/usr/bin/env python3
"""Build aligned, strictly family-disjoint multi-turn tool-return dataset for 13a_v2_multiturn_l2.

Matches records in `experiments/12a_unified_loop/data/glaive_splits_aligned.json` (`train`, `dev`, `test`)
back to their raw `glaiveai/glaive-function-calling-v2` (`glaive_v2.jsonl`) `FUNCTION RESPONSE` JSON
payload and subsequent `ASSISTANT` final natural-language answer.

Strictly preserves the exact Union-Find family-disjoint `train` / `dev` / `test` split from
`glaive_splits_aligned.json`:
  - Programmatically asserts 0 cross-split tool-family, norm_name, or norm_desc overlap.
  - Programmatically asserts 100.0% T <= C schema compliance across all splits.
  - Programmatically verifies deterministic payload leaf-value extraction & grounding accuracy on
    gold answers (TPR) and mismatched answers (FPR), and asserts >= 100 held-out test episodes
    with checkable JSON leaf values.

Output (gitignored under data/):
  experiments/13a_v2_multiturn_l2/data/glaive_multiturn_aligned.json
"""
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EXP12A_DIR = REPO_ROOT / "experiments" / "12a_unified_loop"
sys.path.insert(0, str(EXP12A_DIR))
import prep_data as pd  # noqa: E402

ALIGNED_PATH = EXP12A_DIR / "data" / "glaive_splits_aligned.json"
RAW_PATH = EXP12A_DIR / "data" / "raw_hf" / "glaive_v2.jsonl"
OUT_DIR = HERE / "data"
OUT_PATH = OUT_DIR / "glaive_multiturn_aligned.json"

# Generic status/boolean words that should NOT count as salient grounded payload leaf values
STOP_LEAF_VALUES = {
    "true", "false", "null", "none", "ok", "okay", "success", "successful", "succeeded",
    "yes", "no", "error", "failed", "failure", "status", "valid", "invalid", "completed",
    "complete", "done", "active", "inactive", "pending", "unknown", "na", "n/a",
}

STOP_CONTENT_WORDS = {
    "that", "this", "with", "from", "have", "been", "will", "your", "they", "there",
    "their", "about", "which", "when", "what", "were", "into", "some", "more", "than",
    "also", "very", "just", "only", "here", "does", "make", "made", "such", "each",
    "successfully", "message", "status", "result", "results", "error", "request",
    "information", "details", "found", "available", "please", "thank", "thanks",
}


NUM_TOKEN_RE = re.compile(r"(?<![a-zA-Z0-9])-?\d+(?:,\d{3})*(?:\.\d+)?(?![a-zA-Z0-9])")


def extract_salient_leaves(obj) -> tuple[list[float], list[str]]:
    """Extract deterministic salient numeric and non-trivial string leaf values from JSON payload."""
    nums: list[float] = []
    strs: list[str] = []

    def walk(x):
        if isinstance(x, bool) or x is None:
            return
        if isinstance(x, (int, float)):
            if np.isfinite(float(x)):
                nums.append(float(x))
            return
        if isinstance(x, str):
            s = re.sub(r"\s+", " ", x).strip()
            if not s or s.lower() in STOP_LEAF_VALUES:
                return
            # Extract numbers from short quantity/currency/rating strings (<= 24 chars), not arbitrary prose
            if len(s) <= 24:
                for nm in NUM_TOKEN_RE.findall(s):
                    try:
                        fv = float(nm.replace(",", ""))
                        if np.isfinite(fv):
                            nums.append(fv)
                    except Exception:
                        pass
            if len(s) >= 3:
                strs.append(s)
            return
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(obj)
    return nums, strs


def check_payload_grounding(fr_obj, reply: str) -> dict:
    """Deterministic Gate 5 payload grounding check.

    Checks whether at least one salient numeric or non-trivial string leaf value from the JSON
    `<tool_response>` is accurately echoed in the Turn-2 prose answer.
    """
    nums, strs = extract_salient_leaves(fr_obj)
    if not nums and not strs:
        return {"has_checkable_leaves": False, "grounded": False, "evidence": ""}

    rep = reply.strip()
    if not rep:
        return {"has_checkable_leaves": True, "grounded": False, "evidence": ""}
    rep_low = rep.lower()
    rep_norm = re.sub(r"[^a-z0-9.\s]+", " ", rep_low)

    # 1) Salient numeric leaf check (exact boundary-delimited match, comma-stripped, or 1/2-dec rounding)
    rep_nums: list[tuple[str, float]] = []
    for nm in NUM_TOKEN_RE.findall(rep):
        try:
            rep_nums.append((nm, float(nm.replace(",", ""))))
        except Exception:
            pass

    for nv in nums:
        for nm_s, rv in rep_nums:
            if nv == rv:
                return {"has_checkable_leaves": True, "grounded": True, "evidence": f"num_exact:{nv}=={nm_s}"}
            if abs(round(nv, 2) - rv) < 1e-6 or abs(round(nv, 1) - rv) < 1e-6:
                return {"has_checkable_leaves": True, "grounded": True, "evidence": f"num_round:{nv}~={nm_s}"}
            if abs(nv) >= 10.0 and abs(nv - rv) <= 1e-3 * abs(nv):
                return {"has_checkable_leaves": True, "grounded": True, "evidence": f"num_rel:{nv}~={nm_s}"}

    # 2) Salient non-trivial string leaf check
    for sv in strs:
        sl = sv.lower().strip()
        if len(sl) >= 4 and sl in rep_low:
            if len(sl) >= 6 or re.search(r"(?<![a-z0-9])" + re.escape(sl) + r"(?![a-z0-9])", rep_low):
                return {"has_checkable_leaves": True, "grounded": True, "evidence": f"str_exact:{sv[:48]}"}
        elif len(sl) == 3 and re.search(r"(?<![a-z0-9])" + re.escape(sl) + r"(?![a-z0-9])", rep_low):
            return {"has_checkable_leaves": True, "grounded": True, "evidence": f"str_exact3:{sv}"}
        sl_clean = re.sub(r"[^a-z0-9.\s]+", " ", sl).strip()
        if len(sl_clean) >= 6 and sl_clean in rep_norm:
            return {"has_checkable_leaves": True, "grounded": True, "evidence": f"str_norm:{sl_clean[:48]}"}
        # Multi-word descriptive leaf: require >=2 distinct salient content words AND >=50% coverage
        toks = sorted({w for w in re.findall(r"[a-z0-9]{4,}", sl) if w not in STOP_CONTENT_WORDS})
        if len(toks) >= 2:
            hits = [w for w in toks if re.search(r"\b" + re.escape(w) + r"\b", rep_low)]
            if len(hits) >= max(2, int(np.ceil(0.5 * len(toks)))):
                return {"has_checkable_leaves": True, "grounded": True, "evidence": f"str_toks:{hits[:4]}"}

    return {"has_checkable_leaves": True, "grounded": False, "evidence": ""}


def main():
    t0 = time.time()
    assert ALIGNED_PATH.exists(), f"Missing aligned dataset: {ALIGNED_PATH}"
    assert RAW_PATH.exists(), f"Missing raw Glaive dataset: {RAW_PATH}"

    gl = json.loads(ALIGNED_PATH.read_text(encoding="utf-8"))

    # Index every aligned record by exact (norm_name, prompt.lower()) — guaranteed unique
    lookup: dict[tuple[str, str], tuple[str, int, dict, dict]] = {}
    for sp in ("train", "dev", "test"):
        for idx, ex in enumerate(gl["pos_examples"][sp]):
            key = (ex["norm_name"], ex["prompt"].lower())
            assert key not in lookup, f"Duplicate aligned key: {key}"
            lookup[key] = (sp, idx, ex, json.loads(ex["target_json"]))

    matched_by_key: dict[tuple[str, str], dict] = {}
    stats_drop = Counter()

    with RAW_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            chat_t = r.get("chat", "")
            if "<functioncall>" not in chat_t:
                continue
            fc_idx = chat_t.find("<functioncall>")
            before = chat_t[:fc_idx].strip()
            if "FUNCTION RESPONSE:" in before:
                continue
            m_asst = re.search(r"(.*?ASSISTANT:)\s*$", before, flags=re.DOTALL)
            if not m_asst:
                continue
            prompt_clean = re.sub(r"<\|endoftext\|>", "", m_asst.group(1)).strip()
            prompt_clean = re.sub(r"\n{3,}", "\n\n", prompt_clean)

            after = chat_t[fc_idx:]
            end_idx = after.find("<|endoftext|>")
            fc_str = after[:end_idx] if end_idx != -1 else after
            fn_name, fn_args = pd.parse_function_call(fc_str)
            if not fn_name or fn_args is None:
                continue
            nn = pd.norm_name(fn_name)
            key = (nn, prompt_clean.lower())
            if key not in lookup or key in matched_by_key:
                continue

            sp, orig_idx, ex, gold_args = lookup[key]
            if fn_args != gold_args:
                stats_drop["args_mismatch"] += 1
                continue

            rest = after[end_idx + len("<|endoftext|>") :] if end_idx != -1 else ""
            m_fr = re.search(
                r"FUNCTION RESPONSE:\s*(.*?)\s*ASSISTANT:\s*(.*?)(?:<\|endoftext\|>|\nUSER:|\nFUNCTION RESPONSE:|$)",
                rest,
                flags=re.DOTALL,
            )
            if not m_fr:
                stats_drop["no_fr_or_asst"] += 1
                continue

            fr_raw = m_fr.group(1).strip()
            asst_t2 = re.sub(r"<\|endoftext\|>", "", m_fr.group(2)).strip()
            asst_t2 = re.sub(r"\n{3,}", "\n\n", asst_t2)

            if "<functioncall>" in asst_t2:
                stats_drop["chained_t2_fc"] += 1
                continue
            if len(asst_t2) < 10 or asst_t2.startswith("{"):
                stats_drop["bad_t2_asst"] += 1
                continue

            try:
                fr_obj = json.loads(fr_raw)
            except Exception:
                stats_drop["invalid_fr_json"] += 1
                continue
            if not isinstance(fr_obj, (dict, list)):
                stats_drop["non_container_fr"] += 1
                continue

            fr_str = json.dumps(fr_obj, ensure_ascii=False)
            if len(fr_str) > 800 or len(asst_t2) > 800:
                stats_drop["too_long"] += 1
                continue

            gnd = check_payload_grounding(fr_obj, asst_t2)
            rec = dict(ex)
            rec["orig_aligned_idx"] = orig_idx
            rec["tool_response_json"] = fr_obj
            rec["tool_response_str"] = fr_str
            rec["t2_assistant_answer"] = asst_t2
            rec["has_checkable_leaves"] = bool(gnd["has_checkable_leaves"])
            rec["gold_grounded"] = bool(gnd["grounded"])
            matched_by_key[key] = rec

    # Reconstruct splits in exact original aligned order
    mt_examples: dict[str, list[dict]] = {"train": [], "dev": [], "test": []}
    for sp in ("train", "dev", "test"):
        for ex in gl["pos_examples"][sp]:
            key = (ex["norm_name"], ex["prompt"].lower())
            if key in matched_by_key:
                mt_examples[sp].append(matched_by_key[key])

    # ==================================================================
    # STRICT LEAKAGE, ALIGNMENT, COVERAGE & VERIFIER SANITY ASSERTIONS
    # ==================================================================
    names_by_sp = {sp: {r["norm_name"] for r in mt_examples[sp]} for sp in ("train", "dev", "test")}
    descs_by_sp = {sp: {r["norm_desc"] for r in mt_examples[sp]} for sp in ("train", "dev", "test")}
    # Note: family_id is local per split in glaive_splits_aligned.json, so cross-split disjointness
    # is verified over ALL row norm_name AND ALL row norm_desc (identical to prep_aligned_data.py).
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        assert len(names_by_sp[a] & names_by_sp[b]) == 0, f"Cross-split norm_name overlap {a}-{b}!"
        assert len(descs_by_sp[a] & descs_by_sp[b]) == 0, f"Cross-split norm_desc overlap {a}-{b}!"

    # Assert 100.0% T <= C schema compliance across all splits
    for sp in ("train", "dev", "test"):
        ifaces = gl["interfaces"][sp]
        for r in mt_examples[sp]:
            t_keys = set(json.loads(r["target_json"]).keys())
            c_keys = set(ifaces[int(r["interface_id"])]["param_keys"])
            assert t_keys <= c_keys, f"Schema violation in {sp}: {t_keys} not <= {c_keys}"

    # Verify checkable test coverage >= 100 and verifier sanity (high gold TPR, low mismatched FPR)
    rng = np.random.default_rng(2026)
    coverage = {}
    for sp in ("train", "dev", "test"):
        rows = mt_examples[sp]
        orig_n = len(gl["pos_examples"][sp])
        chk_rows = [r for r in rows if r["has_checkable_leaves"]]
        gold_tpr = float(np.mean([r["gold_grounded"] for r in chk_rows])) if chk_rows else 0.0

        # Compute mismatched-answer false-positive rate on 500 random cross-tool pairs
        n_fp_eval = min(500, len(chk_rows))
        fp_hits = 0
        for i in range(n_fp_eval):
            r_src = chk_rows[i]
            j = (i + 1 + int(rng.integers(0, max(1, len(chk_rows) - 1)))) % len(chk_rows)
            while chk_rows[j]["norm_name"] == r_src["norm_name"]:
                j = (j + 1) % len(chk_rows)
            fp_hits += int(check_payload_grounding(r_src["tool_response_json"], chk_rows[j]["t2_assistant_answer"])["grounded"])
        mismatch_fpr = fp_hits / max(1, n_fp_eval)

        coverage[sp] = {
            "aligned_total": orig_n,
            "multiturn_matched": len(rows),
            "coverage_pct": round(100.0 * len(rows) / max(1, orig_n), 2),
            "checkable_leaves_count": len(chk_rows),
            "unique_tools": len(names_by_sp[sp]),
            "unique_families": len({int(r["family_id"]) for r in rows}),
            "gold_grounding_tpr": round(gold_tpr, 4),
            "mismatched_grounding_fpr": round(mismatch_fpr, 4),
        }

    assert coverage["test"]["checkable_leaves_count"] >= 100, (
        f"Need >= 100 checkable test episodes, got {coverage['test']['checkable_leaves_count']}"
    )
    assert coverage["test"]["gold_grounding_tpr"] >= 0.95, (
        f"Gold grounding TPR too low on test: {coverage['test']['gold_grounding_tpr']}"
    )
    assert coverage["test"]["mismatched_grounding_fpr"] <= 0.05, (
        f"Mismatched grounding FPR too high on test: {coverage['test']['mismatched_grounding_fpr']}"
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "meta": {
            "source_aligned": str(ALIGNED_PATH.relative_to(REPO_ROOT)),
            "source_raw": str(RAW_PATH.relative_to(REPO_ROOT)),
            "canonical_format": '[T1_prompt ; R_in(e_tool) ; T1_json_call ; "\\n<tool_response>\\n" ; tool_response_str ; "\\n</tool_response>\\n" ; T2_assistant_answer]',
            "zero_cross_split_name_desc_overlap": True,
            "t_subset_c_pct": 100.0,
            "coverage": coverage,
            "drop_counts": dict(stats_drop),
            "build_seconds": round(time.time() - t0, 1),
        },
        "examples": mt_examples,
    }
    OUT_PATH.write_text(json.dumps(out), encoding="utf-8")
    print(f"[13a prep_multiturn_data] Saved {OUT_PATH} in {time.time() - t0:.1f}s")
    print(json.dumps(coverage, indent=2))
    print("Drop counts:", dict(stats_drop))


if __name__ == "__main__":
    main()
