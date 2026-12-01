#!/usr/bin/env python3
"""Step 3: Build schema-aligned, leakage-free glaive_splits_aligned.json.

Fixes the first-seen schema collapse bug in 12a/prep_data.py without touching
the original glaive_splits.json:
1. Decouples split/menu family identity (Union-Find over ALL row norm_name & norm_desc)
   from row-level interface identity (exact norm_name, norm_desc, sorted param_keys).
2. Drops the tiny handful (~29) of raw Glaive rows where target keys T are not a subset
   of the row's own declared schema R.
3. Asserts 100.0% T <= C on train/dev/test and 0% cross-split norm_name / norm_desc overlap
   across ALL rows (not just first-seen representatives).
"""
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP12A_DIR = REPO_ROOT / "experiments" / "12a_unified_loop"
sys.path.insert(0, str(EXP12A_DIR))
import prep_data as pd  # noqa: E402


class UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        p = self.parent.setdefault(x, x)
        while p != self.parent[p]:
            self.parent[p] = self.parent[self.parent[p]]
            p = self.parent[p]
        self.parent[x] = p
        return p

    def union(self, a: str, b: str):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def main():
    t0 = time.time()
    raw_path = pd.RAW_DIR / "glaive_v2.jsonl"
    assert raw_path.exists(), f"Missing raw dataset: {raw_path}"

    pos_by_tool: dict[str, list[dict]] = defaultdict(list)
    notool_chats: list[dict] = []
    seen_queries: set[str] = set()
    dropped_t_not_sub_r = 0

    with raw_path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            sys_t = r.get("system", "")
            chat_t = r.get("chat", "")
            user_q, asst_r = pd.parse_first_turn(chat_t)
            if not user_q or not asst_r:
                continue
            if len(user_q) < 12 or len(user_q) > 450:
                continue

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
            fn_name, fn_args = pd.parse_function_call(fc_str)
            if not fn_name or fn_args is None:
                continue

            sys_tools = pd.parse_system_tools(sys_t)
            nn = pd.norm_name(fn_name)
            matched = None
            for st in sys_tools:
                if pd.norm_name(st["name"]) == nn:
                    matched = st
                    break
            if matched is None:
                continue

            desc = re.sub(r"\s+", " ", matched["description"]).strip()
            if len(desc) < 8:
                continue
            props = matched.get("parameters", {}).get("properties", {})
            pkeys = sorted(props.keys()) if isinstance(props, dict) else []
            target_json = json.dumps(fn_args, ensure_ascii=False)
            if len(target_json) > 260:
                continue

            # Drop genuinely inconsistent raw Glaive rows (target keys not in row schema)
            if not (set(fn_args.keys()) <= set(pkeys)):
                dropped_t_not_sub_r += 1
                continue

            q_key = f"{nn}::{prompt_clean.lower()}"
            if q_key in seen_queries:
                continue
            seen_queries.add(q_key)

            nd = pd.norm_desc(desc)
            tname = matched["name"].strip()
            pkey_str = ", ".join(pkeys) if pkeys else "none"
            opt_text = f"TOOL: {tname} | {desc} | params: {pkey_str}"

            pos_by_tool[nn].append({
                "prompt": prompt_clean,
                "norm_name": nn,
                "tool_name": tname,
                "description": desc,
                "norm_desc": nd,
                "param_keys": pkeys,
                "option_text": opt_text,
                "target_json": " " + target_json,
            })

    # Union-Find over ALL row (norm_name, norm_desc) links so zero cross-split name OR desc leakage
    uf = UnionFind()
    for nn, rows in pos_by_tool.items():
        n_node = f"N::{nn}"
        uf.find(n_node)
        for row in rows:
            uf.union(n_node, f"D::{row['norm_desc']}")

    fam_to_tools: dict[str, list[str]] = defaultdict(list)
    for nn in sorted(pos_by_tool.keys()):
        fam_to_tools[uf.find(f"N::{nn}")].append(nn)

    largest_fams = sorted(
        ((len(nns), sum(len(pos_by_tool[nn]) for nn in nns), nns[:5]) for nns in fam_to_tools.values()),
        reverse=True,
    )[:8]
    print(f"[aligned prep] parsed tools={len(pos_by_tool)} families={len(fam_to_tools)} dropped(T not<= R)={dropped_t_not_sub_r}")
    print(f"[aligned prep] largest Union-Find families (n_tools, n_rows, sample): {largest_fams}")

    # Frequency-stratified 80/10/10 split over families (same block-10 method as prep_data.py)
    fam_keys = sorted(
        fam_to_tools.keys(),
        key=lambda fk: (-sum(len(pos_by_tool[nn]) for nn in fam_to_tools[fk]), fk),
    )
    rng = np.random.default_rng(2026)
    split_fams = {"train": [], "dev": [], "test": []}
    for b_start in range(0, len(fam_keys), 10):
        block = list(fam_keys[b_start : b_start + 10])
        rng.shuffle(block)
        for j, fk in enumerate(block):
            if j == 0 and len(block) >= 2:
                split_fams["test"].append(fk)
            elif j == 1 and len(block) >= 3:
                split_fams["dev"].append(fk)
            else:
                split_fams["train"].append(fk)

    tools_by_split: dict[str, list[dict]] = {}
    interfaces_by_split: dict[str, list[dict]] = {}
    pos_by_split: dict[str, list[dict]] = {}
    all_names: dict[str, set[str]] = {}
    all_descs: dict[str, set[str]] = {}

    for sp_name, fks in split_fams.items():
        tlist = []
        ilist = []
        elist = []
        iface_map: dict[tuple, int] = {}
        cap = 250 if sp_name == "train" else 150

        for fam_idx, fk in enumerate(fks):
            for nn in sorted(fam_to_tools[fk]):
                tid = len(tlist)
                exs = list(pos_by_tool[nn])
                rng.shuffle(exs)
                kept = exs[:cap]

                # Register all unique interfaces actually present in kept rows
                iface_counts = Counter()
                iface_ids_for_tool: list[int] = []
                for ex in kept:
                    ikey = (nn, ex["norm_desc"], tuple(ex["param_keys"]))
                    if ikey not in iface_map:
                        iid = len(ilist)
                        iface_map[ikey] = iid
                        ilist.append({
                            "interface_id": iid,
                            "tool_id": tid,
                            "family_id": fam_idx,
                            "name": ex["tool_name"],
                            "norm_name": nn,
                            "description": ex["description"],
                            "norm_desc": ex["norm_desc"],
                            "param_keys": ex["param_keys"],
                            "option_text": ex["option_text"],
                            "count": 0,
                        })
                        iface_ids_for_tool.append(iid)
                    iid = iface_map[ikey]
                    ilist[iid]["count"] += 1
                    iface_counts[iid] += 1

                    ex_out = dict(ex)
                    ex_out["tool_id"] = tid
                    ex_out["family_id"] = fam_idx
                    ex_out["interface_id"] = iid
                    elist.append(ex_out)

                # Canonical tool entry uses the most frequent interface as its default representative
                rep_iid = iface_counts.most_common(1)[0][0]
                rep = ilist[rep_iid]
                tlist.append({
                    "id": tid,
                    "family_id": fam_idx,
                    "name": rep["name"],
                    "norm_name": nn,
                    "description": rep["description"],
                    "norm_desc": rep["norm_desc"],
                    "param_keys": rep["param_keys"],
                    "option_text": rep["option_text"],
                    "default_interface_id": rep_iid,
                    "interface_ids": iface_ids_for_tool,
                })

        rng.shuffle(elist)
        nbrs = pd.build_hard_neighbors(tlist, top_k=20)
        for tid, nb in enumerate(nbrs):
            # Exclude tools in the same Union-Find family from hard_neighbors (prevents semantic-duplicate false negatives)
            my_fam = tlist[tid]["family_id"]
            tlist[tid]["hard_neighbors"] = [j for j in nb if tlist[j]["family_id"] != my_fam]

        tools_by_split[sp_name] = tlist
        interfaces_by_split[sp_name] = ilist
        pos_by_split[sp_name] = elist
        all_names[sp_name] = {ex["norm_name"] for ex in elist}
        all_descs[sp_name] = {ex["norm_desc"] for ex in elist}

    # STRICT ASSERTIONS: zero overlap across ALL rows & 100.0% T <= C
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        assert len(all_names[a] & all_names[b]) == 0, f"Name overlap {a}-{b}"
        assert len(all_descs[a] & all_descs[b]) == 0, f"Desc overlap {a}-{b}"

    for sp_name in ("train", "dev", "test"):
        ifaces = interfaces_by_split[sp_name]
        for ex in pos_by_split[sp_name]:
            t_keys = set(json.loads(ex["target_json"]).keys())
            c_keys = set(ifaces[ex["interface_id"]]["param_keys"])
            assert t_keys <= c_keys, f"Alignment violation in {sp_name}: {t_keys} not <= {c_keys}"

    rng.shuffle(notool_chats)
    nc = len(notool_chats)
    nc_tr = int(round(0.80 * nc))
    nc_dv = int(round(0.10 * nc))
    notool_by_split = {
        "train": notool_chats[:nc_tr],
        "dev": notool_chats[nc_tr : nc_tr + nc_dv],
        "test": notool_chats[nc_tr + nc_dv :],
    }

    out_path = pd.DATA_DIR / "glaive_splits_aligned.json"
    out = {
        "meta": {
            "schema_aligned": True,
            "t_subset_c_pct": 100.0,
            "dropped_raw_t_not_sub_r": dropped_t_not_sub_r,
            "zero_row_level_name_desc_overlap": True,
        },
        "tools": tools_by_split,
        "interfaces": interfaces_by_split,
        "pos_examples": pos_by_split,
        "notool_chat": notool_by_split,
    }
    out_path.write_text(json.dumps(out), encoding="utf-8")

    stats = {
        sp: {
            "families": len({t["family_id"] for t in tools_by_split[sp]}),
            "tools": len(tools_by_split[sp]),
            "interfaces": len(interfaces_by_split[sp]),
            "pos": len(pos_by_split[sp]),
            "notool": len(notool_by_split[sp]),
        }
        for sp in ("train", "dev", "test")
    }
    print(f"[aligned prep] Saved {out_path} in {time.time() - t0:.1f}s")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
