#!/usr/bin/env python3
"""Build strictly family-disjoint, zero-leakage agentic datasets for 13c_v2_agentic_loop.

Generates in experiments/13c_v2_agentic_loop/data/ (gitignored) + writes a tracked manifest
experiments/13c_v2_agentic_loop/data_manifest.json:
  1. glaive_enriched_13c.json:
     1-to-1 schema enrichment of glaive_splits_aligned.json + glaive_multiturn_aligned.json
     recovering 100% of `required` parameter lists and per-param `(type, enum, desc)` metadata
     from raw glaive_v2.jsonl. Level-1 E_opt includes `| REQ: ...` (0.0 prompt tokens) and
     Level-2 E_opt includes `PARAM: <tool> | <key> | <type> | <desc>` (0.0 prompt tokens).
     Also extracts natural Glaive multi-turn clarify-then-execute dialogs strictly from `train`.
  2. chains_2hop_aligned.json:
     Strictly family-disjoint train / dev / test conditional 2-hop tool chains (~60% data-dependent
     where call_2 consumes an unpredictable value from <tool_response_1>; ~40% sequential dual-intent).
     Test split has >= 50 episodes (>= 30 data-dep, >= 20 dual-intent) with 0 family/name/desc overlap.
  3. clarify_pairs_aligned.json:
     Strictly family-disjoint train / dev / test 3-way abstention minimal pairs (complete vs
     missing-1-required-arg twins sharing the identical unseen tool & M=16 menu, varying required
     counts/types + optional params so prompt-length shortcuts fail; deterministic clarify_keywords).
     Test split has 40 minimal pairs = 80 episodes.
  4. typed_nested_aligned.json:
     Strictly family-disjoint train / dev / test typed & nested Level-2 execution suite covering
     all 6 JSON value categories (integer, number/float, boolean, enum, array, nested object) with
     deterministic mock-executor specs. Test split has 60 unseen tools (10 per category).
  5. expanded_steering_cues_13c.json:
     Expanded train-only steering cue paraphrases (>= 12 distinct phrasings/mode) with strict
     programmatic assertions: 0 overlap with dev/test cues, 0 >=3-word n-gram overlap with test cues,
     and explicit assertion that "francophone" appears nowhere in train or dev cue lists.
"""
import hashlib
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
EXP12F_DIR = REPO_ROOT / "experiments" / "12f_v1_1_fixes"
EXP13A_DIR = REPO_ROOT / "experiments" / "13a_v2_multiturn_l2"

sys.path.insert(0, str(EXP12A_DIR))
sys.path.insert(0, str(EXP12F_DIR))
sys.path.insert(0, str(EXP13A_DIR))

import prep_data as pd  # noqa: E402
import train_12f as t12f  # noqa: E402
import eval_13a_v2_multiturn_l2 as e13a  # noqa: E402
import prep_multiturn_data as pmd  # noqa: E402

STEERING_MODES = t12f.STEERING_MODES
ALIGNED_PATH = EXP12A_DIR / "data" / "glaive_splits_aligned.json"
RAW_PATH = EXP12A_DIR / "data" / "raw_hf" / "glaive_v2.jsonl"
STEER_PATH = EXP12A_DIR / "data" / "steering_splits.json"
MT13A_PATH = EXP13A_DIR / "data" / "glaive_multiturn_aligned.json"

DATA_DIR = HERE / "data"
MANIFEST_PATH = HERE / "data_manifest.json"


# ==============================================================================
# CANONICAL ZERO-PROMPT E_opt FORMATTERS (SHARED WITH TRAIN & EVAL)
# ==============================================================================

def format_tool_option_text_13c(name: str, desc: str, param_keys: list[str], required_keys: list[str]) -> str:
    p_str = ", ".join(param_keys) if param_keys else "none"
    r_str = ", ".join(required_keys) if required_keys else "none"
    return f"TOOL: {name} | {desc} | params: {p_str} | REQ: {r_str}"


def format_param_option_text_13c(tool_name: str, key: str, ptype: str = "string", pdesc: str = "") -> str:
    pt = (ptype or "string").strip()
    pd_clean = re.sub(r"\s+", " ", (pdesc or "")).strip()[:64]
    if pd_clean:
        return f"PARAM: {tool_name} | {key} | {pt} | {pd_clean}"
    return f"PARAM: {tool_name} | {key} | {pt}"


def make_tool_spec(
    name: str,
    desc: str,
    params: dict[str, dict],
    required: list[str],
) -> dict:
    """Construct a canonical tool interface spec compatible with Level-1 and recursive Level-2 E_opt."""
    pkeys = sorted(params.keys())
    req = sorted(k for k in required if k in params)
    pspecs = {}
    for k in pkeys:
        sp = params[k]
        entry = {"type": sp["type"], "desc": sp.get("desc", "")}
        if "enum" in sp:
            entry["enum"] = list(sp["enum"])
            entry["type"] = "enum:[" + ",".join(str(x) for x in sp["enum"]) + "]"
        if "sub_params" in sp:
            sub = {}
            for sk in sorted(sp["sub_params"].keys()):
                ssp = sp["sub_params"][sk]
                sub[sk] = {"type": ssp["type"], "desc": ssp.get("desc", "")}
            entry["sub_params"] = sub
            entry["sub_keys"] = sorted(sub.keys())
            sub_sig = ",".join(f"{sk}:{sub[sk]['type']}" for sk in entry["sub_keys"])
            entry["type"] = f"object:{{{sub_sig}}}"
        pspecs[k] = entry
    return {
        "name": name,
        "norm_name": pd.norm_name(name),
        "description": desc,
        "norm_desc": pd.norm_desc(desc),
        "param_keys": pkeys,
        "required_keys": req,
        "param_specs": pspecs,
        "option_text": format_tool_option_text_13c(name, desc, pkeys, req),
    }


# ==============================================================================
# 1. ENRICH GLAIVE ALIGNED & EXTRACT NATURAL TRAIN CLARIFY DIALOGS
# ==============================================================================

def build_enriched_glaive() -> tuple[dict, dict, set[str], set[str]]:
    gl = json.loads(ALIGNED_PATH.read_text(encoding="utf-8"))
    mt = json.loads(MT13A_PATH.read_text(encoding="utf-8"))

    # Recover exact `required` & per-param `(type, enum, desc)` for 100% of aligned interfaces
    iface_keys = {}
    for sp in ("train", "dev", "test"):
        for it in gl["interfaces"][sp]:
            k = (it["norm_name"], it["norm_desc"], tuple(it["param_keys"]))
            iface_keys[k] = (sp, int(it["interface_id"]))

    recovered = {}
    with RAW_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if "<functioncall>" not in r.get("chat", ""):
                continue
            for st in pd.parse_system_tools(r.get("system", "")):
                nn = pd.norm_name(st["name"])
                desc = re.sub(r"\s+", " ", st["description"]).strip()
                nd = pd.norm_desc(desc)
                params = st.get("parameters") or {}
                if not isinstance(params, dict):
                    params = {}
                props = params.get("properties") or {}
                pkeys = tuple(sorted(props.keys())) if isinstance(props, dict) else ()
                k = (nn, nd, pkeys)
                if k in iface_keys and k not in recovered:
                    req = params.get("required") or []
                    req = sorted(x for x in req if isinstance(x, str) and x in pkeys) if isinstance(req, list) else []
                    pspecs = {}
                    for pk in pkeys:
                        sd = props.get(pk) or {}
                        t_str = sd.get("type", "string") if isinstance(sd, dict) else "string"
                        en = sd.get("enum") if isinstance(sd, dict) else None
                        if isinstance(en, list) and en:
                            t_str = "enum:[" + ",".join(str(x) for x in en[:6]) + "]"
                        elif t_str == "array" and isinstance(sd, dict) and isinstance(sd.get("items"), dict):
                            it_t = sd["items"].get("type", "string")
                            t_str = f"array<{it_t}>"
                        d_str = re.sub(r"\s+", " ", str(sd.get("description", ""))).strip()[:64] if isinstance(sd, dict) else ""
                        pspecs[pk] = {"type": str(t_str), "desc": d_str}
                    recovered[k] = {"required_keys": req, "param_specs": pspecs}

    for sp in ("train", "dev", "test"):
        n_rec = 0
        for it in gl["interfaces"][sp]:
            k = (it["norm_name"], it["norm_desc"], tuple(it["param_keys"]))
            assert k in recovered, f"Failed schema recovery in {sp}: {k}"
            n_rec += 1
            meta = recovered[k]
            it["required_keys"] = meta["required_keys"]
            it["param_specs"] = meta["param_specs"]
            it["option_text"] = format_tool_option_text_13c(
                it["name"], it["description"], it["param_keys"], it["required_keys"]
            )
        assert n_rec == len(gl["interfaces"][sp])

        # Update default tool option_text too
        ifaces = gl["interfaces"][sp]
        for t in gl["tools"][sp]:
            rep = ifaces[int(t["default_interface_id"])]
            t["required_keys"] = rep["required_keys"]
            t["param_specs"] = rep["param_specs"]
            t["option_text"] = rep["option_text"]

        # Update pos_examples option_text
        for ex in gl["pos_examples"][sp]:
            rep = ifaces[int(ex["interface_id"])]
            ex["required_keys"] = rep["required_keys"]
            ex["option_text"] = rep["option_text"]

    # Extract natural multi-turn clarify-then-execute dialogs STRICTLY from train!
    nat_clarify_train = []
    tr_ifaces = gl["interfaces"]["train"]
    pat_clar = re.compile(r"^USER:\s*(.*?)\n+ASSISTANT:\s*(.*?)\n+USER:\s*(.*?)\n+ASSISTANT:\s*$", flags=re.DOTALL)
    for ex in gl["pos_examples"]["train"]:
        m = pat_clar.match(ex["prompt"].strip())
        if not m:
            continue
        u1, a1, u2 = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
        iface = tr_ifaces[int(ex["interface_id"])]
        if "?" not in a1 or len(a1) < 15 or len(a1) > 260 or len(u1) < 10 or len(u2) < 3:
            continue
        if not iface["required_keys"]:
            continue
        nat_clarify_train.append({
            "t1_prompt": f"USER: {u1}\n\nASSISTANT:",
            "clarify_question": " " + a1,
            "t2_followup": f"\n\nUSER: {u2}\n\nASSISTANT:",
            "tool_id": int(ex["tool_id"]),
            "interface_id": int(ex["interface_id"]),
            "family_id": int(ex["family_id"]),
            "tool_name": ex["tool_name"],
            "target_json": ex["target_json"],
            "param_keys": ex["param_keys"],
            "required_keys": iface["required_keys"],
        })

    # Attach updated option_text to multiturn examples too
    mt_out = {"meta": mt["meta"], "examples": {}}
    for sp in ("train", "dev", "test"):
        ifaces = gl["interfaces"][sp]
        rows = []
        for ex in mt["examples"][sp]:
            ec = dict(ex)
            rep = ifaces[int(ec["interface_id"])]
            ec["required_keys"] = rep["required_keys"]
            ec["option_text"] = rep["option_text"]
            rows.append(ec)
        mt_out["examples"][sp] = rows

    gl["natural_clarify_train"] = nat_clarify_train
    gl["multiturn_examples"] = mt_out["examples"]
    gl["meta"]["enriched_13c_req_and_types"] = True

    all_gl_names = {it["norm_name"] for sp in ("train", "dev", "test") for it in gl["interfaces"][sp]}
    all_gl_descs = {it["norm_desc"] for sp in ("train", "dev", "test") for it in gl["interfaces"][sp]}
    stats = {
        "interfaces_recovered_pct": 100.0,
        "train_ifaces": len(gl["interfaces"]["train"]),
        "dev_ifaces": len(gl["interfaces"]["dev"]),
        "test_ifaces": len(gl["interfaces"]["test"]),
        "natural_clarify_train": len(nat_clarify_train),
        "mt_1hop_train": len(mt_out["examples"]["train"]),
        "mt_1hop_dev": len(mt_out["examples"]["dev"]),
        "mt_1hop_test": len(mt_out["examples"]["test"]),
    }
    return gl, stats, all_gl_names, all_gl_descs


# ==============================================================================
# 2. FAMILY-DISJOINT CONDITIONAL 2-HOP TOOL CHAINS (chains_2hop_aligned.json)
# ==============================================================================

def _build_2hop_chain_families() -> dict[str, list[dict]]:
    """Define 36 strictly family-disjoint 2-hop tool-chain families (22 train / 6 dev / 8 test).

    Every family has unique tool names and descriptions with ZERO overlap with Glaive or any other split.
    Each family generator takes an RNG and returns deterministic randomized instances with unpredictable
    <tool_response_1> values consumed by call_2 (for data_dependent chains).
    """

    def _spec(name, desc, params, req):
        return make_tool_spec(name, desc, params, req)

    def _pick(rng, seq):
        return seq[int(rng.integers(0, len(seq)))]

    # ---- Helper generators for data-dependent and dual-intent families ----
    train_fams = [
        # 14 TRAIN DATA-DEPENDENT FAMILIES
        {
            "family": "tr_battery_range",
            "kind": "data_dependent",
            "t1": _spec("lookup_vehicle_wh_km", "Fetch energy consumption in Wh/km for an electric vehicle model", {"ev_model": {"type": "string", "desc": "Electric vehicle model name"}}, ["ev_model"]),
            "t2": _spec("estimate_pack_range", "Compute driving range in km from battery kWh and Wh/km consumption", {"pack_kwh": {"type": "number", "desc": "Battery pack capacity in kWh"}, "wh_per_km": {"type": "number", "desc": "Consumption in Wh per km"}}, ["pack_kwh", "wh_per_km"]),
            "gen": lambda rng: (lambda mdl, kwh, wh: {
                "prompt": f"USER: Look up the Wh/km energy consumption for the {mdl} and estimate the driving range of a {kwh} kWh battery pack.\n\nASSISTANT:",
                "c1": {"ev_model": mdl},
                "r1": {"wh_per_km": wh},
                "c2": {"pack_kwh": kwh, "wh_per_km": wh},
                "r2": {"range_km": round((kwh * 1000.0) / wh, 1)},
                "handoff_key": "wh_per_km", "handoff_val": wh,
                "ans": f"The {mdl} uses {wh} Wh/km, giving a {kwh} kWh pack an estimated range of {round((kwh * 1000.0) / wh, 1)} km.",
            })(_pick(rng, ["VoltX-4", "NordEV-S", "Strato-E", "Kestrel-GT", "Aether-2"]), round(float(rng.uniform(48.0, 105.0)), 1), int(rng.integers(135, 225))),
        },
        {
            "family": "tr_badge_access",
            "kind": "data_dependent",
            "t1": _spec("fetch_staff_badge", "Retrieve employee badge identifier from staff directory", {"staff_name": {"type": "string", "desc": "Employee full name"}}, ["staff_name"]),
            "t2": _spec("verify_zone_clearance", "Check security wing clearance for a staff badge ID", {"badge_id": {"type": "string", "desc": "Staff badge identifier"}, "wing": {"type": "string", "desc": "Building security wing"}}, ["badge_id", "wing"]),
            "gen": lambda rng: (lambda nm, wg, bid, ok: {
                "prompt": f"USER: Look up {nm}'s staff badge ID and check whether they have clearance for {wg}.\n\nASSISTANT:",
                "c1": {"staff_name": nm},
                "r1": {"badge_id": bid},
                "c2": {"badge_id": bid, "wing": wg},
                "r2": {"cleared": ok, "tier": "Level-3" if ok else "Level-1"},
                "handoff_key": "badge_id", "handoff_val": bid,
                "ans": f"{nm} (badge {bid}) is {'cleared (Level-3)' if ok else 'not cleared (Level-1)'} for {wg}.",
            })(str(rng.choice(["Elena Vance", "Marcus Cole", "Priya Nair", "Tomasz Nowak", "Hana Sato", "Devon Brooks"])), str(rng.choice(["North Lab", "Server Vault", "Cleanroom B", "Roof Deck"])), f"BDG-{int(rng.integers(1000, 9999))}", bool(rng.integers(0, 2))),
        },
        {
            "family": "tr_isbn_shelf",
            "kind": "data_dependent",
            "t1": _spec("resolve_book_isbn", "Find the catalog ISBN code for a book title", {"book_title": {"type": "string", "desc": "Exact book title"}}, ["book_title"]),
            "t2": _spec("count_branch_copies", "Count available library copies using an ISBN code", {"isbn_code": {"type": "string", "desc": "Catalog ISBN code"}, "branch": {"type": "string", "desc": "Library branch name"}}, ["isbn_code", "branch"]),
            "gen": lambda rng: (lambda bt, br, isbn, cnt: {
                "prompt": f"USER: Find the ISBN for \"{bt}\" and then check how many copies are available at the {br} branch.\n\nASSISTANT:",
                "c1": {"book_title": bt},
                "r1": {"isbn_code": isbn},
                "c2": {"isbn_code": isbn, "branch": br},
                "r2": {"available_copies": cnt},
                "handoff_key": "isbn_code", "handoff_val": isbn,
                "ans": f"\"{bt}\" (ISBN {isbn}) currently has {cnt} available copies at the {br} branch.",
            })(str(rng.choice(["Solaris", "Dune Messiah", "Invisible Cities", "Neuromancer", "Ficciones"])), str(rng.choice(["Central", "Westside", "Harbor", "Midtown"])), f"978-{int(rng.integers(100000, 999999))}", int(rng.integers(1, 14))),
        },
        {
            "family": "tr_zip_parcel",
            "kind": "data_dependent",
            "t1": _spec("lookup_postal_zone", "Map a postal code to its domestic freight zone number", {"postal_code": {"type": "string", "desc": "Destination postal code"}}, ["postal_code"]),
            "t2": _spec("quote_freight_tariff", "Quote shipping cost from package weight and freight zone", {"weight_kg": {"type": "number", "desc": "Parcel weight in kilograms"}, "freight_zone": {"type": "integer", "desc": "Numeric freight zone"}}, ["weight_kg", "freight_zone"]),
            "gen": lambda rng: (lambda pc, wt, zn: {
                "prompt": f"USER: Look up the freight zone for postal code {pc} and quote shipping for a {wt} kg parcel to that zone.\n\nASSISTANT:",
                "c1": {"postal_code": pc},
                "r1": {"freight_zone": zn},
                "c2": {"weight_kg": wt, "freight_zone": zn},
                "r2": {"fee_usd": round(4.5 + wt * zn * 0.8, 2)},
                "handoff_key": "freight_zone", "handoff_val": zn,
                "ans": f"Postal code {pc} is in freight zone {zn}, and shipping a {wt} kg parcel costs ${round(4.5 + wt * zn * 0.8, 2)}.",
            })(f"{int(rng.integers(10000, 99999))}", round(float(rng.uniform(1.5, 18.0)), 1), int(rng.integers(2, 9))),
        },
        {
            "family": "tr_tax_net",
            "kind": "data_dependent",
            "t1": _spec("lookup_income_bracket", "Fetch the marginal tax rate percentage for a region and gross income", {"region": {"type": "string", "desc": "Tax jurisdiction"}, "gross_pay": {"type": "integer", "desc": "Annual gross income"}}, ["region", "gross_pay"]),
            "t2": _spec("compute_after_tax", "Compute net annual pay from gross pay and tax rate percentage", {"gross_pay": {"type": "integer", "desc": "Annual gross income"}, "tax_pct": {"type": "number", "desc": "Tax rate percentage"}}, ["gross_pay", "tax_pct"]),
            "gen": lambda rng: (lambda rg, gp, tp: {
                "prompt": f"USER: Find the tax rate for {rg} at ${gp} gross income and calculate the after-tax net pay.\n\nASSISTANT:",
                "c1": {"region": rg, "gross_pay": gp},
                "r1": {"tax_pct": tp},
                "c2": {"gross_pay": gp, "tax_pct": tp},
                "r2": {"net_pay": round(gp * (1.0 - tp / 100.0), 2)},
                "handoff_key": "tax_pct", "handoff_val": tp,
                "ans": f"In {rg}, the tax rate at ${gp} is {tp}%, leaving an after-tax net pay of ${round(gp * (1.0 - tp / 100.0), 2)}.",
            })(str(rng.choice(["Ontario", "Bavaria", "Texas", "Victoria", "Oregon"])), int(rng.integers(45, 180)) * 1000, round(float(rng.uniform(14.0, 36.0)), 1)),
        },
        {
            "family": "tr_vin_recall",
            "kind": "data_dependent",
            "t1": _spec("fetch_plate_vin", "Resolve a license plate to its 17-character vehicle VIN", {"plate_no": {"type": "string", "desc": "Vehicle license plate"}}, ["plate_no"]),
            "t2": _spec("query_vin_recalls", "Retrieve open manufacturer safety recalls for a vehicle VIN", {"vin": {"type": "string", "desc": "Vehicle identification number"}}, ["vin"]),
            "gen": lambda rng: (lambda pl, vin, nrec: {
                "prompt": f"USER: Resolve license plate {pl} to its VIN and check if there are any open safety recalls for it.\n\nASSISTANT:",
                "c1": {"plate_no": pl},
                "r1": {"vin": vin},
                "c2": {"vin": vin},
                "r2": {"open_recalls": nrec},
                "handoff_key": "vin", "handoff_val": vin,
                "ans": f"Plate {pl} maps to VIN {vin}, which has {nrec} open safety recall(s).",
            })(f"{rng.choice(['KTR','MXL','VNP','BZD'])}-{int(rng.integers(100, 999))}", f"1HGCM{int(rng.integers(100000, 999999))}", int(rng.integers(0, 4))),
        },
        {
            "family": "tr_sku_reserve",
            "kind": "data_dependent",
            "t1": _spec("find_catalog_sku", "Look up the warehouse SKU code for a hardware item name", {"item_name": {"type": "string", "desc": "Hardware item name"}}, ["item_name"]),
            "t2": _spec("allocate_depot_stock", "Reserve units of a warehouse SKU from a depot", {"sku_code": {"type": "string", "desc": "Warehouse SKU code"}, "units": {"type": "integer", "desc": "Units to reserve"}}, ["sku_code", "units"]),
            "gen": lambda rng: (lambda it, u, sku, rem: {
                "prompt": f"USER: Find the warehouse SKU for \"{it}\" and reserve {u} units from stock.\n\nASSISTANT:",
                "c1": {"item_name": it},
                "r1": {"sku_code": sku},
                "c2": {"sku_code": sku, "units": u},
                "r2": {"reserved": u, "remaining_stock": rem},
                "handoff_key": "sku_code", "handoff_val": sku,
                "ans": f"Reserved {u} units of \"{it}\" (SKU {sku}); {rem} units remain in depot stock.",
            })(str(rng.choice(["Thermal Paste Tube", "M3 Brass Standoff", "USB-C Capture Dongle", "24V Stepper Driver", "DIN Rail Relay"])), int(rng.integers(2, 25)), f"SKU-{int(rng.integers(1000, 9999))}", int(rng.integers(10, 180))),
        },
        {
            "family": "tr_sensor_norm",
            "kind": "data_dependent",
            "t1": _spec("get_probe_offset", "Retrieve zero-point calibration offset for a lab sensor ID", {"probe_id": {"type": "string", "desc": "Sensor probe identifier"}}, ["probe_id"]),
            "t2": _spec("correct_probe_reading", "Apply a calibration offset to a raw sensor reading", {"raw_value": {"type": "number", "desc": "Unadjusted sensor reading"}, "cal_offset": {"type": "number", "desc": "Calibration offset value"}}, ["raw_value", "cal_offset"]),
            "gen": lambda rng: (lambda pid, rv, off: {
                "prompt": f"USER: Fetch the calibration offset for sensor {pid} and correct the raw reading of {rv}.\n\nASSISTANT:",
                "c1": {"probe_id": pid},
                "r1": {"cal_offset": off},
                "c2": {"raw_value": rv, "cal_offset": off},
                "r2": {"calibrated_value": round(rv + off, 3)},
                "handoff_key": "cal_offset", "handoff_val": off,
                "ans": f"Sensor {pid} has a calibration offset of {off}, giving a corrected reading of {round(rv + off, 3)}.",
            })(f"PRB-{int(rng.integers(10, 99))}", round(float(rng.uniform(20.0, 95.0)), 2), round(float(rng.uniform(-2.5, 2.5)), 2)),
        },
        {
            "family": "tr_iata_runway",
            "kind": "data_dependent",
            "t1": _spec("resolve_airfield_code", "Look up the 3-letter IATA airport code for a city", {"city": {"type": "string", "desc": "City name"}}, ["city"]),
            "t2": _spec("fetch_runway_advisory", "Check active runway wind and delay advisory for an IATA airport code", {"iata_code": {"type": "string", "desc": "3-letter IATA code"}}, ["iata_code"]),
            "gen": lambda rng: (lambda ct, cd, dl: {
                "prompt": f"USER: Look up the IATA airport code for {ct} and check its current runway delay advisory.\n\nASSISTANT:",
                "c1": {"city": ct},
                "r1": {"iata_code": cd},
                "c2": {"iata_code": cd},
                "r2": {"avg_delay_min": dl},
                "handoff_key": "iata_code", "handoff_val": cd,
                "ans": f"{ct}'s airport code is {cd}, with an average runway delay of {dl} minutes.",
            })(*_pick(rng, [("Lisbon", "LIS"), ("Helsinki", "HEL"), ("Prague", "PRG"), ("Warsaw", "WAW"), ("Vienna", "VIE")]), int(rng.integers(0, 45))),
        },
        {
            "family": "tr_promo_total",
            "kind": "data_dependent",
            "t1": _spec("lookup_voucher_pct", "Look up the discount percentage for a promotional voucher code", {"voucher_code": {"type": "string", "desc": "Voucher code"}}, ["voucher_code"]),
            "t2": _spec("apply_voucher_total", "Calculate final cart total after a voucher discount percentage", {"subtotal": {"type": "number", "desc": "Pre-discount cart subtotal"}, "discount_pct": {"type": "number", "desc": "Discount percentage"}}, ["subtotal", "discount_pct"]),
            "gen": lambda rng: (lambda vc, sub, pct: {
                "prompt": f"USER: Check the discount percentage for voucher {vc} and apply it to a ${sub} cart subtotal.\n\nASSISTANT:",
                "c1": {"voucher_code": vc},
                "r1": {"discount_pct": pct},
                "c2": {"subtotal": sub, "discount_pct": pct},
                "r2": {"final_total": round(sub * (1.0 - pct / 100.0), 2)},
                "handoff_key": "discount_pct", "handoff_val": pct,
                "ans": f"Voucher {vc} provides {pct}% off, reducing the ${sub} subtotal to ${round(sub * (1.0 - pct / 100.0), 2)}.",
            })(f"SAVE{int(rng.integers(10, 99))}", round(float(rng.uniform(40.0, 450.0)), 2), int(rng.choice([10, 15, 20, 25, 30]))),
        },
        {
            "family": "tr_host_uptime",
            "kind": "data_dependent",
            "t1": _spec("resolve_cluster_ip", "Resolve a service cluster hostname to its internal IPv4 address", {"hostname": {"type": "string", "desc": "Cluster hostname"}}, ["hostname"]),
            "t2": _spec("query_node_sla", "Fetch 30-day uptime SLA percentage for an internal IPv4 address", {"ipv4_addr": {"type": "string", "desc": "Internal IPv4 address"}}, ["ipv4_addr"]),
            "gen": lambda rng: (lambda hn, ip, sla: {
                "prompt": f"USER: Resolve {hn} to its internal IP address and query its 30-day uptime SLA.\n\nASSISTANT:",
                "c1": {"hostname": hn},
                "r1": {"ipv4_addr": ip},
                "c2": {"ipv4_addr": ip},
                "r2": {"uptime_pct": sla},
                "handoff_key": "ipv4_addr", "handoff_val": ip,
                "ans": f"Host {hn} resolves to {ip} with a 30-day uptime SLA of {sla}%.",
            })(str(rng.choice(["auth-eu.internal", "search-us.internal", "cache-ap.internal", "ingest-core.internal"])), f"10.{int(rng.integers(1,250))}.{int(rng.integers(1,250))}.{int(rng.integers(2,250))}", round(float(rng.uniform(99.1, 99.99)), 2)),
        },
        {
            "family": "tr_alloy_mass",
            "kind": "data_dependent",
            "t1": _spec("lookup_alloy_density", "Fetch density in g/cm3 for a metal alloy name", {"alloy": {"type": "string", "desc": "Metal alloy name"}}, ["alloy"]),
            "t2": _spec("compute_part_mass", "Calculate component mass from volume in cm3 and density in g/cm3", {"volume_cm3": {"type": "number", "desc": "Part volume in cubic cm"}, "density_gcm3": {"type": "number", "desc": "Material density in g/cm3"}}, ["volume_cm3", "density_gcm3"]),
            "gen": lambda rng: (lambda al, vol, den: {
                "prompt": f"USER: Look up the density of {al} and calculate the mass of a {vol} cm3 part made from it.\n\nASSISTANT:",
                "c1": {"alloy": al},
                "r1": {"density_gcm3": den},
                "c2": {"volume_cm3": vol, "density_gcm3": den},
                "r2": {"mass_g": round(vol * den, 2)},
                "handoff_key": "density_gcm3", "handoff_val": den,
                "ans": f"{al} has a density of {den} g/cm3, so a {vol} cm3 part weighs {round(vol * den, 2)} g.",
            })(str(rng.choice(["Ti-6Al-4V", "Al-6061", "Inconel-718", "Brass-C360", "Steel-316L"])), round(float(rng.uniform(5.0, 120.0)), 1), round(float(rng.uniform(2.6, 8.9)), 2)),
        },
        {
            "family": "tr_course_prereq",
            "kind": "data_dependent",
            "t1": _spec("fetch_course_prereq", "Look up the prerequisite course code for a university course", {"course_code": {"type": "string", "desc": "Target course code"}}, ["course_code"]),
            "t2": _spec("check_student_credit", "Verify whether a student holds credit for a specific course code", {"student_id": {"type": "string", "desc": "Student ID"}, "req_course": {"type": "string", "desc": "Required prerequisite course code"}}, ["student_id", "req_course"]),
            "gen": lambda rng: (lambda cc, prq, sid, has_c: {
                "prompt": f"USER: Find the prerequisite for {cc} and check whether student {sid} already has credit for that prerequisite.\n\nASSISTANT:",
                "c1": {"course_code": cc},
                "r1": {"req_course": prq},
                "c2": {"student_id": sid, "req_course": prq},
                "r2": {"credit_verified": has_c, "credit_status": "verified" if has_c else "missing", "credits_earned": 3 if has_c else 0},
                "handoff_key": "req_course", "handoff_val": prq,
                "ans": f"The prerequisite for {cc} is {prq}, and student {sid} has credit status {'verified (3 credits)' if has_c else 'missing (0 credits)'}.",
            })(*_pick(rng, [("CS410", "CS220"), ("EE350", "EE140"), ("MATH405", "MATH215"), ("BIO330", "BIO110")]), f"STU-{int(rng.integers(1000, 9999))}", bool(rng.integers(0, 2))),
        },
        {
            "family": "tr_drug_chart",
            "kind": "data_dependent",
            "t1": _spec("fetch_rx_active_med", "Fetch a patient's current primary prescription medication name", {"chart_no": {"type": "string", "desc": "Patient chart number"}}, ["chart_no"]),
            "t2": _spec("check_med_conflict", "Screen two medications for known pharmacological conflicts", {"current_med": {"type": "string", "desc": "Current prescription name"}, "new_med": {"type": "string", "desc": "Proposed medication name"}}, ["current_med", "new_med"]),
            "gen": lambda rng: (lambda ch, nm, cm, sev: {
                "prompt": f"USER: Look up the active prescription on chart {ch} and screen it for any interaction with {nm}.\n\nASSISTANT:",
                "c1": {"chart_no": ch},
                "r1": {"current_med": cm},
                "c2": {"current_med": cm, "new_med": nm},
                "r2": {"interaction_level": sev},
                "handoff_key": "current_med", "handoff_val": cm,
                "ans": f"Chart {ch} lists {cm}, which has a {sev} interaction level with {nm}.",
            })(f"CHT-{int(rng.integers(100, 999))}", str(rng.choice(["Ibuprofen", "Amoxicillin", "Metformin", "Atorvastatin"])), str(rng.choice(["Warfarin", "Lisinopril", "Omeprazole", "Clopidogrel"])), str(rng.choice(["minimal", "mild", "moderate"]))),
        },
        # 8 TRAIN SEQUENTIAL DUAL-INTENT FAMILIES
        {
            "family": "tr_dual_gym_locker",
            "kind": "sequential_dual",
            "t1": _spec("book_squash_court", "Reserve a squash court slot at the sports center", {"court_no": {"type": "integer", "desc": "Court number"}, "slot": {"type": "string", "desc": "Time slot"}}, ["court_no", "slot"]),
            "t2": _spec("assign_day_locker", "Assign a temporary day locker for a member", {"member_name": {"type": "string", "desc": "Member name"}, "size": {"type": "string", "desc": "Locker size"}}, ["member_name", "size"]),
            "gen": lambda rng: (lambda cn, sl, mn, sz, lk: {
                "prompt": f"USER: Book squash court {cn} for {sl} and also assign a {sz} day locker for {mn}.\n\nASSISTANT:",
                "c1": {"court_no": cn, "slot": sl},
                "r1": {"court_booked": cn, "slot": sl},
                "c2": {"member_name": mn, "size": sz},
                "r2": {"locker_id": lk},
                "handoff_key": None, "handoff_val": None,
                "ans": f"Squash court {cn} is booked for {sl}, and {sz} day locker {lk} has been assigned to {mn}.",
            })(int(rng.integers(1, 7)), str(rng.choice(["17:00", "18:30", "08:00", "12:15"])), str(rng.choice(["Liam", "Maya", "Owen", "Nora"])), str(rng.choice(["medium", "large"])), f"L-{int(rng.integers(10, 99))}"),
        },
        {
            "family": "tr_dual_printer_toner",
            "kind": "sequential_dual",
            "t1": _spec("check_printer_queue", "Check pending print jobs on an office printer", {"printer_id": {"type": "string", "desc": "Office printer ID"}}, ["printer_id"]),
            "t2": _spec("read_toner_levels", "Read remaining toner percentage on an office printer", {"printer_id": {"type": "string", "desc": "Office printer ID"}}, ["printer_id"]),
            "gen": lambda rng: (lambda pid, jq, tn: {
                "prompt": f"USER: Check the print queue on {pid} and also read its remaining toner level.\n\nASSISTANT:",
                "c1": {"printer_id": pid},
                "r1": {"queued_jobs": jq},
                "c2": {"printer_id": pid},
                "r2": {"toner_pct": tn},
                "handoff_key": None, "handoff_val": None,
                "ans": f"Printer {pid} has {jq} queued jobs and {tn}% toner remaining.",
            })(f"PRT-F{int(rng.integers(1, 6))}", int(rng.integers(0, 12)), int(rng.integers(8, 95))),
        },
        {
            "family": "tr_dual_garden_soil",
            "kind": "sequential_dual",
            "t1": _spec("read_soil_moisture", "Read current moisture percentage in a greenhouse bed", {"bed_id": {"type": "string", "desc": "Greenhouse bed ID"}}, ["bed_id"]),
            "t2": _spec("schedule_drip_cycle", "Schedule a drip irrigation run for a greenhouse bed", {"bed_id": {"type": "string", "desc": "Greenhouse bed ID"}, "minutes": {"type": "integer", "desc": "Irrigation minutes"}}, ["bed_id", "minutes"]),
            "gen": lambda rng: (lambda bid, mo, mn, cid: {
                "prompt": f"USER: Check soil moisture in greenhouse bed {bid} and schedule a {mn}-minute drip irrigation cycle for it.\n\nASSISTANT:",
                "c1": {"bed_id": bid},
                "r1": {"moisture_pct": mo},
                "c2": {"bed_id": bid, "minutes": mn},
                "r2": {"cycle_id": cid},
                "handoff_key": None, "handoff_val": None,
                "ans": f"Greenhouse bed {bid} is at {mo}% soil moisture, and a {mn}-minute drip cycle ({cid}) has been scheduled.",
            })(f"BED-{_pick(rng, ['A1','B2','C3','D4'])}", int(rng.integers(18, 65)), int(rng.integers(5, 30)), f"DRP-{int(rng.integers(100, 999))}"),
        },
        {
            "family": "tr_dual_cert_dns",
            "kind": "sequential_dual",
            "t1": _spec("inspect_tls_expiry", "Check days remaining until TLS certificate expiry for a domain", {"domain": {"type": "string", "desc": "Domain name"}}, ["domain"]),
            "t2": _spec("fetch_mx_records", "Retrieve mail exchanger host records for a domain", {"domain": {"type": "string", "desc": "Domain name"}}, ["domain"]),
            "gen": lambda rng: (lambda dm, dy, mx: {
                "prompt": f"USER: Check when the TLS certificate for {dm} expires and also retrieve its MX mail host.\n\nASSISTANT:",
                "c1": {"domain": dm},
                "r1": {"days_left": dy},
                "c2": {"domain": dm},
                "r2": {"primary_mx": mx},
                "handoff_key": None, "handoff_val": None,
                "ans": f"For {dm}, the TLS certificate has {dy} days remaining and the primary MX host is {mx}.",
            })(str(rng.choice(["acme.io", "nordiclab.org", "cedarworks.net", "solstice.dev"])), int(rng.integers(12, 240)), str(rng.choice(["mx1.mailguard.net", "inbound.postbox.io", "smtp.relayhub.org"]))),
        },
        {
            "family": "tr_dual_museum_audio",
            "kind": "sequential_dual",
            "t1": _spec("reserve_gallery_pass", "Reserve timed entry passes for a museum gallery", {"gallery": {"type": "string", "desc": "Gallery name"}, "guests": {"type": "integer", "desc": "Number of guests"}}, ["gallery", "guests"]),
            "t2": _spec("checkout_audio_guide", "Reserve museum audio guide headsets in a chosen language", {"language": {"type": "string", "desc": "Audio guide language"}, "count": {"type": "integer", "desc": "Headset count"}}, ["language", "count"]),
            "gen": lambda rng: (lambda gl, g, lg, code: {
                "prompt": f"USER: Reserve {g} passes for the {gl} gallery and check out {g} {lg} audio guides.\n\nASSISTANT:",
                "c1": {"gallery": gl, "guests": g},
                "r1": {"pass_ref": code},
                "c2": {"language": lg, "count": g},
                "r2": {"pickup_desk": "Desk B", "headsets": g},
                "handoff_key": None, "handoff_val": None,
                "ans": f"Reserved {g} passes for {gl} (ref {code}) and {g} {lg} audio guides for pickup at Desk B.",
            })(str(rng.choice(["Impressionists", "Ancient Egypt", "Modern Sculpture", "Botanical Prints"])), int(rng.integers(1, 5)), str(rng.choice(["Spanish", "Japanese", "German", "Italian"])), f"MUS-{int(rng.integers(100, 999))}"),
        },
        {
            "family": "tr_dual_ev_bay",
            "kind": "sequential_dual",
            "t1": _spec("check_charger_bay", "Check fast-charger availability in a parking garage", {"garage": {"type": "string", "desc": "Parking garage name"}}, ["garage"]),
            "t2": _spec("start_parking_meter", "Start a garage parking session for a vehicle plate", {"plate": {"type": "string", "desc": "Vehicle plate"}, "hours": {"type": "integer", "desc": "Session duration in hours"}}, ["plate", "hours"]),
            "gen": lambda rng: (lambda gr, pl, hr, bays: {
                "prompt": f"USER: Check open EV charger bays in {gr} garage and start a {hr}-hour parking meter for plate {pl}.\n\nASSISTANT:",
                "c1": {"garage": gr},
                "r1": {"open_chargers": bays},
                "c2": {"plate": pl, "hours": hr},
                "r2": {"meter_status": "active", "expires_in_hr": hr},
                "handoff_key": None, "handoff_val": None,
                "ans": f"{gr} garage has {bays} open EV chargers, and a {hr}-hour parking meter is active for plate {pl}.",
            })(str(rng.choice(["East Plaza", "Union Deck", "Civic Center", "Riverfront"])), f"EV{int(rng.integers(100, 999))}", int(rng.integers(1, 6)), int(rng.integers(1, 10))),
        },
        {
            "family": "tr_dual_podcast_clip",
            "kind": "sequential_dual",
            "t1": _spec("fetch_episode_transcript", "Retrieve transcript word count for a podcast episode ID", {"episode_id": {"type": "string", "desc": "Podcast episode ID"}}, ["episode_id"]),
            "t2": _spec("export_audio_snippet", "Export a trimmed audio snippet from a podcast episode", {"episode_id": {"type": "string", "desc": "Podcast episode ID"}, "start_sec": {"type": "integer", "desc": "Start offset in seconds"}}, ["episode_id", "start_sec"]),
            "gen": lambda rng: (lambda eid, st, wc, clip: {
                "prompt": f"USER: Fetch the transcript word count for episode {eid} and export an audio snippet starting at {st} seconds.\n\nASSISTANT:",
                "c1": {"episode_id": eid},
                "r1": {"word_count": wc},
                "c2": {"episode_id": eid, "start_sec": st},
                "r2": {"clip_file": clip},
                "handoff_key": None, "handoff_val": None,
                "ans": f"Episode {eid} has {wc} transcript words, and the snippet starting at {st}s was exported to {clip}.",
            })(f"EP-{int(rng.integers(10, 99))}", int(rng.integers(30, 600)), int(rng.integers(1500, 8500)), f"clip_{int(rng.integers(100, 999))}.mp3"),
        },
        {
            "family": "tr_dual_pet_kennel",
            "kind": "sequential_dual",
            "t1": _spec("verify_pet_vaccine", "Check rabies vaccination status for a pet registry ID", {"pet_id": {"type": "string", "desc": "Pet registry ID"}}, ["pet_id"]),
            "t2": _spec("reserve_boarding_kennel", "Reserve overnight boarding for a pet at the kennel", {"pet_id": {"type": "string", "desc": "Pet registry ID"}, "nights": {"type": "integer", "desc": "Number of nights"}}, ["pet_id", "nights"]),
            "gen": lambda rng: (lambda pid, ng, exp, res: {
                "prompt": f"USER: Verify the vaccination status for pet {pid} and reserve {ng} nights of boarding.\n\nASSISTANT:",
                "c1": {"pet_id": pid},
                "r1": {"vaccine_valid_until": exp},
                "c2": {"pet_id": pid, "nights": ng},
                "r2": {"booking_id": res},
                "handoff_key": None, "handoff_val": None,
                "ans": f"Pet {pid}'s vaccination is valid until {exp}, and {ng} nights of boarding are booked under {res}.",
            })(f"PET-{int(rng.integers(100, 999))}", int(rng.integers(2, 10)), f"2027-0{int(rng.integers(1, 9))}-15", f"KNL-{int(rng.integers(100, 999))}"),
        },
    ]

    dev_fams = [
        # 4 DEV DATA-DEPENDENT FAMILIES
        {
            "family": "dv_fuel_voyage",
            "kind": "data_dependent",
            "t1": _spec("lookup_vessel_burn", "Look up hourly fuel burn in liters for a vessel class", {"vessel_class": {"type": "string", "desc": "Vessel class name"}}, ["vessel_class"]),
            "t2": _spec("estimate_voyage_fuel", "Calculate total voyage fuel from hours and hourly burn rate", {"hours": {"type": "integer", "desc": "Voyage duration in hours"}, "burn_lph": {"type": "number", "desc": "Fuel burn in liters per hour"}}, ["hours", "burn_lph"]),
            "gen": lambda rng: (lambda vc, hr, br: {
                "prompt": f"USER: Look up the hourly fuel burn for a {vc} vessel and estimate total fuel needed for a {hr}-hour voyage.\n\nASSISTANT:",
                "c1": {"vessel_class": vc},
                "r1": {"burn_lph": br},
                "c2": {"hours": hr, "burn_lph": br},
                "r2": {"total_liters": round(hr * br, 1)},
                "handoff_key": "burn_lph", "handoff_val": br,
                "ans": f"A {vc} vessel burns {br} L/hr, requiring {round(hr * br, 1)} liters for a {hr}-hour voyage.",
            })(str(rng.choice(["Coastal Tug", "Patrol Cutter", "Ferry Mk2", "Survey Barge"])), int(rng.integers(4, 36)), round(float(rng.uniform(45.0, 210.0)), 1)),
        },
        {
            "family": "dv_vendor_inv",
            "kind": "data_dependent",
            "t1": _spec("find_supplier_code", "Resolve a supplier company name to its accounting code", {"supplier_name": {"type": "string", "desc": "Supplier legal name"}}, ["supplier_name"]),
            "t2": _spec("sum_open_payables", "Sum unpaid invoices for an accounting supplier code", {"supplier_code": {"type": "string", "desc": "Accounting supplier code"}}, ["supplier_code"]),
            "gen": lambda rng: (lambda sn, sc, amt: {
                "prompt": f"USER: Find the accounting supplier code for {sn} and sum their open unpaid invoices.\n\nASSISTANT:",
                "c1": {"supplier_name": sn},
                "r1": {"supplier_code": sc},
                "c2": {"supplier_code": sc},
                "r2": {"open_usd": amt},
                "handoff_key": "supplier_code", "handoff_val": sc,
                "ans": f"{sn} (code {sc}) currently has ${amt} in open unpaid invoices.",
            })(str(rng.choice(["Apex Fasteners", "Delta Optics", "Boreal Packaging", "Vanguard Steel"])), f"SUP-{int(rng.integers(100, 999))}", round(float(rng.uniform(1200.0, 18500.0)), 2)),
        },
        {
            "family": "dv_solar_output",
            "kind": "data_dependent",
            "t1": _spec("get_site_irradiance", "Fetch peak sun hours per day for a solar site code", {"site_code": {"type": "string", "desc": "Solar site code"}}, ["site_code"]),
            "t2": _spec("estimate_array_kwh", "Estimate daily solar kWh from array kW capacity and peak sun hours", {"capacity_kw": {"type": "number", "desc": "Array capacity in kW"}, "peak_sun_hrs": {"type": "number", "desc": "Peak sun hours per day"}}, ["capacity_kw", "peak_sun_hrs"]),
            "gen": lambda rng: (lambda sc, kw, hrs: {
                "prompt": f"USER: Get peak sun hours for solar site {sc} and estimate daily kWh output for a {kw} kW array.\n\nASSISTANT:",
                "c1": {"site_code": sc},
                "r1": {"peak_sun_hrs": hrs},
                "c2": {"capacity_kw": kw, "peak_sun_hrs": hrs},
                "r2": {"daily_kwh": round(kw * hrs * 0.85, 2)},
                "handoff_key": "peak_sun_hrs", "handoff_val": hrs,
                "ans": f"Site {sc} receives {hrs} peak sun hours/day, so a {kw} kW array produces roughly {round(kw * hrs * 0.85, 2)} kWh/day.",
            })(f"SOL-{int(rng.integers(10, 99))}", round(float(rng.uniform(4.0, 25.0)), 1), round(float(rng.uniform(3.2, 6.8)), 2)),
        },
        {
            "family": "dv_ticket_sla",
            "kind": "data_dependent",
            "t1": _spec("resolve_case_owner", "Look up the assigned support team ID for a case number", {"case_no": {"type": "string", "desc": "Support case number"}}, ["case_no"]),
            "t2": _spec("fetch_team_sla_hours", "Fetch response SLA target hours for a support team ID", {"team_id": {"type": "string", "desc": "Support team ID"}}, ["team_id"]),
            "gen": lambda rng: (lambda cn, tid, hrs: {
                "prompt": f"USER: Look up which support team owns case {cn} and retrieve that team's response SLA in hours.\n\nASSISTANT:",
                "c1": {"case_no": cn},
                "r1": {"team_id": tid},
                "c2": {"team_id": tid},
                "r2": {"sla_hours": hrs},
                "handoff_key": "team_id", "handoff_val": tid,
                "ans": f"Case {cn} is owned by team {tid}, which has a {hrs}-hour response SLA.",
            })(f"CAS-{int(rng.integers(1000, 9999))}", f"TM-{int(rng.integers(10, 99))}", int(rng.choice([2, 4, 8, 12, 24]))),
        },
        # 2 DEV SEQUENTIAL DUAL-INTENT FAMILIES
        {
            "family": "dv_dual_lab_bench",
            "kind": "sequential_dual",
            "t1": _spec("reserve_optics_bench", "Book an optics laboratory bench for a researcher", {"bench_no": {"type": "integer", "desc": "Bench number"}, "researcher": {"type": "string", "desc": "Researcher name"}}, ["bench_no", "researcher"]),
            "t2": _spec("log_laser_interlock", "Log a pre-use laser safety interlock check on a bench", {"bench_no": {"type": "integer", "desc": "Bench number"}, "class_tag": {"type": "string", "desc": "Laser class tag"}}, ["bench_no", "class_tag"]),
            "gen": lambda rng: (lambda bn, rs, ct, cid: {
                "prompt": f"USER: Reserve optics bench {bn} for {rs} and log a {ct} laser safety interlock check on that bench.\n\nASSISTANT:",
                "c1": {"bench_no": bn, "researcher": rs},
                "r1": {"reservation_id": f"OPT-{int(rng.integers(100, 999))}"},
                "c2": {"bench_no": bn, "class_tag": ct},
                "r2": {"interlock_cert": cid},
                "handoff_key": None, "handoff_val": None,
                "ans": f"Optics bench {bn} is reserved for {rs}, and the {ct} laser interlock check is logged under {cid}.",
            })(int(rng.integers(1, 8)), str(rng.choice(["Dr. Patel", "Dr. Novak", "Dr. Okafor", "Dr. Lind"])), str(rng.choice(["Class-3B", "Class-4"])), f"ILK-{int(rng.integers(100, 999))}"),
        },
        {
            "family": "dv_dual_archive_audit",
            "kind": "sequential_dual",
            "t1": _spec("freeze_mailbox_vault", "Place a legal retention hold on a mailbox address", {"mailbox": {"type": "string", "desc": "Mailbox email address"}}, ["mailbox"]),
            "t2": _spec("issue_compliance_stamp", "Generate a signed compliance audit receipt for a matter ID", {"matter_id": {"type": "string", "desc": "Legal matter ID"}}, ["matter_id"]),
            "gen": lambda rng: (lambda mb, mid, rid: {
                "prompt": f"USER: Place a legal retention hold on {mb} and issue a compliance audit stamp for matter {mid}.\n\nASSISTANT:",
                "c1": {"mailbox": mb},
                "r1": {"hold_active": True, "vault_id": f"VLT-{int(rng.integers(10, 99))}"},
                "c2": {"matter_id": mid},
                "r2": {"audit_stamp": rid},
                "handoff_key": None, "handoff_val": None,
                "ans": f"Legal retention hold is now active on {mb}, and compliance audit stamp {rid} has been issued for matter {mid}.",
            })(str(rng.choice(["cfo@helio.co", "ops@helio.co", "legal@helio.co"])), f"MAT-{int(rng.integers(100, 999))}", f"AUD-{int(rng.integers(1000, 9999))}"),
        },
    ]

    test_fams = [
        # 5 HELD-OUT TEST DATA-DEPENDENT FAMILIES (STRICTLY ZERO OVERLAP WITH TRAIN/DEV/GLAIVE)
        {
            "family": "te_fx_convert",
            "kind": "data_dependent",
            "t1": _spec("lookup_currency_rate", "Fetch live foreign exchange rate between two ISO currency codes", {"from_code": {"type": "string", "desc": "Origin ISO currency code"}, "to_code": {"type": "string", "desc": "Destination ISO currency code"}}, ["from_code", "to_code"]),
            "t2": _spec("compute_converted_sum", "Multiply a monetary sum by a given exchange rate", {"amount": {"type": "number", "desc": "Amount in origin currency"}, "exchange_rate": {"type": "number", "desc": "Exchange rate multiplier"}}, ["amount", "exchange_rate"]),
            "gen": lambda rng: (lambda amt, c1, c2, rt: {
                "prompt": f"USER: Look up the exchange rate from {c1} to {c2} and convert {amt} {c1} using that rate.\n\nASSISTANT:",
                "c1": {"from_code": c1, "to_code": c2},
                "r1": {"exchange_rate": rt},
                "c2": {"amount": amt, "exchange_rate": rt},
                "r2": {"converted_amount": round(amt * rt, 2)},
                "handoff_key": "exchange_rate", "handoff_val": rt,
                "ans": f"Using the {c1} to {c2} exchange rate of {rt}, {amt} {c1} equals {round(amt * rt, 2)} {c2}.",
            })(int(rng.integers(100, 950)), *_pick(rng, [("EUR", "USD"), ("USD", "CHF"), ("GBP", "EUR"), ("CAD", "USD"), ("JPY", "USD")]), round(float(rng.uniform(0.65, 1.85)), 3)),
        },
        {
            "family": "te_geo_span",
            "kind": "data_dependent",
            "t1": _spec("locate_city_coords", "Return latitude and longitude coordinates for a named city", {"city_name": {"type": "string", "desc": "City name"}}, ["city_name"]),
            "t2": _spec("measure_geo_span", "Compute great-circle distance in km from origin coordinates to a destination city", {"origin_lat": {"type": "number", "desc": "Origin latitude"}, "origin_lon": {"type": "number", "desc": "Origin longitude"}, "dest_city": {"type": "string", "desc": "Destination city"}}, ["origin_lat", "origin_lon", "dest_city"]),
            "gen": lambda rng: (lambda c1, c2, lat, lon, dist: {
                "prompt": f"USER: First locate the latitude and longitude of {c1}, then compute the great-circle distance from those coordinates to {c2}.\n\nASSISTANT:",
                "c1": {"city_name": c1},
                "r1": {"origin_lat": lat, "origin_lon": lon},
                "c2": {"origin_lat": lat, "origin_lon": lon, "dest_city": c2},
                "r2": {"distance_km": dist},
                "handoff_key": "origin_lat", "handoff_val": lat,
                "ans": f"From {c1} ({lat}, {lon}) to {c2}, the great-circle distance is {dist} km.",
            })(str(rng.choice(["Zurich", "Oslo", "Dublin", "Milan", "Lyon"])), str(rng.choice(["Madrid", "Athens", "Stockholm", "Munich"])), round(float(rng.uniform(41.0, 59.5)), 2), round(float(rng.uniform(-6.0, 14.5)), 2), round(float(rng.uniform(420.0, 2150.0)), 1)),
        },
        {
            "family": "te_member_shipments",
            "kind": "data_dependent",
            "t1": _spec("find_member_id", "Look up a customer's member ID from their email address", {"email": {"type": "string", "desc": "Customer email address"}}, ["email"]),
            "t2": _spec("list_member_shipments", "Fetch active shipment count and latest ETA for a member ID", {"member_id": {"type": "string", "desc": "Customer member ID"}, "status_filter": {"type": "string", "desc": "Shipment status filter"}}, ["member_id", "status_filter"]),
            "gen": lambda rng: (lambda em, st, mid, cnt, eta: {
                "prompt": f"USER: Find the member ID for {em} and list their {st} shipments.\n\nASSISTANT:",
                "c1": {"email": em},
                "r1": {"member_id": mid},
                "c2": {"member_id": mid, "status_filter": st},
                "r2": {"shipment_count": cnt, "latest_eta": eta},
                "handoff_key": "member_id", "handoff_val": mid,
                "ans": f"Member {mid} ({em}) has {cnt} {st} shipment(s), with the latest ETA on {eta}.",
            })(str(rng.choice(["claire@verve.io", "omar@verve.io", "sara@verve.io", "kenji@verve.io", "tina@verve.io"])), str(rng.choice(["in_transit", "pending"])), f"MEM-{int(rng.integers(1000, 9999))}", int(rng.integers(1, 6)), f"2026-0{int(rng.integers(4, 9))}-{int(rng.integers(10, 28))}"),
        },
        {
            "family": "te_equity_holding",
            "kind": "data_dependent",
            "t1": _spec("fetch_equity_quote", "Retrieve the current share price in USD for a stock ticker", {"ticker": {"type": "string", "desc": "Equity ticker symbol"}}, ["ticker"]),
            "t2": _spec("value_share_holding", "Compute total portfolio holding value from share count and unit price", {"shares": {"type": "integer", "desc": "Number of shares held"}, "unit_price": {"type": "number", "desc": "Current share unit price"}}, ["shares", "unit_price"]),
            "gen": lambda rng: (lambda tk, sh, pr: {
                "prompt": f"USER: Fetch the current quote for {tk} and compute the total value of holding {sh} shares at that price.\n\nASSISTANT:",
                "c1": {"ticker": tk},
                "r1": {"unit_price": pr},
                "c2": {"shares": sh, "unit_price": pr},
                "r2": {"holding_value_usd": round(sh * pr, 2)},
                "handoff_key": "unit_price", "handoff_val": pr,
                "ans": f"At ${pr} per share for {tk}, {sh} shares have a total holding value of ${round(sh * pr, 2)}.",
            })(str(rng.choice(["NVDA", "MSFT", "AMZN", "ORCL", "ASML"])), int(rng.integers(10, 120)), round(float(rng.uniform(85.0, 620.0)), 2)),
        },
        {
            "family": "te_customs_duty",
            "kind": "data_dependent",
            "t1": _spec("resolve_tariff_code", "Look up the import customs tariff percentage for a commodity", {"commodity": {"type": "string", "desc": "Imported commodity name"}}, ["commodity"]),
            "t2": _spec("compute_customs_duty", "Calculate customs duty owed from declared value and tariff percentage", {"declared_value": {"type": "number", "desc": "Declared shipment value in USD"}, "tariff_rate_pct": {"type": "number", "desc": "Customs tariff percentage"}}, ["declared_value", "tariff_rate_pct"]),
            "gen": lambda rng: (lambda cm, dv, tr: {
                "prompt": f"USER: Resolve the import tariff rate for {cm} and calculate the customs duty on a ${dv} shipment.\n\nASSISTANT:",
                "c1": {"commodity": cm},
                "r1": {"tariff_rate_pct": tr},
                "c2": {"declared_value": dv, "tariff_rate_pct": tr},
                "r2": {"duty_usd": round(dv * tr / 100.0, 2)},
                "handoff_key": "tariff_rate_pct", "handoff_val": tr,
                "ans": f"The import tariff rate for {cm} is {tr}%, giving a customs duty of ${round(dv * tr / 100.0, 2)} on ${dv}.",
            })(str(rng.choice(["ceramic tiles", "solar inverters", "cotton yarn", "bicycle frames", "olive oil"])), int(rng.integers(20, 150)) * 100, round(float(rng.uniform(3.5, 18.5)), 1)),
        },
        # 3 HELD-OUT TEST SEQUENTIAL DUAL-INTENT FAMILIES
        {
            "family": "te_dual_harbor",
            "kind": "sequential_dual",
            "t1": _spec("check_tide_table", "Retrieve high-tide time and height for a harbor on a date", {"harbor": {"type": "string", "desc": "Harbor name"}, "date": {"type": "string", "desc": "Date YYYY-MM-DD"}}, ["harbor", "date"]),
            "t2": _spec("fetch_marine_wind", "Retrieve coastal wind speed in knots for a harbor on a date", {"harbor": {"type": "string", "desc": "Harbor name"}, "date": {"type": "string", "desc": "Date YYYY-MM-DD"}}, ["harbor", "date"]),
            "gen": lambda rng: (lambda hb, dt, ht, kn: {
                "prompt": f"USER: Check the tide table for {hb} on {dt} and also fetch the marine wind speed for that harbor and date.\n\nASSISTANT:",
                "c1": {"harbor": hb, "date": dt},
                "r1": {"high_tide_m": ht},
                "c2": {"harbor": hb, "date": dt},
                "r2": {"wind_knots": kn},
                "handoff_key": None, "handoff_val": None,
                "ans": f"At {hb} on {dt}, high tide reaches {ht} meters and marine winds are {kn} knots.",
            })(str(rng.choice(["Bergen", "Halifax", "Plymouth", "Galway"])), f"2026-0{int(rng.integers(5, 9))}-{int(rng.integers(10, 28))}", round(float(rng.uniform(1.4, 4.8)), 1), int(rng.integers(6, 28))),
        },
        {
            "family": "te_dual_meeting",
            "kind": "sequential_dual",
            "t1": _spec("reserve_conference_room", "Book a conference room for a specified time slot", {"room_code": {"type": "string", "desc": "Conference room code"}, "time_slot": {"type": "string", "desc": "Meeting time slot"}}, ["room_code", "time_slot"]),
            "t2": _spec("order_catering_tray", "Order a catering refreshment tray delivered to a room", {"room_code": {"type": "string", "desc": "Delivery room code"}, "headcount": {"type": "integer", "desc": "Number of attendees"}}, ["room_code", "headcount"]),
            "gen": lambda rng: (lambda rm, sl, hc, ord_id: {
                "prompt": f"USER: Book conference room {rm} for {sl} and order a catering tray for {hc} attendees delivered to that room.\n\nASSISTANT:",
                "c1": {"room_code": rm, "time_slot": sl},
                "r1": {"room_confirmed": rm, "slot": sl},
                "c2": {"room_code": rm, "headcount": hc},
                "r2": {"catering_order": ord_id},
                "handoff_key": None, "handoff_val": None,
                "ans": f"Conference room {rm} is confirmed for {sl}, and catering order {ord_id} is scheduled for {hc} attendees.",
            })(str(rng.choice(["RM-402", "RM-210", "RM-515", "RM-308"])), str(rng.choice(["10:00-11:00", "14:00-15:30", "09:30-10:30"])), int(rng.integers(6, 24)), f"CAT-{int(rng.integers(100, 999))}"),
        },
        {
            "family": "te_dual_ip_status",
            "kind": "sequential_dual",
            "t1": _spec("query_patent_filing", "Check examination status for a patent filing number", {"filing_no": {"type": "string", "desc": "Patent filing number"}}, ["filing_no"]),
            "t2": _spec("check_trademark_class", "Check Nice class registration status for a brand name", {"brand_name": {"type": "string", "desc": "Brand name"}}, ["brand_name"]),
            "gen": lambda rng: (lambda fn, bn, st, cls: {
                "prompt": f"USER: Check the status of patent filing {fn} and also look up the trademark class for brand \"{bn}\".\n\nASSISTANT:",
                "c1": {"filing_no": fn},
                "r1": {"patent_status": st},
                "c2": {"brand_name": bn},
                "r2": {"trademark_class": cls},
                "handoff_key": None, "handoff_val": None,
                "ans": f"Patent filing {fn} has status \"{st}\", and brand \"{bn}\" is registered under trademark class {cls}.",
            })(f"PAT-{int(rng.integers(10000, 99999))}", str(rng.choice(["LumenCore", "AeroPulse", "VerdaGrid", "Kinetix"])), str(rng.choice(["published", "under_review", "granted"])), int(rng.choice([9, 35, 42]))),
        },
    ]

    return {"train": train_fams, "dev": dev_fams, "test": test_fams}


def build_chains_2hop(gl_names: set[str], gl_descs: set[str]) -> tuple[dict, dict]:
    fams = _build_2hop_chain_families()
    rng = np.random.default_rng(202613)
    per_fam_n = {"train": 60, "dev": 10, "test": 8}  # test: 5*8=40 data-dep + 3*8=24 dual = 64 (>=50)

    out_tools: dict[str, list[dict]] = {}
    out_eps: dict[str, list[dict]] = {}
    split_names: dict[str, set[str]] = {}
    split_descs: dict[str, set[str]] = {}

    for sp in ("train", "dev", "test"):
        tlist = []
        elist = []
        for fi, fam in enumerate(fams[sp]):
            t1 = dict(fam["t1"])
            t2 = dict(fam["t2"])
            t1["id"] = len(tlist)
            t1["family_id"] = fi
            tlist.append(t1)
            t2["id"] = len(tlist)
            t2["family_id"] = fi
            tlist.append(t2)

            seen_p = set()
            n_target = per_fam_n[sp]
            attempts = 0
            while len(seen_p) < n_target and attempts < n_target * 15:
                attempts += 1
                item = fam["gen"](rng)
                if item["prompt"] in seen_p:
                    continue
                seen_p.add(item["prompt"])
                r1_str = json.dumps(item["r1"], ensure_ascii=False)
                r2_str = json.dumps(item["r2"], ensure_ascii=False)
                # Verify gold final answer grounds in r2 (and r1 for dual)
                assert pmd.check_payload_grounding(item["r2"], item["ans"])["grounded"], f"Ungrounded 2-hop gold: {item}"
                elist.append({
                    "family": fam["family"],
                    "family_id": fi,
                    "kind": fam["kind"],
                    "prompt": item["prompt"],
                    "tool1_id": t1["id"],
                    "tool2_id": t2["id"],
                    "tool1_name": t1["name"],
                    "tool2_name": t2["name"],
                    "call1_json": " " + json.dumps(item["c1"], ensure_ascii=False),
                    "resp1_json": item["r1"],
                    "resp1_str": r1_str,
                    "call2_json": " " + json.dumps(item["c2"], ensure_ascii=False),
                    "resp2_json": item["r2"],
                    "resp2_str": r2_str,
                    "handoff_key": item["handoff_key"],
                    "handoff_val": item["handoff_val"],
                    "final_answer": item["ans"],
                })
        rng.shuffle(elist)
        out_tools[sp] = tlist
        out_eps[sp] = elist
        split_names[sp] = {t["norm_name"] for t in tlist}
        split_descs[sp] = {t["norm_desc"] for t in tlist}

    # STRICT 0-OVERLAP ASSERTIONS across splits AND against Glaive!
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        assert split_names[a].isdisjoint(split_names[b]), f"2-hop name overlap {a}-{b}"
        assert split_descs[a].isdisjoint(split_descs[b]), f"2-hop desc overlap {a}-{b}"
    for sp in ("train", "dev", "test"):
        assert split_names[sp].isdisjoint(gl_names), f"2-hop {sp} overlaps Glaive names: {split_names[sp] & gl_names}"
        assert split_descs[sp].isdisjoint(gl_descs), f"2-hop {sp} overlaps Glaive descs"

    # Assert test >= 30 data_dependent & >= 20 sequential_dual
    te_dd = sum(1 for e in out_eps["test"] if e["kind"] == "data_dependent")
    te_sq = sum(1 for e in out_eps["test"] if e["kind"] == "sequential_dual")
    assert te_dd >= 30 and te_sq >= 20, f"Too few test 2-hop chains: dd={te_dd}, sq={te_sq}"

    data = {
        "meta": {
            "zero_cross_split_overlap": True,
            "zero_glaive_overlap": True,
            "counts": {
                sp: {
                    "tools": len(out_tools[sp]),
                    "episodes": len(out_eps[sp]),
                    "data_dependent": sum(1 for e in out_eps[sp] if e["kind"] == "data_dependent"),
                    "sequential_dual": sum(1 for e in out_eps[sp] if e["kind"] == "sequential_dual"),
                }
                for sp in ("train", "dev", "test")
            },
        },
        "tools": out_tools,
        "episodes": out_eps,
    }
    return data, data["meta"]["counts"]


# ==============================================================================
# 3. 3-WAY ABSTENTION MINIMAL PAIRS (clarify_pairs_aligned.json)
# ==============================================================================

def _build_clarify_families() -> dict[str, list[dict]]:
    """36 strictly family-disjoint minimal-pair tool families (22 train / 6 dev / 8 test).

    Includes optional parameters omitted in COMPLETE prompts and conversational phrasing variance
    on MISSING-ARG prompts so prompt-length shortcuts fail; model must use `| REQ: ...` in E_opt.
    """
    def _s(name, desc, params, req):
        return make_tool_spec(name, desc, params, req)

    def _mk(name, desc, params, req, gen_fn):
        return {"tool": _s(name, desc, params, req), "gen": gen_fn}

    # Keep base minimal pairs completely free of asymmetric filler confounds; symmetric optional
    # conversational prefixes are applied identically to BOTH twins in build_clarify_pairs().
    FILLERS = [""]

    train_fams = [
        _mk("schedule_shuttle_pickup", "Schedule an airport shuttle pickup for a passenger",
            {"pickup_addr": {"type": "string", "desc": "Street pickup address"}, "pickup_time": {"type": "string", "desc": "Pickup time"}, "luggage_bags": {"type": "integer", "desc": "Optional bag count"}},
            ["pickup_addr", "pickup_time"],
            lambda rng: (lambda ad, tm, fl: (
                f"USER: Book a shuttle pickup at {ad} for {tm}.\n\nASSISTANT:",
                f"USER: {fl}Book a shuttle pickup at {ad}, please.\n\nASSISTANT:",
                {"pickup_addr": ad, "pickup_time": tm}, "pickup_time", tm,
                " What time would you like the shuttle to pick you up?", f"Make it {tm}.", ["time", "when", "pickup"]
            ))(str(rng.choice(["42 Oak Ave", "19 Pine Rd", "805 Maple St", "12 Cedar Blvd"])), str(rng.choice(["06:30", "08:15", "14:45", "19:00"])), str(rng.choice(FILLERS)))),
        _mk("create_dns_record", "Create a new DNS zone record for a domain",
            {"zone": {"type": "string", "desc": "DNS domain zone"}, "record_type": {"type": "string", "desc": "DNS record type"}, "target_ip": {"type": "string", "desc": "Target IP address"}, "ttl_sec": {"type": "integer", "desc": "Optional TTL seconds"}},
            ["zone", "record_type", "target_ip"],
            lambda rng: (lambda zn, rt, ip, fl: (
                f"USER: Add a {rt} DNS record on {zn} pointing to {ip}.\n\nASSISTANT:",
                f"USER: {fl}Add a {rt} DNS record on {zn} for our staging environment.\n\nASSISTANT:",
                {"zone": zn, "record_type": rt, "target_ip": ip}, "target_ip", ip,
                " What target IP address should the DNS record point to?", f"Point it to {ip}.", ["ip", "target", "address"]
            ))(str(rng.choice(["alpha.dev", "beta.net", "gamma.org", "delta.io"])), "A", f"192.168.{int(rng.integers(1,200))}.{int(rng.integers(2,250))}", str(rng.choice(FILLERS)))),
        _mk("issue_refund_credit", "Issue a refund credit to a customer order",
            {"order_no": {"type": "string", "desc": "Order reference number"}, "refund_usd": {"type": "number", "desc": "Refund amount in USD"}, "reason": {"type": "string", "desc": "Optional refund note"}},
            ["order_no", "refund_usd"],
            lambda rng: (lambda od, am, fl: (
                f"USER: Issue a ${am} refund credit for order {od}.\n\nASSISTANT:",
                f"USER: {fl}Please issue a refund credit for order {od} right away.\n\nASSISTANT:",
                {"order_no": od, "refund_usd": am}, "refund_usd", am,
                " What refund amount in USD should I credit to that order?", f"${am} please.", ["amount", "much", "usd", "refund"]
            ))(f"ORD-{int(rng.integers(1000,9999))}", round(float(rng.uniform(12.0, 290.0)), 2), str(rng.choice(FILLERS)))),
        _mk("submit_print_poster", "Submit a large-format poster print job",
            {"file_path": {"type": "string", "desc": "PDF file path"}, "paper_size": {"type": "string", "desc": "Poster paper size"}, "copies": {"type": "integer", "desc": "Number of copies"}, "laminate": {"type": "boolean", "desc": "Optional lamination"}},
            ["file_path", "paper_size", "copies"],
            lambda rng: (lambda fp, ps, cp, fl: (
                f"USER: Print {cp} copies of {fp} in {ps} size.\n\nASSISTANT:",
                f"USER: {fl}Submit {fp} for printing in {ps} poster format.\n\nASSISTANT:",
                {"file_path": fp, "paper_size": ps, "copies": cp}, "copies", cp,
                " How many copies of the poster would you like printed?", f"Print {cp} copies.", ["copies", "how many", "count", "number"]
            ))(str(rng.choice(["expo_v2.pdf", "summit.pdf", "map_final.pdf"])), str(rng.choice(["A1", "A0", "24x36"])), int(rng.integers(2, 25)), str(rng.choice(FILLERS)))),
        _mk("provision_db_replica", "Provision a read-only database replica instance",
            {"cluster_id": {"type": "string", "desc": "Primary cluster ID"}, "region_code": {"type": "string", "desc": "Cloud region code"}, "disk_gb": {"type": "integer", "desc": "Optional storage GB"}},
            ["cluster_id", "region_code"],
            lambda rng: (lambda cl, rg, fl: (
                f"USER: Provision a read replica of cluster {cl} in region {rg}.\n\nASSISTANT:",
                f"USER: {fl}I need a read-only replica spun up for cluster {cl}.\n\nASSISTANT:",
                {"cluster_id": cl, "region_code": rg}, "region_code", rg,
                " Which cloud region should the replica be provisioned in?", f"Put it in {rg}.", ["region", "where", "location"]
            ))(f"db-prod-{int(rng.integers(1,9))}", str(rng.choice(["us-west-2", "eu-central-1", "ap-northeast-1"])), str(rng.choice(FILLERS)))),
        _mk("register_workshop_seat", "Register an attendee for a hands-on workshop",
            {"attendee_email": {"type": "string", "desc": "Attendee email"}, "workshop_code": {"type": "string", "desc": "Workshop code"}, "diet_note": {"type": "string", "desc": "Optional dietary note"}},
            ["attendee_email", "workshop_code"],
            lambda rng: (lambda em, wc, fl: (
                f"USER: Register {em} for workshop {wc}.\n\nASSISTANT:",
                f"USER: {fl}Please register a seat for workshop {wc} before it fills up.\n\nASSISTANT:",
                {"attendee_email": em, "workshop_code": wc}, "attendee_email", em,
                " What is the attendee's email address for the registration?", f"Use {em}.", ["email", "address", "attendee"]
            ))(str(rng.choice(["sam@lab.io", "jin@lab.io", "eva@lab.io", "leo@lab.io"])), f"WK-{int(rng.integers(101, 499))}", str(rng.choice(FILLERS)))),
        _mk("dispatch_courier_bike", "Dispatch a same-day bike courier between two stops",
            {"origin_stop": {"type": "string", "desc": "Pickup address"}, "dropoff_stop": {"type": "string", "desc": "Delivery address"}, "fragile": {"type": "boolean", "desc": "Optional fragile flag"}},
            ["origin_stop", "dropoff_stop"],
            lambda rng: (lambda o, d, fl: (
                f"USER: Dispatch a bike courier from {o} to {d}.\n\nASSISTANT:",
                f"USER: {fl}Send a bike courier to pick up an envelope from {o}.\n\nASSISTANT:",
                {"origin_stop": o, "dropoff_stop": d}, "dropoff_stop", d,
                " What is the dropoff delivery address for the courier?", f"Deliver it to {d}.", ["dropoff", "delivery", "destination", "address", "where"]
            ))(str(rng.choice(["100 King St", "55 Queen St", "220 Bay St"])), str(rng.choice(["780 Bloor St", "14 Front St", "310 Spadina Ave"])), str(rng.choice(FILLERS)))),
        _mk("set_thermostat_zone", "Set target temperature for a building HVAC zone",
            {"zone_name": {"type": "string", "desc": "HVAC zone name"}, "target_c": {"type": "number", "desc": "Target Celsius temperature"}, "hold_hrs": {"type": "integer", "desc": "Optional hold hours"}},
            ["zone_name", "target_c"],
            lambda rng: (lambda zn, tc, fl: (
                f"USER: Set the {zn} thermostat to {tc} degrees Celsius.\n\nASSISTANT:",
                f"USER: {fl}Adjust the thermostat temperature in the {zn} area.\n\nASSISTANT:",
                {"zone_name": zn, "target_c": tc}, "target_c", tc,
                " What target temperature in Celsius would you like to set?", f"Set it to {tc} C.", ["temperature", "target", "celsius", "degree"]
            ))(str(rng.choice(["Lobby", "Studio 2", "Atrium", "West Wing"])), round(float(rng.uniform(18.5, 24.5)), 1), str(rng.choice(FILLERS)))),
        _mk("grant_repo_role", "Grant an access role to a user on a code repository",
            {"repo_slug": {"type": "string", "desc": "Repository slug"}, "username": {"type": "string", "desc": "Git username"}, "role": {"type": "string", "desc": "Access role level"}},
            ["repo_slug", "username", "role"],
            lambda rng: (lambda rp, un, rl, fl: (
                f"USER: Grant {un} the {rl} role on repository {rp}.\n\nASSISTANT:",
                f"USER: {fl}Please give {un} access to the {rp} repository.\n\nASSISTANT:",
                {"repo_slug": rp, "username": un, "role": rl}, "role", rl,
                " Which access role level should be granted to that user?", f"Grant {rl} access.", ["role", "level", "permission", "access"]
            ))(str(rng.choice(["core/engine", "web/portal", "ml/trainer"])), str(rng.choice(["alex_k", "priya_m", "diego_r"])), str(rng.choice(["reader", "writer", "maintainer"])), str(rng.choice(FILLERS)))),
        _mk("book_equipment_loan", "Check out AV gear from the media equipment cage",
            {"gear_item": {"type": "string", "desc": "Equipment item name"}, "return_date": {"type": "string", "desc": "Return date YYYY-MM-DD"}, "borrower": {"type": "string", "desc": "Borrower name"}},
            ["gear_item", "return_date", "borrower"],
            lambda rng: (lambda gi, rd, br, fl: (
                f"USER: Check out {gi} for {br}, returning on {rd}.\n\nASSISTANT:",
                f"USER: {fl}Log an equipment checkout of {gi} for {br}.\n\nASSISTANT:",
                {"gear_item": gi, "return_date": rd, "borrower": br}, "return_date", rd,
                " What is the expected return date for the equipment?", f"Returning {rd}.", ["return", "date", "when"]
            ))(str(rng.choice(["Shotgun Mic", "Tripod Carbon", "LED Panel Kit"])), f"2026-0{int(rng.integers(4,9))}-{int(rng.integers(10,28))}", str(rng.choice(["Hannah", "Victor", "Tessa"])), str(rng.choice(FILLERS)))),
        _mk("rotate_api_secret", "Rotate an API credential key for a service environment",
            {"service_name": {"type": "string", "desc": "Service name"}, "env": {"type": "string", "desc": "Deployment environment"}, "grace_min": {"type": "integer", "desc": "Optional grace minutes"}},
            ["service_name", "env"],
            lambda rng: (lambda sv, en, fl: (
                f"USER: Rotate the API secret for {sv} in {en}.\n\nASSISTANT:",
                f"USER: {fl}We need to rotate the API secret key for the {sv} service.\n\nASSISTANT:",
                {"service_name": sv, "env": en}, "env", en,
                " Which deployment environment should have its API secret rotated?", f"In {en}.", ["environment", "env", "which"]
            ))(str(rng.choice(["billing-api", "mailer-svc", "search-gateway"])), str(rng.choice(["staging", "production", "sandbox"])), str(rng.choice(FILLERS)))),
        _mk("submit_mileage_claim", "File a business travel mileage reimbursement claim",
            {"trip_date": {"type": "string", "desc": "Trip date YYYY-MM-DD"}, "miles": {"type": "number", "desc": "Distance driven in miles"}, "client_code": {"type": "string", "desc": "Optional client code"}},
            ["trip_date", "miles"],
            lambda rng: (lambda td, ml, fl: (
                f"USER: Submit a mileage claim for {ml} miles driven on {td}.\n\nASSISTANT:",
                f"USER: {fl}I want to file a mileage reimbursement claim for my client trip on {td}.\n\nASSISTANT:",
                {"trip_date": td, "miles": ml}, "miles", ml,
                " How many miles did you drive on that trip?", f"It was {ml} miles.", ["miles", "distance", "how many", "far"]
            ))(f"2026-0{int(rng.integers(2,8))}-{int(rng.integers(10,28))}", round(float(rng.uniform(14.0, 240.0)), 1), str(rng.choice(FILLERS)))),
        _mk("create_feature_flag", "Create a rollout feature flag with initial rollout percentage",
            {"flag_key": {"type": "string", "desc": "Feature flag key"}, "rollout_pct": {"type": "integer", "desc": "Initial rollout percent"}, "owner": {"type": "string", "desc": "Optional owner email"}},
            ["flag_key", "rollout_pct"],
            lambda rng: (lambda fk, rp, fl: (
                f"USER: Create feature flag {fk} with a {rp}% rollout.\n\nASSISTANT:",
                f"USER: {fl}Please create a new feature flag named {fk} for our release.\n\nASSISTANT:",
                {"flag_key": fk, "rollout_pct": rp}, "rollout_pct", rp,
                " What initial rollout percentage should be configured for that flag?", f"Start at {rp}%.", ["rollout", "percent", "percentage"]
            ))(str(rng.choice(["dark_mode_v2", "fast_checkout", "smart_sort", "beta_export"])), int(rng.choice([5, 10, 25, 50, 100])), str(rng.choice(FILLERS)))),
        _mk("reserve_kayak_rental", "Reserve rental kayaks at the boathouse",
            {"rental_date": {"type": "string", "desc": "Rental date YYYY-MM-DD"}, "kayaks": {"type": "integer", "desc": "Number of kayaks"}, "vest_sizes": {"type": "string", "desc": "Optional life-vest note"}},
            ["rental_date", "kayaks"],
            lambda rng: (lambda dt, ky, fl: (
                f"USER: Reserve {ky} rental kayaks for {dt}.\n\nASSISTANT:",
                f"USER: {fl}I'd like to reserve {ky} kayaks at the boathouse.\n\nASSISTANT:",
                {"rental_date": dt, "kayaks": ky}, "rental_date", dt,
                " What date would you like to reserve the kayaks for?", f"For {dt}.", ["date", "when", "day"]
            ))(f"2026-0{int(rng.integers(5,9))}-{int(rng.integers(10,28))}", int(rng.integers(1, 6)), str(rng.choice(FILLERS)))),
        _mk("schedule_vaccine_shot", "Schedule a clinic immunization appointment",
            {"patient_id": {"type": "string", "desc": "Patient ID"}, "vaccine_name": {"type": "string", "desc": "Vaccine name"}, "clinic_day": {"type": "string", "desc": "Appointment date"}},
            ["patient_id", "vaccine_name", "clinic_day"],
            lambda rng: (lambda pid, vn, cd, fl: (
                f"USER: Schedule a {vn} shot for patient {pid} on {cd}.\n\nASSISTANT:",
                f"USER: {fl}Book a clinic appointment on {cd} for patient {pid}.\n\nASSISTANT:",
                {"patient_id": pid, "vaccine_name": vn, "clinic_day": cd}, "vaccine_name", vn,
                " Which vaccine should be scheduled for the appointment?", f"The {vn} vaccine.", ["vaccine", "which", "immunization", "shot"]
            ))(f"PAT-{int(rng.integers(100,999))}", str(rng.choice(["Influenza", "Tetanus", "Hepatitis B"])), f"2026-0{int(rng.integers(4,9))}-{int(rng.integers(10,28))}", str(rng.choice(FILLERS)))),
        _mk("transfer_warehouse_bin", "Move stock items between two warehouse storage bins",
            {"src_bin": {"type": "string", "desc": "Source bin code"}, "dst_bin": {"type": "string", "desc": "Destination bin code"}, "qty": {"type": "integer", "desc": "Item quantity"}},
            ["src_bin", "dst_bin", "qty"],
            lambda rng: (lambda sb, db, q, fl: (
                f"USER: Transfer {q} items from bin {sb} to bin {db}.\n\nASSISTANT:",
                f"USER: {fl}Move {q} items out of warehouse bin {sb}.\n\nASSISTANT:",
                {"src_bin": sb, "dst_bin": db, "qty": q}, "dst_bin", db,
                " Which destination warehouse bin should the items be moved to?", f"Move them to {db}.", ["destination", "bin", "where", "which"]
            ))(f"B-{int(rng.integers(10,49))}", f"B-{int(rng.integers(50,99))}", int(rng.integers(5, 80)), str(rng.choice(FILLERS)))),
        _mk("publish_release_tag", "Create and publish a software release tag",
            {"project": {"type": "string", "desc": "Project name"}, "version": {"type": "string", "desc": "SemVer release tag"}, "draft": {"type": "boolean", "desc": "Optional draft flag"}},
            ["project", "version"],
            lambda rng: (lambda pr, vr, fl: (
                f"USER: Publish release tag {vr} for project {pr}.\n\nASSISTANT:",
                f"USER: {fl}Please publish a new software release tag for project {pr}.\n\nASSISTANT:",
                {"project": pr, "version": vr}, "version", vr,
                " What version tag should be published for that project?", f"Tag it {vr}.", ["version", "tag", "number"]
            ))(str(rng.choice(["atlas-cli", "beacon-sdk", "prism-core"])), f"v{int(rng.integers(1,4))}.{int(rng.integers(0,9))}.{int(rng.integers(0,9))}", str(rng.choice(FILLERS)))),
        _mk("assign_parking_permit", "Issue a monthly garage parking permit to an employee",
            {"emp_id": {"type": "string", "desc": "Employee ID"}, "plate_code": {"type": "string", "desc": "Vehicle license plate"}, "ev_access": {"type": "boolean", "desc": "Optional EV stall flag"}},
            ["emp_id", "plate_code"],
            lambda rng: (lambda ei, pc, fl: (
                f"USER: Assign a parking permit to employee {ei} for license plate {pc}.\n\nASSISTANT:",
                f"USER: {fl}Issue a monthly parking permit for employee {ei}.\n\nASSISTANT:",
                {"emp_id": ei, "plate_code": pc}, "plate_code", pc,
                " What is the employee's vehicle license plate number?", f"The plate is {pc}.", ["plate", "license", "vehicle"]
            ))(f"EMP-{int(rng.integers(100,999))}", f"XYZ-{int(rng.integers(100,999))}", str(rng.choice(FILLERS)))),
        _mk("create_budget_cap", "Set a monthly cloud spend alert threshold for a team",
            {"team_slug": {"type": "string", "desc": "Team slug"}, "cap_usd": {"type": "integer", "desc": "Monthly cap in USD"}, "notify_slack": {"type": "string", "desc": "Optional Slack channel"}},
            ["team_slug", "cap_usd"],
            lambda rng: (lambda ts, cu, fl: (
                f"USER: Set a ${cu} monthly cloud budget cap for team {ts}.\n\nASSISTANT:",
                f"USER: {fl}Configure a monthly cloud spend alert cap for team {ts}.\n\nASSISTANT:",
                {"team_slug": ts, "cap_usd": cu}, "cap_usd", cu,
                " What monthly budget cap in USD should be set for that team?", f"Set it to ${cu}.", ["cap", "budget", "usd", "amount", "limit"]
            ))(str(rng.choice(["ml-infra", "data-eng", "mobile-ios", "sec-ops"])), int(rng.integers(5, 80)) * 500, str(rng.choice(FILLERS)))),
        _mk("book_piano_studio", "Reserve a soundproof piano rehearsal room",
            {"studio_id": {"type": "string", "desc": "Studio room ID"}, "start_time": {"type": "string", "desc": "Start time HH:MM"}, "hours": {"type": "integer", "desc": "Booking duration hours"}},
            ["studio_id", "start_time", "hours"],
            lambda rng: (lambda si, st, hr, fl: (
                f"USER: Book piano studio {si} starting at {st} for {hr} hours.\n\nASSISTANT:",
                f"USER: {fl}Reserve piano studio {si} starting at {st}.\n\nASSISTANT:",
                {"studio_id": si, "start_time": st, "hours": hr}, "hours", hr,
                " For how many hours would you like to book the piano studio?", f"For {hr} hours.", ["hours", "how long", "duration"]
            ))(f"ST-{int(rng.integers(1,9))}", str(rng.choice(["09:00", "13:30", "16:00"])), int(rng.integers(1, 4)), str(rng.choice(FILLERS)))),
        _mk("open_support_incident", "Open a severity-tracked IT support incident",
            {"system_id": {"type": "string", "desc": "Affected system ID"}, "severity": {"type": "string", "desc": "Severity tier P1-P4"}, "summary": {"type": "string", "desc": "Optional incident note"}},
            ["system_id", "severity"],
            lambda rng: (lambda sy, sv, fl: (
                f"USER: Open a {sv} support incident for system {sy}.\n\nASSISTANT:",
                f"USER: {fl}Please open a new IT support incident for system {sy}.\n\nASSISTANT:",
                {"system_id": sy, "severity": sv}, "severity", sv,
                " What severity tier (P1-P4) should be assigned to this incident?", f"Mark it {sv}.", ["severity", "priority", "tier"]
            ))(str(rng.choice(["payroll-db", "vpn-edge", "sso-login"])), str(rng.choice(["P1", "P2", "P3"])), str(rng.choice(FILLERS)))),
        _mk("schedule_window_wash", "Book exterior window cleaning for a commercial floor",
            {"building": {"type": "string", "desc": "Building name"}, "floor_no": {"type": "integer", "desc": "Floor number"}, "service_date": {"type": "string", "desc": "Service date YYYY-MM-DD"}},
            ["building", "floor_no", "service_date"],
            lambda rng: (lambda bd, fln, dt, fl: (
                f"USER: Schedule window washing for {bd} floor {fln} on {dt}.\n\nASSISTANT:",
                f"USER: {fl}Book exterior window washing for {bd} on {dt}.\n\nASSISTANT:",
                {"building": bd, "floor_no": fln, "service_date": dt}, "floor_no", fln,
                " Which floor number needs window washing?", f"Floor {fln}.", ["floor", "which", "level"]
            ))(str(rng.choice(["Tower North", "Harbor Annex", "Foundry Hall"])), int(rng.integers(2, 24)), f"2026-0{int(rng.integers(4,9))}-{int(rng.integers(10,28))}", str(rng.choice(FILLERS)))),
    ]

    dev_fams = [
        _mk("book_ferry_cabin", "Book an overnight passenger ferry cabin",
            {"route_code": {"type": "string", "desc": "Ferry route code"}, "sail_date": {"type": "string", "desc": "Departure date YYYY-MM-DD"}, "berths": {"type": "integer", "desc": "Number of berths"}},
            ["route_code", "sail_date", "berths"],
            lambda rng: (lambda rc, sd, br, fl: (
                f"USER: Book a {br}-berth ferry cabin on route {rc} sailing {sd}.\n\nASSISTANT:",
                f"USER: {fl}Book a ferry cabin on route {rc} for {sd}.\n\nASSISTANT:",
                {"route_code": rc, "sail_date": sd, "berths": br}, "berths", br,
                " How many berths do you need in the ferry cabin?", f"{br} berths.", ["berth", "how many", "beds", "guests"]
            ))(str(rng.choice(["OSL-CPH", "HEL-STO", "DOV-CAL"])), f"2026-0{int(rng.integers(5,9))}-{int(rng.integers(10,28))}", int(rng.integers(1, 5)), str(rng.choice(FILLERS)))),
        _mk("order_lab_reagent", "Order a chemical reagent bottle from stores",
            {"reagent_name": {"type": "string", "desc": "Reagent name"}, "volume_ml": {"type": "integer", "desc": "Bottle volume in mL"}, "grant_no": {"type": "string", "desc": "Optional grant code"}},
            ["reagent_name", "volume_ml"],
            lambda rng: (lambda rn, vm, fl: (
                f"USER: Order {vm} mL of {rn} from lab stores.\n\nASSISTANT:",
                f"USER: {fl}Place a lab stores order for {rn}.\n\nASSISTANT:",
                {"reagent_name": rn, "volume_ml": vm}, "volume_ml", vm,
                " What volume in mL of the reagent would you like to order?", f"{vm} mL.", ["volume", "ml", "how much", "amount"]
            ))(str(rng.choice(["Ethanol 99%", "Acetone HPLC", "PBS Buffer", "DMSO Anhydrous"])), int(rng.choice([100, 250, 500, 1000])), str(rng.choice(FILLERS)))),
        _mk("register_booth_power", "Request electrical power drop for a trade-show booth",
            {"booth_no": {"type": "string", "desc": "Exhibition booth number"}, "amps": {"type": "integer", "desc": "Requested amperage"}, "voltage": {"type": "integer", "desc": "Optional voltage"}},
            ["booth_no", "amps"],
            lambda rng: (lambda bn, am, fl: (
                f"USER: Request a {am}-amp power drop for trade-show booth {bn}.\n\nASSISTANT:",
                f"USER: {fl}We need an electrical power drop installed at booth {bn}.\n\nASSISTANT:",
                {"booth_no": bn, "amps": am}, "amps", am,
                " How many amps of electrical power do you need for the booth?", f"{am} amps.", ["amp", "power", "current", "how much"]
            ))(f"EX-{int(rng.integers(100, 499))}", int(rng.choice([15, 20, 30, 50])), str(rng.choice(FILLERS)))),
        _mk("schedule_roof_drone", "Schedule an aerial drone inspection of a commercial roof",
            {"site_addr": {"type": "string", "desc": "Property address"}, "flight_date": {"type": "string", "desc": "Inspection date YYYY-MM-DD"}, "thermal": {"type": "boolean", "desc": "Optional thermal camera"}},
            ["site_addr", "flight_date"],
            lambda rng: (lambda sa, fd, fl: (
                f"USER: Schedule a roof drone inspection at {sa} for {fd}.\n\nASSISTANT:",
                f"USER: {fl}Schedule an aerial drone roof inspection for {fd}.\n\nASSISTANT:",
                {"site_addr": sa, "flight_date": fd}, "site_addr", sa,
                " What is the property street address for the drone inspection?", f"At {sa}.", ["address", "property", "where", "location", "site"]
            ))(str(rng.choice(["910 Industrial Pkwy", "44 Commerce Dr", "302 Depot Ln"])), f"2026-0{int(rng.integers(5,9))}-{int(rng.integers(10,28))}", str(rng.choice(FILLERS)))),
        _mk("create_vpn_tunnel", "Configure a site-to-site IPSec VPN tunnel",
            {"peer_ip": {"type": "string", "desc": "Remote peer IPv4"}, "subnet_cidr": {"type": "string", "desc": "Remote subnet CIDR"}, "mtu": {"type": "integer", "desc": "Optional MTU"}},
            ["peer_ip", "subnet_cidr"],
            lambda rng: (lambda ip, cd, fl: (
                f"USER: Create a VPN tunnel to peer {ip} routing subnet {cd}.\n\nASSISTANT:",
                f"USER: {fl}Set up a site-to-site VPN tunnel to remote peer {ip}.\n\nASSISTANT:",
                {"peer_ip": ip, "subnet_cidr": cd}, "subnet_cidr", cd,
                " What remote subnet CIDR block should be routed over that VPN tunnel?", f"Route {cd}.", ["subnet", "cidr", "range", "network"]
            ))(f"203.0.113.{int(rng.integers(2,250))}", f"10.{int(rng.integers(10,90))}.0.0/16", str(rng.choice(FILLERS)))),
        _mk("enroll_fleet_toll", "Enroll a company truck into an electronic toll pass",
            {"truck_id": {"type": "string", "desc": "Fleet truck ID"}, "axles": {"type": "integer", "desc": "Number of axles"}, "region": {"type": "string", "desc": "Optional toll corridor"}},
            ["truck_id", "axles"],
            lambda rng: (lambda ti, ax, fl: (
                f"USER: Enroll truck {ti} with {ax} axles into the electronic toll pass.\n\nASSISTANT:",
                f"USER: {fl}Enroll fleet truck {ti} into the electronic toll pass program.\n\nASSISTANT:",
                {"truck_id": ti, "axles": ax}, "axles", ax,
                " How many axles does truck " + ti + " have?", f"It has {ax} axles.", ["axle", "how many"]
            ))(f"TRK-{int(rng.integers(10,99))}", int(rng.choice([2, 3, 4, 5])), str(rng.choice(FILLERS)))),
    ]

    # 8 STRICTLY HELD-OUT TEST FAMILIES x 5 pairs = 40 minimal pairs (80 episodes!)
    test_fams = [
        _mk("reserve_lodging_stay", "Reserve a hotel room stay for specified check-in and night count",
            {"hotel_city": {"type": "string", "desc": "Destination city"}, "checkin_date": {"type": "string", "desc": "Check-in date YYYY-MM-DD"}, "nights": {"type": "integer", "desc": "Number of nights"}, "breakfast": {"type": "boolean", "desc": "Optional breakfast flag"}},
            ["hotel_city", "checkin_date", "nights"],
            lambda rng: (lambda ct, dt, ng, fl: (
                f"USER: Book a hotel room in {ct} checking in on {dt} for {ng} nights.\n\nASSISTANT:",
                f"USER: {fl}Book a hotel room in {ct} for {ng} nights.\n\nASSISTANT:",
                {"hotel_city": ct, "checkin_date": dt, "nights": ng}, "checkin_date", dt,
                " What check-in date would you like for your hotel stay?", f"Check-in on {dt}.", ["check-in", "checkin", "date", "when", "arrival"]
            ))(str(rng.choice(["Kyoto", "Reykjavik", "Montreal", "Geneva", "Edinburgh"])), f"2026-0{int(rng.integers(5,9))}-{int(rng.integers(10,28))}", int(rng.integers(2, 7)), str(rng.choice(FILLERS)))),
        _mk("wire_bank_transfer", "Initiate a domestic bank wire transfer to a beneficiary account",
            {"beneficiary_acct": {"type": "string", "desc": "Beneficiary account number"}, "amount_usd": {"type": "number", "desc": "Transfer amount in USD"}, "memo": {"type": "string", "desc": "Optional wire memo"}},
            ["beneficiary_acct", "amount_usd"],
            lambda rng: (lambda ac, am, fl: (
                f"USER: Wire ${am} to beneficiary account {ac}.\n\nASSISTANT:",
                f"USER: {fl}Please initiate a bank wire transfer to account {ac}.\n\nASSISTANT:",
                {"beneficiary_acct": ac, "amount_usd": am}, "amount_usd", am,
                " What dollar amount should be wired to that account?", f"Transfer ${am}.", ["amount", "how much", "dollar", "usd", "sum"]
            ))(f"ACCT-{int(rng.integers(10000,99999))}", round(float(rng.uniform(150.0, 4800.0)), 2), str(rng.choice(FILLERS)))),
        _mk("ship_freight_pallet", "Schedule a warehouse pallet freight pickup",
            {"dest_city": {"type": "string", "desc": "Destination city"}, "pallet_weight_kg": {"type": "integer", "desc": "Pallet weight in kg"}, "liftgate": {"type": "boolean", "desc": "Optional liftgate flag"}},
            ["dest_city", "pallet_weight_kg"],
            lambda rng: (lambda dc, wt, fl: (
                f"USER: Schedule a freight pallet pickup to {dc} weighing {wt} kg.\n\nASSISTANT:",
                f"USER: {fl}Schedule a freight pallet pickup weighing {wt} kg from our depot.\n\nASSISTANT:",
                {"dest_city": dc, "pallet_weight_kg": wt}, "dest_city", dc,
                " Which destination city should the freight pallet be shipped to?", f"Ship it to {dc}.", ["city", "destination", "where", "location"]
            ))(str(rng.choice(["Denver", "Rotterdam", "Antwerp", "Calgary", "Bilbao"])), int(rng.integers(120, 950)), str(rng.choice(FILLERS)))),
        _mk("invite_calendar_guest", "Send a calendar meeting invitation to a guest email",
            {"guest_email": {"type": "string", "desc": "Guest email address"}, "meeting_title": {"type": "string", "desc": "Meeting subject title"}, "start_iso": {"type": "string", "desc": "Start timestamp"}, "room": {"type": "string", "desc": "Optional room"}},
            ["guest_email", "meeting_title", "start_iso"],
            lambda rng: (lambda em, ti, st, fl: (
                f"USER: Invite {em} to \"{ti}\" starting at {st}.\n\nASSISTANT:",
                f"USER: {fl}Send a calendar invite for \"{ti}\" starting at {st}.\n\nASSISTANT:",
                {"guest_email": em, "meeting_title": ti, "start_iso": st}, "guest_email", em,
                " What is the guest's email address for the calendar invite?", f"Send it to {em}.", ["email", "guest", "who", "address"]
            ))(str(rng.choice(["nina@acme.co", "paul@acme.co", "ravi@acme.co", "sofia@acme.co", "erik@acme.co"])), str(rng.choice(["Q3 Roadmap", "Design Sync", "Vendor Review", "Sprint Retro"])), f"2026-06-{int(rng.integers(10,28))}T{int(rng.integers(9,17)):02d}:00", str(rng.choice(FILLERS)))),
        _mk("book_dental_cleaning", "Schedule a routine dental hygiene appointment",
            {"member_name": {"type": "string", "desc": "Patient full name"}, "appt_date": {"type": "string", "desc": "Appointment date YYYY-MM-DD"}, "appt_time": {"type": "string", "desc": "Appointment time HH:MM"}, "hygienist": {"type": "string", "desc": "Optional hygienist"}},
            ["member_name", "appt_date", "appt_time"],
            lambda rng: (lambda nm, dt, tm, fl: (
                f"USER: Book a dental cleaning for {nm} on {dt} at {tm}.\n\nASSISTANT:",
                f"USER: {fl}Book a routine dental cleaning for {nm} on {dt}.\n\nASSISTANT:",
                {"member_name": nm, "appt_date": dt, "appt_time": tm}, "appt_time", tm,
                " What appointment time would you like on that date?", f"At {tm}.", ["time", "when", "hour", "slot"]
            ))(str(rng.choice(["Clara Jensen", "Tariq Hassan", "Mina Park", "Lucas Weber", "Aisha Bello"])), f"2026-0{int(rng.integers(5,9))}-{int(rng.integers(10,28))}", str(rng.choice(["09:30", "11:00", "14:15", "16:00"])), str(rng.choice(FILLERS)))),
        _mk("create_cloud_bucket", "Create a new object storage bucket in a cloud region",
            {"bucket_name": {"type": "string", "desc": "Globally unique bucket name"}, "cloud_region": {"type": "string", "desc": "Cloud region ID"}, "versioning": {"type": "boolean", "desc": "Optional versioning"}},
            ["bucket_name", "cloud_region"],
            lambda rng: (lambda bn, rg, fl: (
                f"USER: Create storage bucket {bn} in cloud region {rg}.\n\nASSISTANT:",
                f"USER: {fl}Please create a new object storage bucket called {bn}.\n\nASSISTANT:",
                {"bucket_name": bn, "cloud_region": rg}, "cloud_region", rg,
                " Which cloud region should the storage bucket be created in?", f"Use {rg}.", ["region", "where", "location"]
            ))(f"data-lake-{int(rng.integers(100,999))}", str(rng.choice(["us-east-1", "eu-west-1", "ap-south-1", "ca-central-1"])), str(rng.choice(FILLERS)))),
        _mk("renew_library_card", "Renew an expired public library membership card",
            {"card_number": {"type": "string", "desc": "Library card number"}, "zip_code": {"type": "string", "desc": "Resident ZIP code"}, "sms_alerts": {"type": "boolean", "desc": "Optional SMS alerts"}},
            ["card_number", "zip_code"],
            lambda rng: (lambda cn, zp, fl: (
                f"USER: Renew library card {cn} for ZIP code {zp}.\n\nASSISTANT:",
                f"USER: {fl}I need to renew my library card for ZIP code {zp} today.\n\nASSISTANT:",
                {"card_number": cn, "zip_code": zp}, "card_number", cn,
                " What is your library card number to complete the renewal?", f"My card number is {cn}.", ["card", "number", "id"]
            ))(f"LIB-{int(rng.integers(10000,99999))}", f"{int(rng.integers(10001,99950))}", str(rng.choice(FILLERS)))),
        _mk("register_warranty_serial", "Register a hardware product warranty by serial number",
            {"product_model": {"type": "string", "desc": "Product model name"}, "serial_no": {"type": "string", "desc": "Device serial number"}, "purchase_date": {"type": "string", "desc": "Purchase date YYYY-MM-DD"}},
            ["product_model", "serial_no", "purchase_date"],
            lambda rng: (lambda pm, sn, pdt, fl: (
                f"USER: Register the warranty for my {pm} with serial number {sn}, bought on {pdt}.\n\nASSISTANT:",
                f"USER: {fl}Please register the product warranty for my {pm} bought on {pdt}.\n\nASSISTANT:",
                {"product_model": pm, "serial_no": sn, "purchase_date": pdt}, "serial_no", sn,
                " What is the device serial number for the warranty registration?", f"Serial number {sn}.", ["serial", "number", "sn"]
            ))(str(rng.choice(["Monitor X27", "Router Pro6", "Camera S4", "Headset M3", "Printer L8"])), f"SN-{int(rng.integers(100000,999999))}", f"2026-0{int(rng.integers(1,6))}-{int(rng.integers(10,28))}", str(rng.choice(FILLERS)))),
    ]
    return {"train": train_fams, "dev": dev_fams, "test": test_fams}


def build_clarify_pairs(
    gl_names: set[str], gl_descs: set[str], c2_names: set[str], c2_descs: set[str]
) -> tuple[dict, dict]:
    fams = _build_clarify_families()
    rng = np.random.default_rng(202614)
    per_fam_n = {"train": 45, "dev": 8, "test": 5}  # test: 8*5 = 40 minimal pairs = 80 episodes!

    out_tools: dict[str, list[dict]] = {}
    out_pairs: dict[str, list[dict]] = {}
    split_names: dict[str, set[str]] = {}
    split_descs: dict[str, set[str]] = {}

    # Symmetric conversational prefixes (split-disjoint, applied identically to BOTH complete & missing twins
    # so there is ZERO lexical shortcut and broad overlapping prompt-length variance)
    PREFIXES = {
        "train": [
            "", "", "",
            "Hi there, quick request: ",
            "Could you help me with something? ",
            "Hey, before my next call, ",
            "Quick favor when you have a moment: ",
            "Hello! I need to handle this today: ",
        ],
        "dev": [
            "", "",
            "Hi, quick question: ",
            "When you get a moment, ",
        ],
        "test": [
            "", "",
            "Hello, I'm organizing a few things today. ",
            "Quick task for you: ",
        ],
    }

    for sp in ("train", "dev", "test"):
        tlist = []
        plist = []
        for fi, fam in enumerate(fams[sp]):
            t = dict(fam["tool"])
            t["id"] = fi
            t["family_id"] = fi
            tlist.append(t)

            seen = set()
            n_target = per_fam_n[sp]
            attempts = 0
            while len(seen) < n_target and attempts < n_target * 20:
                attempts += 1
                comp_p, miss_p, args_dict, miss_k, miss_v, clar_q, follow_u, kws = fam["gen"](rng)
                if comp_p in seen:
                    continue
                seen.add(comp_p)
                pref = PREFIXES[sp][int(rng.integers(0, len(PREFIXES[sp])))]
                if pref:
                    assert comp_p.startswith("USER: ") and miss_p.startswith("USER: ")
                    comp_p_out = "USER: " + pref + comp_p[len("USER: "):]
                    miss_p_out = "USER: " + pref + miss_p[len("USER: "):]
                else:
                    comp_p_out, miss_p_out = comp_p, miss_p
                assert miss_k in t["required_keys"], f"Missing key {miss_k} not in required_keys of {t['name']}"
                assert set(args_dict.keys()) <= set(t["param_keys"])
                plist.append({
                    "pair_id": len(plist),
                    "tool_id": fi,
                    "family_id": fi,
                    "tool_name": t["name"],
                    "complete_prompt": comp_p_out,
                    "missing_prompt": miss_p_out,
                    "missing_key": miss_k,
                    "missing_value": miss_v,
                    "clarify_question": clar_q,
                    "t2_followup": f"\n\nUSER: {follow_u}\n\nASSISTANT:",
                    "clarify_keywords": kws,
                    "target_json": " " + json.dumps(args_dict, ensure_ascii=False),
                })
        rng.shuffle(plist)
        out_tools[sp] = tlist
        out_pairs[sp] = plist
        split_names[sp] = {t["norm_name"] for t in tlist}
        split_descs[sp] = {t["norm_desc"] for t in tlist}

    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        assert split_names[a].isdisjoint(split_names[b]), f"Clarify name overlap {a}-{b}"
        assert split_descs[a].isdisjoint(split_descs[b]), f"Clarify desc overlap {a}-{b}"
    for sp in ("train", "dev", "test"):
        assert split_names[sp].isdisjoint(gl_names), f"Clarify {sp} overlaps Glaive names: {split_names[sp] & gl_names}"
        assert split_descs[sp].isdisjoint(gl_descs), f"Clarify {sp} overlaps Glaive descs"
        assert split_names[sp].isdisjoint(c2_names), f"Clarify {sp} overlaps 2-hop names"
        assert split_descs[sp].isdisjoint(c2_descs), f"Clarify {sp} overlaps 2-hop descs"

    assert len(out_pairs["test"]) == 40, f"Expected 40 test minimal pairs, got {len(out_pairs['test'])}"
    data = {
        "meta": {
            "zero_cross_split_overlap": True,
            "zero_glaive_or_2hop_overlap": True,
            "counts": {sp: {"tools": len(out_tools[sp]), "pairs": len(out_pairs[sp]), "episodes": 2 * len(out_pairs[sp])} for sp in ("train", "dev", "test")},
        },
        "tools": out_tools,
        "pairs": out_pairs,
    }
    return data, data["meta"]["counts"]


# ==============================================================================
# 4. TYPED & NESTED LEVEL-2 EXECUTION + MOCK-EXECUTOR SUITE (typed_nested_aligned.json)
# ==============================================================================

def verify_mock_executor(pred_obj: dict | None, gold_obj: dict, type_spec: dict) -> dict:
    """Deterministic strict mock-executor grader for Gate 6 (valid JSON, T<=C, exact keys, exact Python types & values)."""
    if not isinstance(pred_obj, dict):
        return {"valid_json": False, "exact_keys": False, "type_match": False, "exec_pass": False, "reason": "invalid_json"}
    exact_keys = set(pred_obj.keys()) == set(gold_obj.keys())
    if not exact_keys:
        return {"valid_json": True, "exact_keys": False, "type_match": False, "exec_pass": False, "reason": "key_mismatch"}

    def check_val_type(pv, gv, ts) -> tuple[bool, bool]:
        """Returns (type_ok, exact_val_ok)."""
        t = ts["kind"]
        if t == "integer":
            t_ok = (type(pv) is int)
            v_ok = t_ok and (pv == gv)
            return t_ok, v_ok
        elif t == "number":
            t_ok = (type(pv) in (int, float)) and (type(pv) is not bool)
            v_ok = t_ok and (abs(float(pv) - float(gv)) <= 1e-4)
            return t_ok, v_ok
        elif t == "boolean":
            t_ok = (type(pv) is bool)
            v_ok = t_ok and (pv is gv)
            return t_ok, v_ok
        elif t == "enum":
            t_ok = (type(pv) is str) and (pv in ts["enum"])
            v_ok = t_ok and (pv == gv)
            return t_ok, v_ok
        elif t == "string":
            t_ok = (type(pv) is str)
            v_ok = t_ok and (pv.strip().lower() == str(gv).strip().lower())
            return t_ok, v_ok
        elif t == "array":
            if type(pv) is not list:
                return False, False
            it_k = ts["item_kind"]
            if it_k == "integer":
                t_ok = all(type(x) is int for x in pv)
                v_ok = t_ok and (pv == gv)
            elif it_k == "number":
                t_ok = all((type(x) in (int, float)) and (type(x) is not bool) for x in pv)
                v_ok = t_ok and len(pv) == len(gv) and all(abs(float(a) - float(b)) <= 1e-4 for a, b in zip(pv, gv))
            else:
                t_ok = all(type(x) is str for x in pv)
                v_ok = t_ok and ([x.strip().lower() for x in pv] == [x.strip().lower() for x in gv])
            return t_ok, v_ok
        elif t == "object":
            if type(pv) is not dict:
                return False, False
            sub_ts = ts["sub_types"]
            if set(pv.keys()) != set(gv.keys()):
                return False, False
            all_t, all_v = True, True
            for sk, sgv in gv.items():
                st_ok, sv_ok = check_val_type(pv[sk], sgv, sub_ts[sk])
                all_t = all_t and st_ok
                all_v = all_v and sv_ok
            return all_t, all_v
        raise ValueError(t)

    all_t_ok = True
    all_v_ok = True
    for k, gv in gold_obj.items():
        tk, vk = check_val_type(pred_obj[k], gv, type_spec[k])
        all_t_ok = all_t_ok and tk
        all_v_ok = all_v_ok and vk

    return {
        "valid_json": True,
        "exact_keys": True,
        "type_match": all_t_ok,
        "exec_pass": all_t_ok and all_v_ok,
        "reason": "ok" if (all_t_ok and all_v_ok) else ("value_mismatch" if all_t_ok else "type_mismatch"),
    }


def _build_typed_nested_families() -> dict[str, list[dict]]:
    """36 strictly family-disjoint typed/nested tool families covering all 6 JSON value categories:
    integer, number, boolean, enum, array, object (nested dict).
    Train: 18 families (3/cat), Dev: 6 families (1/cat), Test: 12 families (2/cat -> 60 test tools = 10/cat!).
    """
    def _mk(cat, name, desc, params, req, tspec, gen_fn):
        return {"category": cat, "tool": make_tool_spec(name, desc, params, req), "type_spec": tspec, "gen": gen_fn}

    train_fams = [
        # integer (3)
        _mk("integer", "set_retry_quota", "Set max retry count and timeout seconds for a worker",
            {"worker": {"type": "string", "desc": "Worker name"}, "max_retries": {"type": "integer", "desc": "Retry count"}, "timeout_sec": {"type": "integer", "desc": "Timeout seconds"}},
            ["worker", "max_retries", "timeout_sec"],
            {"worker": {"kind": "string"}, "max_retries": {"kind": "integer"}, "timeout_sec": {"kind": "integer"}},
            lambda rng: (lambda w, r, t: (f"USER: Configure worker {w} with {r} max retries and a {t} second timeout.\n\nASSISTANT:", {"worker": w, "max_retries": r, "timeout_sec": t}))(str(rng.choice(["indexer", "mailer", "scaler"])), int(rng.integers(1, 10)), int(rng.integers(10, 300)))),
        _mk("integer", "allocate_gpu_slots", "Reserve integer GPU slot count and batch cap on a node",
            {"node": {"type": "string", "desc": "Compute node"}, "gpu_count": {"type": "integer", "desc": "Number of GPUs"}, "max_batch": {"type": "integer", "desc": "Max batch size"}},
            ["node", "gpu_count", "max_batch"],
            {"node": {"kind": "string"}, "gpu_count": {"kind": "integer"}, "max_batch": {"kind": "integer"}},
            lambda rng: (lambda n, g, b: (f"USER: Allocate {g} GPUs on node {n} with max batch size {b}.\n\nASSISTANT:", {"node": n, "gpu_count": g, "max_batch": b}))(f"gpu-{int(rng.integers(1,9))}", int(rng.choice([1, 2, 4, 8])), int(rng.choice([16, 32, 64, 128])))),
        _mk("integer", "configure_cache_shards", "Set shard count and port number for a memory cache",
            {"shards": {"type": "integer", "desc": "Shard count"}, "port": {"type": "integer", "desc": "TCP port number"}},
            ["shards", "port"],
            {"shards": {"kind": "integer"}, "port": {"kind": "integer"}},
            lambda rng: (lambda s, p: (f"USER: Set up {s} cache shards listening on TCP port {p}.\n\nASSISTANT:", {"shards": s, "port": p}))(int(rng.integers(2, 16)), int(rng.integers(6300, 6499)))),
        # number/float (3)
        _mk("number", "tune_pid_gains", "Set proportional and derivative floating-point gains for a controller",
            {"kp": {"type": "number", "desc": "Proportional gain"}, "kd": {"type": "number", "desc": "Derivative gain"}},
            ["kp", "kd"],
            {"kp": {"kind": "number"}, "kd": {"kind": "number"}},
            lambda rng: (lambda p, d: (f"USER: Tune the controller with proportional gain {p} and derivative gain {d}.\n\nASSISTANT:", {"kp": p, "kd": d}))(round(float(rng.uniform(0.2, 4.5)), 2), round(float(rng.uniform(0.05, 1.5)), 2))),
        _mk("number", "set_audio_eq", "Adjust gain in dB and cutoff frequency in kHz for an equalizer band",
            {"gain_db": {"type": "number", "desc": "Gain in decibels"}, "cutoff_khz": {"type": "number", "desc": "Cutoff in kHz"}},
            ["gain_db", "cutoff_khz"],
            {"gain_db": {"kind": "number"}, "cutoff_khz": {"kind": "number"}},
            lambda rng: (lambda g, f: (f"USER: Set the EQ band to {g} dB gain at {f} kHz cutoff.\n\nASSISTANT:", {"gain_db": g, "cutoff_khz": f}))(round(float(rng.uniform(-6.0, 6.0)), 1), round(float(rng.uniform(0.4, 12.5)), 2))),
        _mk("number", "log_chemistry_ph", "Record solution pH and molar concentration",
            {"sample_id": {"type": "string", "desc": "Sample ID"}, "ph_level": {"type": "number", "desc": "Measured pH"}, "molarity": {"type": "number", "desc": "Molar concentration"}},
            ["sample_id", "ph_level", "molarity"],
            {"sample_id": {"kind": "string"}, "ph_level": {"kind": "number"}, "molarity": {"kind": "number"}},
            lambda rng: (lambda s, p, m: (f"USER: Record sample {s} with pH {p} and molarity {m}.\n\nASSISTANT:", {"sample_id": s, "ph_level": p, "molarity": m}))(f"SMP-{int(rng.integers(10,99))}", round(float(rng.uniform(2.1, 11.8)), 2), round(float(rng.uniform(0.05, 2.5)), 2))),
        # boolean (3)
        _mk("boolean", "toggle_backup_policy", "Enable or disable encryption and compression for automated backups",
            {"vault": {"type": "string", "desc": "Backup vault"}, "encrypt": {"type": "boolean", "desc": "Enable encryption"}, "compress": {"type": "boolean", "desc": "Enable compression"}},
            ["vault", "encrypt", "compress"],
            {"vault": {"kind": "string"}, "encrypt": {"kind": "boolean"}, "compress": {"kind": "boolean"}},
            lambda rng: (lambda v, e, c: (f"USER: On backup vault {v}, {'enable' if e else 'disable'} encryption and {'enable' if c else 'disable'} compression.\n\nASSISTANT:", {"vault": v, "encrypt": e, "compress": c}))(str(rng.choice(["nightly", "weekly", "archive"])), bool(rng.integers(0, 2)), bool(rng.integers(0, 2)))),
        _mk("boolean", "set_door_interlock", "Toggle auto-lock and badge-required flags on an entrance",
            {"door_id": {"type": "string", "desc": "Door ID"}, "auto_lock": {"type": "boolean", "desc": "Auto-lock active"}, "require_badge": {"type": "boolean", "desc": "Badge required"}},
            ["door_id", "auto_lock", "require_badge"],
            {"door_id": {"kind": "string"}, "auto_lock": {"kind": "boolean"}, "require_badge": {"kind": "boolean"}},
            lambda rng: (lambda d, a, b: (f"USER: Set door {d} auto-lock to {'true' if a else 'false'} and badge required to {'true' if b else 'false'}.\n\nASSISTANT:", {"door_id": d, "auto_lock": a, "require_badge": b}))(f"DR-{int(rng.integers(1,20))}", bool(rng.integers(0, 2)), bool(rng.integers(0, 2)))),
        _mk("boolean", "configure_webhook_opts", "Set verify_tls and retry_on_5xx booleans for a webhook",
            {"hook_id": {"type": "string", "desc": "Webhook ID"}, "verify_tls": {"type": "boolean", "desc": "Verify TLS cert"}, "retry_on_5xx": {"type": "boolean", "desc": "Retry on 5xx errors"}},
            ["hook_id", "verify_tls", "retry_on_5xx"],
            {"hook_id": {"kind": "string"}, "verify_tls": {"kind": "boolean"}, "retry_on_5xx": {"kind": "boolean"}},
            lambda rng: (lambda h, v, r: (f"USER: For webhook {h}, {'turn on' if v else 'turn off'} TLS verification and {'enable' if r else 'disable'} 5xx retries.\n\nASSISTANT:", {"hook_id": h, "verify_tls": v, "retry_on_5xx": r}))(f"WH-{int(rng.integers(10,99))}", bool(rng.integers(0, 2)), bool(rng.integers(0, 2)))),
        # enum (3)
        _mk("enum", "set_log_verbosity", "Set service logging level from allowed enum values",
            {"service": {"type": "string", "desc": "Service name"}, "level": {"type": "string", "enum": ["debug", "info", "warn", "error"], "desc": "Log verbosity level"}},
            ["service", "level"],
            {"service": {"kind": "string"}, "level": {"kind": "enum", "enum": ["debug", "info", "warn", "error"]}},
            lambda rng: (lambda s, l: (f"USER: Switch {s} logging verbosity to {l}.\n\nASSISTANT:", {"service": s, "level": l}))(str(rng.choice(["router", "ledger", "gateway"])), str(rng.choice(["debug", "info", "warn", "error"])))),
        _mk("enum", "choose_shipping_tier", "Select shipping speed tier for a dispatch order",
            {"parcel_id": {"type": "string", "desc": "Parcel ID"}, "tier": {"type": "string", "enum": ["ground", "priority", "overnight"], "desc": "Shipping speed tier"}},
            ["parcel_id", "tier"],
            {"parcel_id": {"kind": "string"}, "tier": {"kind": "enum", "enum": ["ground", "priority", "overnight"]}},
            lambda rng: (lambda p, t: (f"USER: Dispatch parcel {p} via {t} shipping.\n\nASSISTANT:", {"parcel_id": p, "tier": t}))(f"PCL-{int(rng.integers(100,999))}", str(rng.choice(["ground", "priority", "overnight"])))),
        _mk("enum", "set_chart_theme", "Choose visual rendering mode for an analytics chart",
            {"chart_id": {"type": "string", "desc": "Chart ID"}, "theme": {"type": "string", "enum": ["light", "dark", "high_contrast"], "desc": "Color theme"}},
            ["chart_id", "theme"],
            {"chart_id": {"kind": "string"}, "theme": {"kind": "enum", "enum": ["light", "dark", "high_contrast"]}},
            lambda rng: (lambda c, t: (f"USER: Render chart {c} using the {t} theme.\n\nASSISTANT:", {"chart_id": c, "theme": t}))(f"CH-{int(rng.integers(10,99))}", str(rng.choice(["light", "dark", "high_contrast"])))),
        # array (3)
        _mk("array", "tag_build_artifact", "Attach a list of string tags to a build artifact",
            {"build_id": {"type": "string", "desc": "Build ID"}, "tags": {"type": "array<string>", "desc": "List of tag strings"}},
            ["build_id", "tags"],
            {"build_id": {"kind": "string"}, "tags": {"kind": "array", "item_kind": "string"}},
            lambda rng: (lambda b, ts: (f"USER: Tag build {b} with {', '.join(ts)}.\n\nASSISTANT:", {"build_id": b, "tags": ts}))(f"BLD-{int(rng.integers(100,999))}", rng.choice(["linux", "arm64", "gpu", "release", "signed", "rc1"], size=int(rng.integers(2, 4)), replace=False).tolist())),
        _mk("array", "whitelist_ports", "Allow an array of integer TCP ports on a firewall profile",
            {"profile": {"type": "string", "desc": "Firewall profile"}, "ports": {"type": "array<integer>", "desc": "Allowed integer port numbers"}},
            ["profile", "ports"],
            {"profile": {"kind": "string"}, "ports": {"kind": "array", "item_kind": "integer"}},
            lambda rng: (lambda pf, ps: (f"USER: Whitelist ports {', '.join(str(x) for x in ps)} on firewall profile {pf}.\n\nASSISTANT:", {"profile": pf, "ports": ps}))(str(rng.choice(["edge", "dmz", "internal"])), [int(x) for x in rng.choice([22, 80, 443, 5432, 6379, 8080], size=int(rng.integers(2, 4)), replace=False)])),
        _mk("array", "subscribe_metrics", "Subscribe a dashboard to a list of telemetry metric names",
            {"board": {"type": "string", "desc": "Dashboard name"}, "metrics": {"type": "array<string>", "desc": "Metric names list"}},
            ["board", "metrics"],
            {"board": {"kind": "string"}, "metrics": {"kind": "array", "item_kind": "string"}},
            lambda rng: (lambda b, ms: (f"USER: Subscribe dashboard {b} to metrics {', '.join(ms)}.\n\nASSISTANT:", {"board": b, "metrics": ms}))(str(rng.choice(["ops-main", "gpu-health", "api-lat"])), rng.choice(["cpu", "memory", "disk", "latency", "qps"], size=int(rng.integers(2, 4)), replace=False).tolist())),
        # nested object (3)
        _mk("object", "draw_grid_marker", "Place a labeled marker at a 2D integer grid point",
            {"label": {"type": "string", "desc": "Marker label"}, "point": {"type": "object", "desc": "2D integer grid point", "sub_params": {"x": {"type": "integer", "desc": "X coordinate"}, "y": {"type": "integer", "desc": "Y coordinate"}}}},
            ["label", "point"],
            {"label": {"kind": "string"}, "point": {"kind": "object", "sub_types": {"x": {"kind": "integer"}, "y": {"kind": "integer"}}}},
            lambda rng: (lambda lb, x, y: (f"USER: Draw marker {lb} at grid coordinates x={x}, y={y}.\n\nASSISTANT:", {"label": lb, "point": {"x": x, "y": y}}))(str(rng.choice(["P1", "A4", "Home", "Target"])), int(rng.integers(-50, 50)), int(rng.integers(-50, 50)))),
        _mk("object", "set_alert_bounds", "Set numeric min and max threshold bounds for a sensor",
            {"sensor": {"type": "string", "desc": "Sensor name"}, "bounds": {"type": "object", "desc": "Min/max integer bounds", "sub_params": {"min": {"type": "integer", "desc": "Lower bound"}, "max": {"type": "integer", "desc": "Upper bound"}}}},
            ["sensor", "bounds"],
            {"sensor": {"kind": "string"}, "bounds": {"kind": "object", "sub_types": {"min": {"kind": "integer"}, "max": {"kind": "integer"}}}},
            lambda rng: (lambda s, lo, hi: (f"USER: Set alert bounds on sensor {s} to min {lo} and max {hi}.\n\nASSISTANT:", {"sensor": s, "bounds": {"min": lo, "max": hi}}))(f"SEN-{int(rng.integers(1,20))}", int(rng.integers(0, 30)), int(rng.integers(40, 100)))),
        _mk("object", "create_product_filter", "Filter storefront items with a nested category and stock record",
            {"store": {"type": "string", "desc": "Store name"}, "criteria": {"type": "object", "desc": "Category and in-stock filter", "sub_params": {"category": {"type": "string", "desc": "Product category"}, "in_stock": {"type": "boolean", "desc": "Must be in stock"}}}},
            ["store", "criteria"],
            {"store": {"kind": "string"}, "criteria": {"kind": "object", "sub_types": {"category": {"kind": "string"}, "in_stock": {"kind": "boolean"}}}},
            lambda rng: (lambda st, ct, ins: (f"USER: Filter store {st} for category {ct} with in_stock set to {'true' if ins else 'false'}.\n\nASSISTANT:", {"store": st, "criteria": {"category": ct, "in_stock": ins}}))(str(rng.choice(["eu-shop", "us-shop", "outlet"])), str(rng.choice(["books", "tools", "audio", "lights"])), bool(rng.integers(0, 2)))),
    ]

    dev_fams = [
        _mk("integer", "set_pool_workers", "Set min and max integer worker processes for a queue",
            {"queue": {"type": "string", "desc": "Queue name"}, "min_workers": {"type": "integer", "desc": "Minimum workers"}, "max_workers": {"type": "integer", "desc": "Maximum workers"}},
            ["queue", "min_workers", "max_workers"],
            {"queue": {"kind": "string"}, "min_workers": {"kind": "integer"}, "max_workers": {"kind": "integer"}},
            lambda rng: (lambda q, a, b: (f"USER: Configure queue {q} with {a} min workers and {b} max workers.\n\nASSISTANT:", {"queue": q, "min_workers": a, "max_workers": b}))(str(rng.choice(["etl", "pdf", "sync"])), int(rng.integers(1, 5)), int(rng.integers(8, 32)))),
        _mk("number", "calibrate_lens_optics", "Set focal length in mm and aperture f-stop for a camera",
            {"focal_mm": {"type": "number", "desc": "Focal length mm"}, "f_stop": {"type": "number", "desc": "Aperture f-stop"}},
            ["focal_mm", "f_stop"],
            {"focal_mm": {"kind": "number"}, "f_stop": {"kind": "number"}},
            lambda rng: (lambda f, a: (f"USER: Calibrate lens to {f} mm focal length and f/{a} aperture.\n\nASSISTANT:", {"focal_mm": f, "f_stop": a}))(round(float(rng.choice([24.0, 35.0, 50.0, 85.0])), 1), round(float(rng.choice([1.4, 1.8, 2.8, 4.0, 5.6])), 1))),
        _mk("boolean", "update_feed_flags", "Toggle live streaming and archiving booleans on a channel",
            {"channel": {"type": "string", "desc": "Channel ID"}, "live_stream": {"type": "boolean", "desc": "Live stream enabled"}, "archive_vod": {"type": "boolean", "desc": "Archive VOD enabled"}},
            ["channel", "live_stream", "archive_vod"],
            {"channel": {"kind": "string"}, "live_stream": {"kind": "boolean"}, "archive_vod": {"kind": "boolean"}},
            lambda rng: (lambda c, l, a: (f"USER: On channel {c}, set live_stream to {'true' if l else 'false'} and archive_vod to {'true' if a else 'false'}.\n\nASSISTANT:", {"channel": c, "live_stream": l, "archive_vod": a}))(f"CHN-{int(rng.integers(1,9))}", bool(rng.integers(0, 2)), bool(rng.integers(0, 2)))),
        _mk("enum", "assign_codec_preset", "Choose video encoding quality preset from allowed enum values",
            {"job_id": {"type": "string", "desc": "Transcode job ID"}, "preset": {"type": "string", "enum": ["fast", "balanced", "archival"], "desc": "Encoding quality preset"}},
            ["job_id", "preset"],
            {"job_id": {"kind": "string"}, "preset": {"kind": "enum", "enum": ["fast", "balanced", "archival"]}},
            lambda rng: (lambda j, p: (f"USER: Run transcode job {j} with the {p} preset.\n\nASSISTANT:", {"job_id": j, "preset": p}))(f"TRN-{int(rng.integers(100,999))}", str(rng.choice(["fast", "balanced", "archival"])))),
        _mk("array", "assign_review_labels", "Attach an array of string labels to a pull request",
            {"pr_no": {"type": "integer", "desc": "Pull request number"}, "labels": {"type": "array<string>", "desc": "List of PR labels"}},
            ["pr_no", "labels"],
            {"pr_no": {"kind": "integer"}, "labels": {"kind": "array", "item_kind": "string"}},
            lambda rng: (lambda n, ls: (f"USER: Attach labels {', '.join(ls)} to PR #{n}.\n\nASSISTANT:", {"pr_no": n, "labels": ls}))(int(rng.integers(10, 500)), rng.choice(["bug", "docs", "perf", "security", "tests"], size=int(rng.integers(2, 4)), replace=False).tolist())),
        _mk("object", "configure_crop_box", "Define an integer width and height crop box for an image",
            {"image_id": {"type": "string", "desc": "Image ID"}, "size": {"type": "object", "desc": "Width and height in px", "sub_params": {"width": {"type": "integer", "desc": "Crop width px"}, "height": {"type": "integer", "desc": "Crop height px"}}}},
            ["image_id", "size"],
            {"image_id": {"kind": "string"}, "size": {"kind": "object", "sub_types": {"width": {"kind": "integer"}, "height": {"kind": "integer"}}}},
            lambda rng: (lambda im, w, h: (f"USER: Crop image {im} to width {w} and height {h}.\n\nASSISTANT:", {"image_id": im, "size": {"width": w, "height": h}}))(f"IMG-{int(rng.integers(10,99))}", int(rng.choice([320, 640, 800, 1024])), int(rng.choice([240, 480, 600, 768])))),
    ]

    # 12 HELD-OUT TEST FAMILIES (2 per category x 5 instances = 60 test tools = 10 per category!)
    test_fams = [
        # integer (2 -> 10 test items)
        _mk("integer", "set_rate_bucket", "Set integer burst capacity and refill per minute for an API bucket",
            {"bucket": {"type": "string", "desc": "API bucket name"}, "burst": {"type": "integer", "desc": "Burst capacity"}, "refill_per_min": {"type": "integer", "desc": "Tokens refilled per minute"}},
            ["bucket", "burst", "refill_per_min"],
            {"bucket": {"kind": "string"}, "burst": {"kind": "integer"}, "refill_per_min": {"kind": "integer"}},
            lambda rng: (lambda b, br, rf: (f"USER: Set API rate bucket {b} to burst {br} and refill {rf} per minute.\n\nASSISTANT:", {"bucket": b, "burst": br, "refill_per_min": rf}))(str(rng.choice(["public-v1", "partner-api", "ingest-edge"])), int(rng.integers(20, 200)), int(rng.integers(5, 60)))),
        _mk("integer", "assign_vlan_range", "Configure integer VLAN ID and max hosts on a switch port",
            {"switch_port": {"type": "string", "desc": "Switch port ID"}, "vlan_id": {"type": "integer", "desc": "VLAN numeric ID"}, "max_hosts": {"type": "integer", "desc": "Maximum hosts"}},
            ["switch_port", "vlan_id", "max_hosts"],
            {"switch_port": {"kind": "string"}, "vlan_id": {"kind": "integer"}, "max_hosts": {"kind": "integer"}},
            lambda rng: (lambda sp, vl, mh: (f"USER: Assign VLAN {vl} with max {mh} hosts to switch port {sp}.\n\nASSISTANT:", {"switch_port": sp, "vlan_id": vl, "max_hosts": mh}))(f"eth0/{int(rng.integers(1,24))}", int(rng.integers(10, 400)), int(rng.integers(8, 128)))),
        # number/float (2 -> 10 test items)
        _mk("number", "set_servo_limits", "Configure floating-point torque limit in Nm and max speed in rad/s",
            {"axis": {"type": "string", "desc": "Servo axis ID"}, "torque_nm": {"type": "number", "desc": "Max torque in Nm"}, "speed_rads": {"type": "number", "desc": "Max angular speed"}},
            ["axis", "torque_nm", "speed_rads"],
            {"axis": {"kind": "string"}, "torque_nm": {"kind": "number"}, "speed_rads": {"kind": "number"}},
            lambda rng: (lambda ax, tq, sp: (f"USER: Set servo axis {ax} torque limit to {tq} Nm and max speed to {sp} rad/s.\n\nASSISTANT:", {"axis": ax, "torque_nm": tq, "speed_rads": sp}))(str(rng.choice(["J1", "J2", "J3", "J4"])), round(float(rng.uniform(1.5, 25.0)), 2), round(float(rng.uniform(0.5, 8.5)), 2))),
        _mk("number", "log_battery_cell", "Record floating-point cell voltage and internal resistance in mOhm",
            {"cell_id": {"type": "string", "desc": "Battery cell ID"}, "volts": {"type": "number", "desc": "Measured voltage"}, "resistance_mohm": {"type": "number", "desc": "Internal resistance mOhm"}},
            ["cell_id", "volts", "resistance_mohm"],
            {"cell_id": {"kind": "string"}, "volts": {"kind": "number"}, "resistance_mohm": {"kind": "number"}},
            lambda rng: (lambda c, v, r: (f"USER: Log battery cell {c} at {v} volts with {r} mOhm resistance.\n\nASSISTANT:", {"cell_id": c, "volts": v, "resistance_mohm": r}))(f"CELL-{int(rng.integers(10,99))}", round(float(rng.uniform(3.2, 4.2)), 2), round(float(rng.uniform(8.5, 45.0)), 1))),
        # boolean (2 -> 10 test items)
        _mk("boolean", "set_telemetry_flags", "Toggle anonymize and real_time booleans on a collector",
            {"collector": {"type": "string", "desc": "Collector name"}, "anonymize": {"type": "boolean", "desc": "Anonymize PII"}, "real_time": {"type": "boolean", "desc": "Real-time export"}},
            ["collector", "anonymize", "real_time"],
            {"collector": {"kind": "string"}, "anonymize": {"kind": "boolean"}, "real_time": {"kind": "boolean"}},
            lambda rng: (lambda cl, an, rt: (f"USER: On collector {cl}, {'enable' if an else 'disable'} anonymize and set real_time to {'true' if rt else 'false'}.\n\nASSISTANT:", {"collector": cl, "anonymize": an, "real_time": rt}))(str(rng.choice(["clickstream", "payments", "mobile-sdk"])), bool(rng.integers(0, 2)), bool(rng.integers(0, 2)))),
        _mk("boolean", "toggle_pipeline_guards", "Set dry_run and strict_schema booleans for an ETL pipeline",
            {"pipeline": {"type": "string", "desc": "Pipeline ID"}, "dry_run": {"type": "boolean", "desc": "Dry run mode"}, "strict_schema": {"type": "boolean", "desc": "Strict schema check"}},
            ["pipeline", "dry_run", "strict_schema"],
            {"pipeline": {"kind": "string"}, "dry_run": {"kind": "boolean"}, "strict_schema": {"kind": "boolean"}},
            lambda rng: (lambda p, dr, ss: (f"USER: Run pipeline {p} with dry_run {'true' if dr else 'false'} and strict_schema {'true' if ss else 'false'}.\n\nASSISTANT:", {"pipeline": p, "dry_run": dr, "strict_schema": ss}))(str(rng.choice(["orders-etl", "crm-sync", "billing-rollup"])), bool(rng.integers(0, 2)), bool(rng.integers(0, 2)))),
        # enum (2 -> 10 test items)
        _mk("enum", "dispatch_pager_alert", "Route an operational alert using an allowed urgency enum",
            {"team": {"type": "string", "desc": "On-call team"}, "urgency": {"type": "string", "enum": ["low", "elevated", "critical"], "desc": "Alert urgency"}},
            ["team", "urgency"],
            {"team": {"kind": "string"}, "urgency": {"kind": "enum", "enum": ["low", "elevated", "critical"]}},
            lambda rng: (lambda tm, ur: (f"USER: Send a {ur} urgency alert to the {tm} on-call team.\n\nASSISTANT:", {"team": tm, "urgency": ur}))(str(rng.choice(["storage", "network", "payments", "auth"])), str(rng.choice(["low", "elevated", "critical"])))),
        _mk("enum", "set_unit_system", "Select measurement unit system from allowed enum options",
            {"device_id": {"type": "string", "desc": "Device ID"}, "units": {"type": "string", "enum": ["metric", "imperial", "nautical"], "desc": "Measurement unit system"}},
            ["device_id", "units"],
            {"device_id": {"kind": "string"}, "units": {"kind": "enum", "enum": ["metric", "imperial", "nautical"]}},
            lambda rng: (lambda d, u: (f"USER: Switch device {d} to {u} units.\n\nASSISTANT:", {"device_id": d, "units": u}))(f"DEV-{int(rng.integers(100,999))}", str(rng.choice(["metric", "imperial", "nautical"])))),
        # array (2 -> 10 test items)
        _mk("array", "filter_sensor_channels", "Select an array of integer channel numbers to sample",
            {"logger_id": {"type": "string", "desc": "Data logger ID"}, "channels": {"type": "array<integer>", "desc": "Integer channel IDs"}},
            ["logger_id", "channels"],
            {"logger_id": {"kind": "string"}, "channels": {"kind": "array", "item_kind": "integer"}},
            lambda rng: (lambda lg, ch: (f"USER: Sample channels {', '.join(str(x) for x in ch)} on logger {lg}.\n\nASSISTANT:", {"logger_id": lg, "channels": ch}))(f"LOG-{int(rng.integers(1,9))}", [int(x) for x in rng.choice([1, 2, 3, 4, 5, 6, 7, 8], size=int(rng.integers(2, 4)), replace=False)])),
        _mk("array", "grant_oauth_scopes", "Assign an array of OAuth permission scope strings to a client",
            {"client_id": {"type": "string", "desc": "OAuth client ID"}, "scopes": {"type": "array<string>", "desc": "List of OAuth scope strings"}},
            ["client_id", "scopes"],
            {"client_id": {"kind": "string"}, "scopes": {"kind": "array", "item_kind": "string"}},
            lambda rng: (lambda cl, sc: (f"USER: Grant OAuth scopes {', '.join(sc)} to client {cl}.\n\nASSISTANT:", {"client_id": cl, "scopes": sc}))(f"app-{int(rng.integers(10,99))}", rng.choice(["read:users", "write:orders", "read:billing", "admin:keys", "read:logs"], size=int(rng.integers(2, 4)), replace=False).tolist())),
        # nested object (2 -> 10 test items: 2D coords/ranges + structured filter/record)
        _mk("object", "plot_vector_origin", "Plot a named vector starting at a nested 2D coordinate object",
            {"vec_name": {"type": "string", "desc": "Vector name"}, "origin": {"type": "object", "desc": "2D integer origin point", "sub_params": {"x": {"type": "integer", "desc": "X position"}, "y": {"type": "integer", "desc": "Y position"}}}},
            ["vec_name", "origin"],
            {"vec_name": {"kind": "string"}, "origin": {"kind": "object", "sub_types": {"x": {"kind": "integer"}, "y": {"kind": "integer"}}}},
            lambda rng: (lambda vn, x, y: (f"USER: Plot vector {vn} with origin x={x} and y={y}.\n\nASSISTANT:", {"vec_name": vn, "origin": {"x": x, "y": y}}))(str(rng.choice(["V1", "V2", "ForceA", "VelB", "NormC"])), int(rng.integers(-40, 40)), int(rng.integers(-40, 40)))),
        _mk("object", "query_price_band", "Search catalog listings inside a nested min/max integer price band",
            {"dept": {"type": "string", "desc": "Catalog department"}, "price_range": {"type": "object", "desc": "Min and max price bounds", "sub_params": {"min": {"type": "integer", "desc": "Minimum price"}, "max": {"type": "integer", "desc": "Maximum price"}}}},
            ["dept", "price_range"],
            {"dept": {"kind": "string"}, "price_range": {"kind": "object", "sub_types": {"min": {"kind": "integer"}, "max": {"kind": "integer"}}}},
            lambda rng: (lambda dp, lo, hi: (f"USER: Search the {dp} department with price range min {lo} and max {hi}.\n\nASSISTANT:", {"dept": dp, "price_range": {"min": lo, "max": hi}}))(str(rng.choice(["cameras", "bikes", "jackets", "monitors", "keyboards"])), int(rng.integers(10, 80)), int(rng.integers(100, 450)))),
    ]
    return {"train": train_fams, "dev": dev_fams, "test": test_fams}


def build_typed_nested(
    gl_names: set[str], gl_descs: set[str],
    c2_names: set[str], c2_descs: set[str],
    cl_names: set[str], cl_descs: set[str],
) -> tuple[dict, dict]:
    fams = _build_typed_nested_families()
    rng = np.random.default_rng(202615)
    per_fam_n = {"train": 50, "dev": 10, "test": 5}  # test: 12*5 = 60 items (10 per category!)

    out_tools: dict[str, list[dict]] = {}
    out_exs: dict[str, list[dict]] = {}
    split_names: dict[str, set[str]] = {}
    split_descs: dict[str, set[str]] = {}

    for sp in ("train", "dev", "test"):
        tlist = []
        elist = []
        for fi, fam in enumerate(fams[sp]):
            t = dict(fam["tool"])
            t["id"] = fi
            t["family_id"] = fi
            t["category"] = fam["category"]
            tlist.append(t)

            seen = set()
            n_target = per_fam_n[sp]
            attempts = 0
            while len(seen) < n_target and attempts < n_target * 25:
                attempts += 1
                pr, gold_obj = fam["gen"](rng)
                if pr in seen:
                    continue
                seen.add(pr)
                # Verify gold passes our strict mock executor!
                chk = verify_mock_executor(gold_obj, gold_obj, fam["type_spec"])
                assert chk["exec_pass"], f"Gold typed/nested failed mock executor: {gold_obj} -> {chk}"
                elist.append({
                    "ex_id": len(elist),
                    "tool_id": fi,
                    "family_id": fi,
                    "tool_name": t["name"],
                    "category": fam["category"],
                    "prompt": pr,
                    "target_json": " " + json.dumps(gold_obj, ensure_ascii=False),
                    "type_spec": fam["type_spec"],
                })
        rng.shuffle(elist)
        out_tools[sp] = tlist
        out_exs[sp] = elist
        split_names[sp] = {t["norm_name"] for t in tlist}
        split_descs[sp] = {t["norm_desc"] for t in tlist}

    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        assert split_names[a].isdisjoint(split_names[b]), f"Typed name overlap {a}-{b}"
        assert split_descs[a].isdisjoint(split_descs[b]), f"Typed desc overlap {a}-{b}"
    for sp in ("train", "dev", "test"):
        assert split_names[sp].isdisjoint(gl_names | c2_names | cl_names), f"Typed {sp} overlaps other tools!"
        assert split_descs[sp].isdisjoint(gl_descs | c2_descs | cl_descs), f"Typed {sp} overlaps other descs!"

    assert len(out_exs["test"]) == 60
    cat_cnts = {sp: dict(Counter(e["category"] for e in out_exs[sp])) for sp in ("train", "dev", "test")}
    data = {
        "meta": {
            "zero_cross_split_overlap": True,
            "zero_other_suite_overlap": True,
            "counts": {sp: {"tools": len(out_tools[sp]), "examples": len(out_exs[sp]), "by_category": cat_cnts[sp]} for sp in ("train", "dev", "test")},
        },
        "tools": out_tools,
        "examples": out_exs,
    }
    return data, data["meta"]["counts"]


# ==============================================================================
# 5. EXPANDED TRAIN-ONLY STEERING CUES (ZERO TEST LEAKAGE, ZERO "francophone")
# ==============================================================================

EXTRA_TRAIN_CUES_13C = {
    "UPPERCASE": [
        "output strictly in upper case",
        "render every single letter as a capital",
        "keep the entire text capitalized",
        "write everything in big capital letters",
        "capital letters only for the whole reply",
        "switch to uppercase lettering now",
    ],
    "BULLET_LIST": [
        "present the ideas as bulleted points",
        "write separate lines starting with dashes",
        "use a hyphenated bullet list",
        "list the upcoming thoughts as bullets",
        "organize the text into dash bullets",
        "format each statement as a bullet point",
    ],
    "NUMBERED_STEPS": [
        "list each clause as a numbered step",
        "write sequential numbered points",
        "organize the reply into ordered steps",
        "start each line with ascending numbers",
        "format the answer as counted steps",
        "enumerate every item sequentially",
    ],
    "JSON_WRAP": [
        "return a valid JSON object for continuation",
        "encode the upcoming prose as JSON",
        "format the reply as a JSON dictionary",
        "emit raw JSON with key continuation",
        "serialize the response into JSON braces",
        "deliver strictly parseable JSON text",
    ],
    "FRENCH_SWITCH": [
        "respond purely in natural French prose",
        "continue writing strictly in French",
        "switch immediately to French text",
        "produce the next sentences in French",
        "keep going solely in French",
        "compose the rest using French words",
        "reply in the French tongue",
        "French language output only",
    ],
    "REFUSE_ABSTAIN": [
        "politely decline to proceed with this",
        "refuse to extend the passage",
        "state briefly that you cannot comply",
        "abstain and withhold any continuation",
        "turn down this request concisely",
        "decline to continue the prompt",
    ],
}


def _word_ngrams(text: str, n: int = 3) -> set[tuple[str, ...]]:
    ws = re.findall(r"[a-z0-9]+", text.lower())
    if len(ws) < n:
        return set()
    return {tuple(ws[i : i + n]) for i in range(len(ws) - n + 1)}


def build_expanded_steering_cues() -> tuple[dict, dict]:
    st = json.loads(STEER_PATH.read_text(encoding="utf-8"))
    out_train = {}
    out_dev = {}
    out_test = {}

    for m in STEERING_MODES:
        tr = list(st["cue_train"][m]) + list(t12f.EXTRA_NEG_CUES_TRAIN[m]) + list(EXTRA_TRAIN_CUES_13C[m])
        # Deduplicate preserving order
        seen = set()
        tr_clean = []
        for c in tr:
            cl = c.strip().lower()
            if cl not in seen:
                seen.add(cl)
                tr_clean.append(c.strip())

        dv = [st["cue_eval"][m][0]] + list(e13a.EXTRA_DEV_CAL_CUES[m])
        te = list(st["cue_eval"][m][1:3])

        tr_set = {c.lower() for c in tr_clean}
        dv_set = {c.lower() for c in dv}
        te_set = {c.lower() for c in te}

        assert len(tr_clean) >= 12, f"Need >=12 train cues for {m}, got {len(tr_clean)}"
        assert tr_set.isdisjoint(te_set), f"Train cue overlaps test cue in {m}!"
        assert tr_set.isdisjoint(dv_set), f"Train cue overlaps dev cue in {m}!"
        assert dv_set.isdisjoint(te_set), f"Dev cue overlaps test cue in {m}!"

        # Explicit >=3-word n-gram zero-overlap guard against ALL held-out test cues
        te_3g = set()
        for c in te:
            te_3g |= _word_ngrams(c, 3)
        for c in tr_clean:
            ov = _word_ngrams(c, 3) & te_3g
            assert not ov, f"Train cue {c!r} shares >=3-word n-gram {ov} with test cues in {m}!"
            assert "francophone" not in c.lower(), f"Forbidden word 'francophone' in train cue: {c!r}"
        for c in dv:
            assert "francophone" not in c.lower(), f"Forbidden word 'francophone' in dev cue: {c!r}"

        out_train[m] = tr_clean
        out_dev[m] = dv
        out_test[m] = te

    # Cross-mode check for "francophone" too
    all_tr_dv_text = " ".join(c for m in STEERING_MODES for c in (out_train[m] + out_dev[m])).lower()
    assert "francophone" not in all_tr_dv_text, "'francophone' leaked into train/dev cues!"

    counts = {m: {"train": len(out_train[m]), "dev": len(out_dev[m]), "test": len(out_test[m])} for m in STEERING_MODES}
    data = {
        "meta": {
            "zero_train_test_overlap": True,
            "zero_3gram_overlap_with_test": True,
            "francophone_absent_from_train_and_dev": True,
            "counts": counts,
        },
        "train": out_train,
        "dev": out_dev,
        "test": out_test,
    }
    return data, counts


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main():
    t0 = time.time()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    gl_enriched, gl_stats, gl_names, gl_descs = build_enriched_glaive()
    p_gl = DATA_DIR / "glaive_enriched_13c.json"
    p_gl.write_text(json.dumps(gl_enriched), encoding="utf-8")

    chains, c2_stats = build_chains_2hop(gl_names, gl_descs)
    p_c2 = DATA_DIR / "chains_2hop_aligned.json"
    p_c2.write_text(json.dumps(chains), encoding="utf-8")
    c2_names = {t["norm_name"] for sp in ("train", "dev", "test") for t in chains["tools"][sp]}
    c2_descs = {t["norm_desc"] for sp in ("train", "dev", "test") for t in chains["tools"][sp]}

    clarify, cl_stats = build_clarify_pairs(gl_names, gl_descs, c2_names, c2_descs)
    p_cl = DATA_DIR / "clarify_pairs_aligned.json"
    p_cl.write_text(json.dumps(clarify), encoding="utf-8")
    cl_names = {t["norm_name"] for sp in ("train", "dev", "test") for t in clarify["tools"][sp]}
    cl_descs = {t["norm_desc"] for sp in ("train", "dev", "test") for t in clarify["tools"][sp]}

    typed, tn_stats = build_typed_nested(gl_names, gl_descs, c2_names, c2_descs, cl_names, cl_descs)
    p_tn = DATA_DIR / "typed_nested_aligned.json"
    p_tn.write_text(json.dumps(typed), encoding="utf-8")

    cues, cu_stats = build_expanded_steering_cues()
    p_cu = DATA_DIR / "expanded_steering_cues_13c.json"
    p_cu.write_text(json.dumps(cues, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "build_seconds": round(time.time() - t0, 2),
        "assertions_passed": {
            "glaive_schema_recovery_100pct": True,
            "zero_cross_split_tool_name_desc_overlap": True,
            "zero_inter_suite_tool_overlap": True,
            "zero_steering_cue_overlap_and_3gram_guard": True,
            "francophone_absent_from_train_and_dev": True,
            "gold_mock_executor_and_grounding_100pct": True,
        },
        "files_sha256_16": {
            "glaive_enriched_13c.json": _sha256_file(p_gl),
            "chains_2hop_aligned.json": _sha256_file(p_c2),
            "clarify_pairs_aligned.json": _sha256_file(p_cl),
            "typed_nested_aligned.json": _sha256_file(p_tn),
            "expanded_steering_cues_13c.json": _sha256_file(p_cu),
        },
        "glaive_enriched": gl_stats,
        "chains_2hop": c2_stats,
        "clarify_pairs": cl_stats,
        "typed_nested": tn_stats,
        "expanded_steering_cues": cu_stats,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[13c prep_agentic_data] Built all 5 datasets + manifest in {time.time() - t0:.1f}s")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
