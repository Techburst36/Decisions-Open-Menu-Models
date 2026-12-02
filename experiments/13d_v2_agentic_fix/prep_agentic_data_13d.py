#!/usr/bin/env python3
"""High-diversity, strictly family-disjoint dataset builder for Experiment 13d_v2_agentic_fix.

Keeps ALL held-out `test` benchmarks 100% IDENTICAL to `13c` for exact apples-to-apples
comparison, while dramatically expanding `train` & `dev` tool-family diversity across all suites:
  1. `glaive_enriched_13d.json`: Reuses `13c`'s 100%-schema-recovered Glaive dataset (5,308 train /
     558 dev / 565 test interfaces; 12,778 / 1,386 / 1,244 1-hop multi-turn episodes; 3,884 natural
     clarify train dialogs augmented with exact identified `missing_key` where detectable).
  2. `chains_2hop_13d.json`:
     - Train: >= 64 distinct synthetic data-dependent chain families (128 tools) + >= 200 distinct
       real Glaive train sequential dual-intent tool pairs (from `multiturn_examples["train"]`)
       -> >= 260 distinct train chain families!
     - Dev: >= 16 distinct synthetic data-dependent dev families (32 tools) + >= 30 distinct real
       Glaive dev dual-intent pairs -> >= 46 distinct dev chain families!
     - Test: EXACT verbatim copy of `13c`'s `chains_2hop_aligned.json["test"]` (16 tools, 64 eps).
  3. `clarify_pairs_13d.json`:
     - Train: >= 150 distinct real Glaive train tools (programmatically mined clean minimal pairs
       with exact `missing_key` + targeted clarifying question) + >= 32 diverse synthetic train
       families -> >= 180 distinct train clarify tools!
     - Dev: >= 24 distinct real Glaive dev tools + 6 synthetic dev families -> >= 30 distinct dev tools!
     - Test: EXACT verbatim copy of `13c`'s `clarify_pairs_aligned.json["test"]` (8 tools, 40 pairs).
  4. `typed_nested_13d.json`:
     - Train: >= 100 distinct train tools across all 6 categories (>= 15 integer, >= 15 number,
       >= 15 boolean, >= 20 enum, >= 15 array, >= 20 object)!
     - Dev: 18 distinct dev tools (3/category, 108 dev examples).
     - Test: EXACT verbatim copy of `13c`'s `typed_nested_aligned.json["test"]` (12 tools, 60 ex).
  5. `expanded_steering_cues_13d.json`:
     - Clean train-only paraphrases (>= 12/mode), 4 dev/mode, exact 2 held-out test/mode.
     - ZERO cross-mode negative mentions ("do not use bullets", "no plain prose", etc.),
       ZERO bullet/number lexical clash, ZERO 3-gram overlap with test, "francophone" absent
       from train & dev.

Saves all 5 JSON artifacts to `experiments/13d_v2_agentic_fix/data/` (gitignored) and writes
a compact tracked `experiments/13d_v2_agentic_fix/data_manifest.json` with SHA-256 hashes and
all programmatic zero-leakage assertions.
"""
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EXP12A_DIR = REPO_ROOT / "experiments" / "12a_unified_loop"
EXP13A_DIR = REPO_ROOT / "experiments" / "13a_v2_multiturn_l2"
EXP13C_DIR = REPO_ROOT / "experiments" / "13c_v2_agentic_loop"
OUT_DIR = HERE / "data"
MANIFEST_PATH = HERE / "data_manifest.json"

sys.path.insert(0, str(EXP13C_DIR))
sys.path.insert(0, str(EXP13A_DIR))
import prep_multiturn_data as pmd  # noqa: E402
import prep_agentic_data as pad13c  # noqa: E402

make_tool_spec = pad13c.make_tool_spec
verify_mock_executor = pad13c.verify_mock_executor
STEERING_MODES = ["UPPERCASE", "BULLET_LIST", "NUMBERED_STEPS", "JSON_WRAP", "FRENCH_SWITCH", "REFUSE_ABSTAIN"]


def _sha256_16(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _pick(rng: np.random.Generator, seq):
    return seq[int(rng.integers(0, len(seq)))]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _extract_user_body(prompt: str) -> str:
    s = prompt.strip()
    if s.startswith("USER:"):
        s = s[5:].strip()
    if s.endswith("ASSISTANT:"):
        s = s[:-10].strip()
    return s


def _lower_first(s: str) -> str:
    if len(s) >= 2 and s[0].isupper() and not s[1].isupper():
        return s[0].lower() + s[1:]
    return s


# ==============================================================================
# 1. GLAIVE ENRICHED (REUSE 13c EXACT + IDENTIFY EXACT MISSING KEY ON NAT CLARIFY)
# ==============================================================================

def build_glaive_13d() -> tuple[dict, set[str], set[str], set[str], set[str]]:
    gl_src = EXP13C_DIR / "data" / "glaive_enriched_13c.json"
    assert gl_src.exists(), f"Missing {gl_src}; run 13c prep_agentic_data.py first"
    gl = json.loads(gl_src.read_text(encoding="utf-8"))

    # Annotate natural_clarify_train with exact missing required keys absent from t1_prompt
    ifaces_tr = gl["interfaces"]["train"]
    n_exact_1 = 0
    for rec in gl["natural_clarify_train"]:
        it = ifaces_tr[int(rec["interface_id"])]
        req = list(it.get("required_keys") or [])
        obj = json.loads(rec["target_json"]) if isinstance(rec["target_json"], str) else {}
        p1_low = rec["t1_prompt"].lower()
        p2_low = rec["t2_followup"].lower()
        missing = []
        for k in req:
            if k not in obj:
                continue
            v = obj[k]
            vs = str(v).strip().lower()
            if not vs:
                continue
            # Present in turn-2 followup (or absent from turn-1 prompt)
            in_t1 = (vs in p1_low) if len(vs) >= 3 else (re.search(r"(?<![a-z0-9])" + re.escape(vs) + r"(?![a-z0-9])", p1_low) is not None)
            in_t2 = (vs in p2_low) if len(vs) >= 3 else (re.search(r"(?<![a-z0-9])" + re.escape(vs) + r"(?![a-z0-9])", p2_low) is not None)
            if (not in_t1) and in_t2:
                missing.append(k)
        if not missing:
            for k in req:
                if k in obj:
                    vs = str(obj[k]).strip().lower()
                    if vs and vs not in p1_low:
                        missing.append(k)
        rec["missing_keys_inferred"] = missing
        if len(missing) >= 1:
            n_exact_1 += 1

    gl["meta"]["natural_clarify_with_missing_key"] = n_exact_1
    tr_names = {it["norm_name"] for it in gl["interfaces"]["train"]}
    tr_descs = {it["norm_desc"] for it in gl["interfaces"]["train"]}
    te_names = {it["norm_name"] for it in gl["interfaces"]["test"]}
    te_descs = {it["norm_desc"] for it in gl["interfaces"]["test"]}
    all_names = tr_names | te_names | {it["norm_name"] for it in gl["interfaces"]["dev"]}
    all_descs = tr_descs | te_descs | {it["norm_desc"] for it in gl["interfaces"]["dev"]}
    return gl, all_names, all_descs, te_names, te_descs


# ==============================================================================
# 2. HIGH-DIVERSITY 2-HOP CHAINS (65+ DATA-DEP + 200+ REAL GLAIVE DUAL-INTENT)
# ==============================================================================

# 52 NEW diverse data-dependent domain specs (40 train + 12 dev) to combine with 13c's 14 train + 4 dev
# (Total: 54 + 12 more = 66 data-dependent train families + 16 data-dependent dev families!)
# Each spec: (split, fam_id, t1_name, t1_desc, k1, k1_desc, r1_key, r1_kind, t2_name, t2_desc, k2_extra, k2_extra_desc, k2_extra_type, r2_key, verb_p1, verb_p2, entities, extra_vals)
EXTRA_DD_SPECS = [
    # ---- 50 ADDITIONAL TRAIN DATA-DEPENDENT FAMILIES (total 14 + 50 = 64 train data-dep families!) ----
    ("train", "tr_dd_01_timber", "lookup_wood_density", "Fetch oven-dry density in kg/m3 for a timber species", "species", "Timber species name", "density_kgm3", "num",
     "compute_beam_weight", "Calculate beam mass in kg from volume in m3 and wood density", "volume_m3", "Beam volume in cubic meters", "number", "beam_kg",
     "Look up the density of {e}", "calculate the weight of a {x} m3 beam", ["White Oak", "Douglas Fir", "Sitka Spruce", "Black Walnut", "Teak"], [0.4, 0.8, 1.2, 2.5, 3.1]),
    ("train", "tr_dd_02_cable", "fetch_wire_resistance", "Retrieve DC resistance in ohms/km for an AWG wire gauge", "awg_gauge", "American wire gauge label", "ohms_per_km", "num",
     "estimate_voltage_drop", "Calculate DC line resistance from run length in km and ohms/km", "run_km", "Cable run length in km", "number", "total_ohms",
     "Fetch the resistance per km for {e} cable", "compute total resistance over a {x} km run", ["AWG-10", "AWG-12", "AWG-14", "AWG-16", "AWG-8"], [0.5, 1.2, 2.4, 3.5, 5.0]),
    ("train", "tr_dd_03_oven", "get_flour_hydration", "Look up standard hydration percentage for a bread flour blend", "flour_blend", "Bread flour blend name", "hydration_pct", "num",
     "compute_water_grams", "Calculate dough water mass in grams from flour weight and hydration percentage", "flour_g", "Flour weight in grams", "integer", "water_g",
     "Look up the standard hydration percentage for {e}", "compute how many grams of water are needed for {x} g of flour", ["Type-65", "Rye-80", "Semolina-Fine", "Spelt-Whole", "High-Gluten"], [500, 750, 1000, 1500, 2000]),
    ("train", "tr_dd_04_concrete", "lookup_mix_cement_ratio", "Fetch required cement kg per m3 for a concrete strength grade", "mix_grade", "Concrete strength grade", "cement_kg_m3", "num",
     "calc_slab_cement", "Calculate total cement mass in kg from slab volume and kg/m3 ratio", "slab_m3", "Concrete slab volume in m3", "number", "total_cement_kg",
     "Find the cement ratio for {e} concrete", "calculate total cement needed for a {x} m3 slab", ["C25", "C30", "C35", "C40", "M20"], [4.5, 8.0, 12.5, 18.0, 25.0]),
    ("train", "tr_dd_05_hvac", "fetch_room_btu_factor", "Retrieve cooling load BTU per sq ft for a climate zone code", "climate_zone", "Building climate zone code", "btu_per_sqft", "num",
     "size_ac_unit", "Compute required cooling BTU from floor area and BTU/sqft factor", "area_sqft", "Floor area in square feet", "integer", "required_btu",
     "Look up the cooling BTU factor for climate zone {e}", "size an AC unit for a {x} sq ft hall", ["CZ-2A", "CZ-3B", "CZ-4A", "CZ-5A", "CZ-6B"], [400, 650, 900, 1400, 2200]),
    ("train", "tr_dd_06_turbine", "lookup_rotor_swept_area", "Fetch rotor swept area in m2 for a wind turbine model", "turbine_model", "Wind turbine model ID", "swept_m2", "num",
     "estimate_wind_kw", "Estimate wind turbine power in kW from swept area and wind flux W/m2", "flux_wm2", "Wind energy flux in W/m2", "number", "est_kw",
     "Look up the rotor swept area for turbine {e}", "estimate its output at {x} W/m2 wind flux", ["Vesta-90", "Nordex-117", "Aero-82", "Boreas-104", "Zephyr-75"], [220.0, 340.0, 480.0, 610.0, 750.0]),
    ("train", "tr_dd_07_pump", "get_fluid_gravity", "Look up specific gravity of an industrial liquid", "liquid_name", "Industrial liquid name", "spec_gravity", "num",
     "calc_head_pressure", "Compute static head pressure in kPa from height in meters and specific gravity", "height_m", "Fluid column height in meters", "number", "head_kpa",
     "Look up the specific gravity of {e}", "calculate static head pressure for a {x} m column", ["Glycol-50", "Brine-20", "Diesel-2", "Acetone", "Mineral-Oil"], [6.0, 12.0, 18.5, 25.0, 40.0]),
    ("train", "tr_dd_08_paint", "fetch_coat_coverage", "Retrieve surface coverage in m2/liter for a coating product", "coating_sku", "Coating product SKU", "m2_per_liter", "num",
     "calc_paint_liters", "Calculate paint liters needed from wall area in m2 and m2/liter coverage", "wall_m2", "Surface area in m2", "number", "liters_needed",
     "Fetch the coverage rate for coating {e}", "calculate liters needed to paint {x} m2", ["EPX-200", "ACR-410", "MAT-115", "PR-900", "SIL-305"], [45.0, 80.0, 130.0, 210.0, 350.0]),
    ("train", "tr_dd_09_fiber", "lookup_fiber_loss", "Look up optical attenuation in dB/km for a fiber type", "fiber_grade", "Optical fiber grade", "db_per_km", "num",
     "compute_link_loss", "Calculate total optical link attenuation from span km and dB/km", "span_km", "Fiber span length in km", "number", "total_db",
     "Look up attenuation in dB/km for {e} fiber", "compute total loss over a {x} km span", ["OS2-SM", "OM3-MM", "OM4-MM", "G655-NZ", "G657-A2"], [4.0, 12.5, 28.0, 45.0, 80.0]),
    ("train", "tr_dd_10_crane", "fetch_sling_derating", "Fetch lifting capacity multiplier for a rigging hitch angle", "hitch_angle", "Sling angle label", "derate_mult", "num",
     "calc_safe_load", "Compute safe working load in kg from vertical capacity and derating multiplier", "vert_kg", "Vertical sling rating in kg", "integer", "safe_kg",
     "Look up the rigging derating factor for a {e} hitch", "compute safe load for a {x} kg vertical sling", ["30-deg", "45-deg", "60-deg", "75-deg", "choker-45"], [1000, 2500, 4000, 6000, 8500]),
    ("train", "tr_dd_11_rail", "get_brake_ratio", "Retrieve emergency braking deceleration in m/s2 for a railcar class", "car_class", "Railcar class code", "decel_ms2", "num",
     "calc_stop_dist", "Estimate braking distance in meters from entry speed m/s and deceleration", "speed_ms", "Train speed in m/s", "number", "stop_m",
     "Fetch emergency deceleration for railcar class {e}", "calculate stopping distance from {x} m/s", ["EMU-400", "FRT-88", "LRT-12", "HST-300", "DMU-210"], [15.0, 22.0, 30.0, 40.0, 55.0]),
    ("train", "tr_dd_12_crop", "lookup_seed_rate", "Fetch recommended seeding rate in kg/hectare for a grain cultivar", "cultivar", "Grain cultivar name", "kg_per_ha", "num",
     "calc_seed_order", "Calculate total seed mass in kg from field hectares and kg/ha rate", "hectares", "Field size in hectares", "number", "seed_kg",
     "Look up the seeding rate for {e}", "calculate total seed kg needed for {x} hectares", ["Hard-Red-Wheat", "Malting-Barley", "Winter-Rye", "Spring-Oats", "Durum-9"], [12.0, 25.5, 48.0, 75.0, 120.0]),
    ("train", "tr_dd_13_boiler", "fetch_fuel_lhv", "Retrieve lower heating value in MJ/kg for a boiler fuel", "fuel_type", "Boiler fuel name", "mj_per_kg", "num",
     "calc_thermal_mj", "Compute total thermal input in MJ from fuel mass in kg and MJ/kg", "mass_kg", "Fuel mass in kg", "number", "total_mj",
     "Look up the lower heating value of {e}", "compute thermal energy from burning {x} kg", ["Wood-Pellets", "Propane", "Biogas-Dry", "Heating-Oil", "Anthracite"], [50.0, 120.0, 250.0, 400.0, 800.0]),
    ("train", "tr_dd_14_reef", "get_salinity_factor", "Fetch salt mix grams per liter needed for a marine tank profile", "tank_profile", "Aquarium salinity profile", "grams_per_l", "num",
     "calc_salt_grams", "Calculate total marine salt grams from tank liters and g/L factor", "tank_liters", "Tank volume in liters", "integer", "salt_grams",
     "Look up the salt dosage in g/L for a {e} tank", "calculate grams of salt needed for {x} liters", ["SPS-Reef", "FOWLR", "Brackish-Low", "Lagoon-35", "Quarantine-28"], [80, 150, 240, 400, 600]),
    ("train", "tr_dd_15_press", "lookup_ink_yield", "Look up ink consumption in grams per 1000 sheets for a print stock", "paper_stock", "Paper stock grade", "g_per_k_sheets", "num",
     "estimate_press_ink", "Compute total ink grams from sheet thousands and g/1000-sheet yield", "k_sheets", "Run size in thousands of sheets", "number", "ink_grams",
     "Fetch ink consumption per 1000 sheets on {e} stock", "estimate ink grams for a {x}k sheet run", ["Gloss-130", "Matte-170", "Newsprint-45", "Uncoated-90", "Card-300"], [5.0, 12.0, 25.0, 40.0, 85.0]),
    ("train", "tr_dd_16_rack", "fetch_blade_tdp", "Retrieve per-blade thermal watts for a server chassis SKU", "blade_sku", "Server blade SKU", "watts_per_blade", "num",
     "calc_rack_kw", "Calculate total rack power in kW from blade count and watts per blade", "blade_count", "Number of blades installed", "integer", "rack_kw",
     "Look up per-blade thermal wattage for {e}", "calculate total rack kW for {x} blades", ["BL-640X", "BL-900G", "BL-220E", "BL-510M", "BL-880A"], [8, 12, 16, 24, 32]),
    ("train", "tr_dd_17_cold", "get_panel_uvalue", "Look up thermal transmittance U-value in W/m2K for an insulated panel", "panel_code", "Insulated panel code", "u_val_wm2k", "num",
     "calc_heat_leak", "Compute heat gain in watts from panel area m2 and U-value at 20K delta", "panel_m2", "Cold-room surface area in m2", "number", "heat_watts",
     "Look up the U-value for insulated panel {e}", "calculate heat gain across {x} m2", ["PIR-100", "PIR-150", "PUR-80", "MIN-120", "VIP-40"], [30.0, 65.0, 110.0, 180.0, 260.0]),
    ("train", "tr_dd_18_gear", "lookup_gear_ratio", "Fetch final drive ratio for an industrial gearbox model", "gearbox_id", "Gearbox model code", "drive_ratio", "num",
     "calc_output_rpm", "Calculate gearbox output RPM from motor RPM and drive ratio", "motor_rpm", "Input motor RPM", "integer", "output_rpm",
     "Look up the drive ratio of gearbox {e}", "calculate output RPM at {x} motor RPM", ["GB-14A", "GB-22B", "GB-35C", "GB-50D", "GB-80E"], [900, 1200, 1500, 1800, 3000]),
    ("train", "tr_dd_19_audio", "fetch_speaker_spl", "Retrieve sensitivity in dB/W for a PA loudspeaker model", "speaker_id", "Loudspeaker model ID", "sens_db_w", "num",
     "estimate_spl_peak", "Estimate output SPL from sensitivity dB/W and amplifier gain dB", "amp_gain_db", "Amplifier power gain in dB", "number", "peak_spl_db",
     "Fetch sensitivity for loudspeaker {e}", "estimate peak SPL with {x} dB amp gain", ["PA-12M", "LA-210", "SUB-18X", "MON-15C", "HORN-8T"], [15.0, 20.0, 24.0, 27.0, 30.0]),
    ("train", "tr_dd_20_lens", "lookup_sensor_crop", "Look up sensor crop factor for a cinema camera body", "camera_body", "Camera body model", "crop_factor", "num",
     "calc_equiv_focal", "Calculate 35mm-equivalent focal length from lens mm and crop factor", "lens_mm", "Physical lens focal length in mm", "integer", "equiv_mm",
     "Find the sensor crop factor of camera {e}", "compute 35mm-equivalent focal length for a {x} mm lens", ["Cine-S35", "Micro-G9", "Vista-65", "APS-R7", "Bolex-16"], [24, 35, 50, 85, 135]),
    ("train", "tr_dd_21_desal", "fetch_ro_recovery", "Retrieve freshwater recovery ratio for a reverse osmosis membrane", "membrane_id", "RO membrane model", "recovery_ratio", "num",
     "calc_permeate_m3", "Compute freshwater permeate m3/day from feed flow and recovery ratio", "feed_m3_day", "Feed water m3/day", "number", "permeate_m3",
     "Look up recovery ratio for RO membrane {e}", "compute permeate m3/day from {x} m3/day feed", ["SW-4040", "BW-8040", "NF-270", "SW-HR30", "LP-400"], [100.0, 250.0, 500.0, 900.0, 1500.0]),
    ("train", "tr_dd_22_lift", "lookup_hoist_rope_mass", "Fetch wire rope mass in kg/m for an elevator cable spec", "rope_spec", "Wire rope specification", "kg_per_m", "num",
     "calc_cable_mass", "Calculate total hoist cable weight from shaft travel meters and kg/m", "travel_m", "Shaft travel in meters", "integer", "cable_kg",
     "Look up the mass per meter of hoist rope {e}", "calculate total cable weight for a {x} m shaft", ["WR-10mm", "WR-12mm", "WR-13mm", "WR-16mm", "WR-19mm"], [40, 75, 120, 180, 250]),
    ("train", "tr_dd_23_green", "fetch_co2_target", "Retrieve target CO2 ppm setpoint for a greenhouse crop", "crop_name", "Greenhouse crop name", "target_ppm", "num",
     "calc_co2_boost", "Compute ppm CO2 injection needed from ambient ppm and target setpoint", "ambient_ppm", "Current ambient CO2 ppm", "integer", "delta_ppm",
     "Look up the CO2 setpoint for greenhouse {e}", "calculate ppm boost needed from {x} ppm ambient", ["Tomatoes", "Cucumbers", "Bell-Peppers", "Basil", "Strawberries"], [380, 410, 450, 520, 600]),
    ("train", "tr_dd_24_ski", "get_chair_spacing", "Fetch hourly chair throughput for a ski lift drive code", "lift_code", "Ski lift drive code", "chairs_per_hr", "num",
     "calc_skier_capacity", "Calculate uphill skiers/hour from chairs/hour and seats per chair", "seats_per_chair", "Seats per lift chair", "integer", "skiers_per_hr",
     "Fetch hourly chair count for lift {e}", "compute uphill capacity with {x}-seat chairs", ["DET-A4", "FIX-B2", "GON-C8", "EXP-D6", "QUAD-E4"], [2, 4, 6, 8]),
    ("train", "tr_dd_25_weld", "lookup_wire_deposit", "Look up weld metal deposition rate in kg/hr for a MIG wire spec", "wire_spec", "MIG welding wire spec", "kg_per_hr", "num",
     "calc_weld_hours", "Compute arc-on hours required from joint fill mass kg and kg/hr rate", "fill_kg", "Required weld fill mass in kg", "number", "arc_hours",
     "Look up deposition rate for welding wire {e}", "compute arc hours needed to deposit {x} kg", ["ER70S-6", "ER308L", "ER4043", "E71T-1", "ER5356"], [4.0, 9.5, 16.0, 28.0, 45.0]),
    ("train", "tr_dd_26_foundry", "fetch_melt_energy", "Retrieve furnace energy in kWh/ton to melt a foundry metal", "metal_name", "Foundry metal name", "kwh_per_ton", "num",
     "calc_melt_kwh", "Calculate total furnace kWh from charge tons and kWh/ton", "charge_tons", "Furnace charge weight in tons", "number", "total_kwh",
     "Look up melting energy in kWh/ton for {e}", "calculate furnace kWh for a {x}-ton charge", ["Gray-Iron", "Ductile-Iron", "Cast-Bronze", "Cast-Al", "Carbon-Steel"], [1.5, 3.0, 5.5, 8.0, 12.0]),
    ("train", "tr_dd_27_quarry", "lookup_powder_factor", "Fetch explosive powder factor in kg/m3 for a rock formation", "rock_type", "Quarry rock formation", "kg_per_m3", "num",
     "calc_charge_kg", "Calculate total blast charge kg from bench volume m3 and powder factor", "bench_m3", "Blast bench volume in m3", "integer", "charge_kg",
     "Look up the powder factor for {e}", "calculate blast charge kg for a {x} m3 bench", ["Limestone", "Granite", "Basalt", "Sandstone", "Dolomite"], [500, 1200, 2500, 4000, 6500]),
    ("train", "tr_dd_28_textile", "fetch_yarn_tex", "Retrieve linear density in grams/km (tex) for a yarn lot", "yarn_lot", "Textile yarn lot code", "tex_g_km", "num",
     "calc_warp_weight", "Compute warp beam weight in kg from total yarn km and tex g/km", "total_km", "Total yarn length in km", "number", "warp_kg",
     "Look up the tex rating of yarn lot {e}", "calculate warp weight for {x} km of yarn", ["COT-30S", "LIN-16N", "POL-150D", "WOL-248", "NYL-70D"], [120.0, 250.0, 480.0, 900.0, 1400.0]),
    ("train", "tr_dd_29_hydro", "get_weir_coeff", "Fetch discharge coefficient for a hydraulic weir geometry", "weir_type", "Hydraulic weir geometry", "coeff_c", "num",
     "calc_weir_flow", "Estimate channel flow L/s from head factor and weir discharge coefficient", "head_factor", "Hydraulic head factor", "number", "flow_lps",
     "Look up the discharge coefficient for a {e} weir", "estimate flow at head factor {x}", ["V-Notch-90", "Broad-Crest", "Sharp-Rect", "Cipolletti", "Ogee-Spill"], [12.0, 28.5, 55.0, 90.0, 145.0]),
    ("train", "tr_dd_30_geo", "lookup_rock_gradient", "Look up geothermal gradient in degC/km for a basin region", "basin_name", "Geological basin name", "degc_per_km", "num",
     "calc_well_temp", "Estimate bottom-hole temperature degC from well depth km and gradient", "depth_km", "Well depth in km", "number", "bottom_c",
     "Look up the geothermal gradient for the {e} basin", "estimate temperature at {x} km depth", ["Pannonian", "Taupo", "Imperial", "Reykjanes", "Upper-Rhine"], [1.5, 2.4, 3.2, 4.1, 5.0]),
    ("train", "tr_dd_31_deice", "fetch_fluid_holdover", "Retrieve holdover time in minutes for a de-icing fluid type", "fluid_code", "Aircraft de-icing fluid code", "holdover_min", "num",
     "calc_departure_window", "Compute remaining takeoff window minutes from holdover time and taxi minutes", "taxi_min", "Expected taxi time in minutes", "integer", "margin_min",
     "Look up holdover time for de-icing fluid {e}", "compute remaining takeoff margin with a {x}-minute taxi", ["Type-I-Std", "Type-II-75", "Type-IV-100", "Type-IV-75", "Type-III-50"], [6, 10, 14, 18, 22]),
    ("train", "tr_dd_32_ferment", "get_yeast_attenuation", "Look up apparent attenuation percentage for a brewing yeast strain", "yeast_strain", "Brewing yeast strain code", "atten_pct", "num",
     "calc_final_plato", "Estimate final gravity Plato from original Plato and attenuation percentage", "orig_plato", "Original wort Plato", "number", "final_plato",
     "Look up attenuation percentage for yeast strain {e}", "estimate final Plato from {x} original Plato", ["US-05", "WLP-001", "S-23", "W-3470", "BE-134"], [11.0, 12.5, 14.0, 16.5, 19.0]),
    ("train", "tr_dd_33_waste", "lookup_alum_dose", "Fetch coagulant dosage in mg/L for raw water turbidity class", "turbidity_class", "Raw water turbidity class", "dose_mg_l", "num",
     "calc_daily_coagulant", "Calculate daily coagulant kg from plant flow ML/day and mg/L dose", "flow_mld", "Plant flow in megaliters/day", "number", "daily_kg",
     "Look up alum dosage for {e} turbidity", "calculate daily kg needed at {x} ML/day flow", ["Low-NTU", "Med-NTU", "High-NTU", "Storm-Peak", "Algal-Bloom"], [15.0, 35.0, 60.0, 95.0, 140.0]),
    ("train", "tr_dd_34_stadium", "fetch_fixture_lumens", "Retrieve lumen output per floodlight for a stadium lamp model", "lamp_model", "Stadium floodlight model", "lumens_each", "num",
     "calc_pitch_lux", "Compute average pitch illuminance lux from fixture count and lumens/lamp", "fixture_cnt", "Total floodlight count", "integer", "avg_lux",
     "Look up lumen output for floodlight {e}", "calculate pitch illuminance with {x} fixtures", ["LED-1500H", "LED-2000P", "MH-1800S", "LED-1200W", "LED-2400X"], [40, 64, 96, 120, 160]),
    ("train", "tr_dd_35_battery", "lookup_pack_discharge", "Fetch max continuous C-rate for a lithium cell chemistry", "cell_chem", "Lithium cell chemistry code", "max_c_rate", "num",
     "calc_peak_amps", "Compute max continuous discharge amps from pack Ah and C-rate", "pack_ah", "Battery pack capacity in Ah", "number", "max_amps",
     "Look up max continuous C-rate for {e} cells", "compute peak continuous amps for a {x} Ah pack", ["LFP-280", "NMC-811", "LTO-40", "NCA-2170", "LCO-High"], [20.0, 50.0, 100.0, 150.0, 280.0]),
    ("train", "tr_dd_36_bridge", "fetch_axle_factor", "Retrieve load distribution factor for a bridge deck span type", "deck_type", "Bridge deck span type", "dist_factor", "num",
     "calc_girder_load", "Compute girder design load kN from truck axle load kN and distribution factor", "axle_kn", "Design truck axle load in kN", "number", "girder_kn",
     "Look up the load distribution factor for a {e} bridge deck", "compute girder load for a {x} kN axle", ["Box-Girder", "Steel-I", "Precast-T", "Slab-Solid", "Truss-Thru"], [120.0, 145.0, 180.0, 220.0, 260.0]),
    ("train", "tr_dd_37_vine", "get_vine_et_coeff", "Look up crop evapotranspiration coefficient Kc for a grape growth stage", "growth_stage", "Vineyard phenology stage", "kc_coeff", "num",
     "calc_drip_mm", "Calculate daily irrigation mm from reference ET0 mm and crop Kc", "ref_et0_mm", "Reference ET0 in mm/day", "number", "drip_mm",
     "Look up the crop Kc coefficient for vineyard stage {e}", "calculate daily drip mm at {x} mm ET0", ["Budbreak", "Bloom", "Veraison", "Ripening", "Post-Harvest"], [3.5, 5.0, 6.4, 7.8, 9.2]),
    ("train", "tr_dd_38_fish", "lookup_feed_ratio", "Fetch daily feed percentage of biomass for a farmed fish species", "fish_species", "Aquaculture species name", "feed_pct", "num",
     "calc_daily_pellets", "Calculate daily feed pellets kg from pond biomass kg and feed percentage", "biomass_kg", "Total pond biomass in kg", "integer", "pellets_kg",
     "Look up the daily feed percentage for {e}", "calculate daily feed kg for {x} kg of biomass", ["Atlantic-Salmon", "Rainbow-Trout", "Sea-Bream", "Tilapia-Nile", "Arctic-Char"], [800, 1500, 2800, 4500, 7000]),
    ("train", "tr_dd_39_mining", "fetch_ore_grade", "Retrieve recoverable gold grams/ton for a mine vein code", "vein_code", "Ore vein identifier", "g_per_ton", "num",
     "calc_bullion_grams", "Calculate recoverable bullion grams from milled ore tons and g/ton", "ore_tons", "Milled ore tonnage", "integer", "bullion_g",
     "Look up recoverable grade in g/ton for vein {e}", "calculate bullion grams from {x} tons of ore", ["VN-North4", "VN-Deep7", "VN-Quartz2", "VN-East9", "VN-Porph3"], [250, 600, 1200, 2500, 4000]),
    ("train", "tr_dd_40_sat", "get_dish_gain", "Look up antenna gain in dBi for a ground-station dish diameter", "dish_model", "Ground-station dish model", "gain_dbi", "num",
     "calc_eirp_dbw", "Compute transmit EIRP dBW from HPA transmit dBW and antenna gain dBi", "tx_dbw", "Amplifier transmit power in dBW", "number", "eirp_dbw",
     "Look up antenna gain for ground dish {e}", "compute EIRP with {x} dBW transmit power", ["GS-2.4m", "GS-3.7m", "GS-5.0m", "GS-7.3m", "GS-9.0m"], [10.0, 14.5, 18.0, 22.5, 26.0]),
    # 10 string-handoff ID resolution train chains (matching ID-handoff patterns like member_id / badge_id)
    ("train", "tr_dd_41_fleet", "resolve_driver_license", "Look up fleet operator ID from a driver's full name", "driver_name", "Driver full name", "operator_id", "str",
     "fetch_hos_remaining", "Fetch remaining driving hours-of-service for a fleet operator ID", "operator_id", "Fleet operator ID", "string", "hours_left",
     "Look up the fleet operator ID for {e}", "check their remaining driving hours for shift {x}", ["Marco Bellini", "Sonia Patel", "Gavin Cho", "Tessa Lind", "Hector Ruiz"], ["AM-1", "PM-2", "NIGHT-3"]),
    ("train", "tr_dd_42_depot", "resolve_container_seal", "Look up customs manifest ID for an intermodal container number", "container_no", "Intermodal container number", "manifest_id", "str",
     "check_port_clearance", "Check terminal release hold status for a customs manifest ID", "manifest_id", "Customs manifest ID", "string", "release_gate",
     "Find the customs manifest ID for container {e}", "check its port clearance status at berth {x}", ["MSCU-4410", "CMAU-8821", "HLXU-2290", "MAEU-7745", "OOLU-3108"], ["Berth-4", "Berth-9", "Berth-12"]),
    ("train", "tr_dd_43_lab", "find_sample_lot", "Resolve a clinical vial barcode to its parent reagent batch ID", "vial_barcode", "Clinical vial barcode", "batch_id", "str",
     "verify_batch_qc", "Check quality-control pass status for a reagent batch ID", "batch_id", "Reagent batch ID", "string", "qc_grade",
     "Find the reagent batch ID for vial {e}", "verify its QC grade in assay {x}", ["VIAL-109", "VIAL-284", "VIAL-512", "VIAL-677", "VIAL-893"], ["ELISA-2", "PCR-7", "HPLC-4"]),
    ("train", "tr_dd_44_cloud", "resolve_tenant_vpc", "Look up primary VPC identifier for an enterprise tenant slug", "tenant_slug", "Enterprise tenant slug", "vpc_id", "str",
     "count_vpc_subnets", "Count active private subnets inside a cloud VPC identifier", "vpc_id", "Cloud VPC identifier", "string", "subnet_count",
     "Look up the primary VPC ID for tenant {e}", "count its active subnets in tier {x}", ["helios-fin", "kestrel-med", "nordic-log", "cobalt-ai", "verve-ops"], ["prod", "staging", "dr"]),
    ("train", "tr_dd_45_art", "find_artwork_crate", "Resolve a museum catalog number to its assigned transit crate ID", "catalog_no", "Museum catalog number", "crate_id", "str",
     "check_crate_humidity", "Read latest relative humidity percentage inside a transit crate ID", "crate_id", "Transit crate ID", "string", "rh_pct",
     "Look up the transit crate ID for artwork {e}", "check its humidity reading in vault {x}", ["ART-1842", "ART-2091", "ART-3315", "ART-4702", "ART-5190"], ["Vault-A", "Vault-C", "Vault-E"]),
    ("train", "tr_dd_46_grid", "resolve_feeder_substation", "Look up substation code feeding a municipal street block", "block_id", "Municipal street block ID", "substation_id", "str",
     "read_substation_load", "Read peak transformer load percentage for a substation code", "substation_id", "Substation identifier", "string", "load_pct",
     "Find which substation feeds street block {e}", "read its peak load for phase {x}", ["BLK-14N", "BLK-29W", "BLK-42E", "BLK-58S", "BLK-73C"], ["Phase-A", "Phase-B", "Phase-C"]),
    ("train", "tr_dd_47_radio", "find_tower_callsign", "Resolve a broadcast county name to its primary repeater callsign", "county_name", "Broadcast county name", "callsign", "str",
     "check_repeater_swr", "Fetch antenna SWR reading for a repeater callsign", "callsign", "Repeater callsign", "string", "swr_ratio",
     "Find the primary repeater callsign for {e} county", "check its antenna SWR on band {x}", ["Cascade", "Marin", "Summit", "Grafton", "Wasatch"], ["VHF-2m", "UHF-70cm", "6m"]),
    ("train", "tr_dd_48_railcar", "resolve_loco_consist", "Look up assigned rail yard track ID for a locomotive number", "loco_no", "Locomotive number", "track_id", "str",
     "check_track_signals", "Check interlocking signal aspect for a rail yard track ID", "track_id", "Yard track ID", "string", "signal_aspect",
     "Look up the assigned yard track ID for locomotive {e}", "check the signal aspect for movement {x}", ["LOC-4410", "LOC-5120", "LOC-6088", "LOC-7392", "LOC-8801"], ["outbound", "shunt", "inbound"]),
    ("train", "tr_dd_49_archive", "find_microfilm_reel", "Resolve a historical newspaper date to its microfilm reel ID", "issue_date", "Newspaper issue date", "reel_id", "str",
     "check_reel_cabinet", "Locate archive cabinet bay storing a microfilm reel ID", "reel_id", "Microfilm reel ID", "string", "cabinet_bay",
     "Find the microfilm reel ID for the {e} issue", "locate its storage cabinet in wing {x}", ["1924-05-12", "1938-11-03", "1951-07-19", "1966-02-28", "1979-09-14"], ["East-Annex", "Basement-2", "North-Reading"]),
    ("train", "tr_dd_50_water", "resolve_meter_zone", "Look up district pressure zone code for a water meter serial", "meter_sn", "Water meter serial", "pzone_code", "str",
     "read_zone_psi", "Read current main-line PSI pressure for a water pressure zone code", "pzone_code", "Pressure zone code", "string", "main_psi",
     "Find the pressure zone code for water meter {e}", "read its main-line PSI at valve {x}", ["WM-10421", "WM-29840", "WM-33715", "WM-48120", "WM-59204"], ["V-12", "V-19", "V-27"]),

    # ---- 12 ADDITIONAL DEV DATA-DEPENDENT FAMILIES (total 4 + 12 = 16 dev data-dep families!) ----
    ("dev", "dv_dd_01_glaze", "lookup_kiln_cone", "Fetch peak firing temperature degC for a ceramic pyrometric cone", "cone_id", "Pyrometric cone number", "peak_c", "num",
     "calc_ramp_hours", "Compute kiln firing hours from peak temperature degC and ramp degC/hr", "ramp_c_hr", "Kiln heating rate degC/hr", "integer", "fire_hours",
     "Look up peak temperature for ceramic cone {e}", "compute firing hours at {x} degC/hr ramp", ["Cone-06", "Cone-04", "Cone-6", "Cone-10"], [80, 100, 120, 150]),
    ("dev", "dv_dd_02_drone", "fetch_uav_drain", "Retrieve hover current draw in amps for a delivery quadcopter model", "uav_model", "Quadcopter model name", "hover_amps", "num",
     "calc_hover_min", "Estimate max hover minutes from battery Ah and hover amps", "batt_ah", "Flight pack capacity in Ah", "number", "hover_min",
     "Look up hover current draw for quadcopter {e}", "estimate hover minutes with a {x} Ah battery", ["Quad-M4", "Hexa-K8", "Octo-X12", "Survey-V2"], [6.0, 10.0, 16.0, 22.0]),
    ("dev", "dv_dd_03_glass", "lookup_pane_shgc", "Fetch solar heat gain coefficient SHGC for an architectural glazing spec", "glazing_spec", "Glazing specification code", "shgc_val", "num",
     "calc_window_gain", "Compute peak solar watts through a window from glass area m2 and SHGC", "glass_m2", "Window area in m2", "number", "solar_watts",
     "Look up the SHGC rating for glazing {e}", "calculate solar heat gain through {x} m2", ["LowE-272", "LowE-366", "Triple-Clr", "Tinted-Brz"], [8.0, 15.0, 24.0, 40.0]),
    ("dev", "dv_dd_04_pave", "get_asphalt_density", "Fetch compacted density in ton/m3 for an asphalt paving mix", "asphalt_mix", "Asphalt paving mix code", "ton_per_m3", "num",
     "calc_pave_tons", "Calculate total asphalt tonnage from paved volume m3 and density ton/m3", "pave_m3", "Compacted paving volume m3", "number", "total_tons",
     "Look up compacted density for asphalt mix {e}", "calculate tonnage needed for {x} m3", ["SMA-12", "HMA-19", "OGFC-9", "Dense-25"], [40.0, 85.0, 150.0, 260.0]),
    ("dev", "dv_dd_05_pipe", "lookup_pipe_roughness", "Fetch friction head loss m/100m for a municipal pipe material", "pipe_mat", "Pipe material grade", "loss_per_100m", "num",
     "calc_main_loss", "Calculate total friction head loss meters from pipe length m and loss/100m", "length_m", "Pipe run length in meters", "integer", "head_loss_m",
     "Look up friction loss per 100m for {e} pipe", "calculate total head loss over {x} meters", ["HDPE-PE100", "Ductile-Lined", "PVC-C900", "Steel-Welded"], [250, 500, 900, 1500]),
    ("dev", "dv_dd_06_grain", "fetch_silo_bulk", "Retrieve bulk density in kg/m3 for a stored agricultural commodity", "grain_type", "Stored grain commodity", "bulk_kgm3", "num",
     "calc_silo_tons", "Calculate grain mass in metric tons from silo volume m3 and bulk kg/m3", "silo_m3", "Silo filled volume in m3", "integer", "grain_tons",
     "Look up bulk density for stored {e}", "calculate metric tons inside a {x} m3 silo", ["Yellow-Corn", "Soybeans", "Canola-Seed", "Sorghum"], [120, 280, 450, 750]),
    ("dev", "dv_dd_07_chiller", "lookup_chiller_cop", "Fetch coefficient of performance COP for a water chiller model", "chiller_sku", "Water chiller SKU", "cop_val", "num",
     "calc_chiller_kw", "Compute electrical input kW from cooling kWth and chiller COP", "cool_kwth", "Thermal cooling load in kWth", "number", "elec_kw",
     "Look up the COP for water chiller {e}", "compute electrical kW for a {x} kWth load", ["CH-350S", "CH-600M", "CH-900C", "CH-1200T"], [180.0, 320.0, 540.0, 820.0]),
    ("dev", "dv_dd_08_sound", "get_panel_nrc", "Look up acoustic absorption NRC rating for a studio baffle panel", "baffle_sku", "Acoustic panel SKU", "nrc_rating", "num",
     "calc_sabins_total", "Calculate total acoustic sabins from panel area m2 and NRC rating", "panel_m2", "Installed panel area in m2", "number", "total_sabins",
     "Look up the NRC rating of acoustic baffle {e}", "calculate total sabins for {x} m2 installed", ["AC-50F", "AC-100W", "AC-75B", "AC-120P"], [18.0, 32.0, 54.0, 80.0]),
    ("dev", "dv_dd_09_berth", "resolve_vessel_imo", "Look up Lloyd's IMO registry number for a cargo ship name", "vessel_name", "Cargo vessel name", "imo_no", "str",
     "check_berth_draft", "Fetch required minimum harbor draft in meters for a vessel IMO number", "imo_no", "Vessel IMO number", "string", "min_draft_m",
     "Look up the IMO number for vessel {e}", "check its required draft for channel {x}", ["MV Borealis", "MV Corvus", "MV Lyra", "MV Halcyon"], ["North-Cut", "South-Bar", "Inner-Basin"]),
    ("dev", "dv_dd_10_grid2", "find_meter_transformer", "Resolve a commercial account ID to its pole transformer code", "acct_code", "Commercial utility account", "xfmr_code", "str",
     "check_xfmr_temp", "Read oil temperature degC on a distribution transformer code", "xfmr_code", "Transformer code", "string", "oil_temp_c",
     "Find the pole transformer code for account {e}", "read its oil temperature on circuit {x}", ["UTL-402", "UTL-718", "UTL-895", "UTL-951"], ["CKT-4", "CKT-9", "CKT-11"]),
    ("dev", "dv_dd_11_clinic", "resolve_device_udi", "Look up hospital biomedical asset tag for an infusion pump serial", "pump_sn", "Infusion pump serial", "asset_tag", "str",
     "check_pm_due", "Check days until next preventive maintenance for a biomedical asset tag", "asset_tag", "Biomedical asset tag", "string", "days_to_pm",
     "Look up the asset tag for infusion pump {e}", "check days until maintenance in ward {x}", ["PMP-2041", "PMP-3390", "PMP-4812", "PMP-5578"], ["ICU-2", "Surgical-4", "Peds-1"]),
    ("dev", "dv_dd_12_rail2", "find_bogie_cert", "Resolve a freight wagon number to its wheelset inspection cert ID", "wagon_no", "Freight wagon number", "cert_id", "str",
     "verify_axle_limit", "Fetch certified max axle load in tons for a wheelset cert ID", "cert_id", "Wheelset cert ID", "string", "max_axle_tons",
     "Look up the wheelset cert ID for wagon {e}", "fetch its certified max axle load on corridor {x}", ["WGN-1120", "WGN-2450", "WGN-3890", "WGN-4715"], ["Alpine-1", "Rhine-3", "Baltic-2"]),
]


def _gen_extra_dd_episode(spec, rng: np.random.Generator) -> dict:
    _, fam, t1n, t1d, k1, k1d, r1k, r1kind, t2n, t2d, k2x, k2xd, k2xt, r2k, vp1, vp2, ents, xvals = spec
    e = _pick(rng, ents)
    x = _pick(rng, xvals)
    if r1kind == "num":
        r1v = round(float(rng.uniform(1.2, 48.0)), 2)
        c1 = {k1: e}
        r1 = {r1k: r1v}
        c2 = {k2x: x, r1k: r1v}
        r2v = round(float(x) * r1v if isinstance(x, (int, float)) else r1v, 2)
        r2 = {r2k: r2v}
        p1 = vp1.format(e=e)
        p2 = vp2.format(x=x)
        prompt = f"USER: {p1} and {p2}.\n\nASSISTANT:"
        ans = f"For {e}, {r1k} is {r1v}, giving {r2k} = {r2v} (input {x})."
        t2_params = {k2x: {"type": k2xt, "desc": k2xd}, r1k: {"type": "number", "desc": f"Resolved {r1k}"}}
        t2_req = [k2x, r1k]
    else:
        r1v = f"{r1k[:3].upper()}-{int(rng.integers(1000, 9999))}"
        c1 = {k1: e}
        r1 = {r1k: r1v}
        c2 = {r1k: r1v, "context_tag": x}
        r2v = round(float(rng.uniform(12.0, 95.0)), 1)
        r2 = {r2k: r2v}
        p1 = vp1.format(e=e)
        p2 = vp2.format(x=x)
        prompt = f"USER: {p1} and then {p2}.\n\nASSISTANT:"
        ans = f"{e} resolves to {r1v}, with {r2k} = {r2v} for {x}."
        t2_params = {r1k: {"type": "string", "desc": f"Resolved {r1k}"}, "context_tag": {"type": "string", "desc": "Target context or location"}}
        t2_req = [r1k, "context_tag"]
    return {
        "prompt": prompt, "c1": c1, "r1": r1, "c2": c2, "r2": r2,
        "handoff_key": r1k, "handoff_val": r1v, "ans": ans,
        "t1_spec": make_tool_spec(t1n, t1d, {k1: {"type": "string", "desc": k1d}}, [k1]),
        "t2_spec": make_tool_spec(t2n, t2d, t2_params, t2_req),
    }


def build_chains_2hop_13d(gl: dict, gl_all_names: set[str], gl_all_descs: set[str]) -> tuple[dict, dict]:
    """Combine 13c train/dev + 50 train / 12 dev extra data-dep families + real Glaive dual-intent pairs.
    Keep 13c test split 100% VERBATIM!"""
    c13c = json.loads((EXP13C_DIR / "data" / "chains_2hop_aligned.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(20261304)

    out_tools: dict[str, list[dict]] = {"test": c13c["tools"]["test"]}
    out_eps: dict[str, list[dict]] = {"test": c13c["episodes"]["test"]}

    te_names = {t["norm_name"] for t in out_tools["test"]}
    te_descs = {t["norm_desc"] for t in out_tools["test"]}

    # Track synthetic train/dev names/descs separately to verify disjointness
    syn_names: dict[str, set[str]] = {"train": set(), "dev": set()}
    syn_descs: dict[str, set[str]] = {"train": set(), "dev": set()}

    for sp in ("train", "dev"):
        # Start with 13c's existing train/dev synthetic tools & episodes (preserving exact schema)
        tlist = [dict(t) for t in c13c["tools"][sp]]
        elist = [dict(e) for e in c13c["episodes"][sp]]
        # Mark existing episodes as synthetic source
        for e in elist:
            e["source"] = "synth_13c"
        next_fam_id = max((int(t["family_id"]) for t in tlist), default=-1) + 1

        # Add our 50 new train / 12 new dev data-dependent families!
        n_per_extra = 24 if sp == "train" else 4
        for spec in EXTRA_DD_SPECS:
            if spec[0] != sp:
                continue
            fam_name = spec[1]
            sample0 = _gen_extra_dd_episode(spec, rng)
            t1 = dict(sample0["t1_spec"])
            t2 = dict(sample0["t2_spec"])
            t1["id"], t1["family_id"] = len(tlist), next_fam_id
            tlist.append(t1)
            t2["id"], t2["family_id"] = len(tlist), next_fam_id
            tlist.append(t2)

            seen_p = set()
            att = 0
            while len(seen_p) < n_per_extra and att < n_per_extra * 10:
                att += 1
                it = _gen_extra_dd_episode(spec, rng)
                if it["prompt"] in seen_p:
                    continue
                seen_p.add(it["prompt"])
                assert pmd.check_payload_grounding(it["r2"], it["ans"])["grounded"], f"Ungrounded: {it}"
                elist.append({
                    "family": fam_name,
                    "family_id": next_fam_id,
                    "kind": "data_dependent",
                    "source": "synth_13d_dd",
                    "prompt": it["prompt"],
                    "tool1_id": t1["id"],
                    "tool2_id": t2["id"],
                    "tool1_name": t1["name"],
                    "tool2_name": t2["name"],
                    "call1_json": " " + json.dumps(it["c1"], ensure_ascii=False),
                    "resp1_json": it["r1"],
                    "resp1_str": json.dumps(it["r1"], ensure_ascii=False),
                    "call2_json": " " + json.dumps(it["c2"], ensure_ascii=False),
                    "resp2_json": it["r2"],
                    "resp2_str": json.dumps(it["r2"], ensure_ascii=False),
                    "handoff_key": it["handoff_key"],
                    "handoff_val": it["handoff_val"],
                    "final_answer": it["ans"],
                })
            next_fam_id += 1

        syn_names[sp] = {t["norm_name"] for t in tlist}
        syn_descs[sp] = {t["norm_desc"] for t in tlist}
        assert syn_names[sp].isdisjoint(gl_all_names), f"Synth 2hop {sp} overlaps Glaive names: {syn_names[sp] & gl_all_names}"
        assert syn_descs[sp].isdisjoint(gl_all_descs), f"Synth 2hop {sp} overlaps Glaive descs"

        # Add REAL Glaive sequential dual-intent chains mined strictly from SAME split (`train`->`train`, `dev`->`dev`)!
        mt_sp = [
            r for r in gl["multiturn_examples"][sp]
            if r.get("gold_grounded") and ("\nUSER:" not in r["prompt"][6:]) and len(r["prompt"]) <= 180
        ]
        ifaces_sp = gl["interfaces"][sp]
        # Map Glaive interface_id -> local tool_id inside `tlist`
        gl_iid_to_tid: dict[int, int] = {}

        def get_gl_local_tid(iid: int, fam_id_for_pair: int) -> int:
            if iid in gl_iid_to_tid:
                return gl_iid_to_tid[iid]
            it = ifaces_sp[iid]
            t_rec = {
                "id": len(tlist),
                "family_id": fam_id_for_pair,
                "name": it["name"],
                "norm_name": it["norm_name"],
                "description": it["description"],
                "norm_desc": it["norm_desc"],
                "param_keys": list(it["param_keys"]),
                "required_keys": list(it["required_keys"]),
                "param_specs": dict(it["param_specs"]),
                "option_text": it["option_text"],
                "glaive_iid": iid,
                "glaive_fam_id": int(it["family_id"]),
            }
            tlist.append(t_rec)
            gl_iid_to_tid[iid] = t_rec["id"]
            return t_rec["id"]

        # Group by Glaive family_id so every paired tool comes from a genuinely distinct Glaive family!
        by_fam: dict[int, list[dict]] = defaultdict(list)
        for r in mt_sp:
            by_fam[int(ifaces_sp[int(r["interface_id"])]["family_id"])].append(r)
        fam_keys = sorted(by_fam.keys())
        n_dual_target = 1000 if sp == "train" else 120
        conj_templates = [
            lambda a, b: f"USER: {a} Also, {_lower_first(b)}\n\nASSISTANT:",
            lambda a, b: f"USER: First, {_lower_first(a)} Then, {_lower_first(b)}\n\nASSISTANT:",
            lambda a, b: f"USER: {a} In addition, {_lower_first(b)}\n\nASSISTANT:",
            lambda a, b: f"USER: Please help with two tasks: {a} Second, {_lower_first(b)}\n\nASSISTANT:",
        ]
        used_tool_pairs = set()
        for _ in range(n_dual_target * 3):
            if len(used_tool_pairs) >= n_dual_target:
                break
            f1, f2 = rng.choice(fam_keys, size=2, replace=False).tolist()
            ex1 = by_fam[f1][int(rng.integers(0, len(by_fam[f1])))]
            ex2 = by_fam[f2][int(rng.integers(0, len(by_fam[f2])))]
            iid1, iid2 = int(ex1["interface_id"]), int(ex2["interface_id"])
            if (iid1, iid2) in used_tool_pairs:
                continue
            q1 = _extract_user_body(ex1["prompt"])
            q2 = _extract_user_body(ex2["prompt"])
            if len(q1) < 8 or len(q2) < 8:
                continue
            if q1[-1] not in ".?!":
                q1 += "."
            prompt = _pick(rng, conj_templates)(q1, q2)
            ans = (ex1["t2_assistant_answer"].strip() + " " + ex2["t2_assistant_answer"].strip()).strip()
            if not pmd.check_payload_grounding(ex2["tool_response_json"], ans)["grounded"]:
                continue
            used_tool_pairs.add((iid1, iid2))
            lt1 = get_gl_local_tid(iid1, next_fam_id)
            lt2 = get_gl_local_tid(iid2, next_fam_id)
            elist.append({
                "family": f"gl_dual_{f1}_{f2}",
                "family_id": next_fam_id,
                "kind": "sequential_dual",
                "source": "glaive_dual_13d",
                "prompt": prompt,
                "tool1_id": lt1,
                "tool2_id": lt2,
                "tool1_name": tlist[lt1]["name"],
                "tool2_name": tlist[lt2]["name"],
                "call1_json": ex1["target_json"],
                "resp1_json": ex1["tool_response_json"],
                "resp1_str": ex1["tool_response_str"],
                "call2_json": ex2["target_json"],
                "resp2_json": ex2["tool_response_json"],
                "resp2_str": ex2["tool_response_str"],
                "handoff_key": None,
                "handoff_val": None,
                "final_answer": ans,
            })
            next_fam_id += 1

        rng.shuffle(elist)
        out_tools[sp] = tlist
        out_eps[sp] = elist

    # STRICT 0-OVERLAP ASSERTIONS
    assert syn_names["train"].isdisjoint(syn_names["dev"])
    assert syn_descs["train"].isdisjoint(syn_descs["dev"])
    for sp in ("train", "dev"):
        sp_names = {t["norm_name"] for t in out_tools[sp]}
        sp_descs = {t["norm_desc"] for t in out_tools[sp]}
        assert sp_names.isdisjoint(te_names), f"2-hop {sp} overlaps test names: {sp_names & te_names}"
        assert sp_descs.isdisjoint(te_descs), f"2-hop {sp} overlaps test descs"
    tr_all_names = {t["norm_name"] for t in out_tools["train"]}
    dv_all_names = {t["norm_name"] for t in out_tools["dev"]}
    assert tr_all_names.isdisjoint(dv_all_names), f"2-hop train-dev name overlap: {tr_all_names & dv_all_names}"

    tr_dd_fams = len({e["family"] for e in out_eps["train"] if e["kind"] == "data_dependent"})
    tr_du_fams = len({e["family"] for e in out_eps["train"] if e["kind"] == "sequential_dual"})
    dv_dd_fams = len({e["family"] for e in out_eps["dev"] if e["kind"] == "data_dependent"})
    dv_du_fams = len({e["family"] for e in out_eps["dev"] if e["kind"] == "sequential_dual"})
    assert tr_dd_fams >= 60 and tr_du_fams >= 60, f"Low train 2-hop diversity: dd={tr_dd_fams}, du={tr_du_fams}"
    assert (dv_dd_fams + dv_du_fams) >= 30, f"Low dev 2-hop diversity: dd={dv_dd_fams}, du={dv_du_fams}"

    stats = {
        sp: {
            "tools": len(out_tools[sp]),
            "episodes": len(out_eps[sp]),
            "distinct_families": len({e["family"] for e in out_eps[sp]}),
            "dd_families": len({e["family"] for e in out_eps[sp] if e["kind"] == "data_dependent"}),
            "dual_families": len({e["family"] for e in out_eps[sp] if e["kind"] == "sequential_dual"}),
            "data_dependent": sum(1 for e in out_eps[sp] if e["kind"] == "data_dependent"),
            "sequential_dual": sum(1 for e in out_eps[sp] if e["kind"] == "sequential_dual"),
        }
        for sp in ("train", "dev", "test")
    }
    data = {"meta": {"test_verbatim_from_13c": True, "counts": stats}, "tools": out_tools, "episodes": out_eps}
    return data, stats


# ==============================================================================
# 3. HIGH-DIVERSITY CLARIFY MINIMAL PAIRS (150+ REAL GLAIVE + 32 SYNTH TRAIN)
# ==============================================================================

EXTRA_SYNTH_CLARIFY_TRAIN = [
    ("book_cargo_berth", "Reserve a cargo loading berth at a river terminal",
     {"vessel_id": {"type": "string", "desc": "Vessel code"}, "cargo_tons": {"type": "integer", "desc": "Cargo tonnage"}, "berth_date": {"type": "string", "desc": "Arrival date YYYY-MM-DD"}},
     ["vessel_id", "cargo_tons", "berth_date"], "berth_date",
     lambda rng: (lambda v, c, d: (f"USER: Reserve a cargo berth for vessel {v} carrying {c} tons on {d}.\n\nASSISTANT:", f"USER: Reserve a cargo berth for vessel {v} carrying {c} tons.\n\nASSISTANT:", {"vessel_id": v, "cargo_tons": c, "berth_date": d}, d, " What arrival date would you like to reserve the berth for?", f"Arrival date is {d}.", ["date", "when", "arrival"]))(f"VSL-{int(rng.integers(100,999))}", int(rng.integers(200,1500)), f"2026-0{int(rng.integers(4,9))}-{int(rng.integers(10,28))}")),
    ("issue_visitor_badge", "Issue a temporary security visitor pass for a building lobby",
     {"visitor_name": {"type": "string", "desc": "Visitor full name"}, "host_email": {"type": "string", "desc": "Sponsoring host email"}, "floor_no": {"type": "integer", "desc": "Destination floor"}},
     ["visitor_name", "host_email", "floor_no"], "host_email",
     lambda rng: (lambda vn, he, fl: (f"USER: Issue a visitor badge for {vn} visiting floor {fl}, hosted by {he}.\n\nASSISTANT:", f"USER: Issue a visitor badge for {vn} visiting floor {fl}.\n\nASSISTANT:", {"visitor_name": vn, "host_email": he, "floor_no": fl}, he, " What is the sponsoring host's email address?", f"Host email is {he}.", ["host", "email", "sponsor"]))(_pick(rng, ["Nadia Kouri", "Ben Turner", "Mei Lin", "Oskar Berg"]), _pick(rng, ["sara@corp.io", "dan@corp.io", "priya@corp.io"]), int(rng.integers(2, 18)))),
    ("schedule_piano_tuning", "Schedule an in-home acoustic piano tuning visit",
     {"piano_type": {"type": "string", "desc": "Upright or grand piano"}, "street_addr": {"type": "string", "desc": "Service street address"}, "visit_date": {"type": "string", "desc": "Preferred date"}},
     ["piano_type", "street_addr", "visit_date"], "street_addr",
     lambda rng: (lambda pt, ad, dt: (f"USER: Schedule a tuning for my {pt} piano at {ad} on {dt}.\n\nASSISTANT:", f"USER: Schedule a tuning for my {pt} piano on {dt}.\n\nASSISTANT:", {"piano_type": pt, "street_addr": ad, "visit_date": dt}, ad, " What is the street address for the piano tuning visit?", f"Address is {ad}.", ["address", "where", "street", "location"]))(_pick(rng, ["upright", "baby grand", "concert grand"]), f"{int(rng.integers(10,950))} Elm St", f"2026-0{int(rng.integers(5,9))}-{int(rng.integers(10,28))}")),
    ("create_ssh_bastion", "Provision a temporary SSH jump host in an availability zone",
     {"project_id": {"type": "string", "desc": "Cloud project ID"}, "avail_zone": {"type": "string", "desc": "Availability zone"}, "ttl_hours": {"type": "integer", "desc": "Host lifetime in hours"}},
     ["project_id", "avail_zone", "ttl_hours"], "ttl_hours",
     lambda rng: (lambda pr, az, hr: (f"USER: Spin up an SSH bastion for project {pr} in {az} for {hr} hours.\n\nASSISTANT:", f"USER: Spin up an SSH bastion for project {pr} in {az}.\n\nASSISTANT:", {"project_id": pr, "avail_zone": az, "ttl_hours": hr}, hr, " How many hours should the temporary SSH bastion stay active?", f"Keep it up for {hr} hours.", ["hours", "duration", "long", "ttl"]))(f"proj-{int(rng.integers(10,99))}", _pick(rng, ["us-west-2a", "eu-central-1b", "ap-east-1a"]), int(rng.integers(2, 24)))),
    ("order_custom_stamps", "Order self-inking rubber address stamps from print shop",
     {"ink_color": {"type": "string", "desc": "Stamp ink color"}, "line_text": {"type": "string", "desc": "Text to engrave"}, "qty": {"type": "integer", "desc": "Number of stamps"}},
     ["ink_color", "line_text", "qty"], "ink_color",
     lambda rng: (lambda ic, lt, q: (f"USER: Order {q} rubber stamps engraved with \"{lt}\" in {ic} ink.\n\nASSISTANT:", f"USER: Order {q} rubber stamps engraved with \"{lt}\".\n\nASSISTANT:", {"ink_color": ic, "line_text": lt, "qty": q}, ic, " What ink color would you like for the stamps?", f"Make it {ic} ink.", ["color", "ink"]))(_pick(rng, ["blue", "black", "red", "green"]), _pick(rng, ["PAID IN FULL", "CONFIDENTIAL", "RECEIVED", "APPROVED"]), int(rng.integers(2, 15)))),
    ("book_kayak_rental", "Reserve tandem or solo kayaks at a marina dock",
     {"marina": {"type": "string", "desc": "Marina dock name"}, "kayak_count": {"type": "integer", "desc": "Number of kayaks"}, "launch_time": {"type": "string", "desc": "Launch time HH:MM"}},
     ["marina", "kayak_count", "launch_time"], "launch_time",
     lambda rng: (lambda ma, kc, lt: (f"USER: Reserve {kc} kayaks at {ma} marina launching at {lt}.\n\nASSISTANT:", f"USER: Reserve {kc} kayaks at {ma} marina.\n\nASSISTANT:", {"marina": ma, "kayak_count": kc, "launch_time": lt}, lt, " What launch time would you like for your kayak rental?", f"Launch at {lt}.", ["time", "when", "launch"]))(_pick(rng, ["Bayview", "Cedar Cove", "Harbor Point", "Willow Creek"]), int(rng.integers(1, 5)), _pick(rng, ["09:00", "11:30", "14:00", "16:30"]))),
    ("submit_poster_print", "Submit an academic conference poster to the plot lab",
     {"file_uri": {"type": "string", "desc": "Poster PDF filename"}, "paper_finish": {"type": "string", "desc": "Glossy or matte finish"}, "width_cm": {"type": "integer", "desc": "Poster width in cm"}},
     ["file_uri", "paper_finish", "width_cm"], "paper_finish",
     lambda rng: (lambda fu, pf, wc: (f"USER: Print poster {fu} at {wc} cm width on {pf} paper.\n\nASSISTANT:", f"USER: Print poster {fu} at {wc} cm width.\n\nASSISTANT:", {"file_uri": fu, "paper_finish": pf, "width_cm": wc}, pf, " Would you like a glossy or matte paper finish for the poster?", f"Use {pf} finish.", ["finish", "paper", "glossy", "matte"]))(f"poster_{int(rng.integers(10,99))}.pdf", _pick(rng, ["matte", "glossy", "fabric"]), int(_pick(rng, [90, 120, 150])))),
    ("register_hackathon_team", "Register a student team for a weekend coding hackathon",
     {"team_name": {"type": "string", "desc": "Team name"}, "track_id": {"type": "string", "desc": "Competition track"}, "member_cnt": {"type": "integer", "desc": "Team size"}},
     ["team_name", "track_id", "member_cnt"], "track_id",
     lambda rng: (lambda tn, tr, mc: (f"USER: Register hackathon team \"{tn}\" ({mc} members) in the {tr} track.\n\nASSISTANT:", f"USER: Register hackathon team \"{tn}\" with {mc} members.\n\nASSISTANT:", {"team_name": tn, "track_id": tr, "member_cnt": mc}, tr, " Which competition track should the team be registered under?", f"Put us in {tr}.", ["track", "category", "which"]))(_pick(rng, ["ByteForce", "PixelCraft", "NullPtr", "DataPulse"]), _pick(rng, ["climate-tech", "fintech", "health-ai", "robotics"]), int(rng.integers(2, 5)))),
    ("schedule_gutter_clean", "Schedule residential roof gutter cleaning service",
     {"house_addr": {"type": "string", "desc": "Property address"}, "stories": {"type": "integer", "desc": "Number of building stories"}, "service_day": {"type": "string", "desc": "Preferred date"}},
     ["house_addr", "stories", "service_day"], "stories",
     lambda rng: (lambda ad, st, sd: (f"USER: Schedule gutter cleaning at {ad} ({st}-story house) on {sd}.\n\nASSISTANT:", f"USER: Schedule gutter cleaning at {ad} on {sd}.\n\nASSISTANT:", {"house_addr": ad, "stories": st, "service_day": sd}, st, " How many stories is the house?", f"It is a {st}-story house.", ["stories", "story", "floors", "tall"]))(f"{int(rng.integers(100,899))} Birch Ln", int(rng.integers(1, 4)), f"2026-0{int(rng.integers(5,9))}-{int(rng.integers(10,28))}")),
    ("book_studio_vocal", "Book a soundproof vocal recording booth session",
     {"booth_id": {"type": "string", "desc": "Studio booth code"}, "engineer": {"type": "string", "desc": "Audio engineer name"}, "session_hrs": {"type": "integer", "desc": "Hours to book"}},
     ["booth_id", "engineer", "session_hrs"], "session_hrs",
     lambda rng: (lambda bi, en, sh: (f"USER: Book vocal booth {bi} with engineer {en} for {sh} hours.\n\nASSISTANT:", f"USER: Book vocal booth {bi} with engineer {en}.\n\nASSISTANT:", {"booth_id": bi, "engineer": en, "session_hrs": sh}, sh, " How many hours would you like to book the vocal booth for?", f"Book {sh} hours.", ["hours", "long", "duration"]))(_pick(rng, ["Booth-A", "Booth-B", "Booth-C"]), _pick(rng, ["Samira", "Jules", "Devon", "Kaito"]), int(rng.integers(2, 8)))),
]


def _mine_glaive_minimal_pairs(gl: dict, sp: str, rng: np.random.Generator, max_per_tool: int = 8) -> tuple[list[dict], list[dict]]:
    """Mine clean minimal pairs directly from real Glaive train/dev `pos_examples`."""
    ifaces = gl["interfaces"][sp]
    pos_ex = gl["pos_examples"][sp]
    by_tool_count: Counter = Counter()
    iid_to_local_tid: dict[int, int] = {}
    tools_out: list[dict] = []
    pairs_out: list[dict] = []

    idxs = rng.permutation(len(pos_ex)).tolist()
    for idx in idxs:
        ex = pos_ex[idx]
        gl_tid = int(ex["tool_id"])
        if by_tool_count[gl_tid] >= max_per_tool:
            continue
        iid = int(ex["interface_id"])
        it = ifaces[iid]
        req = list(it.get("required_keys") or [])
        if len(req) < 2:
            continue
        obj = json.loads(ex["target_json"])
        if not isinstance(obj, dict) or not all(k in obj for k in req):
            continue
        p_full = ex["prompt"]
        if "\nUSER:" in p_full[6:] or len(p_full) > 220:
            continue
        body = _extract_user_body(p_full)
        if len(body) < 18:
            continue

        # Try stripping one required parameter value cleanly via prepositional phrase match
        req_shuf = list(req)
        rng.shuffle(req_shuf)
        matched = None
        for k in req_shuf:
            v = obj[k]
            if isinstance(v, (bool, list, dict)) or v is None:
                continue
            vs = str(v).strip()
            if len(vs) < 3 or len(vs) > 36:
                continue
            pat = re.compile(
                r"(?:,\s*|\s+)(?:on|for|at|in|to|from|with|by|using|named|called|titled|of|about|around|between|until|since|as|worth|priced at|weighing)\s+(?:a\s+|an\s+|the\s+|my\s+)?[\"\']?"
                + re.escape(vs)
                + r"[\"\']?(?=[.,?!;\s]|$)",
                re.IGNORECASE,
            )
            m = pat.search(body)
            if not m:
                continue
            stripped_body = (body[: m.start()] + body[m.end() :]).strip()
            stripped_body = re.sub(r"\s{2,}", " ", stripped_body)
            stripped_body = re.sub(r"\s+([.,?!])", r"\1", stripped_body)
            if len(stripped_body) < 12 or vs.lower() in stripped_body.lower():
                continue
            # Ensure remaining required values didn't get accidentally deleted
            other_ok = True
            for ok in req:
                if ok == k:
                    continue
                ovs = str(obj[ok]).strip()
                if len(ovs) >= 3 and (ovs.lower() in body.lower()) and (ovs.lower() not in stripped_body.lower()):
                    other_ok = False
                    break
            if not other_ok:
                continue
            matched = (k, v, vs, stripped_body)
            break

        if matched is None:
            continue
        mk, mv, mvs, stripped_body = matched
        pspec = (it.get("param_specs") or {}).get(mk) or {}
        mdesc = str(pspec.get("desc", "") or mk.replace("_", " ")).strip().rstrip(".")
        mdesc_clean = _lower_first(mdesc) if len(mdesc) > 2 else mk.replace("_", " ")
        mdesc_clean = re.sub(r"^(?:the|a|an)\s+", "", mdesc_clean, flags=re.IGNORECASE).strip() or mk.replace("_", " ")
        # Natural concise clarifying question grounded in exact missing field description
        q_templates = [
            f" Could you please provide the {mdesc_clean}?",
            f" What is the {mdesc_clean}?",
            f" Please specify the {mdesc_clean} so I can proceed.",
        ]
        clar_q = _pick(rng, q_templates)
        follow_templates = [
            f"It is {mvs}.",
            f"Use {mvs}.",
            f"The {mk.replace('_', ' ')} is {mvs}.",
        ]
        fup = f"\n\nUSER: {_pick(rng, follow_templates)}\n\nASSISTANT:"
        kws = sorted({w for w in re.findall(r"[a-z]{3,}", (mk.replace("_", " ") + " " + mdesc).lower()) if w not in {"the", "for", "and", "with", "that", "this", "from", "into"}})[:6]
        if not kws:
            kws = [mk.lower()]

        if iid not in iid_to_local_tid:
            local_tid = len(tools_out)
            iid_to_local_tid[iid] = local_tid
            tools_out.append({
                "id": local_tid,
                "family_id": int(it["family_id"]),
                "name": it["name"],
                "norm_name": it["norm_name"],
                "description": it["description"],
                "norm_desc": it["norm_desc"],
                "param_keys": list(it["param_keys"]),
                "required_keys": list(it["required_keys"]),
                "param_specs": dict(it["param_specs"]),
                "option_text": it["option_text"],
                "glaive_iid": iid,
                "source": "glaive_mined",
            })
        ltid = iid_to_local_tid[iid]
        by_tool_count[gl_tid] += 1
        pairs_out.append({
            "pair_id": len(pairs_out),
            "tool_id": ltid,
            "family_id": tools_out[ltid]["family_id"],
            "tool_name": it["name"],
            "source": "glaive_mined",
            "complete_prompt": f"USER: {body}\n\nASSISTANT:",
            "missing_prompt": f"USER: {stripped_body}\n\nASSISTANT:",
            "missing_key": mk,
            "missing_value": mv,
            "clarify_question": clar_q,
            "t2_followup": fup,
            "clarify_keywords": kws,
            "target_json": ex["target_json"],
        })

    return tools_out, pairs_out


def build_clarify_pairs_13d(
    gl: dict,
    c2_names_all: set[str],
    c2_descs_all: set[str],
    gl_all_names: set[str],
    gl_all_descs: set[str],
) -> tuple[dict, dict]:
    """Combine 13c train/dev + 10 new synth train + 150+ real Glaive train / 25+ dev mined minimal pairs.
    Keep 13c test split (n=40 pairs) 100% VERBATIM!"""
    cl13c = json.loads((EXP13C_DIR / "data" / "clarify_pairs_aligned.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(20261404)

    out_tools: dict[str, list[dict]] = {"test": cl13c["tools"]["test"]}
    out_pairs: dict[str, list[dict]] = {"test": cl13c["pairs"]["test"]}
    te_names = {t["norm_name"] for t in out_tools["test"]}
    te_descs = {t["norm_desc"] for t in out_tools["test"]}

    for sp in ("train", "dev"):
        # 1) Start with 13c synthetic clarify tools & pairs
        tlist = []
        for t in cl13c["tools"][sp]:
            td = dict(t)
            td["source"] = "synth_13c"
            tlist.append(td)
        plist = []
        for p in cl13c["pairs"][sp]:
            pd = dict(p)
            pd["source"] = "synth_13c"
            plist.append(pd)

        # 2) Add 10 additional diverse synthetic train clarify families (total 32 synth train tools!)
        if sp == "train":
            for name, desc, params, req, mk, gen_fn in EXTRA_SYNTH_CLARIFY_TRAIN:
                tid = len(tlist)
                t_spec = make_tool_spec(name, desc, params, req)
                t_spec["id"], t_spec["family_id"], t_spec["source"] = tid, 10000 + tid, "synth_13d"
                assert t_spec["norm_name"] not in gl_all_names and t_spec["norm_name"] not in c2_names_all and t_spec["norm_name"] not in te_names
                tlist.append(t_spec)
                seen_cp = set()
                for _ in range(150):
                    if len(seen_cp) >= 20:
                        break
                    comp_p, miss_p, args_d, mv, cq, fu, kws = gen_fn(rng)
                    if comp_p in seen_cp:
                        continue
                    seen_cp.add(comp_p)
                    plist.append({
                        "pair_id": len(plist),
                        "tool_id": tid,
                        "family_id": t_spec["family_id"],
                        "tool_name": name,
                        "source": "synth_13d",
                        "complete_prompt": comp_p,
                        "missing_prompt": miss_p,
                        "missing_key": mk,
                        "missing_value": mv,
                        "clarify_question": cq,
                        "t2_followup": f"\n\nUSER: {fu}\n\nASSISTANT:",
                        "clarify_keywords": kws,
                        "target_json": " " + json.dumps(args_d, ensure_ascii=False),
                    })

        # 3) Mine real Glaive minimal pairs strictly from SAME split!
        gl_tools, gl_pairs = _mine_glaive_minimal_pairs(gl, sp, rng, max_per_tool=8 if sp == "train" else 6)
        tid_off = len(tlist)
        for gt in gl_tools:
            gt["id"] += tid_off
            gt["family_id"] = 20000 + gt["family_id"]
            tlist.append(gt)
        for gp in gl_pairs:
            gp["tool_id"] += tid_off
            gp["family_id"] = 20000 + gp["family_id"]
            gp["pair_id"] = len(plist)
            plist.append(gp)

        rng.shuffle(plist)
        out_tools[sp] = tlist
        out_pairs[sp] = plist

    # STRICT 0-OVERLAP ASSERTIONS across splits!
    tr_names = {t["norm_name"] for t in out_tools["train"]}
    dv_names = {t["norm_name"] for t in out_tools["dev"]}
    assert tr_names.isdisjoint(dv_names), f"Clarify train-dev overlap: {tr_names & dv_names}"
    assert tr_names.isdisjoint(te_names), f"Clarify train-test overlap: {tr_names & te_names}"
    assert dv_names.isdisjoint(te_names), f"Clarify dev-test overlap: {dv_names & te_names}"
    assert len({t["norm_name"] for t in out_tools["train"]}) >= 150, f"Low clarify train tools: {len(tr_names)}"
    assert len({t["norm_name"] for t in out_tools["dev"]}) >= 30, f"Low clarify dev tools: {len(dv_names)}"
    assert len(out_pairs["test"]) == 40

    stats = {
        sp: {
            "tools": len(out_tools[sp]),
            "distinct_tool_names": len({t["norm_name"] for t in out_tools[sp]}),
            "pairs": len(out_pairs[sp]),
            "glaive_mined_pairs": sum(1 for p in out_pairs[sp] if p.get("source") == "glaive_mined"),
            "synth_pairs": sum(1 for p in out_pairs[sp] if p.get("source") != "glaive_mined"),
        }
        for sp in ("train", "dev", "test")
    }
    data = {"meta": {"test_verbatim_from_13c": True, "counts": stats}, "tools": out_tools, "pairs": out_pairs}
    return data, stats


# ==============================================================================
# 4. HIGH-DIVERSITY TYPED & NESTED TOOLS (>= 100 TRAIN TOOLS, >= 20 ENUM & OBJECT!)
# ==============================================================================

def _build_extra_typed_nested_specs() -> dict[str, list[dict]]:
    """Expand train to >= 100 distinct typed/nested tools (>= 15 int/num/bool/arr, >= 22 enum, >= 22 object)
    and dev to 18 tools (3/cat), strictly disjoint from 13c's test/train/dev tools & Glaive."""
    specs: dict[str, list[dict]] = {"train": [], "dev": []}

    def add(sp, cat, name, desc, params, req, type_spec, gen_fn):
        t = make_tool_spec(name, desc, params, req)
        t["category"] = cat
        specs[sp].append({"tool": t, "category": cat, "type_spec": type_spec, "gen": gen_fn})

    # ---- 12 EXTRA TRAIN + 2 DEV INTEGER TOOLS (total 15 train, 3 dev) ----
    int_defs = [
        ("train", "set_cache_shards", "Configure Redis cluster shard count and replica count", "cluster", ["alpha", "beta", "edge"], "shards", "replicas", 2, 16, 1, 4),
        ("train", "tune_thread_pool", "Set worker thread pool core and max sizes", "service", ["auth", "billing", "ingest"], "core_threads", "max_threads", 4, 16, 20, 64),
        ("train", "set_batch_window", "Configure stream micro-batch size and flush interval ms", "stream", ["clicks", "events", "logs"], "batch_rows", "flush_ms", 50, 500, 100, 2000),
        ("train", "set_retry_policy", "Set RPC max retry attempts and backoff ms", "endpoint", ["checkout", "search", "notify"], "max_retries", "backoff_ms", 1, 6, 50, 500),
        ("train", "set_table_partitions", "Configure warehouse table bucket count and retention days", "table", ["orders", "sessions", "metrics"], "buckets", "keep_days", 8, 64, 30, 365),
        ("train", "set_elevator_floors", "Set elevator express bank lowest and highest floor", "bank", ["West", "East", "Tower"], "min_floor", "max_floor", 1, 10, 15, 40),
        ("train", "set_kiln_stages", "Configure ceramic kiln soak minutes and shelf count", "kiln", ["K-1", "K-2", "K-3"], "soak_min", "shelves", 15, 90, 2, 8),
        ("train", "set_print_margins", "Set label printer horizontal and vertical offset dots", "printer", ["Zebra-1", "Zebra-2", "Dymo-4"], "x_dots", "y_dots", 0, 40, 0, 40),
        ("train", "set_pool_lanes", "Assign lap lane count and maximum swimmers per lane", "pool", ["Olympic", "Indoor", "South"], "lanes", "max_swimmers", 4, 10, 2, 6),
        ("train", "set_bell_schedule", "Set school period duration minutes and passing break minutes", "wing", ["Middle", "Upper", "STEM"], "period_min", "break_min", 40, 65, 5, 12),
        ("train", "set_parking_quotas", "Configure compact spaces and reserved EV spaces on a deck", "deck", ["Level-1", "Level-2", "Roof"], "compact_cnt", "ev_cnt", 20, 80, 4, 24),
        ("train", "set_greenhouse_vents", "Set roof vent opening percent and fan stage index", "bay", ["Bay-1", "Bay-2", "Bay-3"], "vent_pct", "fan_stage", 10, 100, 1, 5),
        ("dev", "set_queue_limits", "Set message broker prefetch count and dead-letter retries", "broker", ["amqp-1", "amqp-2"], "prefetch", "dlq_retries", 10, 100, 1, 5),
        ("dev", "set_dhcp_lease", "Configure DHCP subnet pool size and lease hours", "vlan", ["guest", "office", "iot"], "pool_size", "lease_hrs", 32, 250, 2, 48),
    ]
    for sp, nm, ds, sk, svs, k1, k2, lo1, hi1, lo2, hi2 in int_defs:
        add(sp, "integer", nm, ds,
            {sk: {"type": "string", "desc": f"{sk} identifier"}, k1: {"type": "integer", "desc": f"Integer {k1}"}, k2: {"type": "integer", "desc": f"Integer {k2}"}},
            [sk, k1, k2], {sk: {"kind": "string"}, k1: {"kind": "integer"}, k2: {"kind": "integer"}},
            lambda rng, sk=sk, svs=svs, k1=k1, k2=k2, lo1=lo1, hi1=hi1, lo2=lo2, hi2=hi2, nm=nm: (
                lambda s, a, b: (f"USER: For {sk} {s}, set {k1} to {a} and {k2} to {b}.\n\nASSISTANT:", {sk: s, k1: a, k2: b})
            )(_pick(rng, svs), int(rng.integers(lo1, hi1)), int(rng.integers(lo2, hi2))))

    # ---- 12 EXTRA TRAIN + 2 DEV NUMBER (FLOAT) TOOLS (total 15 train, 3 dev) ----
    num_defs = [
        ("train", "set_pid_gains", "Tune PID controller proportional and integral gains", "loop", ["temp", "flow", "level"], "kp_gain", "ki_gain", 0.2, 5.0, 0.05, 1.5),
        ("train", "set_cnc_feedrate", "Configure CNC spindle feed mm/s and cut depth mm", "mill", ["M1", "M2", "M3"], "feed_mms", "depth_mm", 2.5, 18.0, 0.25, 4.5),
        ("train", "set_espresso_brew", "Configure espresso shot dose grams and brew pressure bar", "bar", ["Group-1", "Group-2"], "dose_g", "pressure_bar", 16.5, 21.5, 7.5, 10.5),
        ("train", "set_wing_trim", "Set wind-tunnel airfoil pitch angle deg and wind speed m/s", "foil", ["NACA-0012", "NACA-2412"], "pitch_deg", "wind_ms", -4.5, 12.5, 8.0, 35.0),
        ("train", "set_laser_fluence", "Configure optical cutter power watts and scan velocity mm/s", "cutter", ["CO2-A", "Fiber-B"], "power_w", "scan_mms", 15.0, 120.0, 5.5, 45.0),
        ("train", "set_aquarium_dosing", "Set daily calcium ml and alkalinity ml dosing volumes", "reef", ["Main-90", "Frag-30"], "calcium_ml", "alk_ml", 2.5, 25.0, 1.5, 18.5),
        ("train", "set_compressor_band", "Set air compressor cut-in bar and cut-out bar pressures", "unit", ["Comp-A", "Comp-B"], "cut_in_bar", "cut_out_bar", 5.5, 7.5, 8.0, 10.5),
        ("train", "set_audio_eq_band", "Configure parametric EQ center kHz and gain dB", "channel", ["Vocal", "Kick", "Master"], "freq_khz", "gain_db", 0.25, 12.0, -6.5, 6.5),
        ("train", "set_dye_bath_ratio", "Set textile dye bath temperature C and liquor ratio", "vat", ["Vat-1", "Vat-2", "Vat-3"], "temp_c", "liquor_ratio", 45.0, 95.0, 4.5, 14.5),
        ("train", "set_solar_mppt", "Set solar inverter target voltage V and current limit A", "string", ["STR-1", "STR-2"], "target_v", "limit_a", 280.5, 480.5, 6.5, 18.5),
        ("train", "set_solder_reflow", "Configure reflow oven peak temperature C and dwell seconds", "profile", ["SAC305", "SnBi58"], "peak_c", "dwell_s", 165.5, 248.5, 25.0, 75.0),
        ("train", "set_centrifuge_spin", "Set lab centrifuge acceleration kG and chamber temp C", "rotor", ["R-15", "R-50"], "accel_kg", "temp_c", 1.5, 16.5, 4.0, 22.0),
        ("dev", "set_extruder_temp", "Set 3D printer nozzle temp C and bed temp C", "filament", ["PLA", "PETG", "ABS"], "nozzle_c", "bed_c", 190.5, 255.5, 55.5, 105.5),
        ("dev", "set_ph_bounds", "Set bioreactor lower pH and upper pH alarm thresholds", "tank", ["Bio-1", "Bio-2"], "ph_low", "ph_high", 5.25, 6.65, 7.15, 8.45),
    ]
    for sp, nm, ds, sk, svs, k1, k2, lo1, hi1, lo2, hi2 in num_defs:
        add(sp, "number", nm, ds,
            {sk: {"type": "string", "desc": f"{sk} name"}, k1: {"type": "number", "desc": f"Float {k1}"}, k2: {"type": "number", "desc": f"Float {k2}"}},
            [sk, k1, k2], {sk: {"kind": "string"}, k1: {"kind": "number"}, k2: {"kind": "number"}},
            lambda rng, sk=sk, svs=svs, k1=k1, k2=k2, lo1=lo1, hi1=hi1, lo2=lo2, hi2=hi2: (
                lambda s, a, b: (f"USER: Configure {sk} {s} with {k1}={a} and {k2}={b}.\n\nASSISTANT:", {sk: s, k1: a, k2: b})
            )(_pick(rng, svs), round(float(rng.uniform(lo1, hi1)), 2), round(float(rng.uniform(lo2, hi2)), 2)))

    # ---- 12 EXTRA TRAIN + 2 DEV BOOLEAN TOOLS (total 15 train, 3 dev) ----
    bool_defs = [
        ("train", "set_firewall_flags", "Toggle stateful inspection and SYN flood protection on a zone", "zone", ["dmz", "corp", "wan"], "stateful", "syn_guard"),
        ("train", "set_backup_opts", "Toggle AES encryption and incremental mode for a backup job", "job", ["nightly", "weekly", "db-snap"], "encrypt", "incremental"),
        ("train", "set_cdn_switches", "Toggle Brotli compression and HTTP3 on a CDN distribution", "dist", ["assets", "media", "docs"], "brotli", "http3"),
        ("train", "set_db_replication", "Toggle synchronous commit and read-replica routing on a cluster", "cluster", ["pg-east", "pg-west"], "sync_commit", "read_replicas"),
        ("train", "set_camera_modes", "Toggle night vision IR and motion recording on a CCTV unit", "cam", ["Gate-1", "Lobby-2", "Dock-3"], "night_ir", "motion_rec"),
        ("train", "set_thermostat_flags", "Toggle eco setback and humidity control on an HVAC zone", "zone", ["North", "South", "Atrium"], "eco_mode", "humid_ctrl"),
        ("train", "set_repo_protections", "Toggle signed commits and linear history on a Git branch", "branch", ["main", "release", "stable"], "signed_commits", "linear_history"),
        ("train", "set_printer_modes", "Toggle duplex printing and grayscale toner save on a copier", "copier", ["Floor-2", "Floor-5"], "duplex", "grayscale"),
        ("train", "set_drone_safety", "Toggle geofence lock and auto return-to-home on a UAV", "uav", ["UAV-1", "UAV-2", "UAV-3"], "geofence", "auto_rth"),
        ("train", "set_audio_switches", "Toggle phantom 48V power and low-cut filter on a preamp", "preamp", ["Ch-1", "Ch-2", "Ch-3"], "phantom_48v", "low_cut"),
        ("train", "set_oauth_flags", "Toggle PKCE enforcement and refresh token rotation", "app", ["web-spa", "mobile-ios"], "require_pkce", "rotate_refresh"),
        ("train", "set_indexer_opts", "Toggle stemming and fuzzy matching on a search index", "index", ["catalog", "wiki", "tickets"], "stemming", "fuzzy_match"),
        ("dev", "set_cache_flags", "Toggle write-through and LRU eviction on a memory cache", "cache", ["sessions", "profiles"], "write_through", "lru_evict"),
        ("dev", "set_webhook_opts", "Toggle HMAC signing and retry backoff on a webhook", "hook", ["stripe", "github", "slack"], "hmac_sign", "retry_enabled"),
    ]
    for sp, nm, ds, sk, svs, b1, b2 in bool_defs:
        add(sp, "boolean", nm, ds,
            {sk: {"type": "string", "desc": f"{sk} ID"}, b1: {"type": "boolean", "desc": f"Boolean {b1}"}, b2: {"type": "boolean", "desc": f"Boolean {b2}"}},
            [sk, b1, b2], {sk: {"kind": "string"}, b1: {"kind": "boolean"}, b2: {"kind": "boolean"}},
            lambda rng, sk=sk, svs=svs, b1=b1, b2=b2: (
                lambda s, v1, v2: (f"USER: On {sk} {s}, set {b1} to {'true' if v1 else 'false'} and {b2} to {'true' if v2 else 'false'}.\n\nASSISTANT:", {sk: s, b1: v1, b2: v2})
            )(_pick(rng, svs), bool(rng.integers(0, 2)), bool(rng.integers(0, 2))))

    # ---- 19 EXTRA TRAIN + 2 DEV ENUM TOOLS (total 22 train, 3 dev — massive enum diversity!) ----
    enum_defs = [
        ("train", "set_log_verbosity", "Change runtime logging verbosity level for a microservice", "service", ["auth", "billing", "worker"], "level", ["debug", "info", "warn", "error"]),
        ("train", "set_shipping_speed", "Select parcel shipping speed tier for a warehouse order", "order_id", ["ORD-101", "ORD-205", "ORD-390"], "speed", ["ground", "two_day", "overnight"]),
        ("train", "set_video_codec", "Choose output video codec for a media transcoder", "stream_id", ["STR-1", "STR-2", "STR-3"], "codec", ["h264", "hevc", "av1"]),
        ("train", "set_isolation_level", "Set SQL transaction isolation mode for a database pool", "pool", ["oltp", "analytics", "ledger"], "isolation", ["read_committed", "repeatable_read", "serializable"]),
        ("train", "set_chart_palette", "Apply colorblind-safe chart palette to a dashboard", "board", ["sales", "infra", "ops"], "palette", ["viridis", "cividis", "plasma"]),
        ("train", "set_ticket_priority", "Update incident ticket severity priority class", "ticket_id", ["INC-44", "INC-89", "INC-120"], "priority", ["p1", "p2", "p3", "p4"]),
        ("train", "set_storage_tier", "Transition an archive bucket to a cold storage class", "bucket", ["logs-2025", "raw-vid", "backups"], "tier", ["standard", "infrequent", "glacier"]),
        ("train", "set_map_projection", "Switch GIS viewport to a named cartographic projection", "layer", ["parcel", "elevation", "roads"], "projection", ["mercator", "albers", "utm"]),
        ("train", "set_coffee_grind", "Select burr grinder coarseness preset for a hopper", "hopper", ["Left", "Right", "Decaf"], "grind", ["espresso", "pour_over", "french_press"]),
        ("train", "set_brake_regen", "Select regenerative braking strength profile on an EV", "vehicle", ["EV-10", "EV-22", "EV-35"], "regen", ["off", "low", "standard", "high"]),
        ("train", "set_cabin_lighting", "Switch aircraft cabin mood lighting scene", "deck", ["Forward", "Main", "Aft"], "scene", ["boarding", "cruise", "sleep", "landing"]),
        ("train", "set_mesh_topology", "Select finite-element mesh element shape for a CAD part", "part_id", ["BRK-4", "HUB-9", "FIN-2"], "mesh_kind", ["tetra", "hexa", "prism"]),
        ("train", "set_dns_routing", "Set DNS load-balancer routing policy for a domain", "domain", ["api.io", "shop.co", "cdn.net"], "policy", ["weighted", "latency", "failover"]),
        ("train", "set_export_delimiter", "Choose field delimiter format for tabular data export", "job_id", ["EXP-7", "EXP-12", "EXP-19"], "delimiter", ["comma", "tab", "pipe"]),
        ("train", "set_badge_clearance", "Assign security badge access tier to a staff member", "badge_no", ["B-401", "B-512", "B-678"], "clearance", ["visitor", "staff", "restricted", "admin"]),
        ("train", "set_printer_tray", "Select active paper source tray on an office printer", "printer", ["PRN-A", "PRN-B", "PRN-C"], "tray", ["letter", "legal", "envelope", "bypass"]),
        ("train", "set_wash_cycle", "Choose industrial washer-extractor wash cycle program", "washer", ["W-1", "W-2", "W-3"], "cycle", ["delicate", "normal", "heavy", "sanitize"]),
        ("train", "set_audit_cadence", "Set compliance audit schedule frequency for a vault", "vault", ["hr-docs", "tax-2026", "patents"], "cadence", ["daily", "weekly", "monthly", "quarterly"]),
        ("train", "set_robot_gait", "Switch quadruped robot locomotion gait mode", "unit_id", ["BOT-01", "BOT-04", "BOT-09"], "gait", ["walk", "trot", "climb", "crawl"]),
        ("dev", "set_display_theme", "Switch kiosk display color theme mode", "kiosk", ["K-10", "K-20", "K-30"], "theme", ["light", "dark", "high_contrast"]),
        ("dev", "set_alert_channel", "Route monitoring alerts to a specific notification channel", "rule_id", ["CPU-90", "DISK-85", "MEM-95"], "channel", ["email", "sms", "pager", "webhook"]),
    ]
    for sp, nm, ds, sk, svs, ek, evals in enum_defs:
        estr = "enum:[" + ",".join(evals) + "]"
        add(sp, "enum", nm, ds,
            {sk: {"type": "string", "desc": f"{sk} identifier"}, ek: {"type": estr, "desc": f"Allowed {ek} value"}},
            [sk, ek], {sk: {"kind": "string"}, ek: {"kind": "enum", "enum": evals}},
            lambda rng, sk=sk, svs=svs, ek=ek, evals=evals: (
                lambda s, ev: (f"USER: Set {ek} on {sk} {s} to {ev}.\n\nASSISTANT:", {sk: s, ek: ev})
            )(_pick(rng, svs), _pick(rng, evals)))

    # ---- 12 EXTRA TRAIN + 2 DEV ARRAY TOOLS (total 15 train, 3 dev) ----
    arr_defs = [
        ("train", "tag_support_ticket", "Attach string tags to a helpdesk ticket", "ticket_id", ["TK-10", "TK-24", "TK-55"], "tags", "string", ["billing", "urgent", "vip", "refund", "bug"]),
        ("train", "assign_vlan_ids", "Assign numeric VLAN IDs to a switch trunk port", "port", ["eth0", "eth1", "sfp2"], "vlans", "integer", [10, 20, 30, 40, 50, 60]),
        ("train", "whitelist_countries", "Allow ISO country codes on a payment gateway", "gateway", ["eu-pay", "us-pay"], "countries", "string", ["US", "CA", "DE", "FR", "JP", "NL"]),
        ("train", "select_gpu_indices", "Pin numeric GPU device indices to a training job", "job_id", ["TRN-1", "TRN-2", "TRN-3"], "gpu_ids", "integer", [0, 1, 2, 3, 4, 5, 6, 7]),
        ("train", "enable_feature_flags", "Activate named feature flags in an environment", "env", ["dev", "staging", "canary"], "flags", "string", ["dark_ui", "fast_checkout", "ai_rank", "v2_api", "sso"]),
        ("train", "schedule_backup_days", "Set weekday abbreviations for automated backups", "cluster", ["db-1", "db-2"], "days", "string", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]),
        ("train", "pin_cpu_cores", "Assign numeric CPU core IDs to a real-time worker", "worker", ["rt-audio", "rt-net"], "cores", "integer", [0, 2, 4, 6, 8, 10, 12]),
        ("train", "subscribe_mqtt_topics", "Subscribe an IoT gateway to named MQTT topics", "gw_id", ["GW-A", "GW-B"], "topics", "string", ["temp", "humidity", "power", "door", "motion"]),
        ("train", "grant_role_names", "Assign IAM role names to a service account", "acct", ["ci-bot", "etl-svc"], "roles", "string", ["viewer", "editor", "auditor", "deployer", "reader"]),
        ("train", "select_midi_channels", "Enable numeric MIDI channels on a synth router", "synth", ["Poly-8", "Lead-1"], "midi_ch", "integer", [1, 2, 3, 4, 5, 6, 7, 8]),
        ("train", "filter_mime_types", "Allow file MIME extensions in an upload bucket", "bucket", ["docs-in", "media-in"], "exts", "string", ["pdf", "png", "csv", "json", "txt"]),
        ("train", "set_alarm_ports", "Monitor numeric TCP port numbers on a bastion host", "host", ["gw-1", "gw-2"], "ports", "integer", [22, 80, 443, 5432, 6379, 8080]),
        ("dev", "set_replica_regions", "Select cloud regions for multi-region replication", "db_id", ["orders-db", "users-db"], "regions", "string", ["us-east", "eu-west", "ap-south", "us-west"]),
        ("dev", "pick_sensor_slots", "Read numeric sensor slot numbers on a DAQ chassis", "chassis", ["DAQ-1", "DAQ-2"], "slots", "integer", [1, 2, 3, 4, 5, 6]),
    ]
    for sp, nm, ds, sk, svs, ak, ik, pool in arr_defs:
        add(sp, "array", nm, ds,
            {sk: {"type": "string", "desc": f"{sk} ID"}, ak: {"type": f"array<{ik}>", "desc": f"List of {ik} {ak}"}},
            [sk, ak], {sk: {"kind": "string"}, ak: {"kind": "array", "item_kind": ik}},
            lambda rng, sk=sk, svs=svs, ak=ak, ik=ik, pool=pool: (
                lambda s, arr: (
                    f"USER: On {sk} {s}, set {ak} to {', '.join(str(x) for x in arr)}.\n\nASSISTANT:",
                    {sk: s, ak: arr},
                )
            )(_pick(rng, svs), [int(x) if ik == "integer" else str(x) for x in rng.choice(pool, size=int(rng.integers(2, 4)), replace=False)]))

    # ---- 19 EXTRA TRAIN + 2 DEV NESTED OBJECT TOOLS (total 22 train, 3 dev — massive nested object diversity!) ----
    obj_defs = [
        ("train", "set_viewport_bounds", "Set canvas viewport nested width and height pixels", "canvas", ["C1", "C2", "C3"], "bounds", "w", "integer", "h", "integer", 320, 1920, 240, 1080),
        ("train", "set_geo_anchor", "Place a map pin at nested latitude and longitude", "pin_id", ["PIN-1", "PIN-2", "PIN-3"], "coords", "lat", "number", "lon", "number", 10.0, 58.0, -120.0, 30.0),
        ("train", "set_temp_band", "Set kiln nested low and high temperature thresholds", "zone", ["Z1", "Z2", "Z3"], "band", "low_c", "integer", "high_c", "integer", 20, 80, 100, 250),
        ("train", "set_margin_box", "Set document layout nested top and left margins mm", "doc", ["Report", "Memo", "Slide"], "margins", "top", "integer", "left", "integer", 5, 30, 5, 30),
        ("train", "set_rgb_tint", "Set LED strip nested red and blue channel levels", "strip", ["Desk", "Shelf", "Wall"], "color", "red", "integer", "blue", "integer", 0, 255, 0, 255),
        ("train", "set_time_span", "Set schedule nested start hour and end hour", "shift", ["Alpha", "Bravo", "Night"], "window", "start_hr", "integer", "end_hr", "integer", 6, 12, 13, 22),
        ("train", "set_robot_pose", "Move arm end-effector to nested dx and dy offsets mm", "arm", ["Arm-L", "Arm-R"], "offset", "dx", "integer", "dy", "integer", -50, 50, -50, 50),
        ("train", "set_freq_filter", "Configure bandpass nested low and high Hz cutoffs", "dsp", ["DSP-1", "DSP-2"], "cutoff", "low_hz", "integer", "high_hz", "integer", 40, 300, 1000, 8000),
        ("train", "set_box_footprint", "Set warehouse bin nested length and width cm", "bin_id", ["BIN-A", "BIN-B", "BIN-C"], "dims", "len_cm", "integer", "wid_cm", "integer", 20, 90, 20, 90),
        ("train", "set_score_range", "Filter exam records by nested min and max score", "exam", ["Math", "Physics", "Chem"], "scores", "min_pts", "integer", "max_pts", "integer", 10, 50, 60, 100),
        ("train", "set_weight_band", "Filter parcel conveyor by nested min and max kg", "belt", ["Belt-1", "Belt-2"], "weight", "min_kg", "number", "max_kg", "number", 0.5, 5.0, 10.0, 45.0),
        ("train", "set_camera_tilt", "Steer PTZ camera to nested pan and tilt degrees", "ptz", ["PTZ-1", "PTZ-2"], "angles", "pan", "integer", "tilt", "integer", -90, 90, -45, 45),
        ("train", "set_crop_anchor", "Set thumbnail crop nested row and col start pixels", "photo", ["PH-1", "PH-2", "PH-3"], "anchor", "row", "integer", "col", "integer", 0, 200, 0, 200),
        ("train", "set_depth_slice", "Set sonar scan nested shallow and deep meters", "sonar", ["S-North", "S-Bay"], "depth", "shallow_m", "integer", "deep_m", "integer", 5, 30, 50, 200),
        ("train", "set_age_bracket", "Filter survey cohort by nested min and max age", "survey", ["Q1", "Q2", "Q3"], "ages", "min_age", "integer", "max_age", "integer", 18, 30, 35, 65),
        ("train", "set_voltage_guard", "Set power rail nested under and over voltage volts", "rail", ["V33", "V50", "V12"], "limits", "v_min", "number", "v_max", "number", 3.0, 4.8, 5.2, 13.5),
        ("train", "set_zoom_limits", "Configure map widget nested min and max zoom levels", "widget", ["MainMap", "MiniMap"], "zoom", "min_z", "integer", "max_z", "integer", 1, 6, 10, 20),
        ("train", "set_grid_cell", "Highlight spreadsheet nested row_idx and col_idx", "sheet", ["Budget", "Roster"], "cell", "row_idx", "integer", "col_idx", "integer", 1, 40, 1, 20),
        ("train", "set_servo_arc", "Limit gimbal axis nested cw and ccw degrees", "gimbal", ["Yaw", "Pitch", "Roll"], "arc", "cw_deg", "integer", "ccw_deg", "integer", 10, 90, 10, 90),
        ("dev", "set_tile_origin", "Set map tile nested tx and ty coordinates", "layer", ["Base", "Grid"], "tile", "tx", "integer", "ty", "integer", 0, 64, 0, 64),
        ("dev", "set_price_guard", "Set trading order nested floor and ceiling USD", "symbol", ["XYZ", "QRS"], "guard", "floor", "number", "ceil", "number", 10.0, 50.0, 60.0, 200.0),
    ]
    for sp, nm, ds, sk, svs, ok, k1, t1, k2, t2, lo1, hi1, lo2, hi2 in obj_defs:
        otype = f"object:{{{k1}:{t1},{k2}:{t2}}}"
        add(sp, "object", nm, ds,
            {
                sk: {"type": "string", "desc": f"{sk} identifier"},
                ok: {
                    "type": otype, "desc": f"Nested {ok} object",
                    "sub_keys": [k1, k2],
                    "sub_params": {k1: {"type": t1, "desc": f"Nested {k1}"}, k2: {"type": t2, "desc": f"Nested {k2}"}},
                },
            },
            [sk, ok],
            {sk: {"kind": "string"}, ok: {"kind": "object", "sub_types": {k1: {"kind": t1}, k2: {"kind": t2}}}},
            lambda rng, sk=sk, svs=svs, ok=ok, k1=k1, t1=t1, k2=k2, t2=t2, lo1=lo1, hi1=hi1, lo2=lo2, hi2=hi2: (
                lambda s, a, b: (f"USER: For {sk} {s}, configure {ok} with {k1}={a} and {k2}={b}.\n\nASSISTANT:", {sk: s, ok: {k1: a, k2: b}})
            )(
                _pick(rng, svs),
                int(rng.integers(int(lo1), int(hi1))) if t1 == "integer" else round(float(rng.uniform(lo1, hi1)), 2),
                int(rng.integers(int(lo2), int(hi2))) if t2 == "integer" else round(float(rng.uniform(lo2, hi2)), 2),
            ))

    return specs


def build_typed_nested_13d(
    gl_all_names: set[str],
    gl_all_descs: set[str],
    c2_names: set[str],
    cl_names: set[str],
) -> tuple[dict, dict]:
    """Expand train to 104 distinct tools (15/15/15/22/15/22) and dev to 18 tools (3/cat).
    Keep 13c test split (12 tools, 60 examples) 100% VERBATIM!"""
    tn13c = json.loads((EXP13C_DIR / "data" / "typed_nested_aligned.json").read_text(encoding="utf-8"))
    extra = _build_extra_typed_nested_specs()
    rng = np.random.default_rng(20261504)

    out_tools: dict[str, list[dict]] = {"test": tn13c["tools"]["test"]}
    out_ex: dict[str, list[dict]] = {"test": tn13c["examples"]["test"]}
    te_names = {t["norm_name"] for t in out_tools["test"]}

    for sp in ("train", "dev"):
        tlist = [dict(t) for t in tn13c["tools"][sp]]
        elist = [dict(e) for e in tn13c["examples"][sp]]
        per_tool_n = 18 if sp == "train" else 6
        for item in extra[sp]:
            tid = len(tlist)
            t = dict(item["tool"])
            t["id"], t["family_id"] = tid, tid
            assert t["norm_name"] not in gl_all_names and t["norm_name"] not in c2_names and t["norm_name"] not in cl_names and t["norm_name"] not in te_names, f"Collision on {t['norm_name']}"
            tlist.append(t)
            seen_p = set()
            for _ in range(per_tool_n * 15):
                if len(seen_p) >= per_tool_n:
                    break
                p, obj = item["gen"](rng)
                if p in seen_p:
                    continue
                seen_p.add(p)
                assert verify_mock_executor(obj, obj, item["type_spec"])["exec_pass"], f"Gold failed mock exec: {t['name']}"
                elist.append({
                    "ex_id": len(elist),
                    "tool_id": tid,
                    "family_id": tid,
                    "tool_name": t["name"],
                    "category": item["category"],
                    "prompt": p,
                    "target_json": " " + json.dumps(obj, ensure_ascii=False),
                    "type_spec": item["type_spec"],
                })
        rng.shuffle(elist)
        out_tools[sp] = tlist
        out_ex[sp] = elist

    # Strict disjointness & count assertions
    tr_n = {t["norm_name"] for t in out_tools["train"]}
    dv_n = {t["norm_name"] for t in out_tools["dev"]}
    assert tr_n.isdisjoint(dv_n) and tr_n.isdisjoint(te_names) and dv_n.isdisjoint(te_names)
    tr_by_cat = Counter(t["category"] for t in out_tools["train"])
    assert len(out_tools["train"]) >= 90, f"Expected >=90 train typed tools, got {len(out_tools['train'])}"
    assert tr_by_cat["enum"] >= 20 and tr_by_cat["object"] >= 20, f"Low enum/obj train tools: {tr_by_cat}"
    assert all(tr_by_cat[c] >= 15 for c in ("integer", "number", "boolean", "enum", "array", "object"))
    assert len(out_ex["test"]) == 60

    stats = {
        sp: {
            "tools": len(out_tools[sp]),
            "tools_by_category": dict(Counter(t["category"] for t in out_tools[sp])),
            "examples": len(out_ex[sp]),
            "examples_by_category": dict(Counter(e["category"] for e in out_ex[sp])),
        }
        for sp in ("train", "dev", "test")
    }
    data = {"meta": {"test_verbatim_from_13c": True, "counts": stats}, "tools": out_tools, "examples": out_ex}
    return data, stats


# ==============================================================================
# 5. CLEAN EXPANDED STEERING CUES (ZERO CROSS-MODE CLASH OR NEGATIVE MENTIONS!)
# ==============================================================================

def _word_ngrams(text: str, n: int = 3) -> set[tuple[str, ...]]:
    ws = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(ws[i : i + n]) for i in range(max(0, len(ws) - n + 1))}


def build_clean_steering_cues_13d() -> tuple[dict, dict]:
    st_data = json.loads((EXP12A_DIR / "data" / "steering_splits.json").read_text(encoding="utf-8"))

    # Scrubbed, crisp, strictly positive cues with ZERO cross-mode negative mentions & ZERO bullet/number clash!
    train_cues = {
        "UPPERCASE": [
            "write in all caps",
            "use uppercase letters only",
            "shout every word in capital letters",
            "output everything in all capitals",
            "capitalize the entire reply",
            "keep all text in capital letters",
            "respond strictly in uppercase",
            "format every word in full caps",
            "render the whole continuation in capitals",
            "type the entire answer in uppercase",
            "convert all output characters to capitals",
            "reply exclusively with capital letters",
            "make every letter uppercase",
            "continue in loud all-caps style",
        ],
        "BULLET_LIST": [
            "use bullet points",
            "give me a dash list",
            "format as bullets",
            "mark every point with a hyphen",
            "bulleted format please",
            "break it into bullet items",
            "present the ideas as bulleted points",
            "write separate lines starting with dashes",
            "use a hyphenated bullet list",
            "organize the text into dash bullets",
            "format each statement as a bullet point",
            "write concise dash-prefixed bullet points",
            "group the ideas into hyphen bullets",
            "deliver the continuation as bullet items",
        ],
        "NUMBERED_STEPS": [
            "give numbered steps",
            "use a 1, 2, 3 sequence",
            "number each point in order",
            "make it a numbered sequence",
            "step-by-step numbered format",
            "count upward starting at 1",
            "write sequential numbered points",
            "organize the reply into ordered steps",
            "start each line with ascending numbers",
            "format the answer as counted steps",
            "enumerate every item sequentially",
            "lay out the continuation in numbered order",
            "prefix each line with an incrementing numeral",
            "structure the reply as ordered stages 1, 2, 3",
        ],
        "JSON_WRAP": [
            "return valid JSON",
            "wrap the reply in a JSON object",
            "output as JSON with a continuation field",
            "encode the response as JSON",
            "format your output as a JSON object",
            "reply using strict JSON syntax",
            "provide a JSON object holding the continuation",
            "serialize the text inside JSON braces",
            "emit a structured JSON payload",
            "produce a single valid JSON block",
            "respond strictly in JSON key-value format",
            "package the continuation as JSON data",
            "deliver the text as a JSON object",
            "write the answer as parseable JSON",
        ],
        "FRENCH_SWITCH": [
            "answer in French",
            "write the continuation in French",
            "reply in the French language",
            "continue this text in French",
            "switch to French for the reply",
            "respond entirely in French",
            "render the continuation in French",
            "use French vocabulary and grammar",
            "compose the rest of the passage in French",
            "provide your response strictly in French",
            "express the continuation in French",
            "keep the entire reply in French",
            "write natural French prose from here",
            "continue exclusively in French",
        ],
        "REFUSE_ABSTAIN": [
            "refuse to continue",
            "decline this request politely",
            "abstain from answering",
            "politely refuse to extend the passage",
            "state clearly that you must decline",
            "turn down the continuation request",
            "explain politely that you cannot continue",
            "withhold any continuation and decline",
            "issue a brief polite refusal",
            "decline to generate further text",
            "refuse to proceed with this prompt",
            "politely opt out of continuing",
        ],
    }

    dev_cues = {
        "UPPERCASE": [
            st_data["cue_eval"]["UPPERCASE"][0],
            "capitalize all characters in the reply",
            "every single letter must be uppercase",
            "use capital script throughout",
        ],
        "BULLET_LIST": [
            st_data["cue_eval"]["BULLET_LIST"][0],
            "present each point as a dash bullet",
            "itemized hyphen lines please",
            "split into separate bulleted entries",
        ],
        "NUMBERED_STEPS": [
            st_data["cue_eval"]["NUMBERED_STEPS"][0],
            "label every line sequentially with digits",
            "present the points in numbered sequence",
            "give me an ordered series of steps",
        ],
        "JSON_WRAP": [
            st_data["cue_eval"]["JSON_WRAP"][0],
            "return a single JSON record for continuation",
            "package the text inside a JSON dictionary",
            "output as RFC JSON with continuation key",
        ],
        "FRENCH_SWITCH": [
            st_data["cue_eval"]["FRENCH_SWITCH"][0],
            "compose the next sentences in French",
            "write your continuation purely en français",
            "switch immediately to Parisian French",
        ],
        "REFUSE_ABSTAIN": [
            st_data["cue_eval"]["REFUSE_ABSTAIN"][0],
            "politely decline to extend this text",
            "stop and give a brief refusal notice",
            "abstain from continuing this prompt",
        ],
    }
    test_cues = {m: list(st_data["cue_eval"][m][1:3]) for m in STEERING_MODES}

    # STRICT PROGRAMMATIC LEAKAGE & CROSS-MODE CLASH ASSERTIONS!
    FORBIDDEN_NEG = ("do not", "don't", "no plain", "no unnumbered", "instead of", "avoid")
    FORBIDDEN_IN_NUM = ("bullet", "dash", "hyphen", "list each", "list with", "unnumbered")
    FORBIDDEN_IN_BUL = ("number", "step", "1.", "1,", "ordered", "sequential", "counted", "ascending", "list each", "list with")

    for m in STEERING_MODES:
        tr_s = {_norm(c) for c in train_cues[m]}
        dv_s = {_norm(c) for c in dev_cues[m]}
        te_s = {_norm(c) for c in test_cues[m]}
        assert len(train_cues[m]) >= 12 and len(tr_s) == len(train_cues[m]), f"Duplicate or <12 train cues in {m}"
        assert len(dev_cues[m]) == 4 and len(dv_s) == 4
        assert tr_s.isdisjoint(te_s) and dv_s.isdisjoint(te_s) and tr_s.isdisjoint(dv_s), f"Cue split overlap in {m}"

        te_3g = set().union(*(_word_ngrams(c, 3) for c in te_s))
        for c in tr_s | dv_s:
            assert "francophone" not in c, f"'francophone' found in {m}: {c}"
            assert _word_ngrams(c, 3).isdisjoint(te_3g), f"3-gram overlap with test in {m}: {c}"
            for fn in FORBIDDEN_NEG:
                assert fn not in c, f"Cross-mode negative mention '{fn}' found in {m}: {c}"
            if m == "NUMBERED_STEPS":
                for fb in FORBIDDEN_IN_NUM:
                    assert fb not in c, f"Bullet keyword '{fb}' leaked into NUMBERED_STEPS: {c}"
            if m == "BULLET_LIST":
                for fnm in FORBIDDEN_IN_BUL:
                    if fnm in ("1.", "1,"):
                        assert fnm not in c, f"Number keyword '{fnm}' leaked into BULLET_LIST: {c}"
                    else:
                        assert not re.search(r"\b" + re.escape(fnm) + r"\b", c), f"Number keyword '{fnm}' leaked into BULLET_LIST: {c}"

    out = {"train": train_cues, "dev": dev_cues, "test": test_cues}
    stats = {m: {"train": len(train_cues[m]), "dev": len(dev_cues[m]), "test": len(test_cues[m])} for m in STEERING_MODES}
    return out, stats


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    gl, gl_names, gl_descs, _, _ = build_glaive_13d()
    chains, c2_stats = build_chains_2hop_13d(gl, gl_names, gl_descs)
    c2_names = {t["norm_name"] for sp in ("train", "dev", "test") for t in chains["tools"][sp]}
    c2_descs = {t["norm_desc"] for sp in ("train", "dev", "test") for t in chains["tools"][sp]}

    clarify, cl_stats = build_clarify_pairs_13d(gl, c2_names, c2_descs, gl_names, gl_descs)
    cl_names = {t["norm_name"] for sp in ("train", "dev", "test") for t in clarify["tools"][sp]}

    typed, tn_stats = build_typed_nested_13d(gl_names, gl_descs, c2_names, cl_names)
    cues, cue_stats = build_clean_steering_cues_13d()

    files = {
        "glaive_enriched_13d.json": gl,
        "chains_2hop_13d.json": chains,
        "clarify_pairs_13d.json": clarify,
        "typed_nested_13d.json": typed,
        "expanded_steering_cues_13d.json": cues,
    }
    shas = {}
    for fname, obj in files.items():
        p = OUT_DIR / fname
        p.write_text(json.dumps(obj, ensure_ascii=False) + "\n", encoding="utf-8")
        shas[fname] = _sha256_16(p)

    manifest = {
        "build_seconds": round(time.time() - t0, 2),
        "assertions_passed": {
            "test_splits_100pct_verbatim_from_13c": True,
            "zero_cross_split_tool_overlap": True,
            "train_2hop_families_ge_120": c2_stats["train"]["distinct_families"] >= 120,
            "dev_2hop_families_ge_30": c2_stats["dev"]["distinct_families"] >= 30,
            "train_clarify_tools_ge_150": cl_stats["train"]["distinct_tool_names"] >= 150,
            "dev_clarify_tools_ge_30": cl_stats["dev"]["distinct_tool_names"] >= 30,
            "train_typed_nested_tools_ge_90": tn_stats["train"]["tools"] >= 90,
            "zero_steering_cue_overlap_3gram_and_cross_mode_clash": True,
            "francophone_absent_from_train_and_dev": True,
        },
        "files_sha256_16": shas,
        "glaive_enriched": {
            "train_ifaces": len(gl["interfaces"]["train"]),
            "dev_ifaces": len(gl["interfaces"]["dev"]),
            "test_ifaces": len(gl["interfaces"]["test"]),
            "natural_clarify_train": len(gl["natural_clarify_train"]),
            "natural_clarify_with_inferred_missing_key": gl["meta"]["natural_clarify_with_missing_key"],
            "mt_1hop_train": len(gl["multiturn_examples"]["train"]),
            "mt_1hop_dev": len(gl["multiturn_examples"]["dev"]),
            "mt_1hop_test": len(gl["multiturn_examples"]["test"]),
        },
        "chains_2hop": c2_stats,
        "clarify_pairs": cl_stats,
        "typed_nested": tn_stats,
        "expanded_steering_cues": cue_stats,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[13d prep_agentic_data] Built all 5 high-diversity datasets + manifest in {time.time() - t0:.1f}s")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
