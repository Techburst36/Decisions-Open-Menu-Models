#!/usr/bin/env python3
"""Shared helpers for Experiment 12f_v1_1_fixes (Phase 1: zero-retrain diagnostics on the frozen 12a checkpoint).

Everything here is READ-ONLY with respect to v1.0 artifacts: the 12a checkpoint, data files, and
eval harnesses are only ever loaded, never written. All outputs go under experiments/12f_v1_1_fixes/.
"""
import functools
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EXP11B_DIR = REPO_ROOT / "experiments" / "11b_pretrained_s2"
EXP12A_DIR = REPO_ROOT / "experiments" / "12a_unified_loop"
EXP12E_DIR = REPO_ROOT / "experiments" / "12e_hardening"
RESULTS_DIR = HERE / "results"

MODEL_ID = "Qwen/Qwen2.5-0.5B"
CKPT_12A = EXP12A_DIR / "runs" / "unified_12a" / "model.pt"

print = functools.partial(print, flush=True)


def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def get_git_info() -> dict:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip())
    except Exception:
        sha, branch, dirty = "unknown", "unknown", True
    return {"git_sha": sha, "git_branch": branch, "git_dirty": dirty}


def load_12a(device: torch.device):
    """Load the frozen 12a Qwen2.5-0.5B (seed 0) checkpoint exactly as 12a/eval.py does. Read-only."""
    assert CKPT_12A.exists(), f"Missing 12a checkpoint: {CKPT_12A}"
    m12a = load_mod("_m12a_12f", EXP12A_DIR / "model.py")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    eos_id = int(tok.eos_token_id)
    model = m12a.UnifiedLoopS2LM(model_id=MODEL_ID, opt_split_layer=18, opt_grad_ckpt=False, device=device)
    ck = torch.load(CKPT_12A, map_location="cpu", weights_only=False)
    model.load_trainable_state_dict(ck["trainable_state"])
    model.eval()
    meta = {
        "ckpt_rel": str(CKPT_12A.relative_to(REPO_ROOT)),
        "ckpt_train_git_sha": ck.get("git_info", {}).get("git_sha", "unknown"),
        "ckpt_seed": int(ck.get("args", {}).get("seed", 0)),
        "learned_scalars": ck.get("learned_scalars", {}),
    }
    del ck
    return model, tok, eos_id, meta


def load_data():
    d = EXP12A_DIR / "data"
    gl = json.loads((d / "glaive_splits.json").read_text(encoding="utf-8"))
    st = json.loads((d / "steering_splits.json").read_text(encoding="utf-8"))
    fr = json.loads((d / "fr_verifiers.json" if (d / "fr_verifiers.json").exists() else d / "fr_verifier.json").read_text(encoding="utf-8"))
    return gl, st, fr


def write_json(name: str, obj) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    p = RESULTS_DIR / name
    p.write_text(json.dumps(obj, indent=2, default=_json_default) + "\n", encoding="utf-8")
    print(f"[12f] wrote {p.relative_to(REPO_ROOT)}")
    return p


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.tolist()
    raise TypeError(f"Not JSON serializable: {type(o)}")


def summarize_dist(arr) -> dict:
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    if a.size == 0:
        return {"n": 0}
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "std": float(a.std()),
        "median": float(np.median(a)),
        "p10": float(np.percentile(a, 10)),
        "p90": float(np.percentile(a, 90)),
        "min": float(a.min()),
        "max": float(a.max()),
    }
