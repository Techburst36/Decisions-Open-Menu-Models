#!/usr/bin/env python3
"""Export and unpack v1.0 release Safetensors adapters + metadata sidecars for the OMM arc.

Exports trainable FP32 adapters & buffers (zero base weights) from:
  1. 12a (Qwen/Qwen2.5-0.5B, seed 0):
       experiments/12a_unified_loop/runs/unified_12a/model.pt
       -> release_assets/omm-v1.0/omm_12a_qwen25_0.5b_s0.safetensors + .meta.json
  2. H3b (HuggingFaceTB/SmolLM3-3B-Base, seed 0):
       experiments/12e_hardening/runs/h3b_unified_smollm3/model.pt
       -> release_assets/omm-v1.0/omm_h3b_smollm3_3b_s0.safetensors + .meta.json

Generates release_assets/omm-v1.0/SHA256SUMS.txt and verifies bit-exact round-trip
parity (max_abs_diff == 0.0 on every tensor + exact non-tensor metadata equality).

Usage:
  # Export both models + SHA256SUMS.txt + bit-exact round-trip parity verification:
  .venv/bin/python experiments/12e_hardening/export_release_safetensors.py

  # Unpack released weights into their default repo checkpoint locations for eval-only verification:
  .venv/bin/python experiments/12e_hardening/export_release_safetensors.py --unpack all
  .venv/bin/python experiments/12e_hardening/export_release_safetensors.py --unpack 12a
  .venv/bin/python experiments/12e_hardening/export_release_safetensors.py --unpack h3b

  # Unpack a single safetensors file to a custom destination .pt path:
  .venv/bin/python experiments/12e_hardening/export_release_safetensors.py \\
      --unpack-file release_assets/omm-v1.0/omm_12a_qwen25_0.5b_s0.safetensors \\
      --dest /tmp/model_12a.pt
"""
import argparse
import hashlib
import json
import subprocess
import tempfile
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
RELEASE_TAG = "omm-v1.0"
DEFAULT_OUT_DIR = REPO_ROOT / "release_assets" / RELEASE_TAG

SPECS = {
    "12a": {
        "stem": "omm_12a_qwen25_0.5b_s0",
        "base_model": "Qwen/Qwen2.5-0.5B",
        "opt_split_layer": 18,
        "source_ckpt": "experiments/12a_unified_loop/runs/unified_12a/model.pt",
        "original_eval_json": "experiments/12a_unified_loop/runs/eval_12a_results.json",
        "stage1_audit_relpath": "experiments/12a_unified_loop/runs/p1_multi/p1_multi_audit.json",
        "stage1_audit_eval_key": "M1_p1_multi",
    },
    "h3b": {
        "stem": "omm_h3b_smollm3_3b_s0",
        "base_model": "HuggingFaceTB/SmolLM3-3B-Base",
        "opt_split_layer": 30,
        "source_ckpt": "experiments/12e_hardening/runs/h3b_unified_smollm3/model.pt",
        "original_eval_json": "experiments/12e_hardening/runs/h3_scale_backbone2.json",
        "stage1_audit_relpath": "experiments/12e_hardening/runs/h3a_p1_multi_smollm3/h3a_audit.json",
        "stage1_audit_eval_key": "h3a_p1_multi",
    },
}


def get_git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _meta_path_for(safetensors_path: Path) -> Path:
    if safetensors_path.suffix != ".safetensors":
        raise ValueError(f"Expected .safetensors path, got {safetensors_path}")
    return safetensors_path.with_suffix(".meta.json")


def _extract_stage1_audit(spec: dict) -> dict | None:
    audit_path = REPO_ROOT / spec["stage1_audit_relpath"]
    if audit_path.exists():
        return json.loads(audit_path.read_text(encoding="utf-8"))
    eval_path = REPO_ROOT / spec["original_eval_json"]
    if eval_path.exists():
        ev = json.loads(eval_path.read_text(encoding="utf-8"))
        return ev.get(spec["stage1_audit_eval_key"])
    return None


def _deep_equal(a: Any, b: Any, path: str = "root") -> tuple[bool, str]:
    if type(a) is not type(b):
        return False, f"{path}: type mismatch {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, dict):
        if list(a.keys()) != list(b.keys()):
            if set(a.keys()) != set(b.keys()):
                return False, f"{path}: key set mismatch {set(a.keys()) ^ set(b.keys())}"
        for k in a:
            ok, msg = _deep_equal(a[k], b[k], f"{path}.{k}")
            if not ok:
                return False, msg
        return True, "ok"
    if isinstance(a, list):
        if len(a) != len(b):
            return False, f"{path}: len mismatch {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            ok, msg = _deep_equal(x, y, f"{path}[{i}]")
            if not ok:
                return False, msg
        return True, "ok"
    if a != b:
        return False, f"{path}: value mismatch {a!r} != {b!r}"
    return True, "ok"


def export_one(key: str, out_dir: Path, release_git_sha: str) -> tuple[Path, Path]:
    spec = SPECS[key]
    src_path = REPO_ROOT / spec["source_ckpt"]
    if not src_path.exists():
        raise FileNotFoundError(f"Source checkpoint not found: {src_path}")

    ckpt = torch.load(src_path, map_location="cpu", weights_only=False)
    if "trainable_state" not in ckpt:
        raise KeyError(f"Expected 'trainable_state' in {src_path}, found {list(ckpt.keys())}")

    raw_sd = ckpt["trainable_state"]
    tensors: dict[str, torch.Tensor] = {}
    tensor_keys: list[str] = []
    dtypes_seen: set[str] = set()
    total_params = 0

    for tk, tv in raw_sd.items():
        if not torch.is_tensor(tv):
            raise TypeError(f"Non-tensor entry in trainable_state[{tk!r}]: {type(tv)}")
        dtypes_seen.add(str(tv.dtype))
        if tv.dtype != torch.float32:
            raise ValueError(
                f"Expected FP32 tensor for {tk!r} to preserve bit-exactness, got {tv.dtype}"
            )
        tensors[tk] = tv.detach().cpu().contiguous().clone()
        tensor_keys.append(tk)
        total_params += tv.numel()

    checkpoint_meta = {k: v for k, v in ckpt.items() if k != "trainable_state"}
    # Ensure checkpoint_meta is strictly JSON-serializable without loss
    json.dumps(checkpoint_meta)

    if "args" in checkpoint_meta:
        summary_args = checkpoint_meta["args"]
    else:
        summary_args = {
            "model": spec["base_model"],
            "opt_split_layer": spec["opt_split_layer"],
            "seed": checkpoint_meta.get("seed"),
            "steps": checkpoint_meta.get("steps"),
            "mb": checkpoint_meta.get("mb"),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    st_path = out_dir / f"{spec['stem']}.safetensors"
    meta_path = _meta_path_for(st_path)

    ckpt_git_info = checkpoint_meta.get("git_info", {})
    st_header_meta = {
        "format": "omm-adapters-fp32-v1",
        "release_tag": RELEASE_TAG,
        "model_key": key,
        "base_model": spec["base_model"],
        "release_git_sha": release_git_sha,
        "checkpoint_git_sha": str(ckpt_git_info.get("git_sha", "unknown")),
        "tensor_count": str(len(tensor_keys)),
        "total_params": str(total_params),
    }
    save_file(tensors, str(st_path), metadata=st_header_meta)
    st_path.chmod(0o644)
    st_sha256 = sha256_file(st_path)

    meta_payload = {
        "format_version": "omm-release-meta-v1",
        "release_tag": RELEASE_TAG,
        "model_key": key,
        "git_sha": release_git_sha,
        "checkpoint_git_sha": ckpt_git_info.get("git_sha", "unknown"),
        "checkpoint_git_dirty": ckpt_git_info.get("git_dirty", None),
        "base_model": spec["base_model"],
        "opt_split_layer": spec["opt_split_layer"],
        "args": summary_args,
        "learned_scalars": checkpoint_meta.get("learned_scalars", {}),
        "param_counts": checkpoint_meta.get("param_counts", {}),
        "original_eval_json": spec["original_eval_json"],
        "default_unpack_ckpt_relpath": spec["source_ckpt"],
        "stage1_audit_relpath": spec["stage1_audit_relpath"],
        "stage1_audit": _extract_stage1_audit(spec),
        "safetensors_file": st_path.name,
        "safetensors_sha256": st_sha256,
        "safetensors_bytes": st_path.stat().st_size,
        "tensor_dtype": "torch.float32",
        "tensor_count": len(tensor_keys),
        "total_params": total_params,
        "tensor_keys": tensor_keys,
        "checkpoint_meta": checkpoint_meta,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[export:{key}] wrote {st_path.relative_to(REPO_ROOT)} "
        f"({st_path.stat().st_size / 1e6:.2f} MB, {len(tensor_keys)} FP32 tensors, {total_params:,} params) "
        f"+ {meta_path.name}"
    )
    return st_path, meta_path


def unpack_file(
    safetensors_path: Path,
    dest_pt: Path,
    *,
    force: bool = False,
    restore_stage1_audit: bool = False,
) -> Path:
    meta_path = _meta_path_for(safetensors_path)
    if not safetensors_path.exists():
        raise FileNotFoundError(f"Safetensors file not found: {safetensors_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata sidecar not found: {meta_path}")
    if dest_pt.exists() and not force:
        raise FileExistsError(
            f"Destination checkpoint already exists: {dest_pt} (pass --force to overwrite)"
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    actual_sha = sha256_file(safetensors_path)
    expected_sha = meta.get("safetensors_sha256")
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(
            f"SHA-256 mismatch for {safetensors_path.name}: expected {expected_sha}, got {actual_sha}"
        )

    loaded = load_file(str(safetensors_path), device="cpu")
    ordered_sd: OrderedDict[str, torch.Tensor] = OrderedDict()
    tensor_keys = meta.get("tensor_keys") or list(loaded.keys())
    if set(tensor_keys) != set(loaded.keys()):
        raise ValueError(
            f"Tensor key mismatch between metadata and safetensors: {set(tensor_keys) ^ set(loaded.keys())}"
        )
    for tk in tensor_keys:
        ordered_sd[tk] = loaded[tk]

    reconstructed = {"trainable_state": ordered_sd}
    for k, v in meta["checkpoint_meta"].items():
        reconstructed[k] = v

    dest_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(reconstructed, dest_pt)

    if restore_stage1_audit and meta.get("stage1_audit") and meta.get("stage1_audit_relpath"):
        audit_dest = REPO_ROOT / meta["stage1_audit_relpath"]
        if not audit_dest.exists():
            audit_dest.parent.mkdir(parents=True, exist_ok=True)
            audit_dest.write_text(json.dumps(meta["stage1_audit"], indent=2) + "\n", encoding="utf-8")
            print(f"[unpack] restored auxiliary Stage-1 audit JSON -> {audit_dest.relative_to(REPO_ROOT)}")

    print(
        f"[unpack] reconstructed {dest_pt} ({dest_pt.stat().st_size / 1e6:.2f} MB, "
        f"{len(ordered_sd)} tensors, sha256 verified)"
    )
    return dest_pt


def verify_roundtrip(key: str, out_dir: Path) -> dict:
    spec = SPECS[key]
    src_path = REPO_ROOT / spec["source_ckpt"]
    st_path = out_dir / f"{spec['stem']}.safetensors"

    orig = torch.load(src_path, map_location="cpu", weights_only=False)
    with tempfile.TemporaryDirectory() as td:
        tmp_pt = Path(td) / "reconstructed.pt"
        unpack_file(st_path, tmp_pt, force=True, restore_stage1_audit=False)
        rec = torch.load(tmp_pt, map_location="cpu", weights_only=False)

    assert set(orig.keys()) == set(rec.keys()), (
        f"Top-level key mismatch: {set(orig.keys()) ^ set(rec.keys())}"
    )

    orig_meta = {k: v for k, v in orig.items() if k != "trainable_state"}
    rec_meta = {k: v for k, v in rec.items() if k != "trainable_state"}
    meta_ok, meta_msg = _deep_equal(orig_meta, rec_meta, path=f"{key}.meta")
    assert meta_ok, f"Metadata round-trip mismatch: {meta_msg}"

    orig_sd = orig["trainable_state"]
    rec_sd = rec["trainable_state"]
    assert list(orig_sd.keys()) == list(rec_sd.keys()), "trainable_state key order mismatch"

    max_abs_diff = 0.0
    bit_exact_count = 0
    for tk in orig_sd:
        t0, t1 = orig_sd[tk], rec_sd[tk]
        assert t0.shape == t1.shape, f"{tk}: shape {t0.shape} != {t1.shape}"
        assert t0.dtype == t1.dtype, f"{tk}: dtype {t0.dtype} != {t1.dtype}"
        diff = float((t0 - t1).abs().max().item())
        if diff > max_abs_diff:
            max_abs_diff = diff
        assert torch.equal(t0, t1), f"{tk}: not bit-exact (max_abs_diff={diff})"
        bit_exact_count += 1

    assert max_abs_diff == 0.0, f"Non-zero max_abs_diff={max_abs_diff}"
    summary = {
        "model_key": key,
        "tensors_checked": bit_exact_count,
        "max_abs_diff": max_abs_diff,
        "all_bit_exact": True,
        "metadata_exact_match": True,
        "top_level_keys": list(rec.keys()),
    }
    print(
        f"[verify:{key}] PASS — {bit_exact_count}/{bit_exact_count} tensors bit-exact "
        f"(max_abs_diff={max_abs_diff:.1f}), metadata exact match=True"
    )
    return summary


def write_and_verify_sha256sums(out_dir: Path, files: list[Path]) -> Path:
    sums_path = out_dir / "SHA256SUMS.txt"
    lines = []
    for f in sorted(files, key=lambda p: p.name):
        digest = sha256_file(f)
        lines.append(f"{digest}  {f.name}")
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Re-verify every entry
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        expected, fname = line.split("  ", 1)
        actual = sha256_file(out_dir / fname)
        assert actual == expected, f"SHA256SUMS mismatch on {fname}"
    print(f"[sha256] wrote and verified {sums_path.relative_to(REPO_ROOT)} ({len(lines)} files)")
    return sums_path


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Release asset directory (default: release_assets/omm-v1.0)",
    )
    ap.add_argument(
        "--unpack",
        choices=["all", "12a", "h3b"],
        default=None,
        help="Unpack released safetensors + meta.json into default repo checkpoint paths",
    )
    ap.add_argument(
        "--unpack-file",
        type=Path,
        default=None,
        help="Unpack a specific .safetensors file (requires --dest)",
    )
    ap.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="Destination .pt path when using --unpack-file",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing destination .pt files during --unpack",
    )
    ap.add_argument(
        "--no-restore-audit",
        action="store_true",
        help="Do not write auxiliary Stage-1 audit JSONs when using --unpack",
    )
    ap.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip round-trip parity verification after export",
    )
    args = ap.parse_args()

    if args.unpack_file is not None:
        if args.dest is None:
            ap.error("--unpack-file requires --dest")
        unpack_file(
            args.unpack_file,
            args.dest,
            force=args.force,
            restore_stage1_audit=not args.no_restore_audit,
        )
        return

    if args.unpack is not None:
        keys = ["12a", "h3b"] if args.unpack == "all" else [args.unpack]
        for k in keys:
            spec = SPECS[k]
            st_path = args.out_dir / f"{spec['stem']}.safetensors"
            dest_pt = REPO_ROOT / spec["source_ckpt"]
            unpack_file(
                st_path,
                dest_pt,
                force=args.force,
                restore_stage1_audit=not args.no_restore_audit,
            )
        return

    # Default mode: export both checkpoints, write SHA256SUMS.txt, and verify bit-exact parity.
    release_git_sha = get_git_sha()
    exported_files: list[Path] = []
    for k in ("12a", "h3b"):
        st_path, meta_path = export_one(k, args.out_dir, release_git_sha)
        exported_files.extend([st_path, meta_path])

    write_and_verify_sha256sums(args.out_dir, exported_files)

    if not args.no_verify:
        for k in ("12a", "h3b"):
            verify_roundtrip(k, args.out_dir)


if __name__ == "__main__":
    main()
