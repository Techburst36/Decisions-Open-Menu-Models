#!/usr/bin/env python3
"""Download ungated HF models for Experiment 12e_hardening pre-flight checks.

Usage:
  .venv/bin/python experiments/12e_hardening/preflight_download.py --models Qwen/Qwen2.5-0.5B-Instruct HuggingFaceTB/SmolLM3-3B-Base
"""
import argparse
import json
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        nargs="+",
        default=["Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM3-3B-Base"],
    )
    args = ap.parse_args()

    api = HfApi()
    out_path = HERE / "data" / "preflight_models.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = json.loads(out_path.read_text()) if out_path.exists() else {}

    for mid in args.models:
        print(f"Fetching {mid} ...")
        info = api.model_info(mid)
        local_dir = snapshot_download(
            repo_id=mid,
            ignore_patterns=["*.msgpack", "*.h5", "*.ot", "original/*"],
        )
        meta[mid] = {"sha": info.sha, "local_dir": local_dir}
        print(f"  cached {mid} (sha={info.sha[:12]}) -> {local_dir}")

    out_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
