# Speed wall: handoff (state as of 2026-11-23)

Start here if you are picking up the Buffalo speed work. Every number below comes from `LOG.md`, where each
experiment's pre-registration, result and verdict are written, newest at the bottom. The search terms in
brackets find the entry.

## Goal and rules

Make NVMe-streamed models on Wick's desktop much faster: an RTX 3080 (10 GB), Ryzen 5800X, 16 GB RAM (WSL capped at
12 GB) and an NVMe at ~2.9 GB/s, running Buffalo (github.com/Techburst36/Buffalo). The targets are 10-30x, honestly
measured.

The rules:
- Pre-register each run in `LOG.md` (metric, line, prediction) before running it. Lines never move.
- Lossless levers must keep output identical; the near-tie rule is in [P1-dense amendment 2].
- Lossy levers must pass the quality rule [PIVOT note]: HumanEval+MBPP, paired against the exact model.
- Neon (Gemini in Antigravity) writes engine code; Claude writes briefs, pre-registrations and verdicts; Wick runs the
  benchmarks.

## Where things stand

| Model | Baseline (start) | Best now | How | Lossless? |
| --- | --- | --- | --- | --- |
| gpt-oss-120b MXFP4 (MoE) | 1.034 s/tok | **0.513 s/tok (2.02x)** | BIOS fix (1.72x) + `--cache-mb 6144`, CPU-only | yes |
| Llama-3.3-70B Q4_K_M (dense) | 10.19 s/tok | **3.10 s/tok (3.29x)** on a code edit | `--ngram --draft 32 --ngram-min-match 2` (draft cap patched 8 -> 64) | yes |
| Llama-3.3-70B + 1B drafter | 10.92 s/tok wall | **1.50 s/tok wall (7.27x)** on 16 code prompts [P1 batch 1] | `--draft-model` Llama-3.2-1B Q8_0, `--draft 32 --draft-tau 0.10`, gl 11 | yes (gated) |

## What has been learned

- **Dense:** one sweep costs the same for 1 to ~17 positions; 33 costs 1.2x [0A]. So speculation pays almost linearly
  with accepted tokens per sweep. The limit is draft coverage, not verify cost.
- **MoE (gpt-oss):** speculation loses at every width (0.58-0.90x). An 8-token block reads ~5x the expert bytes of one
  token, and rejected drafts also evict hot experts from the cache [0B, P1-moe-pilot]. MoE n-gram drafting is CLOSED.
  - Parallel attempts: 8 attempts cost 5.9x the bytes of one [0B variant P].
  - Session-locked expert subsets cover only ~33-47% of later routing (Buffalo's archived trace).
- **GPU for gpt-oss:** putting the dense backbone on CUDA costs +122 ms/tok, even with zero expert uploads (per-layer
  CPU<->GPU hand-offs on WSL2). The VRAM expert tier uploads every miss over PCIe at ~4 GiB/s [L0a, L0a-2].
  CPU-only is currently the fastest gpt-oss setup.
- **Hardware:** the desktop had CPU WHEA crashes, then an I/O-die (bank 27) crash under Buffalo load. A BIOS update
  with DF C-states off and PCIe ASPM off fixed it, and doubled MoE read speed (1.38 -> 2.74 GB/s).

## In progress

- **P1, dense drafter matrix** [P1-dense, amendments 1-2, `experiments/speed/P1_BRIEF.md`]:
  - Neon built `--draft-model` / `--draft-tau` and a hybrid n-gram + lazy-catch-up source on branch `m4-speed-wall`
    (commits eb2644e, 6e5389c, 0789032, 2d1ccba). All 4 gates passed at `--gpu-layers 11`.
  - Matrix: base, ngram, draft-1b, hybrid × 22 prompts. Code/edit batch first, then stop for review.
  - Placement: base and ngram at gl 12, drafter arms at gl 11. Headline vs base at gl 12.
  - Line: >= 2.0x on the code slices.

## Queue (in rough order)

1. P1 verdict, then the prose batch.
2. LADDER [LADDER]: speed vs quality frontier with lossy rungs (quantization, top-k, drop-cold), judged by time to a
   verified answer on EvalPlus hidden tests.
3. gpt-oss byte reduction:
   - `--cache-mb 7168` (RSS was 9.55 GiB at 6144);
   - an exclusive RAM/VRAM cache;
   - cold experts at lower bits;
   - fixing the GPU hand-off cost.
4. Arms C/D [L0a-2 amendment]: pinned uploads; CPU compute of streamed VRAM misses. Both touch the llama.cpp
   submodule, so they need a decision on forking it.
5. Shelved: 06 (KV260 MoE repair), 08 (parallel DSL refiner), FPGA work. The MoE->dense family moved to
   github.com/Techburst36/Moe-dense.

## Practical notes

- Buffalo CLI: `-p` sends raw text, with no chat template.
- Route traces: `--route-trace FILE` (v1 CSV). Replay tools are in `experiments/speed/`
  (`route_overlap.py`, `session_set.py`).
- The 70B file is `/mnt/models/Llama-3.3-70B-Instruct-Q4_K_M.gguf` (a symlink).
- gpt-oss is `/mnt/models/gpt-oss-120b/gpt-oss-120b-MXFP4-00001-of-00002.gguf`.
- The 1B drafter is `/mnt/models/Llama-3.2-1B-Instruct-Q8_0.gguf`.
- Never run two benchmarks at once: they share the disk.
