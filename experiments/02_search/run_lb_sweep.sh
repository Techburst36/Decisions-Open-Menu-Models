#!/usr/bin/env bash
# Rank sweep for low-rank binary layers (d128 x 2), four routes into the same format, vs the ternary curve.
# Needs runs/sudoku_t128x2 and runs/sudoku_t128x2_tern (run_lb.sh trains the first). Pre-registered in LOG.md.
set -euo pipefail
# resumable: a training is skipped when its run dir already holds model.pt (rerun the script after a crash)
train() { local out=$1; shift; if [ -f "$out/model.pt" ]; then echo "skip $out (done)"; else python sudoku.py train "$@"; fi; }
L=runs/sudoku_t128x2
RUNS=""
for R in 2 4 8 16 32 64; do
  # PTQ, raw: SVD-of-ternary-latents init, no training at all
  train ${L}_lb${R}svd0_tern --size t128x2 --rank $R --steps 0 --init-from ${L}_tern --tag _tern
  # PTQ, NanoQuant-style alignment: init as above, then train ONLY the scale vectors
  train ${L}_lb${R}svdsc_tern --size t128x2 --rank $R --steps 3000 --lr 1e-3 --scales-only --init-from ${L}_tern --tag _tern
  # QAT from a trained model (LittleBit-style): init as above, then train everything with binary factors
  train ${L}_lb${R}svd_tern --size t128x2 --rank $R --steps 10000 --lr 5e-4 --init-from ${L}_tern --tag _tern
  # native from scratch with annealing
  train ${L}_lb${R}ann_sweep --size t128x2 --rank $R --lr 1e-3 --anneal --tag _sweep
  RUNS="$RUNS ${L}_lb${R}svd0_tern ${L}_lb${R}svdsc_tern ${L}_lb${R}svd_tern ${L}_lb${R}ann_sweep"
done
python sudoku.py eval --samples 1 --repair-depths 100 --runs runs/sudoku_t32x2_tern runs/sudoku_t64x2_tern \
    ${L}_tern $L $RUNS
