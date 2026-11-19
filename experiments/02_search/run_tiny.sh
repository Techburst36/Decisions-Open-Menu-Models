#!/usr/bin/env bash
# Tiny-model sweep (what could be wired into FPGA logic) + cascade. Pre-registered in LOG.md.
set -euo pipefail
for s in t32x1 t32x2 t64x1 t64x2 t128x2; do
  python sudoku.py train --size $s --ternary --lr 1e-3
done
python sudoku.py train --size t64x2 --lr 1e-3          # full-precision twin: what ternary costs
python sudoku.py eval --runs runs/sudoku_t32x1_tern runs/sudoku_t32x2_tern runs/sudoku_t64x1_tern \
    runs/sudoku_t64x2_tern runs/sudoku_t128x2_tern runs/sudoku_t64x2 --samples 1,8 --repair-depths 100
