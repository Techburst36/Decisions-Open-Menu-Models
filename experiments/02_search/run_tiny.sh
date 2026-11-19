#!/usr/bin/env bash
# Tiny-model sweep (what could be wired into FPGA logic): attention vs Mamba-style, all ternary. Pre-registered in LOG.md.
set -euo pipefail
for s in t32x1 t32x2 t64x1 t64x2 t128x2 m32x1 m32x2 m64x1 m64x2 m128x2; do
  python sudoku.py train --size $s --ternary --lr 1e-3
done
python sudoku.py train --size t64x2 --lr 1e-3          # full-precision twin: what ternary costs
R=runs/sudoku_
python sudoku.py eval --samples 1,8 --repair-depths 100 --runs \
    ${R}t32x1_tern ${R}t32x2_tern ${R}t64x1_tern ${R}t64x2_tern ${R}t128x2_tern ${R}t64x2 \
    ${R}m32x1_tern ${R}m32x2_tern ${R}m64x1_tern ${R}m64x2_tern ${R}m128x2_tern
