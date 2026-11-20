#!/usr/bin/env bash
# Faithful LittleBit (residual path, SmoothSign, Dual-SVID, distillation from the fp teacher, Adam) on Sudoku,
# with distilled ternary students from the same teachers as the fair control. Pre-registered in LOG.md.
set -euo pipefail
skip() { [ -f "$1/model.pt" ] && echo "skip $1 (done)"; }
T=runs/sudoku_t128x2                                    # fp teacher, 56.3%
for R in 3 14 32 64; do
  skip runs/sudoku_t128x2_lbf$R || python lb_faithful.py --teacher $T --rank $R
done
skip runs/sudoku_t128x2_kdtern || python lb_faithful.py --teacher $T --ternary
skip runs/sudoku_t64x2_kdtern || python lb_faithful.py --teacher runs/sudoku_t64x2 --ternary
python sudoku.py eval --samples 1 --repair-depths 100 --runs runs/sudoku_t32x2_tern runs/sudoku_t64x2_tern \
    runs/sudoku_t64x2_kdtern runs/sudoku_t128x2_tern runs/sudoku_t128x2_kdtern $T \
    runs/sudoku_t128x2_lbf3 runs/sudoku_t128x2_lbf14 runs/sudoku_t128x2_lbf32 runs/sudoku_t128x2_lbf64
