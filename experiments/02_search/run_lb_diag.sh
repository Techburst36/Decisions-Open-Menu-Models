#!/usr/bin/env bash
# Diagnostic after run_lb.sh: (1) re-evaluate with unique keys (the first eval showed only one of the two SVD arms per
# rank); (2) the same ranks with FULL-PRECISION factors: is the failure low rank, or binarizing the factors?
set -euo pipefail
train() { local out=$1; shift; if [ -f "$out/model.pt" ]; then echo "skip $out (done)"; else python sudoku.py train "$@"; fi; }
L=runs/sudoku_t128x2
for R in 3 14; do
  train ${L}_lb${R}svdfpf_tern --size t128x2 --rank $R --continuous --lr 5e-4 --steps 10000 --init-from ${L}_tern --tag _tern
  train ${L}_lb${R}fpf --size t128x2 --rank $R --continuous --lr 1e-3
done
python sudoku.py eval --samples 1 --repair-depths 100 --runs runs/sudoku_t32x2_tern runs/sudoku_t64x2_tern \
    ${L}_tern $L ${L}_lb3 ${L}_lb3ann ${L}_lb3svd_fp ${L}_lb3svd_tern ${L}_lb14 ${L}_lb14ann ${L}_lb14svd_fp \
    ${L}_lb14svd_tern ${L}_lb3svdfpf_tern ${L}_lb3fpf ${L}_lb14svdfpf_tern ${L}_lb14fpf
