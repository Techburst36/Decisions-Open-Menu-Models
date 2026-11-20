#!/usr/bin/env bash
# LittleBit-style low-rank binary layers vs ternary, at equal wiring budget. Pre-registered in LOG.md.
# Budget = the ternary twin's nonzero count; rank = largest r whose +/-1 wire count fits (t128x2: 4096 wires per rank).
set -euo pipefail
# resumable: a training is skipped when its run dir already holds model.pt (rerun the script after a crash)
train() { local out=$1; shift; if [ -f "$out/model.pt" ]; then echo "skip $out (done)"; else python sudoku.py train "$@"; fi; }
nz() { python -c "import torch; print(torch.load('$1/model.pt', map_location='cpu')['nonzero_weights'])"; }
R1=$(( $(nz runs/sudoku_t32x2_tern) / 4096 ))
R2=$(( $(nz runs/sudoku_t64x2_tern) / 4096 ))
echo "ranks: r1=$R1 (budget t32x2_tern), r2=$R2 (budget t64x2_tern)"
train runs/sudoku_t128x2 --size t128x2 --lr 1e-3                                # full-precision source for arm C
for R in $R1 $R2; do
  train runs/sudoku_t128x2_lb$R --size t128x2 --rank $R --lr 1e-3               # B: from scratch
  train runs/sudoku_t128x2_lb${R}ann --size t128x2 --rank $R --lr 1e-3 --anneal # B-ann: from scratch, tanh -> sign
  train runs/sudoku_t128x2_lb${R}svd_fp --size t128x2 --rank $R --lr 5e-4 --steps 10000 \
      --init-from runs/sudoku_t128x2 --tag _fp                                   # C: SVD of the fp model, then QAT
  train runs/sudoku_t128x2_lb${R}svd_tern --size t128x2 --rank $R --lr 5e-4 --steps 10000 \
      --init-from runs/sudoku_t128x2_tern --tag _tern                            # C': SVD of the ternary model's latents
done
L=runs/sudoku_t128x2
python sudoku.py eval --samples 1,8 --repair-depths 100 --runs runs/sudoku_t32x2_tern runs/sudoku_t64x2_tern \
    runs/sudoku_t128x2_tern runs/sudoku_t128x2 \
    ${L}_lb${R1} ${L}_lb${R1}ann ${L}_lb${R1}svd_fp ${L}_lb${R1}svd_tern \
    ${L}_lb${R2} ${L}_lb${R2}ann ${L}_lb${R2}svd_fp ${L}_lb${R2}svd_tern
