#!/usr/bin/env bash
# Tiny ternary ranker on every CV fold, then the comparison with the zero-parameter rule (strict scoring).
#   RANKER=r32 NAME=lmeval bash run_ranker.sh
set -euo pipefail
NAME=${NAME:-lmeval}
RANKER=${RANKER:-r32}
FOLDS=${FOLDS:-5}
RUN=${RUN:-runs/code_lm}
for ((i = 0; i < FOLDS; i++)); do
  echo "===== $NAME ranker $RANKER fold $i / $FOLDS"
  python ranker.py --run "$RUN" --data data/code_${NAME}_cv$i --tag ${NAME}_cv$i --size $RANKER --file-cap 1500
done
python ranker_summary.py --run "$RUN" --name $NAME --size $RANKER --folds $FOLDS
