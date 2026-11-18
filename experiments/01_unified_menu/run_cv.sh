#!/usr/bin/env bash
# 5-fold cross-validation over a repo with ONE shared LM (runs/code_lm, trained on library code only).
# Each fold holds out a fifth of the repo's files; the other four fifths are the store.
# Every held-out file is walked (up to FILE_CAP tokens each), so all files get tested once.
#
#   bash run_cv.sh                                   # your CORE repo (NAME=core)
#   NAME=other OWN=~/other_repo EXCLUDE="__pycache__ /tests/" bash run_cv.sh
#
# The second repo must NOT be one of the libraries in CORE's venv (the LM trained on those).
set -euo pipefail
NAME=${NAME:-core}
LIB=${LIB:-~/CORE/venv/lib/python3.10/site-packages}
OWN=${OWN:-~/CORE}
EXCLUDE=${EXCLUDE:-"/venv/ /runs/ /discarded/ /from_clone/ __pycache__"}
FOLDS=${FOLDS:-5}
FILE_CAP=${FILE_CAP:-1500}
RUN=${RUN:-runs/code_lm}
VOCAB=${VOCAB:-data/code/vocab.json}

for ((i = 0; i < FOLDS; i++)); do
  echo "===== $NAME fold $i / $FOLDS"
  python prep.py --out data/code_${NAME}_cv$i --own-folds "$FOLDS" --own-fold "$i" --vocab-from "$VOCAB" --no-menus \
      --lib $LIB --own $OWN --own-exclude $EXCLUDE
  python head2.py --run "$RUN" --data data/code_${NAME}_cv$i --tag ${NAME}_cv$i --walk-tokens 0 --file-cap "$FILE_CAP" --accept 0.7
done
python cv_summary.py --run "$RUN" --pattern "head2_*_${NAME}_cv*.json"
