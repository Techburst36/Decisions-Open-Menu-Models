#!/usr/bin/env bash
# 5-fold cross-validation over your repo with ONE shared LM (runs/code_lm, trained on library code only).
# Each fold holds out a fifth of your files; the other four fifths are the store.
# Every held-out file is walked (up to FILE_CAP tokens each), so all files get tested once.
#
#   bash run_cv.sh                 # defaults below
#   FOLDS=5 FILE_CAP=1500 bash run_cv.sh
set -euo pipefail
LIB=${LIB:-~/CORE/venv/lib/python3.10/site-packages}
OWN=${OWN:-~/CORE}
FOLDS=${FOLDS:-5}
FILE_CAP=${FILE_CAP:-1500}
RUN=${RUN:-runs/code_lm}
VOCAB=${VOCAB:-data/code/vocab.json}

for ((i = 0; i < FOLDS; i++)); do
  echo "===== fold $i / $FOLDS"
  python prep.py --out data/code_cv$i --own-folds "$FOLDS" --own-fold "$i" --vocab-from "$VOCAB" --no-menus \
      --lib $LIB --own $OWN --own-exclude /venv/ /runs/ /discarded/ /from_clone/ __pycache__
  python head2.py --run "$RUN" --data data/code_cv$i --tag cv$i --walk-tokens 0 --file-cap "$FILE_CAP" --accept 0.7
done
python cv_summary.py --run "$RUN"
