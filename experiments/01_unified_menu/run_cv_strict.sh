#!/usr/bin/env bash
# Strict re-score of an existing CV run: emitting <unk> always counts as an error (for the LM and the rule alike).
# Reuses the prepped fold data from run_cv.sh; no head training (rule and LM only), so it is fast.
#   NAME=lmeval bash run_cv_strict.sh
set -euo pipefail
NAME=${NAME:-core}
FOLDS=${FOLDS:-5}
FILE_CAP=${FILE_CAP:-1500}
RUN=${RUN:-runs/code_lm}
for ((i = 0; i < FOLDS; i++)); do
  echo "===== $NAME strict fold $i / $FOLDS"
  python head2.py --run "$RUN" --data data/code_${NAME}_cv$i --tag ${NAME}_strict_cv$i --walk-tokens 0 \
      --file-cap "$FILE_CAP" --baseline-only --unk-is-error
done
python cv_summary.py --run "$RUN" --pattern "head2_*_${NAME}_strict_cv*.json"
