#!/usr/bin/env bash
# Faithful LittleBit on the 5M code LM at matched bits per weight (FP16 scales counted), vs a distilled ternary
# student; held-out perplexity, the papers' own metric. Pre-registered in LOG.md.
set -euo pipefail
for B in 0.3 0.55 1.0; do python lm_littlebit.py --run runs/code_lm --data data/code --bpw $B; done
python lm_littlebit.py --run runs/code_lm --data data/code --ternary
python lm_littlebit.py --run runs/code_lm --data data/code --bpw 0.1 || echo "0.1 bpw: does not fit (FP16 scales alone exceed it)"
