#!/usr/bin/env bash
set -euo pipefail
out="${1:-results/semantic_learning_v5_1}"
bash v51/hyak.sh "$out/syntax-diversity" syntax-diversity v51.train \
    --label syntax-diversity --stage diversity --train-profile diverse \
    --examples 1000000 --models E --seeds 1741,2647,3571 --batch 192 \
    --steps 9000 --heldout-per-split 468 --edit-count 234 --gate-every 750 \
    --dataset-export 1000000
