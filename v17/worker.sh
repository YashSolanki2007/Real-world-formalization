#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$V17_ROOT/.sliding-force-runtime/python:$PWD"
python=/gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python
if [[ $V17_ACTION == prepare ]]; then
    opts=()
    if [[ $V17_NAME == *-pilot ]]; then opts+=(--pilot); fi
    "$python" -B -u -m v17.data --out data --base base "${opts[@]}"
    "$python" -B -u -m v17.teacher --qwen "$V17_ROOT/.v16-qwen-3b" --data data --out teacher
    exit 0
fi
read -r model seed steps fraction width strategy extra < <(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" tasks.tsv)
"$python" -B -u -m v17.train --data data --teacher teacher --out artifacts \
    --model "$model" --seed "$seed" --steps "$steps" --fraction "$fraction" --width "$width" --strategy "$strategy" $extra
