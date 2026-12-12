#!/usr/bin/env bash
#SBATCH --job-name=v25-physics
#SBATCH --account=mathai
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:24:00
set -euo pipefail
runtime="${V25_RUNTIME:?Path to the pinned V24 environment and Playground checkout}"
export PYTHONPATH="$runtime/playground${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export JAX_COMPILATION_CACHE_DIR="$PWD/jax-cache"
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
mkdir -p models
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,power.draw --format=csv -l 2 > models/gpu.csv &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
python_bin="$runtime/env/bin/python"
"$python_bin" -B -m pytest -q -p no:cacheprovider tests/test_v25.py
run() {
    local seed="$1" regime="$2" width="$3" steps="$4"
    shift 4
    "$python_bin" -B -u -m v25.train --require-gpu --data "data/$seed.npz" --seed "$seed" \
      --out "models/$regime-$width-$seed" --regime "$regime" --width "$width" --updates "$steps" --resume --wandb "$@"
}
for seed in 17 29 43; do run "$seed" mixed 36 1000; done
for seed in 17 29 43; do run "$seed" flat 36 850 --modes E G B; done
for width in 16 76; do run 17 mixed "$width" 850 --modes E G; done
"$python_bin" -B -u -m v25.gpu_sim --out models/mjx-warp.json
