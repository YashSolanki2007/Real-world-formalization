#!/usr/bin/env bash
#SBATCH --job-name=v24-go1
#SBATCH --account=mathai
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=30G
#SBATCH --time=00:35:00
set -euo pipefail
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/playground${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=offline
export JAX_COMPILATION_CACHE_DIR="$PWD/jax-cache"
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
v24_out=$1
shift
mkdir -p "$v24_out"
env/bin/python -B -c 'import jax; print("JAX devices:", jax.devices()); assert jax.default_backend() == "gpu"'
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,power.draw --format=csv -l 2 > "$v24_out/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
env/bin/python -B -u -m v24.train --require-gpu --wandb --out "$v24_out" "$@"
