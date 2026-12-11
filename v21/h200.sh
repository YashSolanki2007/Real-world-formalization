#!/usr/bin/env bash
#SBATCH --job-name=v21-blueprint
#SBATCH --account=mathai
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=20G
#SBATCH --time=00:30:00
set -euo pipefail

out=${1:-results/v21}
stage=${2:-skills}
python_bin=${V21_PYTHON:-python3}
mkdir -p "$out"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ -n ${V21_DEPS:-} ]]; then export PYTHONPATH="$V21_DEPS${PYTHONPATH:+:$PYTHONPATH}"; fi
"$python_bin" -B -m pytest -q -p no:cacheprovider tests/test_v21.py
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv -l 1 > "$out/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
if [[ "$stage" == baselines ]]; then
  "$python_bin" -B -u -m v21.baselines --out "$out" --device cuda --resume --wandb offline \
    --steps "${V21_STEPS:-1800}" --count 80
else
  "$python_bin" -B -u -m v21.train --out "$out" --device cuda --amp --resume --wandb offline \
    --steps "${V21_STEPS:-3400}" --batch 1024
fi
