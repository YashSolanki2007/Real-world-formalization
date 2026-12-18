#!/usr/bin/env bash
#SBATCH --job-name=v29-library
#SBATCH --account=mathai
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=42G
#SBATCH --time=00:20:00
#SBATCH --output=results/slurm-%j.log
set -euo pipefail
root="$(cd ../.. && pwd)"
torch_python=/gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python
cpu_python="$PWD/../env/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,power.draw --format=csv -l 5 > "results/gpu-${SLURM_JOB_ID}.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
sample() {
  local model="../v27-study/models/$1"
  if [[ "$1" == 3B ]]; then model="$root/.v16-qwen-3b"; fi
  pin=$("$cpu_python" -B -c 'import json,sys; print(json.load(open("v27/models.json"))[sys.argv[1]])' "$1")
  PYTHONPATH="$root/.sliding-force-runtime/python:$PWD" "$torch_python" -B -u -m v27.infer --weights "$model" --pin "$pin" --source "inputs/$2.json" --out "results/$3.json" --batch 72 --max-tokens 14
}
sample 3B base 3B
"$cpu_python" -B -m v29.requests teacher
sample 7B teacher teacher
sample 7B base 7B
sample 3B memory memory
sample 0.5B base 0.5B
sample 1.5B base 1.5B
