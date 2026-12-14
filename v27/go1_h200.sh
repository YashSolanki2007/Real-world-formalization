#!/usr/bin/env bash
#SBATCH --job-name=v27-go1-choice
#SBATCH --account=mathai
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=30G
#SBATCH --time=00:07:00
set -euo pipefail
root="${V27_ROOT:?Set the Hyak artifacts root}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$root/.sliding-force-runtime/python:$PWD"
python_bin=/gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python
pin=$("$python_bin" -B -c 'import json;print(json.load(open("v27/models.json"))["3B"])')
"$python_bin" -B -u -m v27.infer --weights "$root/.v16-qwen-3b" --pin "$pin" \
    --source inputs/go1-option-requests.json --out results/go1-option-inference.json --max-tokens 55
