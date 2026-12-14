#!/usr/bin/env bash
#SBATCH --job-name=v27-physics-ir
#SBATCH --account=mathai
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=42G
#SBATCH --time=00:28:00
set -euo pipefail
root="${V27_ROOT:?Set the Hyak artifacts root}"
source="$root/.sliding-force-runtime/python"
torch_python=/gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python
local_python="$root/v24-go1-i3TifW/env/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p results
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,power.draw --format=csv -l 5 > "results/gpu-${SLURM_JOB_ID}.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
for size in "$@"; do
    pin=$("$local_python" -B -c 'import json,sys;print(json.load(open("v27/models.json"))[sys.argv[1]])' "$size")
    model="$PWD/models/$size"
    [[ "$size" != 3B ]] || model="$root/.v16-qwen-3b"
    PYTHONPATH="$source:$PWD" "$torch_python" -B -u -m v27.infer --weights "$model" --pin "$pin" \
        --source inputs/initial.json --out "results/$size-first.json"
    "$local_python" -B -m v27.study second --data inputs/cases.json --answers "results/$size-first.json" \
        --out "results/$size-post-requests.json"
    PYTHONPATH="$source:$PWD" "$torch_python" -B -u -m v27.infer --weights "$model" --pin "$pin" \
        --source "results/$size-post-requests.json" --out "results/$size-post.json"
    "$local_python" -B -m v27.study score --data inputs/cases.json --motor inputs/nominal.npz \
        --answers "results/$size-first.json" --post "results/$size-post.json" --size "$size" --out "results/$size-scores.json"
done
