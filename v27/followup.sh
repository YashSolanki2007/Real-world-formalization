#!/usr/bin/env bash
#SBATCH --job-name=v27-command-interface
#SBATCH --account=mathai
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=42G
#SBATCH --time=00:12:00
set -euo pipefail
root="${V27_ROOT:?Set the Hyak artifacts root}"
local_python="$root/v24-go1-i3TifW/env/bin/python"
torch_python=/gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for size in "$@"; do
    model="$PWD/models/$size"
    [[ "$size" != 3B ]] || model="$root/.v16-qwen-3b"
    pin=$("$local_python" -B -c 'import json,sys;print(json.load(open("v27/models.json"))[sys.argv[1]])' "$size")
    PYTHONPATH="$root/.sliding-force-runtime/python:$PWD" "$torch_python" -B -u -m v27.infer \
        --source inputs/followup-requests.json --weights "$model" --pin "$pin" --out "results/$size-followup.json"
    "$local_python" -B -m v27.followup score --data inputs/followup-cases.json --motor inputs/nominal.npz \
        --metadata inputs/followup-options.json --answers "results/$size-followup.json" \
        --out "results/$size-followup-scores.json" --size "$size"
done
