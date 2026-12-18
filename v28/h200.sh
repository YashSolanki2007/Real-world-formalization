#!/usr/bin/env bash
#SBATCH --job-name=v28-typed
#SBATCH --account=mathai
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=7
#SBATCH --mem=42G
#SBATCH --time=00:45:00
set -euo pipefail
root="${V28_ROOT:?Set the experiment storage root}"
study="${1:?Study name}"
methodset="${2:?Comma-separated methods}"
motor_path="${V28_MOTOR:-inputs/motors.npz}"
shift 2
IFS=, read -r -a methods <<< "$methodset"
torch_python=/gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python
cpu_python="$root/v24-go1-i3TifW/env/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,power.draw --format=csv -l 4 > "results/gpu-${SLURM_JOB_ID}.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
run() {
    PYTHONPATH="$PWD/deps:$root/.sliding-force-runtime/python:$PWD" "$torch_python" -B -u -m v28.infer \
        --weights "$model" --pin "$pin" --source "$1" --out "$2"
}
for size in "$@"; do
    model="$root/v24-go1-i3TifW/v27-study/models/$size"
    [[ "$size" != 3B ]] || model="$root/.v16-qwen-3b"
    pin=$("$cpu_python" -B -c 'import json,sys;print(json.load(open("v27/models.json"))[sys.argv[1]])' "$size")
    key="results/$study-$size"
    run "inputs/$study-first-requests.json" "$key-first.json"
    "$cpu_python" -B -m v28.study revise --data "inputs/$study-cases.json" --motor "$motor_path" \
        --first "$key-first.json" --out "$key-post-requests.json" --review "$key-reviews.json" --methods "${methods[@]}"
    run "$key-post-requests.json" "$key-post.json"
    V28_RECEIPT="$key-first.json" "$cpu_python" -B - <<'PY'
import json
import os
from pathlib import Path
import wandb
p=Path(os.environ["V28_RECEIPT"])
x=json.loads(p.read_text())
with wandb.init(project="real-world-formalization-v28",mode="offline",dir=str(p.parent.resolve()),config=x["config"]) as r:
    r.log({"requests":len(x["answers"]), "gpu_bytes":x["config"]["gpu_peak_bytes"]})
PY
done
