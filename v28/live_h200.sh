#!/usr/bin/env bash
#SBATCH --job-name=v28-live
#SBATCH --account=mathai
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=00:10:00
set -euo pipefail
root="${V28_ROOT:?Set Hyak storage root}"
cpu_python="$root/v24-go1-i3TifW/env/bin/python"
torch_python=/gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
pin=$("$cpu_python" -B -c 'import json;print(json.load(open("v27/models.json"))["3B"])')
run() {
    PYTHONPATH="$PWD/deps:$root/.sliding-force-runtime/python:$PWD" "$torch_python" -B -u -m v28.infer \
        --weights "$root/.v16-qwen-3b" --pin "$pin" --source "results/live-$1-requests.json" --out "results/live-$1-inference.json"
}
"$cpu_python" -B -m v28.live prepare --out results --motor inputs/motors.npz
run stage1
"$cpu_python" -B -m v28.live stage2 --out results --motor inputs/motors.npz
run stage2
"$cpu_python" -B -m v28.live finish --out results --motor inputs/motors.npz
