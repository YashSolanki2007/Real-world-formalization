#!/usr/bin/env bash
#SBATCH --job-name=v4-evaluate
#SBATCH --account=mathai
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:30:00
#SBATCH --output=results/formal_locomotion_v4/evaluate-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./v4_runtime.sh
"$V4_PYTHON" -B -u -m formal_world_model.v4.evaluate "$V4_OUTPUT" "$@"
