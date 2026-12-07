#!/usr/bin/env bash
#SBATCH --job-name=v4-teacher
#SBATCH --account=mathai
#SBATCH --partition=gpu-h200
#SBATCH --qos=debug
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=00:25:00
#SBATCH --output=results/formal_locomotion_v4/teacher-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source v4_runtime.sh
"$V4_PYTHON" -B -u -m formal_world_model.v4.teacher "$V4_OUTPUT" --workers "$SLURM_CPUS_PER_TASK" "$@"
