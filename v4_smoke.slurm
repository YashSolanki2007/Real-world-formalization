#!/usr/bin/env bash
#SBATCH --job-name=v4-smoke
#SBATCH --account=mathai
#SBATCH --partition=gpu-h200
#SBATCH --qos=debug
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=15G
#SBATCH --time=00:15:00
#SBATCH --output=results/formal_locomotion_v4/smoke-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./v4_runtime.sh
mkdir -p "$V4_OUTPUT/smoke"
cp "$V4_OUTPUT"/{teacher.json,formal_program_examples.json,environment.json} "$V4_OUTPUT/smoke/"
"$V4_PYTHON" -B -u -m formal_world_model.v4.train "$V4_OUTPUT/smoke" --smoke --workers "$SLURM_CPUS_PER_TASK"
