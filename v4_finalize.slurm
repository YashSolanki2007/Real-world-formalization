#!/usr/bin/env bash
#SBATCH --job-name=v4-artifacts
#SBATCH --account=mathai
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=results/formal_locomotion_v4/artifacts-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./v4_runtime.sh
export PYTHONFAULTHANDLER=1
ulimit -c 0
"$V4_PYTHON" -B -m unittest discover -s tests -p 'test_v4.py' -v > "$V4_OUTPUT/unit_tests.log" 2>&1 || { cat "$V4_OUTPUT/unit_tests.log"; exit 1; }
sacct -n -X -P -j 574946,574952,574953,574962,574965,574975,574976,574977,574993,${V4_TRAINING_JOB:?},${V4_EVAL_JOB:?},$SLURM_JOB_ID \
  --format=JobID,JobName,State,Elapsed,ElapsedRaw,AllocCPUS,AllocTRES,Start,End,ExitCode --delimiter=$'\t' > "$V4_OUTPUT/slurm_accounting.tsv"
export PYTHONPATH="$PWD"
ds=/gpfs/software/miniforge3/25.3.1-3/envs/datascience/bin/python
"$ds" -B -u -m formal_world_model.v4.report "$V4_OUTPUT"
"$ds" -B -u -m formal_world_model.v4.wandb "$V4_OUTPUT"
"$ds" -B -u -m formal_world_model.v4.report "$V4_OUTPUT"
"$ds" -B -u -m formal_world_model.v4.verify "$V4_OUTPUT"
