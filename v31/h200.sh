#!/usr/bin/env bash
#SBATCH --job-name=v31-adapt
#SBATCH --account=mathai
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=00:12:00
#SBATCH --output=results/v31_h200/slurm-%j.log
set -euo pipefail
cache=$(mktemp -d "/tmp/v31-${SLURM_JOB_ID}-XXXXXX")
trap 'rm -rf -- "$cache"' EXIT
export APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_TRANSFORMERS_OFFLINE=1 APPTAINERENV_VLLM_NO_USAGE_STATS=1 APPTAINERENV_DO_NOT_TRACK=1
export APPTAINERENV_VLLM_CACHE_ROOT=/vllm_cache/llm APPTAINERENV_XDG_CACHE_HOME=/vllm_cache/xdg APPTAINERENV_VLLM_WORKER_MULTIPROC_METHOD=spawn
apptainer exec --cleanenv --nv -B "$cache:/vllm_cache" -B "$PWD:/study" -B /gpfs/models:/gpfs/models:ro --pwd /study /gpfs/containers/vllm/vllm-0.28.0-cu129.sif python3 -B -u -m v31.generate "$@"
