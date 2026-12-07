#!/usr/bin/env bash
#SBATCH --job-name=uncertain-v2
#SBATCH --account=mathai
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=02:00:00
#SBATCH --output=results/uncertain_dynamics_v2/slurm-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
runtime="$PWD/results/uncertain_dynamics_v2/.runtime"
mkdir -p "$runtime"/{tmp,cache,config,data}
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$runtime/tmp" XDG_CONFIG_HOME="$runtime/config" XDG_CACHE_HOME="$runtime/cache" XDG_DATA_HOME="$runtime/data"
export MPLCONFIGDIR="$XDG_CONFIG_HOME/matplotlib" TORCH_HOME="$XDG_CACHE_HOME/torch"
export WANDB_CACHE_DIR="$XDG_CACHE_HOME" WANDB_CONFIG_DIR="$XDG_CONFIG_HOME" WANDB_DATA_DIR="$XDG_DATA_HOME"
py=/gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python
"$py" -B -u -m formal_world_model.v2_train --workers "$SLURM_CPUS_PER_TASK" "$@"
