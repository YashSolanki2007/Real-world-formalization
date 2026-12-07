#!/usr/bin/env bash
#SBATCH --job-name=neural-symbolic
#SBATCH --account=mathai
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/dev/null
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
runtime="$PWD/results/neural_symbolic_ablation/.runtime"
mkdir -p "$runtime"/{tmp,config,cache,data}
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$runtime/tmp" XDG_CONFIG_HOME="$runtime/config" XDG_CACHE_HOME="$runtime/cache" XDG_DATA_HOME="$runtime/data"
export MPLCONFIGDIR="$XDG_CONFIG_HOME/matplotlib" TORCH_HOME="$XDG_CACHE_HOME/torch"
model_python=/gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python
"$model_python" -B -u -m formal_world_model.followup --workers "$SLURM_CPUS_PER_TASK" "$@"
