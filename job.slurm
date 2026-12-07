#!/usr/bin/env bash
#SBATCH --job-name=formal-world-model
#SBATCH --account=mathai
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:50:00
#SBATCH --output=results/slurm-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
project_dir="$PWD"
mkdir -p results .runtime/{tmp,cache,config,data}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$project_dir/.runtime/tmp"
export XDG_CACHE_HOME="$project_dir/.runtime/cache" XDG_CONFIG_HOME="$project_dir/.runtime/config" XDG_DATA_HOME="$project_dir/.runtime/data"
export WANDB_CACHE_DIR="$XDG_CACHE_HOME" WANDB_CONFIG_DIR="$XDG_CONFIG_HOME" WANDB_DATA_DIR="$XDG_DATA_HOME"
export TORCH_HOME="$XDG_CACHE_HOME/torch" MPLCONFIGDIR="$XDG_CONFIG_HOME/matplotlib"
if [[ -d "$project_dir/.runtime/python" ]]; then
    export PYTHONPATH="$project_dir/.runtime/python${PYTHONPATH:+:$PYTHONPATH}"
fi
python_bin="${FWM_PYTHON:-/gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python}"
"$python_bin" -B -m unittest discover -s tests -v
"$python_bin" -B -u -m formal_world_model.run_experiments --workers "${SLURM_CPUS_PER_TASK:-1}" "$@"
