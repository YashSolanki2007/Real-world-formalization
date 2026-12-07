#!/usr/bin/env bash
#SBATCH --job-name=formal-v3-train
#SBATCH --account=mathai
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=72G
#SBATCH --time=01:40:00
#SBATCH --output=results/formal_conditioning_v3/train-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
runtime="$PWD/results/formal_conditioning_v3/.runtime"
mkdir -p "$runtime"/{tmp,cache,config,data}
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$runtime/tmp" XDG_CACHE_HOME="$runtime/cache" XDG_CONFIG_HOME="$runtime/config" XDG_DATA_HOME="$runtime/data"
export TORCH_HOME="$XDG_CACHE_HOME/torch" MPLCONFIGDIR="$XDG_CONFIG_HOME/matplotlib"
py=/gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python
"$py" -B -u -m formal_world_model.v3.runner --workers "$SLURM_CPUS_PER_TASK" "$@"
