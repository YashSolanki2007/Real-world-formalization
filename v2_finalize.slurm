#!/usr/bin/env bash
#SBATCH --job-name=v2-artifacts
#SBATCH --account=mathai
#SBATCH --partition=gpu-h200
#SBATCH --qos=debug
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=results/uncertain_dynamics_v2/artifacts-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
folder="$1"
runtime="$PWD/$folder/.runtime"
mkdir -p "$runtime"/{tmp,cache,config,data}
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$runtime/tmp" XDG_CONFIG_HOME="$runtime/config" XDG_CACHE_HOME="$runtime/cache" XDG_DATA_HOME="$runtime/data"
export MPLCONFIGDIR="$XDG_CONFIG_HOME/matplotlib"
export FWM_V2_CHECKPOINT="$folder/checkpoint-final-1741.pt"
model_python=/gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python
plot_python=/gpfs/software/miniforge3/25.3.1-3/envs/datascience/bin/python
if [[ ! -f "$folder/information_access_audit.md" ]]; then
    cp results/uncertain_dynamics_v2/information_access_audit.md "$folder/information_access_audit.md"
fi
"$model_python" -B -m unittest discover -s tests -p 'test_v2.py' -v
"$plot_python" -B -m formal_world_model.v2_report "$folder"
"$plot_python" -B -m formal_world_model.v2_viz "$folder"
"$plot_python" -B -u -m formal_world_model.v2_wandb "$folder"
"$plot_python" -B -m formal_world_model.v2_report "$folder"
