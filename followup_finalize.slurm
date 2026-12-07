#!/usr/bin/env bash
#SBATCH --job-name=ablation-artifacts
#SBATCH --account=mathai
#SBATCH --partition=gpu-h200
#SBATCH --qos=debug
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:12:00
#SBATCH --output=/dev/null
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
folder="$1"
runtime="$PWD/$folder/.runtime"
mkdir -p "$runtime"/{tmp,cache,config,data}
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$runtime/tmp" XDG_CONFIG_HOME="$runtime/config" XDG_CACHE_HOME="$runtime/cache" XDG_DATA_HOME="$runtime/data"
export MPLCONFIGDIR="$XDG_CONFIG_HOME/matplotlib"
model_python=/gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python
plot_python=/gpfs/software/miniforge3/25.3.1-3/envs/datascience/bin/python
if [[ ! -f "$folder/symbolic_information_audit.md" ]]; then
    cp results/neural_symbolic_ablation/symbolic_information_audit.md "$folder/symbolic_information_audit.md"
fi
"$model_python" -B -m formal_world_model.followup_examples "$folder" --workers "$SLURM_CPUS_PER_TASK"
"$plot_python" -B -m formal_world_model.followup_report "$folder"
"$plot_python" -B -m formal_world_model.followup_viz "$folder"
"$plot_python" -B -u -m formal_world_model.followup_wandb "$folder"
"$plot_python" -B -m formal_world_model.followup_report "$folder"
