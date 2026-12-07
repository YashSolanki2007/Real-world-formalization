#!/usr/bin/env bash
#SBATCH --job-name=formal-v3-artifacts
#SBATCH --account=mathai
#SBATCH --partition=gpu-h200
#SBATCH --qos=debug
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=18G
#SBATCH --time=00:25:00
#SBATCH --output=results/formal_conditioning_v3/artifacts-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
folder="$1"
runtime="$PWD/$folder/.runtime"
mkdir -p "$runtime"/{tmp,cache,config,data}
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$runtime/tmp" XDG_CACHE_HOME="$runtime/cache" XDG_CONFIG_HOME="$runtime/config" XDG_DATA_HOME="$runtime/data"
export MPLCONFIGDIR="$XDG_CONFIG_HOME/matplotlib"
export V3_TEST_CHECKPOINT="$(find "$folder" -maxdepth 1 -name 'checkpoint-primary-D-100-*-1741-20000.pt' -print -quit)"
pt=/gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python
ds=/gpfs/software/miniforge3/25.3.1-3/envs/datascience/bin/python
for name in architecture.md formal_language_spec.md training_procedure.md information_access_audit.md; do
    if [[ ! -f "$folder/$name" ]]; then cp "results/formal_conditioning_v3/$name" "$folder/$name"; fi
done
"$pt" -B -m unittest discover -s tests -p 'test_v3.py' -v
"$ds" -B -m formal_world_model.v3.report "$folder"
"$ds" -B -m formal_world_model.v3.viz "$folder"
"$ds" -B -u -m formal_world_model.v3.wandb "$folder"
"$ds" -B -m formal_world_model.v3.report "$folder"
"$ds" -B -m formal_world_model.v3.verify "$folder"
