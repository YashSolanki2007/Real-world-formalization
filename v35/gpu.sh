#!/usr/bin/env bash
#SBATCH --account=mathai
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:15:00
#SBATCH --output=results/v35/slurm-%j.log
set -eu
ulimit -c 0
export PYTHONFAULTHANDLER=1
export V34_HOME=${V34_HOME:-/gpfs/scrubbed/yash2007/v34-runtime}
export LIBERO_CONFIG_PATH="$V34_HOME/libero" NUMBA_CACHE_DIR="$V34_HOME/numba" MPLCONFIGDIR="$V34_HOME/mpl"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export __GL_THREADED_OPTIMIZATIONS=0 __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export PYTHONHASHSEED=34
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ "$1" = pi05 ]; then export PYTHONPATH="$V34_HOME/pi_transformers/src:${PYTHONPATH:-}"; fi
for attempt in 1 2 3 4; do
  "$V34_HOME/env/bin/python" -u -B -m "v35.eval" "$1" "$SLURM_ARRAY_TASK_ID" && exit 0
  echo "Attempt $attempt interrupted, rechecking camera before resuming"
done
exit 1
