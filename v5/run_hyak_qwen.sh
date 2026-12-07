#!/usr/bin/env bash
# Run the pinned 7B teacher with source, questions and artifacts streamed.
set -euo pipefail
base="/gpfs/projects/mathai/permuformer2/yash_data/real-wrld-f"
remote="yash2007@tillicum.hyak.uw.edu"
socket="$PWD/.v5-ssh"
dir="$1"
count="${2:-15000}"
batch="${3:-64}"
worker=$(cat <<'PY'
from io import BytesIO
import sys
fd = sys.stdin.buffer
source_bytes = int(fd.readline())
namespace = {"__name__": "worker", "__package__": "v5"}
exec(compile(fd.read(source_bytes), "<v5-qwen-source>", "exec"), namespace)
namespace["annotate"](BytesIO(fd.read()), int(sys.argv[1]), int(sys.argv[2]))
PY
)
encoded=$(printf '%q %q %q' "$worker" "$batch" "$count")
python3 -B -c 'from pathlib import Path; import sys; source=Path("v5/qwen_batch.py").read_bytes(); sys.stdout.buffer.write(str(len(source)).encode()+b"\n"+source+Path(sys.argv[1]).read_bytes())' "$dir/questions.npz" |
ssh -o BatchMode=yes -S "$socket" "$remote" "cd '$base' && env PYTHONPATH='$base/v5_study' PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 srun --job-name=v5-qwen7b --account=mathai --partition=gpu-h200 --qos=normal --gres=gpu:h200:1 --cpus-per-task=4 --mem=40G --time=01:00:00 /gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python -B -u -c $encoded" |
PYTHONDONTWRITEBYTECODE=1 python3 -B -m v5.artifacts "$dir"
