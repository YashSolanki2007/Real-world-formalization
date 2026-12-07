#!/usr/bin/env bash
# Train E with the same remote source as the core fit, using a memory-only teacher input.
set -euo pipefail
base="/gpfs/projects/mathai/permuformer2/yash_data/real-wrld-f"
remote="yash2007@tillicum.hyak.uw.edu"
socket="$PWD/.v5-ssh"
dest="$1"
verified="$2"
count="$3"
worker=$(cat <<'PY'
import ctypes
import os
import sys
from v5.train import main
libc = ctypes.CDLL(None, use_errno=True)
fd = libc.memfd_create(b"v5-verified-qwen-labels", 0)
if fd < 0:
    raise OSError(ctypes.get_errno(), "Unable to allocate memory-backed teacher input")
with os.fdopen(fd, "wb", closefd=False) as output:
    output.write(sys.stdin.buffer.read())
os.lseek(fd, 0, os.SEEK_SET)
sys.argv.extend(["--teacher", "/proc/self/fd/" + str(fd)])
main()
PY
)
encoded=$(printf '%q' "$worker")
flags=(--stream --study full --architectures E --seeds 1741,2647,3571 --width 160 --layers 4 --epochs 20
       --updates 160 --batch 176 --semantic-batch 160 --semantic-steps 5000 --semantic-examples 250000
       --trajectories 12000 --test-count 28 --teacher-count "$count" --no-references --skip-dataset-artifacts)
escaped=$(printf ' %q' "${flags[@]}")
python3 -B -c 'import json,sys; from itertools import islice; rows=(line for line in sys.stdin if json.loads(line).get("verified")); sys.stdout.writelines(islice(rows,int(sys.argv[1])))' "$count" < "$verified" |
ssh -o BatchMode=yes -S "$socket" "$remote" "cd '$base' && env PYTHONPATH='$base/v5_study' PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 srun --job-name=v5-E --account=mathai --partition=gpu-h200 --qos=normal --gres=gpu:h200:1 --cpus-per-task=8 --mem=35G --time=02:00:00 /gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python -B -u -c $encoded $escaped" |
PYTHONDONTWRITEBYTECODE=1 python3 -B -m v5.artifacts "$dest"
