#!/usr/bin/env bash
# Stream a deterministic source snapshot and binary artifacts through Slurm.
set -euo pipefail
root="/gpfs/projects/mathai/permuformer2/yash_data/real-wrld-f"
remote="yash2007@tillicum.hyak.uw.edu"
socket="$PWD/.v51-ssh"
output=$1 label=$2 module=$3
shift 3
mkdir -p "$output"
duration=02:00:00
qos=normal
if [[ "$label" == audit || "$label" == pilot* ]]; then
    duration=00:25:00
    qos=debug
fi
if [[ "$label" == qwen || "$label" == qwen-timing ]]; then
    duration=00:25:00
fi
bootstrap=$(cat <<'PY'
import ctypes
import os
import runpy
import sys
stream = sys.stdin.buffer
src = stream.read(int(stream.readline()))
libc = ctypes.CDLL(None, use_errno=True)
fd = libc.memfd_create(b"v51-project-source", 0)
if fd < 0:
    raise OSError(ctypes.get_errno(), "Unable to allocate source buffer")
with os.fdopen(fd, "wb", closefd=False) as zip_file:
    zip_file.write(src)
sys.path.insert(0, "/proc/self/fd/" + str(fd))
entry = sys.argv.pop(1)
runpy.run_module(entry, run_name="__main__")
PY
)
encoded=$(printf '%q %q' "$bootstrap" "$module")
escaped=$(printf ' %q' "$@")
python3 -B -c 'from pathlib import Path; from io import BytesIO; import os,sys,zipfile; buf=BytesIO(); archive=zipfile.ZipFile(buf,"w",compression=zipfile.ZIP_DEFLATED); [archive.write(p,str(p)) for d in ("v5","v51") for p in Path(d).glob("*.py")]; archive.close(); body=buf.getvalue(); fd=sys.stdout.buffer; fd.write(str(len(body)).encode()+b"\n"+body); addon=os.getenv("V51_INPUT_FILE"); fd.write(Path(addon).read_bytes()) if addon else None' |
ssh -o BatchMode=yes -S "$socket" "$remote" "cd '$root' && env PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 srun --job-name=v51-$label --account=mathai --partition=gpu-h200 --qos=$qos --gres=gpu:h200:1 --cpus-per-task=8 --mem=48G --time=$duration /gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python -B -u -c $encoded $escaped" |
PYTHONDONTWRITEBYTECODE=1 python3 -B -m v5.artifacts "$output"
