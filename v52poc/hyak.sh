#!/usr/bin/env bash
set -euo pipefail
root="/gpfs/projects/mathai/permuformer2/yash_data/real-wrld-f"
remote="yash2007@tillicum.hyak.uw.edu"
socket="$PWD/.v52-ssh"
output=$1 label=$2
shift 2
mkdir -p "$output"
duration=01:00:00
if [[ "$label" == pilot ]]; then duration=00:22:00; fi
bootstrap=$(cat <<'PY'
import ctypes
import os
import runpy
import sys
source=sys.stdin.buffer.read(int(sys.stdin.buffer.readline()))
fd=ctypes.CDLL(None,use_errno=True).memfd_create(b"poc-source",0)
if fd<0: raise OSError(ctypes.get_errno(),"Source buffer")
with os.fdopen(fd,"wb",closefd=False) as f: f.write(source)
sys.path.insert(0,"/proc/self/fd/"+str(fd))
runpy.run_module(os.getenv("V52POC_MODULE","v52poc.train"),run_name="__main__")
PY
)
encoded=$(printf '%q' "$bootstrap")
escaped=$(printf ' %q' "$@")
python3 -B - <<'PY' |
from io import BytesIO
from pathlib import Path
import os
import sys
import zipfile
buf=BytesIO()
with zipfile.ZipFile(buf,"w",compression=zipfile.ZIP_DEFLATED) as z:
    for root in (Path("v5"),Path("v52poc")):
        for p in (*root.glob("*.py"),*root.glob("*.cpp")): z.write(p,str(p))
def send(raw):
    sys.stdout.buffer.write(str(len(raw)).encode()+b"\n")
    sys.stdout.buffer.write(raw)
send(buf.getvalue())
for name in ("train","validation"):
    send(Path(f"results/semantic_blueprint_v5/datasets/{name}.npz").read_bytes())
extra=os.getenv("V52POC_CHECKPOINT")
if extra: send(Path(extra).read_bytes())
PY
ssh -o BatchMode=yes -S "$socket" "$remote" "cd '$root' && umask 077 && env V52POC_MODULE="${V52POC_MODULE:-v52poc.train}" V52POC_BUILD='$root/.v52-poc-build' PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 srun --job-name=v52poc-$label --account=mathai --partition=gpu-h200 --qos=normal --gres=gpu:h200:1 --cpus-per-task=8 --mem=36G --time=$duration /gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python -B -u -c $encoded $escaped" |
PYTHONDONTWRITEBYTECODE=1 python3 -B -m v5.artifacts "$output"
