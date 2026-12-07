#!/usr/bin/env bash
set -euo pipefail
out=$1 label=$2
shift 2
root="/gpfs/projects/mathai/permuformer2/yash_data/real-wrld-f"
remote="yash2007@tillicum.hyak.uw.edu"
socket="$PWD/.v6-ssh"
mkdir -p "$out"
bootstrap=$(cat <<'PY'
import ctypes,os,runpy,sys
stream=sys.stdin.buffer
archive=stream.read(int(stream.readline()))
fd=ctypes.CDLL(None,use_errno=True).memfd_create(b"v6-source",0)
if fd<0: raise OSError(ctypes.get_errno(),"memfd")
with os.fdopen(fd,"wb",closefd=False) as f: f.write(archive)
sys.path.insert(0,"/proc/self/fd/"+str(fd))
runpy.run_module(os.getenv("V6_MODULE","v6.train"),run_name="__main__")
PY
)
encoded=$(printf "%q" "$bootstrap")
args=$(printf ' %q' "$@")
wire="${V6_DATA:-$out/datasets}"
python3 -B -c 'from io import BytesIO
from pathlib import Path
import os,sys,zipfile
buf=BytesIO()
with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
    for key in ("v5","v52","v6","v7","v8"):
        for p in (*Path(key).glob("*.py"),*Path(key).glob("*.cpp")): z.write(p,str(p))
def send(b):
    sys.stdout.buffer.write(str(len(b)).encode()+b"\n")
    sys.stdout.buffer.write(b)
send(buf.getvalue())
for k in ("train","validation"): send((Path(sys.argv[1])/(k+".npz")).read_bytes())
extra=os.getenv("V6_CHECKPOINT")
if extra: send(Path(extra).read_bytes())' "$wire" |
ssh -o BatchMode=yes -S "$socket" "$remote" "cd '$root' && env V6_MODULE='${V6_MODULE:-v6.train}' V52_BUILD='$root/.v6-native-build' PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 srun --job-name=v6-$label --account=mathai --partition=gpu-h200 --qos=normal --exclude=g004 --gres=gpu:h200:1 --cpus-per-task=8 --mem=38G --time=${V6_TIME:-01:15:00} /gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python -B -u -c $encoded $args" |
PYTHONDONTWRITEBYTECODE=1 python3 -B -m v5.artifacts "$out"
