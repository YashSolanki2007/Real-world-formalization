#!/usr/bin/env bash
# The login filesystem is only used for small, authorized study source and inputs.
# Slurm's stdout is a verified artifact stream, collected into local results.
set -euo pipefail
root="/gpfs/projects/mathai/permuformer2/yash_data/real-wrld-f"
remote="yash2007@tillicum.hyak.uw.edu"
local_out="$1"
label="$2"
shift 2
socket="$PWD/.v5-ssh"
local_cmd=(ssh -o BatchMode=yes -S "$socket")
teacher_local="results/semantic_blueprint_v5/qwen_examples.jsonl"
mkdir -p "$local_out"
rsync -rt --exclude '__pycache__/' -e "ssh -o BatchMode=yes -S $socket" v5 "$remote:$root/v5_study/"
python3 -B -c 'import json,sys; [print(l.rstrip()) for l in sys.stdin if json.loads(l).get("verified")]' < "$teacher_local" |
    "${local_cmd[@]}" "$remote" "cd '$root' && cat > 'v5_study/$label-qwen.jsonl'"
qos=normal
duration=02:30:00
if [[ "$label" == pilot ]]; then
    qos=debug
    duration=00:25:00
fi
escaped=$(printf ' %q' "$@")
"${local_cmd[@]}" "$remote" "cd '$root' && env PYTHONPATH='$root/v5_study' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 srun --job-name=v5-$label --account=mathai --partition=gpu-h200 --qos=$qos --gres=gpu:h200:1 --cpus-per-task=8 --mem=35G --time=$duration /gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python -B -u -m v5.train --stream --teacher '$root/v5_study/$label-qwen.jsonl' $escaped" |
    PYTHONDONTWRITEBYTECODE=1 python3 -u -m v5.artifacts "$local_out"
