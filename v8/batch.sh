#!/usr/bin/env bash
# Submit into a unique directory inside the authorized GPFS project.
set -euo pipefail
out="${1:-results/executable_procedural_blueprints_v8}"
seeds="${2:-2647,3571}"
minutes="${3:-45}"
[[ "$seeds" =~ ^(1741|2647|3571)(,(1741|2647|3571))*$ ]]
[[ "$minutes" =~ ^[0-9]+$ ]] && (( minutes>=1 && minutes<=60 ))
bash v8/hyak.sh "$out" --prepare-only
root=/gpfs/projects/mathai/permuformer2/yash_data/real-wrld-f
remote=yash2007@tillicum.hyak.uw.edu
ssh_args=(-o BatchMode=yes -S "$PWD/.v6-ssh" "$remote")
dir=".v8-batch-$(date -u +%Y%m%dT%H%M%SZ)-$$"
data=results/active_blueprint_manipulation_v6/main_data/datasets
COPYFILE_DISABLE=1 tar --no-xattrs -czf - v5/*.py v6/*.py v7/*.py v8/*.py v52/*.py v52/contact.cpp -C "$data" train.npz validation.npz |
    /usr/bin/ssh "${ssh_args[@]}" "cd '$root' && mkdir '$dir' && cd '$dir' && tar -xzf -"
job=$(/usr/bin/ssh "${ssh_args[@]}" "cd '$root/$dir' && sbatch --parsable --job-name=v8-motor --account=mathai --partition=gpu-h200 --qos=normal --exclude=g004 --gres=gpu:h200:1 --cpus-per-task=8 --mem=38G --time=$minutes --output=slurm-%j.log --export=ALL,V8_SEEDS=${seeds//,/:}" <<'BATCH'
#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR="$PWD"
/gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python -B -u -m v8.train --output artifacts --data . --label v8-resume \
    --arches M --width 132 --seeds "${V8_SEEDS//:/,}" --steps 10000 --batch 384 --every 1250
BATCH
)
[[ "$job" =~ ^[0-9]+$ ]]
printf '%s\t%s\n' "$job" "$dir" > "$out/recovery_job.tsv"
printf '%s\t%s\n' "$job" "$dir" >> "$out/durable_jobs.tsv"
printf 'Submitted %s in %s\n' "$job" "$dir"
