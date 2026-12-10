#!/usr/bin/env bash
set -euo pipefail
action=${1:?submit, status or collect}
output=results/blueprint_distillation/extras
root=/gpfs/projects/mathai/permuformer2/yash_data/real-wrld-f
host=(ssh -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=yes -S "${WORLD_SSH_SOCKET:-$PWD/.v17-ssh}" yash2007@tillicum.hyak.uw.edu)
if [[ $action == submit ]]; then
    [[ ! -e "$output/job.tsv" ]]
    IFS=$'\t' read -r _ source < results/blueprint_distillation/data-full/job.tsv
    [[ $source =~ ^\.v17-data-full-[0-9TZ-]+$ ]]
    dir=".v17-extras-$(date -u +%Y%m%dT%H%M%SZ)-$$"
    "${host[@]}" "cd '$root' && umask 077 && mkdir '$dir'"
    COPYFILE_DISABLE=1 tar --no-xattrs -czf - v5/__init__.py v5/artifacts.py v15/*.py v16/*.py v17/*.py |
        "${host[@]}" "cd '$root/$dir' && tar -xzf -"
    job=$("${host[@]}" "cd '$root/$dir' && sbatch --parsable --account=mathai --partition=gpu-h200 --qos=normal --gres=gpu:h200:1 --cpus-per-task=4 --mem=23G --time=12 --job-name=v17-extras --output=slurm-%j.log --export=ALL,ROOT=$root,SOURCE=$source" <<'BATCH'
#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$ROOT/.sliding-force-runtime/python:$PWD"
py=/gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python
"$py" -B -u -m v17.teacher_extras --qwen "$ROOT/.v16-qwen-3b" --data "$ROOT/$SOURCE/data" --out artifacts
"$py" -B -u -m v17.train --data "$ROOT/$SOURCE/data" --teacher "$ROOT/$SOURCE/teacher" --out artifacts \
  --model F --strategy joint --steps 1800 --seed 17 --tag aligned-token --token-cache artifacts/token_teacher.npz
BATCH
    )
    job=${job%%;*}
    [[ $job =~ ^[0-9]+$ ]]
    mkdir -p "$output"
    printf '%s\t%s\n' "$job" "$dir" > "$output/job.tsv"
    printf '%s\n' "$job"
    exit 0
fi
IFS=$'\t' read -r job dir < "$output/job.tsv"
[[ $job =~ ^[0-9]+$ && $dir =~ ^\.v17-extras-[0-9TZ-]+$ ]]
acct="sacct -n -X -P -j '$job' --format=JobIDRaw,State,ElapsedRaw,AllocTRES,ExitCode"
case "$action" in
    status) "${host[@]}" "squeue -h -j '$job' -o '%i %T %M %R' 2>/dev/null; $acct" ;;
    log) "${host[@]}" "cd '$root/$dir' && tail -n 12 'slurm-$job.log'" ;;
    collect)
        "${host[@]}" "cd '$root/$dir' && tar -czf - artifacts slurm-$job.log" | tar -xzf - -C "$output"
        "${host[@]}" "$acct" > "$output/slurm_accounting.psv"
        ;;
esac
