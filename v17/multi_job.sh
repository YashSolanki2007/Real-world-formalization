#!/usr/bin/env bash
set -euo pipefail
action=${1:?submit, status, or collect}
out=results/blueprint_distillation/multi
root=/gpfs/projects/mathai/permuformer2/yash_data/real-wrld-f
host=(ssh -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=yes -S "${WORLD_SSH_SOCKET:-$PWD/.v17-ssh}" yash2007@tillicum.hyak.uw.edu)
if [[ $action == submit ]]; then
    [[ ! -e "$out/job.tsv" ]]
    IFS=$'\t' read -r source sample < results/blueprint_distillation/main/job.tsv
    prior=$(cut -f2 results/neural_programs/multi/job.tsv)
    [[ $source =~ ^[0-9]+$ && $sample =~ ^\.v17-main-[0-9TZ-]+$ && $prior =~ ^\.v16-multi-[0-9TZ-]+$ ]]
    dir=".v17-multi-$(date -u +%Y%m%dT%H%M%SZ)-$$"
    "${host[@]}" "cd '$root' && umask 077 && mkdir '$dir'"
    COPYFILE_DISABLE=1 tar --no-xattrs -czf - v5/__init__.py v5/artifacts.py v15/*.py v16/*.py v17/*.py |
        "${host[@]}" "cd '$root/$dir' && tar -xzf -"
    job=$("${host[@]}" "cd '$root/$dir' && sbatch --parsable --account=mathai --partition=gpu-h200 --qos=normal --gres=gpu:h200:1 --cpus-per-task=4 --mem=18G --time=9 --dependency=afterok:$source --array=0-8%9 --job-name=v17-multi --output=slurm-%A_%a.log --export=ALL,V17_INIT='$root/$sample/artifacts/weights',V17_MULTI='$root/$prior/data'" <<'BATCH'
#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
seeds=(17 29 43)
kinds=(images text-scratch text-transfer)
seed=${seeds[$((SLURM_ARRAY_TASK_ID / 3))]}
kind=${kinds[$((SLURM_ARRAY_TASK_ID % 3))]}
/gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python -B -u -m v17.multi \
    --data "$V17_MULTI" --initial "$V17_INIT/F-joint-$seed-w96-f100-s1800.pt" \
    --kind "$kind" --seed "$seed" --out artifacts
BATCH
    )
    job=${job%%;*}
    [[ $job =~ ^[0-9]+$ ]]
    mkdir -p "$out"
    printf '%s\t%s\n' "$job" "$dir" > "$out/job.tsv"
    printf '%s\n' "$job"
    exit 0
fi
IFS=$'\t' read -r job dir < "$out/job.tsv"
[[ $job =~ ^[0-9]+$ && $dir =~ ^\.v17-multi-[0-9TZ-]+$ ]]
acct="sacct -n -X -P -j '$job' --format=JobIDRaw,State,ElapsedRaw,AllocTRES,ExitCode"
case "$action" in
    status) "${host[@]}" "squeue -h -j '$job' -o '%i %T %M %R' 2>/dev/null; $acct" ;;
    log) "${host[@]}" "cd '$root/$dir' && ls -t slurm-*.log 2>/dev/null | head -3 | xargs -r tail -n 6" ;;
    collect)
        "${host[@]}" "cd '$root/$dir' && tar -czf - slurm-*.log" | tar -xzf - -C "$out"
        "${host[@]}" "cd '$root/$dir' && tar -czf - -C artifacts ." | tar -xzf - -C "$out"
        "${host[@]}" "$acct" > "$out/slurm_accounting.psv"
        ;;
esac
