#!/usr/bin/env bash
set -euo pipefail

action=${1:?Expected submit, status, or collect}
mode=${2:?Expected pilot or full}
case "$mode" in
    pilot) minutes=15 ;;
    full) minutes=90 ;;
    *) exit 2 ;;
esac

output="results/blueprint_push_ranking/$mode"
root=/gpfs/projects/mathai/permuformer2/yash_data/real-wrld-f
remote=yash2007@tillicum.hyak.uw.edu
socket=${V10_RANK_SSH_SOCKET:-"$PWD/.v6-ssh"}
host=(ssh -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes -S "$socket" "$remote")

if [[ $action == submit ]]; then
    if [[ -e "$output/job.tsv" ]]; then
        printf '%s already has a recorded job.\n' "$mode" >&2
        exit 2
    fi
    directory=".v10-rank-$mode-$(date -u +%Y%m%dT%H%M%SZ)-$$"
    "${host[@]}" "cd '$root' && umask 077 && mkdir '$directory'"
    COPYFILE_DISABLE=1 tar --no-xattrs -czf - v5/*.py v6/*.py v7/*.py v8/*.py v9/*.py v10/*.py v52/*.py v52/contact.cpp |
        "${host[@]}" "cd '$root/$directory' && umask 077 && tar -xzf -"
    job=$("${host[@]}" "cd '$root/$directory' && sbatch --parsable --job-name=v10-rank-$mode --account=mathai --partition=gpu-h200 --qos=normal --gres=gpu:h200:1 --cpus-per-task=8 --mem=38G --time=$minutes --output=slurm-%j.log --export=ALL,V10_RANK_MODE=$mode" <<'BATCH'
#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export V52_BUILD="$PWD/runtime"
/gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python -B -u -m v10.rank_experiment \
    --mode "$V10_RANK_MODE" --device cuda --out artifacts
BATCH
    )
    job=${job%%;*}
    [[ $job =~ ^[0-9]+$ ]]
    mkdir -p "$output"
    printf '%s\t%s\n' "$job" "$directory" > "$output/job.tsv"
    printf 'Submitted job %s in %s\n' "$job" "$directory"
    exit 0
fi

IFS=$'\t' read -r job directory < "$output/job.tsv"
[[ $job =~ ^[0-9]+$ && $directory =~ ^\.v10-rank-(pilot|full)-[0-9TZ-]+$ ]]
accounting="sacct -n -X -P -j '$job' --format=JobIDRaw,State,ElapsedRaw,AllocTRES,Start,End,ExitCode"
case "$action" in
    status)
        "${host[@]}" "squeue -h -j '$job' -o '%i %T %M %R'; $accounting"
        ;;
    collect)
        "${host[@]}" "cd '$root/$directory' && cat 'slurm-$job.log'" > "$output/slurm-$job.log"
        "${host[@]}" "cd '$root/$directory' && test -f artifacts/REPORT.md && tar -czf - -C artifacts ." |
            tar -xzf - -C "$output"
        "${host[@]}" "$accounting" > "$output/slurm_accounting.psv"
        ;;
    *) exit 2 ;;
esac
