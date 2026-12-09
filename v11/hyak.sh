#!/usr/bin/env bash
set -euo pipefail

action=${1:?Use submit, status, or collect}
mode=${2:?Use pilot or full}
study=${3:-transfer}
case "$mode" in
    pilot) minutes=25 ;;
    full) minutes=60 ;;
    *) exit 2 ;;
esac
case "$study" in
    transfer) output="results/panda_arm_blueprint_transfer/$mode"; prefix=v11-panda; module=v11.experiment; sources=() ;;
    scale) output="results/panda_model_scaling/$mode"; prefix=v12-panda-scale; module=v12.experiment; sources=(v12/*.py) ;;
    *) exit 2 ;;
esac
root=/gpfs/projects/mathai/permuformer2/yash_data/real-wrld-f
runtime="$root/.panda-arm-runtime"
socket=${V11_SSH_SOCKET:-"$PWD/.v6-ssh"}
host=(ssh -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes -S "$socket" yash2007@tillicum.hyak.uw.edu)

if [[ $action == submit ]]; then
    [[ ! -e "$output/job.tsv" ]] || { printf 'A job is already recorded for %s.\n' "$mode" >&2; exit 2; }
    directory=".$prefix-$mode-$(date -u +%Y%m%dT%H%M%SZ)-$$"
    "${host[@]}" "cd '$root' && test -f '$runtime/panda-526cc497/panda_nohand.xml' && umask 077 && mkdir '$directory'"
    COPYFILE_DISABLE=1 tar --no-xattrs -czf - v5/*.py v6/*.py v7/*.py v8/*.py v9/*.py v10/*.py v11/*.py v52/*.py v52/contact.cpp ${sources[@]+"${sources[@]}"} |
        "${host[@]}" "cd '$root/$directory' && umask 077 && tar -xzf -"
    job=$("${host[@]}" "cd '$root/$directory' && sbatch --parsable --job-name=$prefix-$mode --account=mathai --partition=gpu-h200 --qos=normal --gres=gpu:h200:1 --cpus-per-task=8 --mem=38G --time=$minutes --output=slurm-%j.log --export=ALL,V11_MODE=$mode,V11_RUNTIME='$runtime',V11_MODULE=$module" <<'BATCH'
#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$V11_RUNTIME/python:$PWD"
/gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python -B -u -m "$V11_MODULE" \
    --assets "$V11_RUNTIME/panda-526cc497" --mode "$V11_MODE" --workers 6 --device cuda --out artifacts
BATCH
    )
    job=${job%%;*}
    [[ $job =~ ^[0-9]+$ ]]
    mkdir -p "$output"
    printf '%s\t%s\n' "$job" "$directory" > "$output/job.tsv"
    printf 'Submitted Panda %s job %s\n' "$mode" "$job"
    exit 0
fi

IFS=$'\t' read -r job directory < "$output/job.tsv"
[[ $job =~ ^[0-9]+$ && $directory =~ ^\.$prefix-(pilot|full)-[0-9TZ-]+$ ]]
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
