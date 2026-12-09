#!/usr/bin/env bash
set -euo pipefail

action=${1:?Use submit, status, log, or collect}
profile=${2:?Use pilot, friction, or composition}
output=${3:-results/formal_world_transfer/$profile}
root=/gpfs/projects/mathai/permuformer2/yash_data/real-wrld-f
socket=${WORLD_SSH_SOCKET:-"$PWD/.v6-ssh"}
host=(ssh -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes -S "$socket" yash2007@tillicum.hyak.uw.edu)

case "$profile" in
    pilot) phase=friction; minutes=12; layout=() ;;
    friction) phase=friction; minutes=28; layout=(--array=0-23%8) ;;
    composition) phase=composition; minutes=18; layout=(--array=0-23%8) ;;
    *) exit 2 ;;
esac

if [[ $action == submit ]]; then
    [[ ! -e "$output/job.tsv" ]] || { printf 'A job is already recorded in %s.\n' "$output" >&2; exit 2; }
    directory=".v15-world-$profile-$(date -u +%Y%m%dT%H%M%SZ)-$$"
    "${host[@]}" "cd '$root' && umask 077 && mkdir '$directory'"
    COPYFILE_DISABLE=1 tar --no-xattrs -czf - v5/__init__.py v5/artifacts.py v15/*.py v15/hyak.sh |
        "${host[@]}" "cd '$root/$directory' && umask 077 && tar -xzf -"
    cd_repo="cd '$root/$directory'"
    if [[ $profile == pilot ]]; then
        deps=()
        log='slurm-%j.log'
    else
        data_job=$("${host[@]}" "$cd_repo && sbatch --parsable --job-name=v15-data-$phase --account=mathai --partition=gpu-h200 --qos=normal --gres=gpu:h200:1 --cpus-per-task=4 --mem=12G --time=5 --output=dataset-%j.log --export=ALL,V15_PHASE=$phase" <<'DATA'
#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python=/gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python
"$python" -B -u -m v15.validate
"$python" -B -u -m v15.data --phase "$V15_PHASE" --profile full --out data
DATA
        )
        data_job=${data_job%%;*}
        [[ $data_job =~ ^[0-9]+$ ]]
        deps=(--dependency="afterok:$data_job")
        log='slurm-%A_%a.log'
    fi
    job=$("${host[@]}" "$cd_repo && sbatch --parsable --job-name=v15-$profile --account=mathai --partition=gpu-h200 --qos=normal --gres=gpu:h200:1 --cpus-per-task=6 --mem=24G --time=$minutes --output=$log --export=ALL,V15_PHASE=$phase,V15_PROFILE=$profile ${layout[@]+"${layout[@]}"} ${deps[@]+"${deps[@]}"}" <<'BATCH'
#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python=/gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv
if [[ $V15_PROFILE == pilot ]]; then
    "$python" -B -u -m v15.validate
    "$python" -B -u -m v15.data --phase friction --profile pilot --out data
    "$python" -B -u -m v15.train --phase friction --data data --out artifacts \
        --steps 230 --validate-every 50 --seeds 17 --diagnostics
else
    seeds=(17 29 43)
    policies=(A B C D E F G H)
    index=$SLURM_ARRAY_TASK_ID
    seed=${seeds[$((index / 8))]}
    policy=${policies[$((index % 8))]}
    if [[ $V15_PROFILE == friction ]]; then
        fractions=(100 1 5 10 25 50)
        steps=600
    else
        fractions=(100)
        steps=600
    fi
    "$python" -B -u -m v15.train --phase "$V15_PHASE" --data data --out artifacts \
        --models "$policy" --seeds "$seed" --fractions "${fractions[@]}" \
        --steps "$steps" --validate-every 100 --diagnostics
fi
BATCH
    )
    job=${job%%;*}
    [[ $job =~ ^[0-9]+$ ]]
    mkdir -p "$output"
    printf '%s\t%s\t%s\n' "$job" "$directory" "${data_job:-}" > "$output/job.tsv"
    printf 'Submitted %s job %s\n' "$profile" "$job"
    exit 0
fi

IFS=$'\t' read -r job directory dataset_job < "$output/job.tsv"
[[ $job =~ ^[0-9]+$ && $directory =~ ^\.v15-world-(pilot|friction|composition)-[0-9TZ-]+$ ]]
accounting="sacct -n -X -P -j '$job' --format=JobIDRaw,State,ElapsedRaw,AllocTRES,Start,End,ExitCode"
case "$action" in
    status)
        "${host[@]}" "squeue -h -j '$job' -o '%i %T %M %R' 2>/dev/null; $accounting"
        ;;
    log)
        "${host[@]}" "cd '$root/$directory' && ls -t slurm-*.log | head -4 | xargs -r tail -n 5"
        ;;
    collect)
        "${host[@]}" "cd '$root/$directory' && tar -czf - -C artifacts --exclude=weights ." |
            tar -xzf - -C "$output"
        "${host[@]}" "cd '$root/$directory' && tar -czf - slurm-*.log $(if [[ $dataset_job ]]; then printf 'dataset-%s.log' "$dataset_job"; fi)" |
            tar -xzf - -C "$output"
        "${host[@]}" "$accounting" > "$output/slurm_accounting.psv"
        ;;
    weights)
        "${host[@]}" "cd '$root/$directory' && tar -czf - -C artifacts weights" |
            tar -xzf - -C "$output"
        ;;
    *) exit 2 ;;
esac
