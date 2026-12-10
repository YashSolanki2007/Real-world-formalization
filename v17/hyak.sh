#!/usr/bin/env bash
set -euo pipefail
action=${1:?prepare, submit, status, log, collect, or weights}
name=${2:?profile name}
[[ $name =~ ^[a-z0-9_-]+$ ]]
output="results/blueprint_distillation/$name"
root=/gpfs/projects/mathai/permuformer2/yash_data/real-wrld-f
remote=(ssh -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=yes -S "${WORLD_SSH_SOCKET:-$PWD/.v17-ssh}" yash2007@tillicum.hyak.uw.edu)
if [[ $action == prepare || $action == submit ]]; then
    [[ ! -e "$output/job.tsv" ]]
    dir=".v17-$name-$(date -u +%Y%m%dT%H%M%SZ)-$$"
    "${remote[@]}" "cd '$root' && umask 077 && mkdir '$dir'"
    COPYFILE_DISABLE=1 tar --no-xattrs -czf - v5/__init__.py v5/artifacts.py v15/*.py v16/*.py v17/*.py v17/worker.sh |
        "${remote[@]}" "cd '$root/$dir' && tar -xzf -"
    specification=()
    if [[ $action == prepare ]]; then
        friction=$(cut -f2 results/neural_programs/friction/job.tsv)
        composition=$(cut -f2 results/neural_programs/composition/job.tsv)
        [[ $friction =~ ^\.v16-friction-[0-9TZ-]+$ && $composition =~ ^\.v16-composition-[0-9TZ-]+$ ]]
        "${remote[@]}" "cd '$root/$dir' && mkdir base && ln -s '$root/$friction/data' base/friction && ln -s '$root/$composition/data' base/composition"
        logfile='slurm-%j.log'
    else
        source=${3:?preparation profile}
        manifest=${4:?task manifest}
        IFS=$'\t' read -r data_job data_dir < "results/blueprint_distillation/$source/job.tsv"
        [[ $data_job =~ ^[0-9]+$ && $data_dir =~ ^\.v17-[a-z0-9_-]+-[0-9TZ-]+$ ]]
        "${remote[@]}" "cd '$root/$dir' && ln -s '$root/$data_dir/data' data && ln -s '$root/$data_dir/teacher' teacher && cat > tasks.tsv" < "$manifest"
        count=$(wc -l < "$manifest" | tr -d ' ')
        specification=(--array=0-$((count - 1))%12)
        if ! "${remote[@]}" "test -s '$root/$data_dir/teacher/teacher.json' && test -s '$root/$data_dir/teacher/teacher.npz'"; then
            specification+=(--dependency="afterok:$data_job")
        fi
        logfile='slurm-%A_%a.log'
    fi
    job=$("${remote[@]}" "cd '$root/$dir' && sbatch --parsable --account=mathai --partition=gpu-h200 --qos=normal --gres=gpu:h200:1 --cpus-per-task=4 --mem=27G --time=18 --job-name=v17-$name --output='$logfile' --export=ALL,V17_ROOT=$root,V17_ACTION=$action,V17_NAME=$name ${specification[@]+"${specification[@]}"} v17/worker.sh")
    job=${job%%;*}
    [[ $job =~ ^[0-9]+$ ]]
    mkdir -p "$output"
    if [[ $action == submit ]]; then cp "$manifest" "$output/tasks.tsv"; fi
    printf '%s\t%s\n' "$job" "$dir" > "$output/job.tsv"
    printf '%s\n' "$job"
    exit 0
fi
IFS=$'\t' read -r job dir < "$output/job.tsv"
[[ $job =~ ^[0-9]+$ && $dir =~ ^\.v17-[a-z0-9_-]+-[0-9TZ-]+$ ]]
accounting="sacct -n -X -P -j '$job' --format=JobIDRaw,State,ElapsedRaw,AllocTRES,ExitCode"
case "$action" in
    status) "${remote[@]}" "squeue -h -j '$job' -o '%i %T %M %R' 2>/dev/null; $accounting" ;;
    log) "${remote[@]}" "cd '$root/$dir' && ls -t slurm-*.log 2>/dev/null | head -3 | xargs -r tail -n 6" ;;
    collect)
        if [[ $name == data-* ]]; then
            "${remote[@]}" "cd '$root/$dir' && tar -czf - teacher/teacher.json teacher/linguistic_examples.json data/language.json slurm-*.log" | tar -xzf - -C "$output"
        else
            "${remote[@]}" "cd '$root/$dir' && tar -czf - slurm-*.log && true" | tar -xzf - -C "$output"
            "${remote[@]}" "cd '$root/$dir' && tar -czf - -C artifacts --exclude=weights ." | tar -xzf - -C "$output"
        fi
        "${remote[@]}" "$accounting" > "$output/slurm_accounting.psv"
        ;;
    weights) "${remote[@]}" "cd '$root/$dir' && tar -czf - -C artifacts weights" | tar -xzf - -C "$output" ;;
esac
