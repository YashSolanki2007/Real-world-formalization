#!/usr/bin/env bash
set -euo pipefail
action=${1:?submit, status, log, collect, or weights}
name=${2:?Name of result directory}
out="results/neural_programs/$name"
root=/gpfs/projects/mathai/permuformer2/yash_data/real-wrld-f
host=(ssh -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes -S "${WORLD_SSH_SOCKET:-$PWD/.v6-ssh}" yash2007@tillicum.hyak.uw.edu)

if [[ $action == submit ]]; then
    phase=${3:?friction, composition or multi}
    manifest=${4:?Task TSV}
    reuse=${5:-}
    [[ $name =~ ^[a-z0-9_-]+$ && $phase =~ ^(friction|composition|multi)$ && ! -e "$out/job.tsv" ]]
    total=$(wc -l < "$manifest" | tr -d ' ')
    prior=()
    dir=".v16-$name-$(date -u +%Y%m%dT%H%M%SZ)-$$"
    "${host[@]}" "cd '$root' && umask 077 && mkdir '$dir'"
    COPYFILE_DISABLE=1 tar --no-xattrs -czf - v5/__init__.py v5/artifacts.py v15/*.py v16/*.py |
        "${host[@]}" "cd '$root/$dir' && tar -xzf -"
    "${host[@]}" "cd '$root/$dir' && cat > tasks.tsv" < "$manifest"
    if [[ $reuse ]]; then
        [[ $reuse =~ ^[a-z0-9_-]+$ ]]
        previous=$(cut -f2 "results/neural_programs/$reuse/job.tsv")
        [[ $previous =~ ^\.v16-[a-z0-9_-]+-[0-9TZ-]+$ ]]
        "${host[@]}" "cd '$root/$dir' && test -s '$root/$previous/data/train.npz' && ln -s '$root/$previous/data' data"
    else
        base=
        if [[ $phase != multi ]]; then
            previous=$(cut -f2 "results/formal_world_transfer/$phase/job.tsv")
            [[ $previous =~ ^\.v15-world-(friction|composition)-[0-9TZ-]+$ ]]
            base="$root/$previous/data"
        fi
        data_job=$("${host[@]}" "cd '$root/$dir' && sbatch --parsable --account=mathai --partition=gpu-h200 --qos=normal --gres=gpu:h200:1 --cpus-per-task=4 --mem=14G --time=5 --job-name=v16-data --output=dataset-%j.log --export=ALL,V16_NAME=$name,V16_PHASE=$phase,V16_BASE='$base'" <<'DATA'
#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
args=()
if [[ $V16_PHASE != multi ]]; then args+=(--base "$V16_BASE"); fi
if [[ $V16_NAME == pilot* ]]; then args+=(--pilot); fi
/gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python -B -u -m v16.scenes \
    --phase "$V16_PHASE" --out data "${args[@]}"
DATA
        )
        data_job=${data_job%%;*}
        [[ $data_job =~ ^[0-9]+$ ]]
        prior=(--dependency="afterok:$data_job")
    fi
    job=$("${host[@]}" "cd '$root/$dir' && sbatch --parsable --account=mathai --partition=gpu-h200 --qos=normal --gres=gpu:h200:1 --cpus-per-task=4 --mem=19G --time=8 --array=0-$((total - 1))%12 --job-name=v16-$name --output=slurm-%A_%a.log --export=ALL,V16_PHASE=$phase ${prior[@]+"${prior[@]}"}" <<'BATCH'
#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
IFS=$'\t' read -r model seed fraction steps passes width message cf inv diag < <(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" tasks.tsv)
args=()
if [[ $cf == 0 ]]; then args+=(--no-cf); fi
if [[ $inv == 1 ]]; then args+=(--invariance); fi
if [[ $diag == 1 ]]; then args+=(--diagnostics); fi
/gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python -B -u -m v16.train \
    --model "$model" --seed "$seed" --phase "$V16_PHASE" --data data --out artifacts \
    --fraction "$fraction" --steps "$steps" --passes "$passes" --width "$width" \
    --message "$message" "${args[@]}"
BATCH
    )
    job=${job%%;*}
    [[ $job =~ ^[0-9]+$ ]]
    mkdir -p "$out"
    cp "$manifest" "$out/tasks.tsv"
    printf '%s\t%s\t%s\n' "$job" "$dir" "${data_job:-}" > "$out/job.tsv"
    printf '%s\n' "$job"
    exit 0
fi
IFS=$'\t' read -r job dir data_job < "$out/job.tsv"
[[ $job =~ ^[0-9]+$ && $dir =~ ^\.v16-[a-z0-9_-]+-[0-9TZ-]+$ ]]
acct="sacct -n -X -P -j '$job' --format=JobIDRaw,State,ElapsedRaw,AllocTRES,ExitCode"
case "$action" in
    status) "${host[@]}" "squeue -h -j '$job' -o '%i %T %M %R' 2>/dev/null; $acct" ;;
    log) "${host[@]}" "cd '$root/$dir' && ls -t slurm-*.log dataset-*.log 2>/dev/null | head -4 | xargs -r tail -n 5" ;;
    collect)
        "${host[@]}" "cd '$root/$dir' && tar -czf - -C artifacts --exclude=weights ." | tar -xzf - -C "$out"
        "${host[@]}" "cd '$root/$dir' && tar -czf - tasks.tsv slurm-*.log ${data_job:+dataset-$data_job.log}" | tar -xzf - -C "$out"
        "${host[@]}" "$acct" > "$out/slurm_accounting.psv"
        ;;
    weights) "${host[@]}" "cd '$root/$dir' && tar -czf - -C artifacts weights" | tar -xzf - -C "$out" ;;
    *) exit 2 ;;
esac
