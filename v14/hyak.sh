#!/usr/bin/env bash
set -euo pipefail

action=${1:?Use submit, status, log, or collect}
output=${2:-results/sliding_block_cross_attention}
root=/gpfs/projects/mathai/permuformer2/yash_data/real-wrld-f
runtime="$root/.sliding-force-runtime"
socket=${SLIDING_SSH_SOCKET:-"$PWD/.v6-ssh"}
host=(ssh -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes -S "$socket" yash2007@tillicum.hyak.uw.edu)

if [[ $action == submit ]]; then
    [[ ! -e "$output/job.tsv" ]] || { printf 'A job is already recorded in %s.\n' "$output" >&2; exit 2; }
    directory=".v14-cross-$(date -u +%Y%m%dT%H%M%SZ)-$$"
    "${host[@]}" "cd '$root' && test -s '$runtime/qwen/model.safetensors' && umask 077 && mkdir '$directory'"
    COPYFILE_DISABLE=1 tar --no-xattrs -czf - v5/__init__.py v5/artifacts.py v13/__init__.py v13/block.py v13/experiment.py v14/*.py |
        "${host[@]}" "cd '$root/$directory' && umask 077 && tar -xzf -"
    job=$("${host[@]}" "cd '$root/$directory' && sbatch --parsable --job-name=v14-cross --account=mathai --partition=gpu-h200 --qos=normal --gres=gpu:h200:1 --cpus-per-task=8 --mem=38G --time=22 --output=slurm-%j.log --export=ALL,SLIDING_RUNTIME='$runtime'" <<'BATCH'
#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$SLIDING_RUNTIME/python:$PWD"
nvidia-smi --query-gpu=name,memory.total --format=csv
/gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python -B -u -m v14.experiment \
    --qwen-path "$SLIDING_RUNTIME/qwen" --out artifacts --weights checkpoints
BATCH
    )
    job=${job%%;*}
    [[ $job =~ ^[0-9]+$ ]]
    mkdir -p "$output"
    printf '%s\t%s\n' "$job" "$directory" > "$output/job.tsv"
    printf 'Submitted cross-attention job %s\n' "$job"
    exit 0
fi

IFS=$'\t' read -r job directory < "$output/job.tsv"
[[ $job =~ ^[0-9]+$ && $directory =~ ^\.v14-cross-[0-9TZ-]+$ ]]
accounting="sacct -n -X -P -j '$job' --format=JobIDRaw,State,ElapsedRaw,AllocTRES,Start,End,ExitCode"
case "$action" in
    status)
        "${host[@]}" "squeue -h -j '$job' -o '%i %T %M %R'; $accounting"
        ;;
    log)
        "${host[@]}" "cd '$root/$directory' && tail -n 12 'slurm-$job.log'"
        ;;
    collect)
        "${host[@]}" "cd '$root/$directory' && cat 'slurm-$job.log'" > "$output/slurm-$job.log"
        "${host[@]}" "cd '$root/$directory' && tar -czf - -C artifacts ." |
            tar -xzf - -C "$output"
        "${host[@]}" "$accounting" > "$output/slurm_accounting.psv"
        ;;
    *) exit 2 ;;
esac
