#!/usr/bin/env bash
set -euo pipefail
action=${1:?submit, status, or collect}
out=results/neural_programs/translation
root=/gpfs/projects/mathai/permuformer2/yash_data/real-wrld-f
host=(ssh -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes -S "${WORLD_SSH_SOCKET:-$PWD/.v6-ssh}" yash2007@tillicum.hyak.uw.edu)
if [[ $action == submit ]]; then
    [[ ! -e "$out/job.tsv" ]]
    IFS=$'\t' read -r multi_job multi_dir _ < results/neural_programs/multi/job.tsv
    [[ $multi_job =~ ^[0-9]+$ && $multi_dir =~ ^\.v16-multi-[0-9TZ-]+$ ]]
    dir=".v16-translation-$(date -u +%Y%m%dT%H%M%SZ)-$$"
    "${host[@]}" "cd '$root' && test -s '.v16-qwen-3b/model.safetensors.index.json' && umask 077 && mkdir '$dir'"
    COPYFILE_DISABLE=1 tar --no-xattrs -czf - v5/__init__.py v5/artifacts.py v15/*.py v16/*.py |
        "${host[@]}" "cd '$root/$dir' && tar -xzf -"
    job=$("${host[@]}" "cd '$root/$dir' && sbatch --parsable --account=mathai --partition=gpu-h200 --qos=normal --gres=gpu:h200:1 --cpus-per-task=4 --mem=24G --time=12 --dependency=afterok:$multi_job --job-name=v16-translate --output=slurm-%j.log --export=ALL,V16_BASE=$root,V16_MULTI=$multi_dir" <<'BATCH'
#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$V16_BASE/.sliding-force-runtime/python:$PWD"
/gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python -B -u -m v16.translate \
    --qwen "$V16_BASE/.v16-qwen-3b" --weights "$V16_BASE/$V16_MULTI/artifacts/weights" \
    --data "$V16_BASE/$V16_MULTI/data" --out artifacts --families 16 --batch 16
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
[[ $job =~ ^[0-9]+$ && $dir =~ ^\.v16-translation-[0-9TZ-]+$ ]]
acct="sacct -n -X -P -j '$job' --format=JobIDRaw,State,ElapsedRaw,AllocTRES,ExitCode"
case "$action" in
    status) "${host[@]}" "squeue -h -j '$job' -o '%i %T %M %R' 2>/dev/null; $acct" ;;
    collect)
        "${host[@]}" "cd '$root/$dir' && tar -czf - artifacts slurm-$job.log" | tar -xzf - -C "$out"
        "${host[@]}" "$acct" > "$out/slurm_accounting.psv"
        ;;
esac
