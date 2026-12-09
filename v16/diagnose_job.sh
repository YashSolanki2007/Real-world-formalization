#!/usr/bin/env bash
set -euo pipefail
action=${1:?submit, status, collect, or weights}
out=${2:-results/neural_programs/phase0}
root=/gpfs/projects/mathai/permuformer2/yash_data/real-wrld-f
host=(ssh -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes -S "${WORLD_SSH_SOCKET:-$PWD/.v6-ssh}" yash2007@tillicum.hyak.uw.edu)
if [[ $action == submit ]]; then
    [[ ! -e "$out/job.tsv" ]]
    phase=${3:-friction}
    previous=$(cut -f2 "results/formal_world_transfer/$phase/job.tsv")
    [[ $previous =~ ^\.v15-world-(friction|composition)-[0-9TZ-]+$ ]]
    dir=".v16-diagnose-$phase-$(date -u +%Y%m%dT%H%M%SZ)-$$"
    "${host[@]}" "cd '$root' && test -s '$previous/data/train.npz' && umask 077 && mkdir '$dir'"
    COPYFILE_DISABLE=1 tar --no-xattrs -czf - v5/__init__.py v5/artifacts.py v15/*.py v16/__init__.py v16/diagnose.py |
        "${host[@]}" "cd '$root/$dir' && tar -xzf -"
    job=$("${host[@]}" "cd '$root/$dir' && sbatch --parsable --account=mathai --partition=gpu-h200 --qos=normal --gres=gpu:h200:1 --cpus-per-task=4 --mem=14G --time=13 --array=0-20%12 --job-name=v16-diagnose --output=slurm-%A_%a.log --export=ALL,PHASE=$phase,DATA='$root/$previous/data'" <<'BATCH'
#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
policies=(B G D E F X Y)
seeds=(17 29 43)
index=$SLURM_ARRAY_TASK_ID
policy=${policies[$((index % 7))]}
seed=${seeds[$((index / 7))]}
steps=5000
if [[ $PHASE == friction && $policy =~ ^(E|F|X)$ ]]; then steps=10000; fi
/gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python -B -u -m v16.diagnose \
    --policy "$policy" --seed "$seed" --steps "$steps" --data "$DATA" --phase "$PHASE" --out artifacts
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
[[ $job =~ ^[0-9]+$ && $dir =~ ^\.v16-diagnose-(friction|composition)-[0-9TZ-]+$ ]]
acct="sacct -n -X -P -j '$job' --format=JobIDRaw,State,ElapsedRaw,AllocTRES,ExitCode"
case "$action" in
    status) "${host[@]}" "squeue -h -j '$job' -o '%i %T %M %R' 2>/dev/null; $acct" ;;
    collect)
        "${host[@]}" "cd '$root/$dir' && tar -czf - -C artifacts --exclude=weights ." | tar -xzf - -C "$out"
        "${host[@]}" "cd '$root/$dir' && tar -czf - slurm-*.log" | tar -xzf - -C "$out"
        "${host[@]}" "$acct" > "$out/slurm_accounting.psv"
        ;;
    weights) "${host[@]}" "cd '$root/$dir' && tar -czf - -C artifacts weights" | tar -xzf - -C "$out" ;;
    *) exit 2 ;;
esac
