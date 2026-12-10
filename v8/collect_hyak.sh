#!/usr/bin/env bash
set -euo pipefail
out="${1:-results/executable_procedural_blueprints_v8}"
root=/gpfs/projects/mathai/permuformer2/yash_data/real-wrld-f
remote=yash2007@tillicum.hyak.uw.edu
ssh_args=(-o BatchMode=yes -S "$PWD/.v6-ssh" "$remote")
IFS=$'\t' read -r job dir < "$out/recovery_job.tsv"
[[ "$job" =~ ^[0-9]+$ && "$dir" =~ ^\.v8-batch-[0-9TZ-]+$ ]]
/usr/bin/ssh "${ssh_args[@]}" "cd '$root/$dir' && cat slurm-$job.log" > "$out/hyak-resumed-$job.log"
/usr/bin/ssh "${ssh_args[@]}" "cd '$root/$dir' && test -f artifacts/completion-v8-resume.json && tar -czf - -C artifacts ." |
    tar -xzf - -C "$out"
jobs="$job"
if [[ -e "$out/durable_jobs.tsv" ]]; then
    while IFS=$'\t' read -r previous _; do
        if [[ "$previous" =~ ^[0-9]+$ && "$previous" != "$job" ]]; then jobs="$jobs,$previous"; fi
    done < "$out/durable_jobs.tsv"
fi
prior=$(sed -n 's/^srun: job \([0-9][0-9]*\) has been allocated resources$/\1/p' "$out/hyak-v8.log" 2>/dev/null | head -1 || true)
if [[ "$prior" =~ ^[0-9]+$ ]]; then jobs="$jobs,$prior"; fi
jobs=$(python3 -c 'import sys; print(",".join(map(str,sorted({int(j) for j in sys.argv[1].split(",")}))))' "$jobs")
/usr/bin/ssh "${ssh_args[@]}" "cd '$root/$dir' && sacct -n -X -P -j $jobs --format=JobIDRaw,JobName,State,ElapsedRaw,AllocTRES,Start,End,ExitCode" |
    tr '|' '\t' > "$out/slurm_accounting.tsv.part"
mv "$out/slurm_accounting.tsv.part" "$out/slurm_accounting.tsv"
