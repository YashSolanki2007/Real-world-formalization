# Reproduce V6.1

Run from the repository root. The launcher checks the original V6 replay files
against their archived SHA-256 digests and uses the Tillicum SSH control socket
`.v6-ssh`. It streams the code and replay to one H200 and receives the result
files locally. The remote working directory is
`/gpfs/projects/mathai/permuformer2/yash_data/real-wrld-f`.

```bash
out=results/active_blueprint_manipulation_v6_1_scaling
ssh -o ControlMaster=yes -o ControlPersist=7200 -o ServerAliveInterval=30 \
  -o StrictHostKeyChecking=yes -N -f -S "$PWD/.v6-ssh" yash2007@tillicum.hyak.uw.edu
bash v6/scaling_hyak.sh "$out" > "$out/hyak-scaling.log" 2>&1
job=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["job"])' "$out/completion-scaling.json")
ssh -o BatchMode=yes -S "$PWD/.v6-ssh" yash2007@tillicum.hyak.uw.edu \
  "cd /gpfs/projects/mathai/permuformer2/yash_data/real-wrld-f && sacct -n -X -P -j $job --format=JobIDRaw,JobName,State,ElapsedRaw,AllocTRES,Start,End,ExitCode" \
  | tr '|' '\t' > "$out/slurm_accounting.tsv"
bash v6/scaling_finalize.sh "$out" > "$out/finalization.log" 2>&1
ssh -S "$PWD/.v6-ssh" -O exit yash2007@tillicum.hyak.uw.edu
```

The finalizer verifies the original frozen checkpoints in place and evaluates
the scaled checkpoints on the same V6 closed-loop episodes. The V6 numerical
and compiled controllers use the same demonstration batches at matching seeds.
Matched checkpoints always represent 10,000 updates. When the validation rule
qualifies a fit for continuation, the same optimizer and sampling state extend
it to 11,250 updates at the matched schedule’s final learning rate. Continuation
checkpoints and results have separate paths and labels.
