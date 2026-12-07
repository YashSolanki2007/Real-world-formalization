# Reproduce V7

Run from the repository root. The launcher streams code and the hashed V6 replay to one H200 on Tillicum. It uses the existing authorized working directory `/gpfs/projects/mathai/permuformer2/yash_data/real-wrld-f` and a 60-minute allocation limit. The new study’s Python modules are in `v7/`.

```bash
out=results/active_blueprint_manipulation_v7
export V52_BUILD="$PWD/$out/.runtime"
python3 -B -m v7.audit --out "$out"
python3 -B -m v7.diagnose --out "$out" --baseline
ssh -o ControlMaster=yes -o ControlPersist=7200 -o ServerAliveInterval=30 \
  -o StrictHostKeyChecking=yes -N -f -S "$PWD/.v6-ssh" yash2007@tillicum.hyak.uw.edu
bash v7/hyak.sh "$out" > "$out/hyak-v7.log" 2>&1
job=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["job"])' "$out/completion-v7.json")
ssh -o BatchMode=yes -S "$PWD/.v6-ssh" yash2007@tillicum.hyak.uw.edu \
  "cd /gpfs/projects/mathai/permuformer2/yash_data/real-wrld-f && sacct -n -X -P -j $job --format=JobIDRaw,JobName,State,ElapsedRaw,AllocTRES,Start,End,ExitCode" \
  | tr '|' '\t' > "$out/slurm_accounting.tsv"
bash v7/finalize.sh "$out" > "$out/finalization.log" 2>&1
ssh -S "$PWD/.v6-ssh" -O exit yash2007@tillicum.hyak.uw.edu
```

The full evaluator reuses the frozen benchmark and archived reference results. The causal and manipulation-stage diagnostics replay small predetermined subsets of the same scenes. Any limited replay clips retain the exact initial scenes and outcomes. W&B is written in native offline format, with checkpoint and media hashes verified after archiving.
