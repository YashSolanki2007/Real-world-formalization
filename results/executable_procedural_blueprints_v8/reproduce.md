# Reproduce V8

Run from the project root. The motor fit uses a single H200 on Tillicum and the original V6 replay. The authenticated SSH control socket is `.v6-ssh`. The durable launcher stores its inputs and outputs under a unique subdirectory of the authorized `/gpfs/projects/mathai/permuformer2/yash_data/real-wrld-f` tree. Collect checkpoints after Slurm reports `COMPLETED`.

```bash
out=results/executable_procedural_blueprints_v8
export PYTHONPATH="$PWD/results/semantic_blueprint_v5/.runtime:$PWD"
export V52_BUILD="$PWD/$out/.runtime"
python3 -B -m v8.audit --out "$out"
python3 -B -m v8.qwen --out "$out"
ssh -o ControlMaster=yes -o ControlPersist=7200 -o ServerAliveInterval=30 \
  -o StrictHostKeyChecking=yes -N -f -S "$PWD/.v6-ssh" yash2007@tillicum.hyak.uw.edu
bash v8/batch.sh "$out" 1741,2647,3571 60
job=$(cut -f1 "$out/recovery_job.tsv")
ssh -o BatchMode=yes -S "$PWD/.v6-ssh" yash2007@tillicum.hyak.uw.edu "sacct -n -X -P -j $job --format=JobIDRaw,State"
bash v8/collect_hyak.sh "$out"
bash v8/finalize.sh "$out"
```

The recorded experiment first used the streamed single-GPU launcher `bash v8/hyak.sh "$out"`. After the connection ended, two durable jobs repeated seeds `2647` and `3571` at the same settings. The first durable submission accepted only the first of two seeds because Slurm treated the comma as an environment-field separator. The launcher now encodes multi-seed arguments without that separator. [Compute accounting](compute_accounting.csv)

Qwen generation uses the installed Ollama `qwen3:8b` model with a pinned digest recorded in the output. Nine task prompts, a 700-token cap, and at most two repair attempts per prompt are fixed. The report can be rebuilt using the archived generation records and generated programs. The physical evaluation does not call Ollama. [Prompt and model records](qwen/generation_records.json)
