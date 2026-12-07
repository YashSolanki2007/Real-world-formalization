# Reproduction

Run from the project root with NumPy, Torch, a C++ compiler, Pandoc, Pillow and
FFmpeg. The offline logging stage can use the existing V5 local SDK runtime.
Establish an approved SSH control connection for Tillicum at `.v52-ssh` first.
The launcher streams the archived V5 data and a source snapshot through Slurm
and stores intermediate build files only inside the authorized Hyak project
directory. It does not regenerate demonstration labels for training.

```sh
out=results/active_blueprint_execution_v5_2_poc
python3 -B -m v52poc.audit
bash v52poc/hyak.sh "$out" pilot --label pilot --arches BCDAE --steps 16000 --every 1000 --batch 384
python3 -B -m v52poc.evaluate --cases 24 --groups familiar,v5_topology,novel_static,novel_mid_episode,axis_swap --label pilot
python3 -B -m v52poc.select_runs
bash v52poc/hyak.sh "$out" replica --label replica --arches ABCDE --seeds 2647,3571 --steps 16000 --every 1000 --batch 384
V52POC_CHECKPOINT="$out/checkpoints/E-s1741-w96.pt" V52POC_MODULE=v52poc.train_interleaved \
  bash v52poc/hyak.sh "$out" interleaved --steps 10500 --batch 384
python3 -B -m v52poc.bridge
python3 -B -m v52poc.evaluate --cases 24 --causal --capture --label full
bash v52poc/finalize.sh "$out"
PYTHONPATH="$PWD/results/semantic_blueprint_v5/.runtime:$PWD" python3 -B -m v52poc.verify "$out"
```

The engineering checkpoint trial used 5,000 updates and was kept separately.
The 16,000-update comparison matches transition sampling, update counts,
architecture size for B through E, and final checkpoint selection. The official
training adds a small set of semantics-neutral probe declarations on the
unchanged archived examples to cover every tested operator. The gate in the
protocol was chosen before the official frozen evaluation.

The selected interleaved seed used E at width 96 and a width-64 residual head.
The above allocations run serially on one H200. The study's Slurm record is
included in `slurm_accounting.tsv`.
