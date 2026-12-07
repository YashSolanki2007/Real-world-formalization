# V5.1 reproduction

Run from the shared repository. The cluster jobs ran on Tillicum H200s.
The launcher packs source into a memory-backed archive on the allocated node
and streams checksummed results into this workspace. It does not allocate any
new directories elsewhere on the cluster. The complete locked training data
and held-out syntax are retained locally.

The original V5 data audit and overfit use the V5 architecture, targets,
and metric. On the new V5.1 data, the reference optimizer is AdamW with
BF16 autocast, FP32 master weights, weight decay 0.008, initial learning
rate 0.0008, cosine decay, and an L2 gradient clipping threshold of 1.
Random sampling draws the same budget for matched models. The three independent
seeds are 1741, 2647 and 3571. Curriculum uses replay below the unlocked level
and a 95% per-level validation prerequisite.

```bash
out=results/semantic_learning_v5_1
python3 -B -m v51.audit --prior results/semantic_blueprint_v5 --out "$out"
bash v51/hyak.sh "$out" audit v51.audit --steps 4500
python3 -B -m unittest discover -s tests -p test_v51.py -v

bash v51/hyak.sh "$out/pilot" pilot-flat v51.train --label pilot-flat --models A,B,C,D,E,F --examples 65000 --steps 1250 --batch 160 --heldout-per-split 156 --dataset-export 1024
bash v51/hyak.sh "$out/pilot" pilot-rec v51.train --label pilot-rec --models G,H,I,J --examples 65000 --steps 1250 --batch 160 --heldout-per-split 156
bash v51/hyak.sh "$out/pilot" pilot-route v51.train --label pilot-route --models R,S,U,V --examples 65000 --steps 1700 --batch 160 --heldout-per-split 156

python3 -B -m v51.teacher prepare --out "$out/qwen" --tokenizer results/semantic_blueprint_v5/.runtime/qwen-hyak/tokenizer.json --count 52
V51_INPUT_FILE="$out/qwen/questions.npz" bash v51/hyak.sh "$out/qwen" qwen v51.teacher annotate --count 2288 --batch 64
python3 -B -m v51.teacher verify --out "$out/qwen"

bash v51/hyak.sh "$out" controls v51.train --label controls --stage core --models A,B,C,D,E,F --seeds 1741,2647,3571 --examples 1000000 --steps 9000 --batch 192 --heldout-per-split 468 --edit-count 234 --gate-every 750 --dataset-export 1000000
bash v51/hyak.sh "$out" recursive v51.train --label recursive --stage core --models G,H,R,S,U,V --seeds 1741,2647,3571 --examples 1000000 --steps 9000 --batch 192 --heldout-per-split 468 --edit-count 234 --gate-every 750
bash v51/extras.sh "$out"
bash v51/hyak.sh "$out" operator-replication v51.train --label operator-replication --stage core --models W --seeds 2647,3571 --examples 1000000 --steps 9000 --batch 192 --heldout-per-split 468 --edit-count 234 --gate-every 750
bash v51/matched_compute.sh "$out"
V51_INPUT_FILE="$out/qwen/questions.npz" bash v51/hyak.sh "$out/qwen/timed" qwen-timing v51.teacher annotate --count 2288 --batch 64
python3 -B -m v51.teacher compare-timing --out "$out/qwen"
bash v51/diversity.sh "$out"
bash v51/finalize.sh "$out"
```

The protected split test compares exact token and literal signatures. A separate
expanded AST shape audit erases numbers and names to measure structural overlap.
An early audit found exact accidental overlaps in reserved sets. Eight
candidate train records were removed from the training pool, including one
that matched a protected validation or editing fixture, before optimization.
The locked evaluation targets were preserved.

Exact core and ablation parameters are in each configurations JSON. The
model table counts allocated trainable parameters, including optional
prediction heads. Source-level
syntax/dependency structure is separated from oracle-computed execution
values. Both absolute and scale-aware metrics are retained. Frozen edit
evaluations compare checksums before and after every suite.

The supplemental launcher runs four numeric-encoding variants against the
hybrid flat trace control, followed by routed structure-only and
local-operator-supervision variants. For capacity, it tests 10M AST trace
when the first full 1.55M fit improves on screening. It tests 50M when 10M
improves the structural macro by at least 2 points or the composition suite
by at least 8 points at matched updates. The threshold and the measured
decision are saved in the configuration directory.

After the first auxiliary operator fit exceeded its same-seed control,
the remaining two preselected seeds were run with the same configuration.
This exploratory ablation adds a separate training loss and incurs additional
computation per update. Autonomous evaluation uses the same forward pass.

The approximate matched-compute launch calibrates update budgets for six
configurations to 82 optimizer-interval seconds using their first full
training logs. The six re-fits share one H200 allocation. Each runs a full
cosine schedule over its preset budget followed by frozen evaluation on the
same locked tests. Reported costs use measured time for those re-fits.

The syntax-diversity comparison recreates the baseline train pool to lock its
size and to protect strictly held-out AST shapes. It then varies arithmetic
tree topology and dependency structures in the training generator and
repeats the AST trace fit on the same three seeds. Before training, candidate
exact matches and strict-novel holdout shapes are excluded. The untouched
common test pools are exported again for verification.

W&B credentials were unavailable. The verified offline archive stores native
run records, optimizer-step curves, per-task results, representative traces,
and study figures. Elapsed time during optimizer intervals includes host
batching and GPU updates. Slurm allocation time, CPU data and oracle
generation, checkpoint and evaluation overhead, and teacher inference are
reported separately. Common-wall-time snapshots measure IID validation.
