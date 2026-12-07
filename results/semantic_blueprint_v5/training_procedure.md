# Training procedure

The authorized Tillicum project filesystem reached its capacity limit during
V5. Source and small question inputs use the authorized project directory.
Slurm streams length-prefixed, SHA-256-checked artifacts to the local V5 results
directory. The full checkpoint and data artifacts are retained there. Tillicum
provides H200 accelerators, which were used in place of the proposed H100s.
The study uses at most two one-H200 processes simultaneously.

From the repository workspace, with the authorized SSH session available, run

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests -v
PYTHONDONTWRITEBYTECODE=1 python3 -B -m v5.validate results/semantic_blueprint_v5
bash v5/run_hyak.sh results/semantic_blueprint_v5/pilot pilot --study pilot --architectures DEBCFA --seeds 1741 --teacher-count 224 --epochs 5 --updates 36 --semantic-steps 300 --semantic-examples 12000 --trajectories 450 --test-count 8 --no-ablations
bash v5/run_hyak.sh results/semantic_blueprint_v5 core --study full --architectures ABCFD --seeds 1741,2647,3571 --width 160 --layers 4 --epochs 20 --updates 160 --batch 176 --semantic-batch 160 --semantic-steps 5000 --semantic-examples 250000 --trajectories 12000 --test-count 28
```

The same full-stage options apply to E with the verified Qwen input and
matching sample count. E may skip duplicate dataset and reference output.
Use the recorded Qwen verification metadata to reproduce the annotation run.
The GPU path uses BF16 autocast, AdamW, gradient clipping, and independent
seeded semantic and physical sampling. Reports use recorded episode values
and a paired crossed bootstrap over independent training seeds and evaluation
tickets. Rebuild the local report and its verified archive with the V5 report
and archive modules. All training progress GIFs are generated from actual
simulation state frames and use fixed evaluation tickets.

For the pinned full teacher and E reproduction, prepare questions locally and
stream the tensors and annotation results through the Hyak login session.

```bash
out=results/semantic_blueprint_v5
questions="$out/.runtime/qwen-hyak"
python3 -B -m v5.qwen_batch prepare "$questions" --count 15000
bash v5/run_hyak_qwen.sh "$questions" 15000 64
python3 -B -m v5.qwen_batch verify "$questions" --output "$out/qwen_7b_examples.jsonl"
cp "$questions/qwen_hyak_verified.json" "$out/configs/qwen-7b.json"
bash v5/run_hyak_e.sh "$out" "$out/qwen_7b_examples.jsonl" 7000
bash v5/finalize.sh "$out"
```

The finalized comparison reports raw and assigned actions on a matched
post-training delegation suite. Within a pair the target expression, target
value, simulator and initial physical state are identical. The assigned
force magnitude or coordinate changes. Separate out-of-authority targets have
an analytic upper bound below the requested tolerance interval.
