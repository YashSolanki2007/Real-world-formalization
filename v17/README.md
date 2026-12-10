# V17 blueprint distillation

The main model consumes four 64 × 64 frames, future actions, and a natural-language description. It predicts position and velocity for the next 20 steps. Its visual frontend is a four-layer CNN with 16 spatial tokens. The text frontend uses two Transformer layers and a 1,024-entry hashed lexical vocabulary. Digits are ordinary tokens. The tokenizer performs no physical parameter extraction.

The experiments compare concatenation, cross-attention, a joint multimodal Transformer, and feature modulation. A GRU provides a learned action-conditioned latent rollout. Gaussian-head runs also predict marginal standard deviations. Qwen adapters and numerical, typed-module, and oracle controls are separately designated.

## Benchmark provenance

- The full scalar study takes 1,600 friction families and 1,600 composition families from V16's corresponding data. Each has five members. Images and actions are stored once per family.
- Primary literal evaluation retains held-out V15/V16 family definitions. Additional suites test unseen drag and spring values, independently formulated laws, and repeated-drive static breakaway.
- Train wording uses literal, alternate and reordered templates. Held wording includes new clause structures, unit/percentage expressions, spelled-out numbers, distractors, omissions and contradictions.
- Teacher features come from the pinned Qwen2.5-3B-Instruct revision in teacher.py. A separately initialized frozen Qwen-shaped model supplies the random-target control. Cache vectors are mean-pooled and randomly projected before student supervision.
- The physical text encoder, visual encoder and dynamics never receive evaluation trajectories during inference. The alignment objective uses four rendered future snapshots and known actions while training. Matching environment IDs define positives, and indistinguishable within-family outcomes are excluded as hard negatives.
- The linguistic exposure study permits quadratic drag in its revealed language bank and never in sensory training. The strict counterpart omits it from its active language/teacher supervision. Spatially varying friction and speed-threshold drag appear in neither student training stream. Teacher pretraining exposure is unknown.
- The multi-object study uses exactly the V16 multi-object simulation with oracle correspondence. The generic language model conditions the object representations on prose and communicates through object-level attention. The transfer run initializes only its text encoder from the matching single-object F checkpoint.

## Local reproduction

Python requires NumPy and PyTorch. Report figures use Matplotlib. Teacher extraction also uses Transformers with the same pinned revision used on Hyak.

```bash
python -m v17.data --pilot --out /tmp/v17-data
python -m v17.validate /tmp/v17-data
python -m v17.train --data /tmp/v17-data --out /tmp/v17-fits \
  --model E --strategy scratch --seed 17 --steps 320 --device cpu
python -m v17.evaluate --data /tmp/v17-data --split id \
  --checkpoint /tmp/v17-fits/weights/E-scratch-17-w96-f100-s320.pt
```

Point data generation at the parent directory of the archived V16 friction/composition data using --base to reproduce the original held-out families. A standalone local pilot without --base regenerates new deterministic families of the same task.

## H200 reproduction

```bash
bash v17/hyak.sh prepare data-pilot
python -m v17.grid pilot > /tmp/v17-pilot.tsv
bash v17/hyak.sh submit pilot data-pilot /tmp/v17-pilot.tsv

bash v17/hyak.sh prepare data-full
python -m v17.grid main > /tmp/v17-main.tsv
bash v17/hyak.sh submit main data-full /tmp/v17-main.tsv
```

The same pattern runs transfer, architecture, prob, scale, passes, and long profiles from the full data. Status, log, collect and weights commands take the profile name. The saved task manifests record exact arguments and seeds. A three-seed transfer-align addendum uses H with the strict strategy and the --use-facts switch. The multi and teacher-extras pilots use multi_job.sh and extras_job.sh, respectively.

```bash
bash v17/multi_job.sh submit
bash v17/extras_job.sh submit
python -m v17.report results/blueprint_distillation
```

The frozen evaluation entry point requires no Qwen installation for student models. Only K requires cached teacher features. The diagnostic programs use archived held-out data to score same-mass contrasts, transfer a learned latent offset, and replay frozen checkpoints. See the research report for decisions about scale and results.
