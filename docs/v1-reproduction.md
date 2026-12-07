# Formal strategy–conditioned neural world models

This experiment trains a small PyTorch world model on procedural gridworld tasks. Its policy predicts actions from observed state and strategy. Its dynamics head predicts the next categorical state given an action. The strategy interpreter creates reference distributions during training and audits executed trajectories during evaluation.

## Reproduce on Tillicum

Run this from the project directory. The batch job uses one H200, runs the unit tests, benchmarks 128 and 256 examples per batch, and runs the three-seed protocol.

    sbatch job.slurm --preset main --output results/reproduction

The smoke preset runs a fast end-to-end check.

    sbatch -q debug --time=00:15:00 job.slurm --preset smoke --output results/smoke-new --disable-checkpoints

The Slurm script uses the shared Hyak PyTorch environment. Set FWM_PYTHON to select a different Python 3.11+ environment with PyTorch and NumPy. For W&B, install its SDK in the selected environment or in .runtime/python. The configured project is formal-strategy-world-models. The default SDK mode is offline. When the SDK is unavailable, losses, system metrics, and evaluation records are written locally. An authenticated environment can explicitly opt into online logging with --wandb online.

The full comparison uses A compact task information, B task instructions in natural language, C the formal DSL, D the DSL with reverse action KL, and E the DSL with reverse KL after exact one-step abstract aggregation. Model D alone additionally has a score-guided inference evaluation. The batches and optimizer schedule remain matched across main variants. The primary protocol includes five reverse-KL pilots and one forward-KL pilot, a held-out composition split, paired frozen strategy edits, and one-seed training-data ablations.

## Outputs

- results/main/REPORT.md summarizes the original run.
- results/main/manifest.json gives the exact dataset streams, task catalog, and throughput benchmark.
- results/main/summary.jsonl.gz contains each run's final evaluation, including the counterfactual sensitivity records and uncertainty measures.
- results/main/metrics-*.jsonl.gz contains the training and validation curves, per-objective gradient norms, and GPU telemetry.
- results/main/traces.jsonl.gz contains expert and executed actions, decoded next states, verification results, and before/after PMFs for a paired edit.
- results/main/comparison.png and policy-pmf.png plot the study and edit distributions. The two example GIFs show actual execution.
- results/main/primary-D-1741-full.pt is the compact Model D checkpoint. Pass --checkpoint-variants A B C D E to retain all five primary checkpoints for the first seed when storage permits. Checkpoints contain half-precision copies of the model weights. Final metrics come from the in-memory evaluation weights.

If present, wandb-offline.verified.json lists the native offline archive and checksum. Concatenate multiple .part files in filename order when extracting the archive. The unabridged trajectory traces remain in the local results.

The dataset is generated in memory. The manifest, deterministic layout streams, and experiment command reproduce it. Training artifacts, caches, and results from the provided Slurm script stay under this directory.

Generate the report and plots for a completed output directory with the project’s Python and an environment with Matplotlib and Pillow.

    python -B -m formal_world_model.report results/reproduction
    python -B -m formal_world_model.visualize results/reproduction
