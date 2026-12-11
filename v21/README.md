# V21 · Executable blueprints for mobile manipulation

This experiment tests whether frozen physical policies can carry out new object selections, task sequences, and branching programs. A typed runtime reads a structured scene, evaluates the program, and hands each local geometric goal to a small controller. The simulator alone applies motor commands and changes physical state. A separate checker scores the resulting object positions and gripper contents.

```mermaid
flowchart LR
    Program[Blueprint source] --> Compile[Parser and type checker]
    Compile --> Runtime[Grounding and task sequencing]
    Scene[Structured perception] --> Runtime
    Runtime -->|"Skill and local goal"| Instructor[Instructor]
    Instructor -->|"Five physical setpoints"| Executor[Executor]
    Executor -->|"Five motor commands"| Simulation[Continuous 2D simulator]
    Simulation --> Scene
    Simulation --> Outcome[Independent final-state checker]
```

The instructor reads the current physical state and the goal relative to the base. Its default period is two simulator ticks, with immediate refresh on skill or target changes. The executor also reads current physical state and runs every tick. Both use a shared trunk conditioned on a skill indicator. Training is supervised imitation. The executor learns from a proportional tracking teacher on randomized physical states and commands. The instructor learns from a proportional goal-to-command teacher and a secondary consistency loss through the frozen executor. Program text, object color, and semantic object IDs stay in the interpreter.

## Reproduce the published run

From the project root, use Python 3.10 or later with PyTorch, NumPy, pytest, Pillow, Matplotlib, and W&B installed. Use an H200-capable CUDA build of PyTorch on the cluster. On Tillicum, the jobs used the shared PyTorch environment and job-local installs of pytest and W&B.

```bash
python -B -m pytest -q -p no:cacheprovider tests/test_v21.py

# Short CPU smoke test
python -B -m v21.train --out results/v21_smoke --device cpu --widths 64 --seeds 17 --steps 180 --batch 512
python -B -m v21.evaluate --models results/v21_smoke --out results/v21_smoke --widths 64 --seeds 17 --methods C D E G
```

Submit two serial jobs from the project root on a shared cluster filesystem. The Slurm script uses the `mathai` account and the `gpu-h200` partition. Set `V21_PYTHON` to the cluster interpreter if needed. If pytest or W&B are installed in a separate directory, point `V21_DEPS` there before submission.

```bash
export V21_PYTHON=/gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python
mkdir -p results/v21_h200 results/v21_h200_baselines
skills_job=$(sbatch --parsable --output=results/v21_h200/skills-%j.out v21/h200.sh results/v21_h200 skills)
baseline_job=$(sbatch --parsable --dependency=afterok:"${skills_job%%;*}" \
  --output=results/v21_h200_baselines/baselines-%j.out v21/h200.sh results/v21_h200_baselines baselines)
```

After both jobs finish, gather both output directories onto the machine running evaluation and assemble the outputs.

```bash
cp results/v21_h200_baselines/checkpoints/* results/v21_h200/checkpoints/
cp results/v21_h200_baselines/training/* results/v21_h200/training/
cp results/v21_h200_baselines/gpu.csv results/v21_h200/gpu-baselines.csv
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -B -m v21.evaluate --models results/v21_h200 --out results/v21_h200 --film
python -B -m v21.evaluate --models results/v21_h200 --out results/v21_h200 --diagnostics
python -B -m v21.media --models results/v21_h200 --out results/v21_h200
python -B -m v21.report --models results/v21_h200 --out results/v21_h200
```

The physical jobs train widths 64 and 128 for 3,400 updates at 1,024 synthetic samples per update. The three learned task baselines train for 1,800 updates on 80 atomic demonstrations each per seed. Seeds are 17, 29, and 43. The H200 script resumes from the latest saved optimizer state in its output directory and records W&B offline. Use a fresh path for a clean run. Raw results retain checkpoint SHA-256 hashes around evaluation, simulator traces, training inputs and optimizer traces, GPU samples, and early/mid/final physical checkpoints.

The GitHub results include the report, per-trial data, simulator replays, training summaries, and recordings. The model weights, optimizer states, and raw W&B archives live with the original runs. The [model artifact manifest](../results/v21_h200/model-artifacts.sha256) lists checkpoint paths and SHA-256 hashes.

## Implementation map

| Component | Files |
|---|---|
| Simulator and perceived scene | [environment.py](environment.py), [perception.py](perception.py) |
| DSL grammar, parser, type checking, and executable tasks | [DSL.md](DSL.md), [dsl.py](dsl.py), [runtime.py](runtime.py) |
| Learned skills, teachers, and training | [models.py](models.py), [train.py](train.py), [h200.sh](h200.sh) |
| Neural and hand-authored baselines | [baselines.py](baselines.py), [static_code.py](static_code.py) |
| Held-out cases, independent scoring, and rollout | [tasks.py](tasks.py), [rollout.py](rollout.py), [evaluate.py](evaluate.py) |
| Graphics and scientific report | [media.py](media.py), [report.py](report.py), [completed report](../results/v21_h200/REPORT.md) |
| Acceptance tests | [test_v21.py](../tests/test_v21.py) |
