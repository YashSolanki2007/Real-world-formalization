# V28 · Zero-shot physical adaptation through executable environment blueprints

V28 starts from the V27 result that small models can choose among evaluated options more reliably than they can produce free-form commands. Here the model writes a reusable mathematical correction. The environment blueprint describes the modeled plant, while the task supplies the existing local velocity objective. The original V24–V27 code, checkpoints, and results stay intact.

## Interface and experimental separation

Each system uses three 96-unit nominal supervised imitation networks. Each network learns on a single, documented nominal physical configuration under one training seed. Inputs are coordinates, velocities, and the local velocity objective; output is a force, torque, or impulse command in physical units. The neural motor and Qwen checkpoints are frozen during evaluation.

The executable environment graph uses the V25 dimension-checked language. The reference simulator is an independent implementation. The sliding model handles uphill and downhill directions, opposite slide directions, gravity projection, static friction, kinetic friction, and stick/restart when a zero crossing occurs within a control interval. In the continuous systems, the next measured velocity follows the chosen action and simulated physical effects. Impact is a discrete contact event. The two-link arm solves both angular accelerations through a coupled two-by-two inertia matrix. The coupled carts have two active commands and opposing interaction forces.

The model receives sensor state, the local objective, the original command, and, depending on the condition, signed and dimensioned physics estimates. The input retains separate measured, commanded, computed, approximate, and unknown quantities. Device coefficients are supplied apparatus measurements for this controlled study. The true plant is independent of the edited, stale, missing, and inaccurate blueprint values. No future simulator observations enter a strict zero-shot prompt. Example [task targets](../results/v28_h200/task-blueprint-examples.json) and an independent [editable physics blueprint](../results/v28_h200/blueprints/block-complete.phys) are provided.

The writable surface consists of fixed actuator names and a small typed grammar.

```text
u0 KEEP
u0 ADD a_force
u0 SET mass * a_desired_acceleration + a_force
u0 SCALE 1.02
u0 IF v0 < goal0 THEN ADD a_force
```

The names in those examples are illustrative fields. Real requests declare their available variables and units. A two-actuator program writes both statements separated by a semicolon. The expression grammar supports arbitrary signed sums of declared compatible terms and dimensionally valid products, plus dimensionless multipliers. The decoder masks tokens with LM Format Enforcer. A separate compiler validates parsed actuator units, dependencies and execution. The language model chooses the symbolic expression and any multiplier; the implementation supplies no desired correction expression or inverse-command number to the program-authoring conditions.

Variants E and F share the same generated first program. F re-evaluates each proposal with the active blueprint and can request one revision. It opts to preserve the original on an invalid or out-of-bounds correction, or after a material modeled regression. Approximate predictions are used as selection guidance. The underlying motor still executes within its actuator limits. H is an independently measured mathematical inverse. I is a V27-style option selector and is a comparison only. G and P both omit the same physical effect, and G additionally sees an actual matched earlier response. Hm is the deterministic incomplete-physics plus observed-discrepancy control.

Compiled programs execute at every 25 ms simulator tick. Free numeric and option-selection comparisons hold the selected correction as an offset while the nominal feedback motor continues updating. The reset benchmark is normally 2 seconds, with a 1-second shared spring window to keep the nonlinear constant-velocity reference inside the actuator limit. Impact is scored at the single collision event. The repeated transition simulation replays the measured inference delay, during which the motor continues operating. It logs current-episode, earlier-episode, and related-regime experience separately.

The separately frozen confirmation motors learn the same nominal tasks from more suitable observation features, including periodic joint coordinates in the arm. Cases in that confirmation use a fresh cohort, including both signs of incline and both slide directions in the pure-slope condition. They retain the same model checkpoint, program grammar and verifier. Arm trajectories are scored with smaller internal RK4 integration steps after a coarse integration pass was unstable under some bounded torques. The update retains the physical equations, actuator limits, and 25 ms control interval.

## Reproduction

Use the pinned [V24 numerical runtime](../v24/README.md), the [V27 frozen Qwen revisions](../v27/models.json), and the existing Hyak PyTorch runtime. Install `lm-format-enforcer==0.11.3` in the experiment's own dependency directory. H200 jobs use one GPU, store input and model SHA-256 receipts, retain raw completions and grammar masks, save partial completed batches for resuming, and log through offline W&B. Native simulation does not require an H200.

```bash
python -B -m pytest -q tests/test_v25.py tests/test_v27.py tests/test_v28.py
python -B -m v28.study prepare --data inputs/core-cases.json --out inputs/core-cases.json \
  --motor inputs/motors.npz --count 36
python -B -m v28.study initial --data inputs/core-cases.json \
  --motor inputs/motors.npz --out inputs/core-first-requests.json
V28_ROOT=/path/to/hyak/experiment/root sbatch v28/h200.sh core A,B,C,D,R,E,F,G,H,I,J,K,L,P,Q,W,Hm 3B
python -B -m v28.study score --systems block --data inputs/core-cases.json --motor inputs/motors.npz \
  --first results/core-3B-first.json --post results/core-3B-post.json \
  --review results/core-3B-reviews.json --out results/v28_h200/core-score-block.json
V28_ROOT=/path/to/hyak/experiment/root sbatch v28/live_h200.sh
python -B -m v28.oracle --out results/v28_h200/go1-oracle.json
python -B -m v28.report --root results/v28_h200
```

The oracle evaluates coordinated joint target changes on the prior frozen Go1 motor and restores the identical simulator state for every candidate. Its future-outcome ranking is for offline evaluation. The [study protocol](../results/v28_h200/protocol.json) specifies the full-course gate. [Scientific report](../results/v28_h200/REPORT.md)
