# V30 · Inference-time changes to executable physics

[Report](../results/v30_h200/REPORT.md) · [Protocol](../results/v30_h200/protocol.json) · [Scored traces and receipts](../results/v30_h200) · [Tests](../tests/test_v30.py)

## Scope and benchmark

A nominal V28 spring motor drives a simulated 1.6 kg cart at 40 Hz. It observes position, velocity and target speed. Its parameters remain fixed. The externally stored correction adds a force to the motor command. The plant computes acceleration independently from the bounded command, the nominal spring and dashpot, and the actual additional load. The target reverses direction after one second. The reference follows the nominal acceleration command, clipped to 6 m/s². The pass criterion is mean absolute error against this reference below 0.20 m/s in each of the two half-second scoring windows. The absolute actuator bound is 32 N.

Each run starts empty. Per device, one editable expression or sum and its current fitted coefficients can persist. Device labels supply explicit bindings. Two-component tests sum the associated programs with no new identification. All sensor variables are normalized by their SI units. x is position, v velocity, w velocity 100 ms earlier, z a second sensor or distractor. The tests expose apparatus descriptions, never simulator implementations, gains, or ground-truth equation identifiers as prompts.

The initial terms are x, v, sign(v), and v times absolute v. Both ordinary viscous damping and quadratic drag lie in that span. The other ten loads involve saturation, relative velocity, slack, position-dependent damping, pressure, periodic force, delayed damping, softening, one-way resistance and nonlinear gap-dependent drag. Tests provide a finite witness against exact representation in the initial span. The extended grammar supplies mathematical operations including products, division, literal powers, elementary functions and min/max. The formulas are not selected from a catalog of true solutions. The grammar, physical coordinates, calibration equipment, ability to add loads and observed apparatus identities are substantial prior knowledge. No claim of unconstrained discovery is intended.

## Code and comparison arms

- [world.py](world.py) contains the simulator, noisy fixture, matched schedules and motor loader. [program.py](program.py) parses restricted scalar syntax with a bounded AST. No model text is run as Python. The numerical solver fits scales, rejecting rank-deficient or excessive coefficients. These checks do not constitute a proof of physical correctness.
- [prompts.py](prompts.py) and [sample.py](sample.py) build frozen counterfactual H200 responses. [experiment.py](experiment.py) consumes them on demand, verifies proposals, replays the same initial condition, and updates the per-device library only on a successful, unclipped outcome with mean unexplained load at most 0.45 N. Rejected programs never overwrite stored ones. Reports count a completed rollout under the tracking threshold even when a stricter admission check fails.
- Method A is the frozen motor. B refits existing coefficients and searches subsets of the four starting terms. C uses 4B to select a sum from those terms. D uses B then 27B on unresolved failures. E checks a 27B proposal after every initial trial and can request another. F uses B then 4B and 27B. G uses B then deterministic expression synthesis. H uses B then 4B. J uses G then 27B. K uses B then 4B, numerical synthesis and 27B. N uses F with memory discarded between episodes. O supplies true loads. E is an every-episode comparison, not an LM issuing motor commands at 40 Hz.
- [search.py](search.py) grows expressions through three stages with beam width 16 using training residuals, retaining up to three distinct predicted vectors. The search has a fixed operation and constant budget, including sine and tanh functions at several scales. This is a strong, domain-informed baseline. The network and the numerical search have different compute and expression budgets.
- [online.py](online.py) and [teacher.py](teacher.py) implement actual conditional calls on moving trajectories without a reset, independent of the fixture study. Different trajectories match different states after intervention. Only separate device memories are processed together in a batch. The simulator pauses during inference. All queries and observations are stored.
- [refit.py](refit.py) estimates a single new scale from the first four or twelve transitions and keeps the expression fixed. [budget.py](budget.py) permutes episode order within each parameter regime, applying a per-device teacher cap. Both are exploratory follow-ups.
- [metrics.py](metrics.py) creates paired and per-group tables. [validate.py](validate.py) rechecks response digests, regenerated prompts, admission history and recorded online trajectories. [figures.py](figures.py) makes the charts.

## Replay on CPU

From the project root, use Python 3.9 or later, NumPy and Matplotlib. The reference scoring environment had NumPy 2.0.2 and Matplotlib 3.9.4. The existing prompts and outputs suffice. Tests also use pytest and the V29 motor accessor. Replaying overwrites generated summaries and traces in the V30 results directory.

```bash
python3 -B -m pytest -q tests/test_v30.py
python3 -B -m v30.experiment
python3 -B -m v30.refit
python3 -B -m v30.budget
python3 -B -m v30.metrics
python3 -B -m v30.figures
python3 -B -m v30.validate
```

The optional command `python3 -B -m v30.online` regenerates the three CPU baselines and overwrites the matched Hyak baselines. Use a separate copy for that comparison. Replaying online model actions uses the saved teacher and hybrid files. Regeneration of those two files requires the actual model. CPU and H200 libraries can differ in floating-point tie-breaking between algebraically equivalent formulas. The standard audit replays saved programs one step at a time, anchoring velocity to the recorded trace to avoid accumulating round-off on unstable trajectories. The Hyak check uses NumPy 2.2.6 in the original container, reruns proposal selection and verifies uninterrupted trajectories. Run `sbatch v30/check.sh` after the moving job completes to repeat that check.

## Repeat inference on Tillicum

Submit from the V30 project directory with v30 and results/v30_h200/inputs/motors.npz present. The latter is a copy of the original V28 motor archive. The shell scripts request the mathai account and one H200 each. The local Apache-licensed Qwen3.8-27B and Qwen3.5-4B weights and vLLM container are read from Hyak. No network model endpoint is used. Generation uses greedy non-thinking mode, up to 85 tokens, with all models frozen. Model inventories and input hashes are in the receipts.

```bash
sbatch -J v30-teacher v30/h200.sh 27 large1 large2 cold
sbatch -J v30-local v30/h200.sh 4 small1 small2 fixed1 fixed2
sbatch -J v30-online v30/online.sh
```

Use a separate working copy if retaining the supplied raw results. Slurm logs and configuration files are in the results directory. Job 643920 was superseded after a sensor-delay test caught a one-tick error. The corrected job is 643925. The independent calibration tables did not change, and the counterfactual prompts were checked again. Only the corrected trajectories enter the reported comparisons.
