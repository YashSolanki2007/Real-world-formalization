# V27 · Physics-grounded representations for frozen language models

V27 runs an information-matched physical correction study with frozen Qwen2.5-Instruct checkpoints at nominal sizes of 0.5B, 1.5B, 3B and 7B. It uses the V25 checked math runtime and keeps earlier experiments and models intact. The Go1 bridge uses the same frozen V24 motor and V26 actuator checks. The study gates Go1 using actual outcomes in the simpler environments.

## Experiment

Each system has one nominal supervised controller. A 64-unit tanh layer and its fitted readout imitate an inverse controller on 2,300 nominal states. The independent nominal imitation test has 300 states per system. The primary set has 21 previously unseen states per system across three seed groups, with shifted masses, coefficients, interactions or added effects. A second set has 12 fresh states per system. The motor stays frozen during all evaluations. The plant runs separately from the editable model.

| System | Controlled quantity | Observed outcome |
|---|---|---|
| Sliding block | Applied force | Acceleration from measured velocity change |
| Incline | Longitudinal applied force | Acceleration from measured velocity change |
| Mass-spring-damper | Applied force | Acceleration from measured velocity change |
| Interacting carts | Pre-contact actuator impulse | Post-impact velocity of cart B |
| Two-link arm | Shoulder actuator torque | Shoulder angular acceleration from measured velocity change |

The typed interface separates measured state, commanded quantities, kinematic projections, exact mathematical relationships, approximate physical predictions, unknown effects, and measured outcomes from earlier ticks. Graph evaluation records declared units, equation dependencies and value availability. A deterministic inverse maps from the physical force, impulse or torque to the corresponding nominal actor's command interface. Simulated Go1 uses a separate damped local Jacobian inverse limited to the selected leg. The inverse caps every joint adjustment relative to the original V24 target.

A command in the primary pre/post condition receives the same initial typed snapshot as the typed-only condition. An additional generation sees the mathematical runtime evaluate the previous command against the local objective. It can preserve that command or revise it. Quantities remain estimates until simulated execution. Output units and actuator bounds are checked independently. Missing, invalid and abstaining outputs are accounted for in scoring.

The calculator comparison uses arithmetic products built from the same observations. Coefficient edits, structural removal and deliberately wrong physics change the supplied blueprint with the plant held fixed. Discrepancy memory uses a previous observed command and response in the same short episode or a preceding cart contact under the same regime. The simulated unmodeled additive force or torque is constant over each short episode. This makes the deterministic memory comparison a controlled system-identification case. It is a favorable setting for that baseline.

The command-selection follow-up shares exactly the same candidate set across the raw and grounded conditions. The candidate set includes the frozen command, a partial mathematical correction, the full mathematical inverse and an inverse that incorporates the previous measured discrepancy. The methods see different evidence about the same candidates. The simulator-based candidate oracle is for offline analysis. The free scalar comparison uses an explicit command field and validates its unit.

## Run

Native preparation, scoring and plotting use the [V24 environment](../v24/README.md). Use the repository root and set `PYTHONPATH` for its pinned Playground. The four checkpoint revisions are in [models.json](models.json). Inference receipts record SHA-256 of every local model and tokenizer file, decoding configuration and GPU usage. Model checkpoints are staged only in the Hyak experiment directory. The V26 3B copy uses the same pinned weight hashes.

```bash
python -B -m pytest -q tests/test_v24.py tests/test_v25.py tests/test_v27.py
python -B -m v27.study data --data inputs/cases.json --motor inputs/nominal.npz
python -B -m v27.study initial --data inputs/cases.json --out inputs/initial.json
V27_ROOT=/path/to/hyak/experiment/root sbatch v27/h200.sh 3B 0.5B 1.5B 7B

python -B -m v27.followup prepare --data inputs/followup-cases.json --motor inputs/nominal.npz \
  --metadata inputs/followup-options.json --out inputs/followup-requests.json
V27_ROOT=/path/to/hyak/experiment/root sbatch v27/followup.sh 3B 0.5B 1.5B 7B

python -B -m v27.report --root results/v27_h200 --gate-only
python -B -m v27.report --root results/v27_h200
```

Closed-loop scoring captures one 20 ms change and a 200 ms control window with bounded feedback offsets for the continuous systems. The cart test resolves a single impact. The Go1 escalation criterion and the normalized model-size comparison are in the [study protocol](../results/v27_h200/protocol.json). [Scientific report](../results/v27_h200/REPORT.md)

To rescore the archived Go1 pilot against the pinned V24 motor, run `python -B -m v27.go1 choice-score --root results/v27_h200`. The archived V27 cases include the initial simulator states used for that pilot. Generating a new pilot input set with `choice-prepare` requires a V26 state collection supplied via `--states`.
