# V35 · Persistent calibration for frozen robot policies

[Study report](../results/v35/REPORT.md) · [Figure](../results/v35/outcomes.png) · [Paired data](../results/v35/scores.csv) · [Tests](../tests/test_v35.py)

Run from the repository root. The archived results include all 72 GPU output shards, the 504 deployment settings, free-motion measurements, both language-model batches, measured correction checks, chronological rule decisions and timing receipts. Model weights and simulator assets live outside this repository. V35 imports V34's observation and policy adapters, nominal response, feature vocabulary and retrieval baseline.

## Inspect and verify the recorded study

The scoring, plotting and auditing commands run offline. The local reference environment uses Python 3.12 with NumPy 1.26.4, pytest, Matplotlib and Pillow. Run the checksum check before regenerating any files.

```bash
(cd results/v35 && shasum -a 256 -c trial-inputs.sha256)
python -B -m v35.metrics
python -B -m v35.visuals
python -B -m pytest -q tests/test_v34.py tests/test_v35.py
```

For a deeper audit run these commands in a copy, with the archived probe and verification data and Qwen receipts. The solver verifies the SHA-256 of each source packet before using responses. Different numerical libraries can change the last digits.

```bash
python -B -m v35.world
python -B -m v35.learn
python -B -m v35.solver 4
python -B -m v35.solver 27
python -B -m v35.plan early
python -B -m v35.plan
python -B -m v35.profile
```

The profiler reruns the original lookup and the indexed implementation, checks the decisions against the archived plan and saves fresh local timings. It skips the first pass and records three timed repetitions.

## Protocol

* [world.py](world.py) defines the test apparatus. Six tasks × 12 conditions × seven cycles give 504 starts. The gain ranges from 0.90 to 1.10. Each consecutive block of 12 contains every condition once. Each cycle of 72 crosses every task with every condition. The perturbations are synthetic transformations of the x motion command. The other six action channels pass through. Backlash uses a moving interval around y. Hysteresis holds the sign of the last large y command. The switching actuator changes at step 60 after each reset.
* [probe.py](probe.py) records commanded xyz and measured x displacement in mm in a standard free-motion pose. Each diagnostic sequence resets the simulator, clears the gripper and settles for 15 ticks. The probe archive has shape 504 × 160 × 4. It supplies fixed diagnostic motions, with adaptive stopping and escalation. All blocks were precomputed for comparison. No controller sees the hidden fault, gain or task outcomes during selection.
* [learn.py](learn.py) uses V34's six-tap response to predict x displacement. The first 24 movements screen for healthy operation at ≤0.39 mm residual RMS. The four V34 fits then compete against error limits of 0.30 mm and 55% of baseline. A previously learned rule must beat 0.33 mm and 50% of baseline. Screening thresholds were informed by preliminary probe statistics. Healthy results are in-simulation diagnostics, with no independent hardware validation.
* Unresolved cases use 64 movements to fit and 32 to validate up to three of 36 terms. Search uses a tiny numerical ridge, a coefficient bound of 1.4 and a 0.035 mm penalty per term. If the winning RMS exceeds 0.30 mm, [generate.py](generate.py) requests up to three formulas from Qwen3.5-4B, then Qwen3.8-27B if still unresolved. Model inputs include deconvolved residuals, binned means, ordered examples and the simple fit. The larger model sees the smaller one's suggestion. These calls are precomputed in batches for the no-memory comparison.
* [language.py](language.py) interprets a restricted expression tree with arithmetic, clipping, comparisons, branching, a fitted threshold and one optional recurrent scalar. It rejects arbitrary Python execution. [solver.py](solver.py) fits each expression alone and with one existing term, adding a 0.015 mm cost for extended syntax. The deterministic winner remains eligible.
* [verify.py](verify.py) takes 40 independent motion commands and executes the same sequence with the correction in LIBERO. Prediction and measured compensated motion must each reduce RMS error by more than 20% against the uncorrected reference before a new rule is admitted. This validation uses a nominal impulse-response estimate. Admission is independent of task completion. The measurements are stored separately from the original 160 steps.
* [plan.py](plan.py) replays the 504 deployments in order. Each memory starts with the original four rules and grows only after verification. The no-Qwen arm maintains its own memory. The no-memory arm can use Qwen but clears new rules between deployments. The full arm stores fitted formulas and coefficients and compares them against fresh observations. Its controller uses only the current entry of the compiled plan. Task rollouts can therefore be distributed across GPUs without leaking future experience. Feedback from task success never updates memory.
* [eval.py](eval.py) performs the task after a reset from the specified LIBERO start. Every ten steps the frozen VLA consumes two images, language and proprioception. Corrections invert the actuator model over 401 possible x commands. If a correction is active, every 24 steps from step 48 the controller checks a recent window for drift. It may fall back to a V34 fit or no correction when the current model's error exceeds 1 mm and the replacement scores below both 0.65 mm and 43% of that error. No live model call is made in a task. The V34 control uses the first 24 task steps for its lookup.
* [metrics.py](metrics.py) checks matching task, initial simulator state and image hashes across all six methods, plus the common V34 and SmolVLA prefix. It fails on inconsistent duplicates. The reported confidence intervals use 10,000 paired resamples of task-by-setting cells. The budget sensitivity counts recorded successes whose task and diagnostic commands fit within 220 ticks.

## Run a fresh study

Use an isolated working directory. Copy v34, v35, results/v34/fits.json and results/v35/starts.json. The latter contains four V34 reference camera hashes for a reset check. Follow the [V34 environment setup](../v34/README.md) for the local LIBERO simulator and the H200 policy environment. Use the same local numerical environment for packet creation and fitting. The Slurm scripts use the Hyak mathai allocation. Transfer the indicated artifacts between local and cluster working directories as needed.

1. Run `python -B -m v35.world`, then `python -B -m v35.probe` and `python -B -m v35.learn`. Transfer messages.json to Hyak.
2. Submit `sbatch v35/qwen.sh 4`. Bring qwen4.json back. Run `python -B -m v35.solver 4` and transfer messages27.json to Hyak.
3. Submit `sbatch v35/qwen.sh 27 27`. The first 27 is model size, the second is the input suffix. Return qwen2727.json and run `python -B -m v35.solver 27`.
4. Run `python -B -m v35.verify simple` and `python -B -m v35.verify advanced` with the local simulator. Build both plans in the order shown above. Transfer schedule.json, early.json and plan.json to the GPU study folder.
5. Submit one array per arm from the GPU study folder. Each shard contains 42 starts. Use a clean output directory because workers skip saved IDs. Wait for all arrays to finish and resubmit any incomplete shards after checking the camera preflight. The optional pool worker is an alternative to separate arrays. Avoid simultaneous writers for the same shard.

```bash
for arm in smolvla pi05 v34 no_lm no_memory full; do
  sbatch --array=0-11 v35/gpu.sh "$arm"
done
```

6. Bring the JSONL shards back to the analysis directory. For a new run, create a new input manifest and score the data. Checksums of rerun logs change with timing and job IDs.

```bash
(cd results/v35 && shasum -a 256 *.jsonl schedule.json starts.json messages*.json qwen*.json early.json plan.json > trial-inputs.sha256)
python -B -m v35.metrics
python -B -m v35.visuals
```
