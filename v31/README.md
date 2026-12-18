# V31 | Learning unlabeled load models over time

[Results and interpretation](../results/v31_h200/REPORT.md) · [Protocol](../results/v31_h200/protocol.md) · [Tests](../tests/test_v31.py)

## Replay

Use the project root, Python 3.9 or newer, NumPy and Matplotlib. The reference numerical replay used NumPy 2.0.2 on the Mac. The V30 module and its copy of the original V28 motor weights in results/v30_h200/inputs/motors.npz are dependencies. All four model response sets are included. Replay overwrites the derived files.

```bash
python3 -B -m pytest -q tests/test_v30.py tests/test_v31.py
python3 -B -m v31.experiment
python3 -B -m v31.metrics
python3 -B -m v31.experiment --explicit
python3 -B -m v31.metrics --explicit
python3 -B -m v31.routing
python3 -B -m v31.retention
python3 -B -m v31.feedback
python3 -B -m v31.robustness
python3 -B -m v31.figure
python3 -B -m v31.audit
```

Use a separate copy for new inference. From the root, first create results/v31_h200 and generate both sets of prompts with `python3 -B -m v31.generate` and `python3 -B -m v31.generate explicit`. On Tillicum submit these four jobs with the project directory and motor archive available.

```bash
sbatch v31/h200.sh 4
sbatch v31/h200.sh 27
sbatch v31/h200.sh 4 -explicit
sbatch v31/h200.sh 27 -explicit
```

Each job requests one H200 on the mathai account. It reads local weights from /gpfs/models and uses greedy vLLM generation with thinking disabled and a maximum of 120 output tokens. The response cache stores model name, shard sizes, prompt digest, tokens and timing. Cached replay makes the proposal for any encounter identical between arms using the same model and prompt. Real workloads could have different batching, latency and prior context.

## Design

- [world.py](world.py) defines a 40 Hz cart, seven simulated loads and three 100-deployment schedules. The first five loads are position-dependent friction, extra mass, speed-dependent resistance, a thermal loss driven by past squared commands and a hysteretic play operator. The last two are a relaxing displacement and a periodic rail. These are stylized models. Each trial starts with hidden state zero. Unseen pairs add the force effects or change mass, with interactions through the motion. All comparisons use matched starts.
- [program.py](program.py) extends V30's restricted expression parser with one scalar recurrence per term. Expressions are interpreted using validated syntax trees. Candidate features use only numbers and motion measurements. Direct command feedthrough is disallowed except inside a direction gate. The script normalizes optional output labels for both prompt sets. The numerical search tries 145 features including 80 stateful filters and products. Its inputs include acceleration and the nominal physics, a substantial prior. Single terms and pairs get a least-squares gain fit with magnitude bounded by 32. The fitter ranks a shortlist using the first 56 samples, selects with 20 validation samples and checks the remaining 20. Every segment must meet 0.34 N RMS error. Each fallback stage reuses these splits, so the confirmation segment is a gate within an episode. Future motion supplies the independent outcome.
- [control.py](control.py) tracks a target velocity that changes every second during the three-second scoring period. The controller evaluates the current expression with the desired acceleration and nominal drive for inverse dynamics. Recurrences use realized measurements when updated. During the adaptive prefix acceleration noise has standard deviation 0.025 m/s². Trajectory scoring uses the simulator's realized motion. Commands saturate at ±32 N. Each trial needs mean absolute velocity error below 0.20 m/s in the final half of all three target holds. This is performance against the nominal response trajectory, including its acceleration limit. Clipping is separately recorded and prevents storage.
- [experiment.py](experiment.py) maintains an independent archive per method per stream. A write requires a successful unclipped trial with unexplained load at most 0.45 N. Equal versions are deduplicated, older versions preserved. The archive contains expressions and coefficients without device names. Prior terms can be combined and refitted. The locked tests permit no persistent changes. The strict test averages prior forces from tick zero. The retrieval-only test scores previously stored programs without changing gains. The refit test also considers pairs of previously stored terms after 96 observed transitions. No model gets sensor samples from the 60 locked tests.
- Modes include the uncorrected motor, recursive least squares on five features (forgetting factor 0.99), static numerical search, stateful numerical search, 4B or 27B escalation after basic fitting, 27B on every unlocked trial, numerical search then 27B (unbounded), the full hybrid and the hybrid with its archive reset after every episode. In the hybrid the order is reuse, basic fit, numerical search, 4B and then 27B. If no stage passes, run the bare motor. Each LM can supply four features, combined with the existing library and basic terms. The large model receives the same measurements as the small one. The numerical solver can pool their proposals. Neither model gets the solver's internal state.
- [retention.py](retention.py) tests successive snapshots of the original hybrid library on the same 60 locked cases. [feedback.py](feedback.py) reuses the original saved decisions and introduces a local observer. It estimates load as applied force minus nominal spring, damping and inertial force. The next command uses the mean of the last correction and the new unexplained load, limited to ±12 N. A separate guard switches off a blueprint if it predicts a correction beyond 12 N, risks clipping or misses the measured load by more than 1 N on average over four ticks. [robustness.py](robustness.py) delays or corrupts only the standalone observer's measurements. No follow-up updates the archived programs.
- [audit.py](audit.py) checks all prompt hashes, model access, trajectories, acceptance gates and archive histories. [metrics.py](metrics.py) exports the aggregate scores. The original and revised prompts use unsuffixed and -explicit filenames respectively. The grouped counts of stored 4B or 27B programs denote the final stage that passed, which can include a combination with other features.
