# V32 | Prediction, identification and transfer

[Results](../results/v32/REPORT.md) · [Design](../results/v32/protocol.md) · [Tests](../tests/test_v32.py)

## Replay from saved proposals

From the project root, use Python 3.9+, NumPy, pytest, MuJoCo and Matplotlib. Reference simulation used NumPy 2.0.2 and MuJoCo 3.3.7 on the Mac. V32 depends on V30's motor loader, results/v30_h200/inputs/motors.npz, V31's simulator and results/v31_h200/sensitivity.csv. Use a separate copy to preserve saved results. Full replay rewrites derived data. Wall times vary.

```bash
python3 -B -m pytest -q tests/test_v32.py
python3 -B -m v32.study
python3 -B -m v32.benchmark
python3 -B -m v32.generalize
python3 -B -m v32.generalize novel
python3 -B -m v32.transfer
python3 -B -m v32.metrics
python3 -B -m v32.followup
python3 -B -m v32.reuse
python3 -B -m v32.audit
python3 -B -m v32.figure
```

## Repeat model inference on Tillicum

Generate inputs locally from the project root with `python3 -B -m v32.diagnose` and `python3 -B -m v32.novel`. Copy v32 and results/v32/messages*.json to the Hyak study root. The launcher requests one H200 under mathai and uses offline vLLM and existing weights.

```bash
sbatch v32/h200.sh 4
sbatch v32/h200.sh 27
sbatch v32/h200.sh 4 -novel
sbatch v32/h200.sh 27 -novel
```

Copy the four qwen*.json receipts back before scoring. [Generation](generate.py) uses greedy decoding, no thinking, at most 160 output tokens and seed 32. Qwen3.5-4B and Qwen3.8-27B receive the same structured evidence. Each model proposes an experiment, a brief explanation and up to two terms. The solver evaluates mathematical terms. Free-text explanations never execute. Calls are generated in batches for paired replay, with no external inference endpoint. The controller consumes a response only on its prescribed branch.

## Implementation

- [Diagnosis](diagnose.py) computes residual correlations and simple fit errors from 48 observations. Names, ground-truth parameters, later samples and success are excluded. The parser extends V31's bounded scalar expression interpreter. A term can have one recurrent scalar, or use measured acceleration as a standalone mass feature. Only bounded direction functions can see the current command.
- [Equations](model.py) include a domain-informed menu of 70 terms. It covers inertia, speed and position nonlinearities, products, mechanical play, exponential memory and squared-effort thermal loss. This is a strong prior designed with V31's mechanisms in mind. One- and two-term least-squares fits are shortlisted with a complexity penalty. The score is the worse of fitting and validation RMS errors in N plus 0.035 per term. A score above 0.32 invokes fallback. Conditional coefficient standard errors in each stored shortlist assume a fixed structure and do not capture model uncertainty. The two best candidates and scores are recorded. The last 24 identification ticks select the program, so test outcomes and forecasts provide the independent check.
- [Probe selection](probes.py) ranks six experiments by predicted speed disagreement among up to six fits to the initial 48 samples. A speed and travel screen rejects predicted excursions beyond 4 m/s or 3.5 m. Force is bounded by 32 N. The solver can push, pull, reverse, rest, oscillate or continue passively. The experiment occupies ticks 48–71, followed by 24 ticks under the original controller. Integrated squared deviation from the nominal command and absolute mechanical work measure intervention cost. These are descriptive costs, without an energy penalty in the selection rule.
- [Study](study.py) follows the 3 × 100 V31 streams. Use the first 32 ticks to fit preliminary hypotheses and 16 to rank them. The hybrid asks 4B if the best penalized score exceeds 0.115 and also asks 27B above 0.23. The last allowed probe proposed wins. Both sets of terms can be combined. The final solver fits on 72 ticks. It reuses prior terms if their score is at most 0.165, otherwise searches the expanded vocabulary. Write only after successful unclipped control with mean unexplained load below 0.38 N. Archive entries include gains. Normal reuse refits them. Strict evaluation averages previously stored corrections from tick zero without identification, observer corrections or model calls.
- [Control](control.py) uses one stored scalar state per recurrent term. Given desired acceleration, it computes the nominal inertial, spring and damping forces plus learned compensation. Direction-dependent forces get four fixed-point iterations. A disturbance observer averages the previous correction with the new residual, bounded at ±12 N. Predictions use the nominal mass plus fitted payload. During the state delay test the controller propagates a timestamped measurement and its stored history with executed commands. During the actuator test it projects through the pending commands and can use the scheduled target at execution. The actuator queue begins with zero force. The six-tick MPC variant simulates five constant-force plans around inverse control and chooses the one with smallest squared tracking error plus a small change penalty. Only the first action executes. Force is bounded inside the optimizer. Its clipping counter measures requests outside the bound, so it does not count plans already limited by construction.
- [Benchmark](benchmark.py) reuses V31's 168 fresh trials. All identification has concluded when each simulated delay starts. Force delay affects the observer residual only. State delay also delays residuals. The update experiment keeps feedback active while delaying application of a fitted program. It is a timing simulation. Forecasts start after the same passive trajectory for every method and use 40 prespecified forces, changed every eight ticks, with no measurement updates. The active arm's identified program is replayed on the passive state and history for these matched tests. The sequential stream instead continues from the actual probe for control and uses the common passive state only for forecasts.
- [Additional tests](generalize.py) evaluate archive snapshots, V31's basis and a thermal ablation. [Extra mechanisms](novel.py) add a one-way clutch, a two-stage lag and a cubic spring. [Reuse](reuse.py) separately accumulates only accepted Qwen terms on those 90 deployments, then freezes them for new singles and mixtures with linear drag. The generic operator comparison adds common unary functions and powers after inspecting these families. [Follow-ups](followup.py) include a command guard, timing and braking.
- [MuJoCo](transfer.py) implements a guided carriage pushing a second unactuated slider with randomized gap, resistance and mass. A separate position controller targets 1.2 m of payload travel within 5 cm and final speed below 0.1 m/s. Simulation uses ten 2.5 ms substeps per control tick. This tests transfer to contact dynamics and a different controller in simulation.
- [Audit](audit.py) checks proposal hashes, regenerated model inputs, archive histories, original observer scores, forecast consistency and frozen transfer replays. [Metrics](metrics.py) produces matched tables. Counts are paired across methods and repeated across delays, with three independent training histories.
