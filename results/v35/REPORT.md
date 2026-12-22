# V35 · Can a frozen policy learn reusable actuator corrections?

[Implementation and reproduction](../../v35/README.md) · [Results by start](scores.csv) · [Aggregate scores](summary.json) · [Rule history](plan.json) · [Input checksums](trial-inputs.sha256)

**V35 completed 318 of 504 starts after calibration, compared with 180 for V34. Giving both systems a common motion budget reduced V35's score to 201.** The largest benefit came from measuring the actuator before the task and fitting a correction. Qwen added 10 net successes over the deterministic version. Persistent memory reduced the estimated number of language-model consultations by 24.3%, but frequent escalation remained necessary.

![Task success, diagnostic cost and model consultations across seven cycles](outcomes.png)

## Six methods on the same 504 simulated starts

The experiment crossed six LIBERO tasks, twelve actuator settings and seven repeats. Each method saw identical initial camera images, simulator states and per-chunk seed schedules. The six tasks involved putting soup, milk or barbecue sauce into a basket, placing a bowl on a plate, opening a drawer and moving a wine bottle onto a cabinet. Both pretrained policies were frozen. All V34 and V35 variants used SmolVLA.

| Method | Successes within 220 task steps | Rate | Successes within 220 steps including probes |
| --- | ---: | ---: | ---: |
| SmolVLA alone | 140 | 27.8% | 140 |
| π0.5 alone | 172 | 34.1% | 172 |
| V34 using the first 24 task movements | 180 | 35.7% | 180 |
| V35 without Qwen | 308 | 61.1% | 171 |
| V35 without persistent memory | 310 | 61.5% | 137 |
| **V35 full** | **318** | **63.1%** | **201** |

**How to read the timing comparison.** V35 gets a separate diagnostic session in a calibration scene, then starts the task from a reset. The first score allows 220 task movements after that session. The last column retrospectively counts the diagnostic commands against the same 220 steps. It holds the recorded actions fixed, excludes CPU and language-model time, and makes no allowance for moving to the calibration pose. Charging 15 settling steps per diagnostic reset as well leaves 200/504. An end-to-end hardware comparison would also have to account for sensing, communication, resets and compute. V34 diagnoses during the task. Its observation period is already in the 220 steps.

V35 used 24 probe steps on 290 starts and 200 on 214, averaging 98.7 extra steps or 4.94 simulated seconds at 20 Hz. Including task movements, it averaged 255.3 steps versus 184.4 for V34. The small policy's gains over standalone π0.5 reflect different information and calibration budgets. The study cannot establish overall superiority of either policy or a general robotics benchmark score.

## What did the LMs contribute?

In the full system the 4B model proposed mathematical features when the deterministic fit's validation error exceeded 0.30 mm. Every escalation to 4B also reached the 27B model. In the complete set of 267 difficult packets for the memory ablation, 4B improved the penalized fit on four. After both models, 38 finalists included a generated expression and 34 passed the independent motion checks. Chronological reuse changed which packets the full controller needed.

* **Compared with no Qwen**, full V35 gained 13 successes and lost three on paired starts. Its selected rule differed on 85 starts. Changes in what the system remembered account for some of the difference.
* **Compared with no persistent memory**, full V35 gained 14 successes and lost six. It used 49,760 diagnostic movements versus 66,304. The no-memory arm kept the original V34 library but discarded each newly discovered rule.
* **Compared with V34**, full V35 gained 155 successes and lost 17 before charging the cost of probes. The changed diagnostic protocol, numerical fitting and memory all contribute to this comparison.

An exploratory bootstrap resampled the 72 task-by-setting cells, preserving paired methods and all seven repeats. The 2.0 percentage point improvement over no Qwen had a 95% resampling interval of +0.4 to +3.6 points. This describes variation across the tested cells. A single shared memory history, repeated tasks and pilot-informed thresholds limit inference to new deployments.

### An example of reuse

On start 207, a soup task with a discontinuous cross-axis fault, Qwen suggested a clipping operation. Numerical fitting produced `1.255 × clip(y, −0.24, 0.24)`. The RMS displacement error on a fresh calibration trajectory fell from 1.77 to 0.42 mm when the controller applied the inverse. The system stored that approximation. It later retrieved it for starts 238, 254 and 264 on the wine, milk and bowl tasks. All three succeeded. Their underlying fault was saturation. A useful compensation can transfer even when the learned formula differs from the true mechanism.

The language model proposed combinations of a fixed set of operators. The controller cached complete fitted expressions, with no unrestricted code generation or policy updates. It did not learn a new physics simulator or synthesize arbitrary operators.

## Did the robot become independent of the larger models?

The system added 201 rules in chronological order. It reused a stored rule on 94 starts, including 40 uses of LM-originated rules. Of those 94 reuses, 82 crossed task boundaries and 39 crossed fault labels. Reuse was followed by 64 successes. Acceptance was based on measured free-motion error, so a rule could enter memory even if the subsequent task failed.

| Cycle of 72 starts | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full V35 successes | 47 | 40 | 45 | 52 | 46 | 46 | 42 |
| Starts requiring Qwen, full | 35 | 31 | 25 | 27 | 25 | 30 | 29 |
| Starts requiring Qwen, no memory | 39 | 38 | 40 | 38 | 36 | 40 | 36 |
| Stored rules reused | 6 | 11 | 17 | 17 | 15 | 11 | 17 |

The answer is **partly**. The full controller would request Qwen on 202 starts versus 267 without memory, including 197/451 repeat fault exposures after the first occurrence of each family. Success did not steadily improve. Both Qwen sizes ran on all 267 candidate packets on Hyak so each comparison could use identical evidence. The 202 figure comes from causal replay of the full controller, with no access to later rules. It implies 404 prompts instead of 534, not measured online latency or billing savings. The GPU jobs took 13.4 s and 42.6 s for the respective batches after loading.

Local CPU selection time grew with the library. [The original implementation](timing.json) took a median 2.71 ms over all starts. [A vectorized replay](fast.json) evaluated each distinct expression once per screen and reproduced the same decisions in 0.069 ms median and 0.210 ms at the 95th percentile. These timings cover lookup only, excluding simulation, new fitting, model calls and control. The GPU episodes used the saved chronological plan.

## Performance against the proposed targets

| Measure | Target | Observed |
| --- | ---: | ---: |
| Familiar faults | ≥80% | 130/168 (77.4%) |
| New fault families | ≥60% | 143/252 (56.7%) |
| Unnecessary corrections on healthy starts | <5% | 0/42, compared with 27/42 in V34 |
| Repeat fault exposures needing Qwen | <5% | 197/451 (43.7%) |
| Rule selection | <1 ms | 0.069 ms in optimized replay |
| Policy retraining | None | None |

All healthy V35 trajectories matched SmolVLA exactly, with 33 successes. The 42 healthy tests all included diagnostic motion, and zero observed false activations does not establish a population rate below 5%. Familiar faults include cross-axis coupling, a quadratic term, a one-step lag and a blend. New means outside V34's initial vocabulary. Each family recurred in V35, so the new-family score includes later reuse.

| New or changing fault | V34 | V35 without Qwen | Full V35 |
| --- | ---: | ---: | ---: |
| Step | 15/42 | 25/42 | 26/42 |
| Deadband | 11/42 | 26/42 | 25/42 |
| Saturation | 20/42 | 26/42 | 31/42 |
| Backlash | 8/42 | 24/42 | 24/42 |
| Hysteresis | 7/42 | 9/42 | 10/42 |
| Compound | 10/42 | 25/42 | 27/42 |
| Switch during execution | 10/42 | 12/42 | 12/42 |

**The next bottleneck is detecting changing dynamics during the task.** At step 60 the switch test replaced linear coupling with a quadratic effect. V35 changed its correction on 24/42 such trials, but only 12/42 trials succeeded overall. The diagnostic reset restarts the fault clock. This makes calibration a poor predictor of later motion. A useful follow-up would test an earlier change detector and a short, targeted movement against a fixed end-to-end budget.

## Integrity

The analysis contains 3,024 unique policy episodes. Six π0.5 episodes were duplicated during a worker handoff. Both copies remain in [the raw shard](pi05-08.jsonl). They match on trajectory, outcome and every other field apart from job identifier and timings. The scorer retains the first and rejects any conflicting duplicate. Workers with unstable camera resets were excluded before scoring. All six methods share state and camera hashes at each start, and V34 matches uncorrected SmolVLA for the first 24 actions. The input manifest covers the 72 raw shards and their Hyak inputs and receipts.

Only the injected x-command channel was altered. The actuators and fault labels are synthetic, the diagnosis uses a fixed free-motion pose, and closed-loop evaluation is in simulation with task-finetuned checkpoints. No raw video, physical robot or external model service was used for this V35 study.
