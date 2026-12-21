# V34 · Can a small robot policy reuse a correction?

[Watch the matched replay](replay.gif) · [Scores by start](scores.csv) · [Full summary](summary.json) · [Methods and reproduction](../../v34/README.md)

**On four simulated actuator faults, a short equation restored most of the lost performance for both frozen policies.** The harder part was deciding when to apply it. Across six tasks, blind selection improved completion from 8/24 to 14/24 for SmolVLA and from 8/24 to 15/24 for π0.5. It also intervened on nine of twelve healthy control runs.

![Paired trials for the two policies](outcomes.png)

## What the robot did

The controller received a task instruction, two 256 × 256 camera views, end-effector pose and finger positions. Either SmolVLA (450M parameters) or π0.5 (3.62B) supplied actions. We used the LIBERO-finetuned LeRobot checkpoints, with no weight changes. Every ten steps the policy generated a new action chunk. Success means that LIBERO reported completion within 220 simulator steps. There was one attempt per condition, with matched initial states, camera images and per-chunk random seeds across treatments.

These are simulated manipulation trials using existing task-trained policies. The held-out conditions are actuator changes, starting poses and transfer of a correction across tasks. Pretraining may include all six tasks. The study does not measure general-purpose zero-shot robotics, hardware performance or parity with π1.

## 1. When we know which device is attached

We calibrated each actuator setting separately using free movements in one soup-can scene. For each setting we used 64 commands for fitting, 32 for validation and 64 independent commands to measure prediction error. A six-step linear response estimated on the healthy arm relates commands to measured x displacement. The model predicts the residual using current and previous commands. At execution a bounded search over 401 possible x commands approximately inverts the fitted distortion.

The first comparison gives each method the matching device's stored fit from the start. It measures compensation after calibration. Each policy had three initial states for each of four tasks, moving soup or milk into a basket, moving a bowl to a plate and opening a drawer. Faults rotated across starts, three appearances per fault per policy. Outcomes are counts from small paired samples and share tasks and calibrations.

| Method | SmolVLA out of 12 | π0.5 out of 12 | Mean held-out x error, mm |
| --- | ---: | ---: | ---: |
| Uncorrected fault | 4 | 5 | 1.041 |
| Linear fit | 6 | 7 | 0.684 |
| Qwen3.5-4B proposed terms | 7 | 8 | 0.678 |
| Qwen3.8-27B proposed terms | 9 | 9 | 0.418 |
| 4B then 27B, retrospective | 10 | 11 | 0.422 |
| Deterministic rule search | **11** | **12** | **0.280** |
| Healthy arm reference | 11 | 12 | — |

The deterministic correction recovered seven failures per policy and lost no successes relative to the faulty baseline. SmolVLA's corrected and healthy totals match, but it completed a different set of starts. Equivalent fitted rules reuse the same simulation. The 138 unique main simulations include the separate contact test below.

Qwen received numerical evidence, including the top twelve feature correlations, and nominated up to three terms. Each model answered four prompts offline. The same numerical fitter and validation penalty scored every approach. Search considered 7,807 subsets of up to three terms from a hand-written vocabulary of 36. The retrospective cascade used the larger model for A and D when 4B validation error exceeded 0.5 mm and 27B improved it. Both sets of calls were actually run. This is a routing estimate, with no measured compute savings.

| Fault | Added to the simulator's x command | Search fit |
| --- | --- | --- |
| A | 0.63 y | 0.568 y |
| B | −0.75 z² | −0.763 z² |
| C | 0.48 (previous x − x) | 0.447 (previous x − x) |
| D | −0.48 y + 0.52 z² + 0.31 (previous x − x) | −0.481 y + 0.188 abs(z) + 0.301 (previous x − x) |

All four true functions could be represented in the vocabulary. Search recovered the structure of three. The fourth used a proxy for the quadratic term, illustrating how accurate local prediction can coexist with a wrong equation. This experiment supports fitting within a bounded family. It gives little evidence about discovering new physics outside that family.

## 2. When the robot has to identify the fault itself

**Deliberate calibration movements.** In a milk scene with six other starts and gains from 65% to 120%, 24 exploratory movements selected the correct stored setting on 30/30 tests including the healthy arm. On a separate sequence of 32 movements per test, mean x displacement RMSE versus healthy motion fell from 0.708 to 0.224 mm. Always using the last stored correction made it worse at 1.218 mm. This is a trajectory test with a reset before scoring.

**During the actual task.** We then ran the BBQ sauce and wine bottle tasks. The robot received no fault identifier during blind selection. It used only its first 24 commands and measured x displacements to choose a stored rule or stay unchanged. It continued from that same state, with no reset, retry, extra probing or Qwen call. We verified that those first 24 transitions matched the uncorrected run.

| Policy | Faulty, unaided | Blind selection | Correct fit supplied from step one | Correctly identified |
| --- | ---: | ---: | ---: | ---: |
| SmolVLA | 3/8 | 7/8 | 7/8 | 7/8 |
| π0.5 | 2/8 | 6/8 | 8/8 | 7/8 |

Blind selection recovered four failures apiece and lost no wins here. Both policies misidentified the quadratic fault on the BBQ task. π0.5 also failed on the wine task despite choosing the right quadratic rule. The preselected rule worked in that case. An accurate diagnosis after 24 steps can come too late.

The healthy controls are a warning. SmolVLA activated an unnecessary correction on one of two starts and π0.5 on both. All three false alarms selected the lag rule. They did not change completion on those starts. In a [retrospective threshold sweep](gating.csv), requiring a 20% improvement in the prediction score eliminated those three activations, while losing one SmolVLA recovery. This calculation picks between two recorded trajectories with identical prefixes. The threshold needs independent validation.

## 3. Fresh starts and an unfamiliar fault

We rotated all four faults, a healthy control and a new fault across six fresh starts per original task. We froze the rule library throughout. Each policy saw all four familiar faults on all four tasks, 16 fault trials per method.

| Policy | Faulty, unaided | Blind selection | Correct fit supplied from step one | Correctly identified |
| --- | ---: | ---: | ---: | ---: |
| SmolVLA | 5/16 | 7/16 | 11/16 | 12/16 |
| π0.5 | 6/16 | 9/16 | 15/16 | 11/16 |

The follow-up was harder. SmolVLA gained two successes and lost none. π0.5 gained four and lost one. The chart combines these starts with the previous eight per policy, giving every familiar fault one appearance on each of six tasks. These are paired outcomes on a small, shared set of simulated conditions. The one-trial gap between policies under blind selection does not establish equivalence.

Across both blind tests, the robot correctly recognized the quadratic fault only 4/12 times and the combined fault 12/12 times. Healthy hardware was mistaken for lag on 9/12 starts. With the retrospective 20% margin, false activations dropped to 0/12 while familiar-fault successes fell from 29/48 to 27/48. This is a tradeoff worth testing prospectively. Using real actions as probes can leave too little evidence to distinguish faults.

For the new fault, the simulator added 0.35 times the sign of y to x only when the magnitude of y exceeded 0.15. This step function falls outside the vocabulary. Without correction both policies scored 0/4. Matching a nearby rule yielded 1/4 for SmolVLA and 2/4 for π0.5. The system reused an existing rule in every case. It never discovered the new step function or requested fresh help during a rollout.

## 4. Contact, timing and failure cases

Tripling movable object mass and inertia while reducing finger friction and changing contact priority left SmolVLA at 8/9 and π0.5 at 9/9. An extra four-tick grip pause and motion limit reduced SmolVLA to 6/9 and left π0.5 at 9/9. The contact changes were combined and the effect of each is unknown. The grip heuristic should stay off by default.

Four separate stress tests used three new starts each, paired with clean runs. Both policies completed all 12 clean references. Each shift was tested on only one task, so these are diagnostics. None of these trials used a fitted actuator correction.

| Shift | Task | SmolVLA | π0.5 |
| --- | --- | ---: | ---: |
| Delay the entire action by two ticks | Soup | 1/3 | 3/3 |
| Multiply both camera inputs by 0.35 | Milk | 1/3 | 3/3 |
| Increase finger-pad contact time constant and priority | Bowl | 3/3 | 3/3 |
| Multiply middle-drawer damping by six | Drawer | 3/3 | 3/3 |

SmolVLA used less GPU memory, but this implementation ran slightly slower. On H200, median time per policy call excluding each episode's first call was 141 ms for SmolVLA and 131 ms for π0.5. The 95th percentiles were 150 ms and 135 ms. Peak PyTorch allocation was 1.30 and 7.67 GB. These are synchronous chunk calls with preprocessing and output transfer, ten executed steps per call. The simulator waits for the policy. This does not demonstrate real-time operation on edge hardware.

Selecting a rule took a median of 0.46 ms for SmolVLA trajectories and 0.42 ms for π0.5. Observing 24 steps first costs 1.2 seconds of simulated motion at 20 Hz. Qwen inference ran on Hyak only, in separate batches of four prompts taking 3.00 and 3.24 seconds after model loading. No remote inference service, fine-tuning or online language model calls were used.

## Integrity and next experiment

We scored **370 unique simulated episodes** across six tasks. Counts comprise 102 primary simulations, 36 contact simulations, 56 additional-task simulations, 128 follow-up simulations and 48 other stress simulations. The initial pilot and earlier runs with a persistent gripper command were excluded. We cleared that command at every reset and reran the comparisons. Repeating free-motion calibration with the reset fix preserved every selected search term and moved each coefficient by less than 0.00001. All task runs used the original stored fits. We also excluded incomplete GPU batches with inconsistent camera renders and repeated their full shards.

The scored files passed state and camera checksum comparisons, and every blind trial matched the first 24 transitions of its control. The [input checksums](inputs.sha256), [fits](fits.json), [memory trials](memory.json) and [traces](traces.npz) are included. The 44-frame [replay](replay.gif) uses simulator camera samples from the first matched soup-can start.

**Next test.** Keep the small policy and the fitted library. Compare an explicit no-change option with a short diagnostic motion when the early actions cannot distinguish the quadratic and lag cases. Measure unnecessary interventions, elapsed time and completed tasks on fresh starts. Reserve larger-model assistance for persistent errors that no stored rule explains, and require a candidate to improve independent measurements before saving it.
