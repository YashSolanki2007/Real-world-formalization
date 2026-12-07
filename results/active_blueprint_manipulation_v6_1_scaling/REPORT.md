# V6.1 · Targeted neural capacity scaling

The 487,394-parameter compiled controller reached **16.4%** on held-out expressions, compared with **16.9%** for its 261,170-parameter V6 counterpart and **10.3%** for the 1,019,954-parameter numerical controller. On the midpoint-to-weighted edit, the scaled compiled and numerical controllers achieved **0.0%** and **0.0%**, respectively.

## Matched at 10,000 optimizer updates

| Controller | Parameters | Familiar | Held-out expressions | Structural edits | Numerical edits | Feasible axis swap | Dependency swap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original numerical | 261,170 | 95.3% | 0.6% | 0.0% | 69.4% | 18.1% | 65.3% |
| Original compiled blueprint | 261,170 | 94.8% | 16.9% | 0.0% | 72.2% | 75.0% | 58.3% |
| Scaled numerical | 1,019,954 | 93.9% | 10.3% | 0.0% | 68.1% | 56.9% | 55.6% |
| Scaled compiled blueprint | 487,394 | 95.5% | 16.4% | 0.0% | 62.5% | 41.7% | 63.9% |
| Contact-aware classical | 0 | 97.4% | 87.5% | 100.0% | 70.8% | 100.0% | 66.7% |

Three independent training seeds per neural controller. The same 744 frozen V6 episodes serve each seed and the classical reference. Each episode must satisfy all mandatory clauses on at least seven of its last eight observations in every phase. Safety failures persist within a phase. Dependency and numerical edit scores use the same complete-episode criterion.

| Paired comparison | Familiar | Held-out expressions | Structural edits |
| --- | ---: | ---: | ---: |
| Scaled numerical minus Original numerical | -0.8 pp (95% CI -3.4 to +1.2) | +9.7 pp (95% CI +0.0 to +19.2) | +0.0 pp (95% CI +0.0 to +0.0) |
| Scaled compiled blueprint minus Original compiled blueprint | +0.4 pp (95% CI -1.5 to +2.4) | -0.6 pp (95% CI -5.0 to +2.5) | +0.0 pp (95% CI +0.0 to +0.0) |
| Scaled compiled blueprint minus Scaled numerical | +0.9 pp (95% CI -0.6 to +2.7) | +6.1 pp (95% CI -1.7 to +16.1) | +0.0 pp (95% CI +0.0 to +0.0) |
| Scaled compiled blueprint minus Contact-aware classical | -1.1 pp (95% CI -3.4 to +0.7) | -71.1 pp (95% CI -79.4 to -62.5) | -100.0 pp (95% CI -100.0 to -100.0) |

Intervals use the existing paired bootstrap over training seeds and matched physical-scene clusters. A zero-width interval for all-zero paired differences describes the observed benchmark. The classical controller has no training seed.

## What greater width changed

1. **Capacity and held-out expressions.** Widening the numerical policy changed success by +9.7 pp (95% CI +0.0 to +19.2). Widening the compiled policy changed it by -0.6 pp (95% CI -5.0 to +2.5).
2. **Compiled model within its own family.** Familiar success changed by +0.4 pp (95% CI -1.5 to +2.4). Midpoint success was 0.0% at 261K and 0.0% at 487K. The complete held-out expression result was 16.4% against the original V6 70% competency gate.
3. **487K compiled versus 1.02M numerical.** The compiled result on held-out expressions differs by +6.1 pp (95% CI -1.7 to +16.1). Frozen feasible-axis performance differs by -15.3 pp (95% CI -100.0 to +100.0).
4. **Frozen structural editability.** With the edited objective active, the final phase alone passed on 0.0% of scaled compiled and 0.0% of scaled numerical trials. Passing every phase gave the structural-edit scores in the main table. The classical controller passed 100.0% of these episodes.
5. **Parameter efficiency.** The compiled model used 47.8% as many parameters as the scaled numerical model. The scaled comparison fell short of the joint V6 competency criteria of 85% familiar and 70% held-out structural success, so the performance difference does not establish parameter efficiency.

## Physical robustness

| Controller | Unfamiliar physics | Impulse | Observation noise | Motor error | Extrapolated target |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original numerical | 91.7% | 76.4% | 97.2% | 86.1% | 94.4% |
| Original compiled blueprint | 93.1% | 79.2% | 94.4% | 84.7% | 98.6% |
| Scaled numerical | 93.1% | 72.2% | 95.8% | 90.3% | 81.9% |
| Scaled compiled blueprint | 90.3% | 70.8% | 94.4% | 88.9% | 90.3% |
| Contact-aware classical | 91.7% | 79.2% | 100.0% | 87.5% | 91.7% |

The episode ledger and per-seed metrics include safety, terminal violation, contact, and command enforcement errors.

## CPU timing

The table averages per-seed batch-one medians with warmed caches and two PyTorch CPU threads. Neural time includes input marshalling. Observation-to-command latency includes the observation history, runtime execution, neural output, and deterministic enforcement. The 80 ms period is the simulated control interval.

| Controller | Nominal neural (ms) | Nominal observation to command (ms) | Axis swap observation to command (ms) |
| --- | ---: | ---: | ---: |
| Original numerical | 0.405 | 0.591 | 0.538 |
| Original compiled blueprint | 0.435 | 0.537 | 0.566 |
| Scaled numerical | 0.451 | 0.613 | 0.582 |
| Scaled compiled blueprint | 0.609 | 0.534 | 0.521 |

## Optional continuation at 11,250 updates

A fit could continue for 1,250 updates at the original cosine schedule’s final learning rate. Selection used the fixed validation draws. Action MSE had to improve by at least 3% over the last two validation intervals and 1% in the last interval. The matched results above always use the 10,000-update checkpoint.

The table compares only the same selected seeds within each controller. Selection counts can differ by controller.

| Controller | Seeds | Familiar matched → continued | Held-out matched → continued | Structural edit matched → continued |
| --- | --- | ---: | ---: | ---: |
| Scaled numerical | 1741, 2647, 3571 | 93.9% → 95.8% | 10.3% → 8.1% | 0.0% → 0.0% |
| Scaled compiled blueprint | 1741, 3571 | 94.5% → 98.2% | 16.2% → 14.6% | 0.0% → 0.0% |

## Data, compute, and artifacts

The original training replay contains 5,162 demonstrations, 536,848 transitions and 448,169 distinct state/action pairs. Both archived replay files matched their V6 hashes. The six new fits ran serially on one H200 for **11.6 GPU-minutes** in Slurm job 585301, including any continuations.

![Training and validation curves. Dashed segments show qualifying continuations.](plots/learning-curves.png)

- [Per seed](per_seed.csv), [aggregate metrics](success_by_suite.csv), [paired effects](paired_differences.csv), [all physical episodes](physical_metrics.csv), and [physical robustness](physics_robustness.csv)
- [Training curves data](training_metrics.csv), [continuation decisions](continuation_selection.csv), [inference timing](inference_latency.csv), and [compute accounting](compute_accounting.csv)
- [Dataset manifest](dataset_manifest.json), [frozen checkpoint hashes](checkpoint_manifest.json), and [reproduction commands](reproduce.md)
- [held out midpoint](media/held-out-midpoint.mp4), [frozen structure edit](media/frozen-structure-edit.mp4), [feasible axis swap](media/feasible-axis-swap.mp4)
- [Verified offline W&B archive](wandb/offline.tar.gz)
