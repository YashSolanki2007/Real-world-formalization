# V4 formal program-conditioned HalfCheetah

At width 64, A averaged **1.73 m/s**, C **1.68 m/s**, and D **1.58 m/s** on matched nominal tests. C minus A was **-0.05 m/s** (paired 95% bootstrap interval -0.61 to +0.41).

The lower bound of every matched capacity and data comparison remained below the prespecified noninferiority margin. The smallest C size cleared the 1.6 m/s point-estimate target below A's first passing size. Both trained from 1,000 demonstration transitions at the lowest tested data budget and had similar nominal speed. These are point estimates from three training seeds.

Across 132 trained models, 1,026 periodic GIFs were recorded during training (1,259 MiB). All periodic recordings were verified against their epoch manifests. The synchronized progression videos use checkpoints 0, 1, 5, 15, and the final epoch. Matched A/C/D panels use the same width, demonstrations, optimizer draws, seeds and test ticket within each condition. Their neural parameter counts and estimated FLOPs differ.

## Width-64 primary comparison and reference controllers

Values are means over matched 10-second episodes. Neural rows show mean ± sample standard deviation across the three independent training seeds for nominal speed. Standard return uses four common 50-second episodes for each fitted controller and each reference.

| Model | Parameters | Nominal m/s | Unfamiliar m/s | Nominal tracking MAE | Unstable fraction | Standard return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A End-to-end | 9,542 | 1.73 ± 0.21 | 0.88 | 0.64 | 0.00 | 1656.2 |
| B Full program | 11,398 | 1.92 ± 0.06 | 0.94 | 0.60 | 0.00 | 1830.4 |
| C Executed | 14,662 | 1.68 ± 0.24 | 1.00 | 0.81 | 0.06 | 1700.3 |
| D Residual | 14,662 | 1.58 ± 0.07 | 0.92 | 0.89 | 0.01 | 1689.2 |
| F Numeric | 14,662 | 1.68 ± 0.24 | 1.00 | 0.81 | 0.06 | 1700.3 |
| E Teacher | 0 | 1.41 | 0.93 | 1.01 | 0.09 | 1213.8 |
| PD PD | 0 | 1.97 | 0.91 | 0.57 | 0.00 | 2095.5 |
| CPG CPG | 0 | 1.80 | 1.03 | 0.61 | 0.05 | 1418.0 |
| G SAC | 71,942 | 8.05 | 2.99 | 6.07 | 0.00 | 9374.5 |

## Capacity and demonstrations

Each threshold requires nominal speed at or above the stated value and instantaneous target-speed MAE ≤ 1.25 m/s. A factor is shown only when the lower bound of the paired 95% interval for C minus A is at least −0.25 m/s. Factors below 1 indicate that C used more resources.

| Resource | Target m/s | Minimum A | Minimum C | Velocity difference 95% interval | A/C |
| --- | ---: | ---: | ---: | --- | ---: |
| parameters | 0.80 | 3750 | 5286 | -0.46 to +0.53 | — |
| parameters | 1.20 | 3750 | 5286 | -0.46 to +0.53 | — |
| parameters | 1.60 | 9542 | 5286 | -0.62 to +0.35 | — |
| parameters | 2.00 | — | — | — | — |
| transitions | 0.80 | 1000 | 1000 | -0.54 to +0.57 | — |
| transitions | 1.20 | 1000 | 1000 | -0.54 to +0.57 | — |
| transitions | 1.60 | 1000 | 1000 | -0.54 to +0.57 | — |
| transitions | 2.00 | — | — | — | — |

## Frozen edits and physical uncertainty

C averaged 1.09 m/s at the 1.15 m/s request and 1.87 m/s at the 3.15 m/s request. Its slow → fast → moderate post-transition segment speeds were 1.11, 2.01, 1.29 m/s.
The timing edit yielded 1.71 m/s and the reduced-stride edit 1.54 m/s. An edited frequency outside the demonstration range yielded 0.92 m/s. Energy proxies are in [frozen gait edits](frozen_gait_edits.csv). This experiment trained with no efficiency-preference command.

C changed from 1.68 to 1.00 m/s with unfamiliar physics. C minus A on that shift was +0.12 m/s (95% interval -0.02 to +0.20). Remaining drift, fall criteria, perturbation recovery and actuator proxies are in [physics robustness](physics_robustness.csv).

## Sixteen research questions

1. **Deterministic locomotion.** The optimized formal gait and feedback controller achieved 1.15, 2.21, 1.86 m/s on its three validation requests, 1.15, 2.15 and 3.15 m/s. The fast target was substantially undershot.
2. **Supervised locomotion.** C at width 32 used 5,286 parameters and averaged 1.66 m/s. Its primary training used only teacher-action regression.
3. **Executed conditioning vs compact goals.** The width-64 paired nominal difference was -0.05 m/s. Seed-wise differences were -0.31, -0.26, 0.43 m/s.
4. **Capacity substitution.** The capacity table has 0 threshold comparisons meeting the noninferiority criterion. The reported factors apply only to the observed model grid.
5. **Demonstration substitution.** The sample table has 0 threshold comparisons meeting the noninferiority criterion. Its denominator counts unique available transitions while optimizer draws are held fixed.
6. **Total training cost.** The teacher search used 4,387,400 simulated steps before 120,000 training and 10,000 validation demonstration steps. This shared cost dominates the data budget. The SAC reference reports 1,000,000 training steps. The two procedures use different objectives and training stacks.
7. **Formalization levels.** Width-64 nominal speed from levels 0 through 5 was 1.73, 1.96, 1.79, 1.71, 1.68, 1.58 m/s. The level-5 result includes a fixed nominal controller. Compare the fixed-width and sample grids alongside the conditioning mechanisms in the completeness table.
8. **Frozen gait edits.** C's observed fast-minus-slow speed difference was +0.79 m/s. Timing and stride edits were performed with zero updates and zero additional demonstrations.
9. **Mid-rollout edits.** The continuous slow → fast → moderate footage and speed traces show acceleration after the fast switch and a slowdown after the second switch. The final segment remained below the 2.15 m/s target.
10. **Physical compensation.** On unfamiliar physics C retained 60% of nominal mean speed. The disturbance, noise and extrapolation tests measure whether that finding extends to different shifts.
11. **Direct vs residual execution.** C and D reached 1.68 and 1.58 m/s on nominal physics. D minus C was -0.10 m/s (95% interval -0.53 to +0.29). Compare D to the zero-parameter PD reference to measure the correction on the same task.
12. **DSL vs numeric scheduler.** F reached 1.68 m/s on the same tests. C minus F was +0.00 m/s (95% interval +0.00 to +0.00). Their learned tensors were identical for each seed. The DSL adds bounded execution and static verification. Both variants use the same neural training signal.
13. **Classical controls.** PD averaged 1.97 m/s and the separately optimized open-loop CPG 1.80 m/s.
14. **Competent RL reference.** The pretrained SAC actor averaged 9374.5 standard return on v5 with the 17-state interface. Its published training environment was v3, and its optimization target was unconstrained forward reward.
15. **Deployment cost.** Batch-one CPU, synchronized batch-one H200 and batched H200 measurements are reported below. The benchmark includes observation packing and action clipping and separates simulator stepping.
16. **Boundaries of the evidence.** Three training seeds and one simulated robot constrain the statistical and physical scope. A fast-teacher tracking shortfall, a finite conditioning vocabulary and moderate perturbation ranges constrain the editing and robustness claims. This study used offline behavioral cloning throughout.

## Compute and deployment

Completed training processes took 27.3 minutes (Hyak job 575017). Frozen testing and comparison-video generation used 5.4 minutes (job 575018). Teacher search recorded 32,953 candidate episodes. The separate tuned CPG search used 1,139,400 control steps. [Slurm accounting](slurm_accounting.tsv) includes setup, the two interrupted training jobs and subsequent stages.

Logged optimizer work was 217.4 seconds across 207,600 updates. Validation used 671.7 seconds. Training media contributed 205,200 simulator steps, 572.5 seconds of frame capture, and 1396.4 summed encoder-worker seconds. Encoder work overlapped capture, so these categories are reported individually.

| Model, width 64 | CPU µs/action | H200 batch 1 µs/action | H200 batch 64 µs/action |
| --- | ---: | ---: | ---: |
| A | 19.06 | 125.41 | 9.87 |
| B | 19.13 | 125.43 | 9.71 |
| C | 46.26 | 216.39 | 22.36 |
| D | 54.86 | 227.14 | 28.64 |
| F | 47.29 | 216.87 | 22.61 |

## Hypothesis assessment

- **H1 · Capacity substitution.** The tested grid yielded no qualifying threshold at which C used fewer parameters.
- **H2 · Supervised locomotion.** C produced 1.68 m/s at width 64 with teacher-action regression.
- **H3 · Sample substitution.** The tested grid yielded no qualifying threshold at which C required fewer demonstration transitions.
- **H4 · Frozen customization.** The continuous switch of formal target and gait parameters changed C's measured segment speeds. Tracking fidelity is reported for each segment.
- **H5 · Physical robustness.** Under unfamiliar dynamics C's paired advantage over A was +0.12 m/s (-0.02 to +0.20).
- **H6 · Completeness.** Mean speed was nonmonotone across direct-control levels.
- **H7 · Total compute.** Measured batch-one latency and estimated training arithmetic are reported independently. Teacher-development interactions must be included in any end-to-end claim.

The selected conditioning mechanism was **film**. The pilot used one training seed. Comparing the selected C/D/F architecture with the concatenation-based A, B and intermediate levels changes both the available condition and how the network consumes it. All primary controllers used 20 epochs, 80 AdamW updates per epoch and batch size 256. The main study uses HalfCheetah-v5, Gymnasium 1.2.2, MuJoCo 3.3.7 and 0.05 s per action. Physics randomization and full optimizer settings are in [training procedure](training_procedure.md).

Failure means mean velocity below 0.30 m/s or stable postures on fewer than 60% of steps. Stable posture uses |pitch| < 0.9 rad and root height above −0.50. The energy proxy is mean squared motor command. The mechanical-work proxy integrates absolute actuator joint power and has no motor efficiency model. Joint reference error compares each step's declared reference with the resulting post-action joint positions. Small-sample intervals use crossed resampling of training seeds and matched test tickets.

## Artifacts

- [Primary comparison videos](training_progress/comparisons/) and [closed-loop demonstrations](media/)
- [Plot collection](plots/) and [per-epoch closed-loop metrics](training_progress/metrics.csv)
- [Episode-level metrics](metrics.csv), [interventions](conditioning_ablations.csv), [compute accounting](compute_accounting.csv), and [latency](inference_efficiency.csv)
- [Completeness scaling](formalization_completeness.csv), [completeness thresholds](formalization_thresholds.csv), and [paired seed statistics](paired_statistics.csv)
- [Dataset manifest](dataset_manifest.json), [training samples](training_samples.json), and [checkpoint manifest](checkpoint_manifest.json)
- [Published SAC reference](https://huggingface.co/sb3/sac-HalfCheetah-v3)
- [Verified native W&B archive](wandb-offline.tar.gz) with 133 runs and 1026 periodic GIF records
