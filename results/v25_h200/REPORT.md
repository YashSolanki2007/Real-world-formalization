# V25 · Editable executable physics for Unitree Go1

V25 retains V24's task runtime and 46,116-parameter Go1 motor. It introduces a separate dimension-checked mathematical program and a learned residual model. Candidate actions are generated from the same frozen motor and use the same bounded joint offsets. Training uses actual simulated branch outcomes. During evaluation the search evaluates mathematical and neural predictions while MuJoCo advances only the selected action.

The primary comparison includes 5,250 method–scene episodes, three independent training seeds and 200 held-out benchmark records across the primary and secondary sweeps.

Executable physics with learned corrections reduced 60 ms physical prediction error. The editable actcan ion-search controller completed fewer rough courses than the original motor. The frozen Go1 edits provide evidence that equations can change predictions, with no reliable improvement in rough-course success. The narrower motor comparison is a single-seed pilot.

## Matched flat and rough benchmark

Each seed supplies 100 unseen courses per terrain, with 25 scenes for each of 1, 4, 10 and 20 skills, and 25 additional familiar four-skill courses. The rough terrain comes from the official V24 model. A separate reference check reproduced V24's first 14 rough outcomes as 8/14 on 20-skill courses.

| Method | Neural params | Flat familiar | Flat unseen | Rough familiar | Rough unseen | Rough 20 skills | Paired difference vs A, rough 20 (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · Frozen V24 | 46,116 | 75/75 | 300/300 | 60/75 | 241/300 | 42/75 | +0.0 pp [+0.0, +0.0] |
| B · Additional raw sensors | 51,241 | 75/75 | 300/300 | 67/75 | 221/300 | 41/75 | -1.3 pp [-46.1, +43.5] |
| C · Raw + executable features | 51,241 | 75/75 | 300/300 | 66/75 | 221/300 | 38/75 | -5.3 pp [-45.5, +34.8] |
| D · Corrected features | 57,499 | 75/75 | 300/300 | 66/75 | 224/300 | 36/75 | -8.0 pp [-34.3, +18.3] |
| E · Fully learned dynamics search | 52,374 | 75/75 | 300/300 | 59/75 | 217/300 | 43/75 | +1.3 pp [-29.0, +31.7] |
| F · Fixed-blueprint residual search | 52,374 | 75/75 | 298/300 | 54/75 | 186/300 | 35/75 | -9.3 pp [-41.3, +22.6] |
| G · Editable residual search | 52,374 | 75/75 | 300/300 | 60/75 | 180/300 | 31/75 | -14.7 pp [-20.4, -8.9] |

Intervals are paired across the three training/evaluation seed groups. They describe seed-level uncertainty for this experiment. The initial B/C/D sweep used logits directly. The primary comparison converts logits to the training score scale and shares the switching margin with physics search. The initial sweep remains in the artifact folder.

## Independent physical prediction audit

MAE summarizes all candidates at 2,940 independent contexts across seven terrains. A learned predictive standard deviation is tested using empirical 90% interval coverage. Errors are normalized per quantity, then averaged. Extra geometry inputs and training labels are shared.

| Predictor | 20 ms normalized MAE | 60 ms normalized MAE | 60 ms vx MAE (m/s) | Coverage at 60 ms | Candidate regret |
|---|---:|---:|---:|---:|---:|
| Persistence · none | 0.070 | 0.128 | 0.066 | — | 0.041 |
| P · Original | 0.111 | 0.144 | 0.048 | — | 0.042 |
| P · Calibrated equations | 0.080 | 0.121 | 0.048 | — | 0.042 |
| E · Original | 0.092 | 0.115 | 0.079 | 88.5% | 0.039 |
| F · Original | 0.071 | 0.104 | 0.058 | 88.9% | 0.041 |
| G · Original | 0.080 | 0.110 | 0.065 | 89.6% | 0.042 |
| G · Calibrated equations | 0.078 | 0.110 | 0.064 | 89.3% | 0.042 |

## Physics edits with frozen neural weights

| Edit | 60 ms normalized MAE | Change in predicted values | Predictive scale | Mean correction at 60 ms | Rough 20 skills | Rough 20 falls | Paired difference vs G original (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 0.110 | 0.000 | 0.133 | 0.111 | 17/45 | 28/45 | +0.0 pp [+0.0, +0.0] |
| Coefficient | 0.109 | 0.001 | 0.133 | 0.110 | 18/45 | 27/45 | +2.2 pp [-7.3, +11.8] |
| Trend proposal | 0.112 | 0.007 | 0.133 | 0.111 | 20/45 | 24/45 | +6.7 pp [-9.9, +23.2] |
| Calibrated equations | 0.110 | 0.041 | 0.133 | 0.097 | 13/45 | 32/45 | -8.9 pp [-43.4, +25.6] |
| Remove traction | 0.108 | 0.015 | 0.139 | 0.116 | 21/45 | 24/45 | +8.9 pp [-0.7, +18.5] |
| New slope term | 0.111 | 0.005 | 0.133 | 0.111 | 19/45 | 25/45 | +4.4 pp [-20.9, +29.7] |
| New module pairing | 0.140 | 0.056 | 0.143 | 0.197 | 21/45 | 24/45 | +8.9 pp [-16.4, +34.2] |
| New quantity (ignored) | 0.110 | 0.000 | 0.133 | 0.111 | 17/45 | 28/45 | +0.0 pp [+0.0, +0.0] |
| Wrong physics | 0.148 | 0.081 | 0.133 | 0.108 | 23/45 | 22/45 | +13.3 pp [-3.2, +29.9] |

## Matched action-search ablation

These methods share the 45 rough 20-skill scenes and the original motor. The search variants share seven candidates and the same cost. A executes the motor output directly.

| Outcome model | Rough 20 successes |
|---|---:|
| A · Original motor | 22/45 |
| E · Fully learned | 26/45 |
| P · Analytical only | 15/45 |
| F · Fixed residual | 24/45 |
| G · Editable residual | 17/45 |

The numerical traction edit used 0.55. An independent seed-707 calibration found a low-slip demand/load proxy near 0.54 at its 90th percentile. This is a measured proxy, with no hidden test friction coefficient supplied to the controller. The calibrated equations are a separate file selected on the same validation split. The reserved slope term projects standard gravity along a ray-measured terrain angle and was absent from every training blueprint. The new output quantity has no trained vocabulary slot and therefore leaves controller predictions unchanged.

In the controlled drag example, the frozen residual's mean velocity MAE changed from 0.0331 m/s to 4.44e-07 m/s after adding the reserved term. An incorrect term gave 0.0661 m/s.

## Additional physical settings

| Terrain | A | B | E | G |
|---|---:|---:|---:|---:|
| 6° slope | 33/120 | 16/120 | 27/120 | 30/120 |
| 9° slope | 1/120 | 1/120 | 4/120 | 1/120 |
| 13° slope | 0/120 | 0/120 | 0/120 | 0/120 |
| Low friction | 114/120 | 110/120 | 100/120 | 96/120 |
| Variable friction | 118/120 | 120/120 | 115/120 | 114/120 |
| Combined slope and variable friction | 6/120 | 1/120 | 3/120 | 1/120 |

Each entry pools familiar four-skill courses and unseen 1-, 4- and 20-skill courses. The 9° sweep yielded a few one-skill successes. All tested controllers failed every 13° course. Raw records preserve task familiarity and course length for each terrain.

| Training regime on rough courses | A | B | E | G |
|---|---:|---:|---:|---:|
| flat | — | 11/36 | 21/36 | 19/36 |
| mixed | 25/36 | — | — | 17/36 |

## Control cost and failures on rough terrain

| Method | Falls | Mean skills passed | Tracking MAE (m/s) | Slip proxy (m/s) | Clearance (m) | Tilt | Yaw-rate MAE (rad/s) | Work proxy (J) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 73 | 87.1% | 0.229 | 0.085 | 0.046 | 0.056 | 0.160 | 357.314 |
| B | 82 | 84.9% | 0.178 | 0.097 | 0.044 | 0.053 | 0.204 | 399.818 |
| C | 87 | 84.4% | 0.183 | 0.099 | 0.044 | 0.054 | 0.208 | 396.096 |
| D | 85 | 86.2% | 0.176 | 0.096 | 0.044 | 0.053 | 0.202 | 403.621 |
| E | 99 | 81.5% | 0.170 | 0.110 | 0.045 | 0.065 | 0.197 | 352.297 |
| F | 131 | 71.2% | 0.186 | 0.141 | 0.048 | 0.089 | 0.278 | 322.653 |
| G | 132 | 73.2% | 0.178 | 0.134 | 0.047 | 0.082 | 0.266 | 329.884 |

| Method | Mean distance before failure (m) | Mean successful 20-skill time (s) | Contact pairs/tick | Math (µs) | Predictor (µs) | Score (µs) | Total CPU (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 2.00 | 27.38 | 4.57 | 0.0 | 0.0 | 0.0 | 122.0 |
| B | 2.19 | 26.27 | 4.62 | 0.0 | 0.0 | 5.2 | 134.3 |
| C | 2.41 | 26.28 | 4.61 | 3.4 | 0.0 | 7.6 | 164.7 |
| D | 2.53 | 26.07 | 4.60 | 2.6 | 9.3 | 21.5 | 179.5 |
| E | 1.76 | 23.94 | 4.57 | 0.1 | 7.5 | 0.9 | 134.5 |
| F | 1.30 | 23.54 | 4.42 | 2.4 | 8.3 | 1.0 | 139.5 |
| G | 1.60 | 23.61 | 4.48 | 2.3 | 8.2 | 1.0 | 137.9 |

Timing is batch wall time per active 20 ms tick on the CPU. Searching occurs every third tick. The unmodified V24 model uses the feet-only contact scene, so contact pairs are logged separately from falls and cannot measure general body collisions. Work is integrated absolute actuator power.

## Task blueprint edits

| Variant | Terrain | Live task edits passed |
|---|---|---:|
| A base | flat | 9/9 |
| A base | uneven | 7/9 |
| G base | flat | 9/9 |
| G base | uneven | 8/9 |
| G structural | flat | 9/9 |
| G structural | uneven | 8/9 |

## Compute and artifacts

The main fitting job trained the three seeds, a flat-only regime and width ablations on one H200. The Slurm elapsed times were 3m23s for the main run, 53s for the data-budget runs and 25s for the compact heads. GPU-vectorized MJX-Warp was checked separately. Core branch labels and frozen-rollout scoring use native MuJoCo. Each primary mixed seed used 3,600 observed contexts and 75,600 branch transitions. All primary methods keep the same V24 motor.

The compact-motor pilot uses a separately distilled width-96 backbone. It passed 30/30 in each nominal primitive and transition gate. Only seed 17 was run at this backbone size.

| Compact architecture | Deployed parameters | Flat 20 skills | Rough 20 skills |
|---|---:|---:|---:|
| A | 24,876 | 24/25 | 4/25 |
| B | 27,001 | 18/25 | 0/25 |
| G | 27,714 | 25/25 | 3/25 |

## V24 two-model reference

The original V24 motor and PPO instructor were rerun in native MuJoCo on seed 17's matched courses. They use the unchanged V24 controller and sensor interface.

| Terrain | Deployed parameters | Familiar 4 skills | Unseen 20 skills |
|---|---:|---:|---:|
| flat | 44,718 | 25/25 | 25/25 |
| uneven | 44,718 | 14/25 | 0/25 |

## Artifacts

- [Reproduction and interface](../../v25/README.md)
- [Course-length plot](plots/course-length.png)
- [Prediction errors](plots/prediction-errors.png)
- [Frozen physics edits](plots/physics-edits.png)
- [Parameters and physical label budget](plots/efficiency.png)
- [Falls and partial completion](plots/rough-failures.png)
- [Original executable physics](physics/base.phys)
- [Physics with the held-out slope term](physics/structural.phys)
- [Calibrated physics](physics/calibrated.phys)
- [Prediction audit](predictions.json)
- [Slurm receipt](slurm.tsv)
- [Matched 20-skill rough-terrain replay](rough-terrain-matched.mp4)
