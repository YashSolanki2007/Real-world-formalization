# Sliding block friction transfer

Target speeds were 5 and 10 m/s. The block started on target with identical history at μ = 0.30, then friction changed between control ticks. Policies were frozen. Metrics average all unseen coefficients and both speeds. Values after ± show sample standard deviation across training seeds.

The block had a mass of 1 kg, a 50 ms control tick, and a ±25 N force limit. Single-coefficient training used μ = 0.30. Varied training used μ in {0.12, 0.22, 0.30, 0.40, 0.52, 0.62}. Held-out coefficients were {0.07, 0.17, 0.35, 0.56, 0.72, 0.86}. All policies learned from the same 16,384 synthetic force labels per matching training seed. The current-context rows use the simulator's true coefficient as input wherever the policy receives one.

## Current coefficient

| Training μ | Policy | Seeds | Trainable parameters | First force MAE (N) | First 0.5 s speed MAE (m/s) | 2 s speed MAE (m/s) | First force gain |
|---|---|---:|---:|---:|---:|---:|---:|
| single | Observations only | 3 | 4,609 | 2.698 ± 0.000 | 0.445 ± 0.028 | 0.802 ± 0.055 | 0.000 ± 0.000 |
| single | Numeric coefficient | 3 | 4,737 | 2.975 ± 0.844 | 0.525 ± 0.160 | 0.960 ± 0.291 | -0.103 ± 0.311 |
| single | Executed law + small policy | 3 | 4,609 | 0.001 ± 0.001 | 0.043 ± 0.025 | 0.093 ± 0.055 | 1.000 ± 0.000 |
| single | Qwen + coefficient text | 1 | 494,069,921 | 2.705 | 0.507 | 0.931 | 0.000 |
| single | Qwen + coefficient and law | 1 | 494,069,921 | 2.695 | 0.495 | 0.905 | -0.000 |
| varied | Observations only | 3 | 4,609 | 2.668 ± 0.053 | 0.175 ± 0.005 | 0.225 ± 0.010 | 0.000 ± 0.000 |
| varied | Numeric coefficient | 3 | 4,737 | 0.243 ± 0.044 | 0.017 ± 0.004 | 0.042 ± 0.010 | 0.910 ± 0.018 |
| varied | Executed law + small policy | 3 | 4,609 | 0.083 ± 0.051 | 0.035 ± 0.005 | 0.073 ± 0.010 | 1.000 ± 0.000 |
| varied | Qwen + coefficient text | 1 | 494,069,921 | 1.774 | 0.270 | 0.472 | 0.444 |
| varied | Qwen + coefficient and law | 1 | 494,069,921 | 1.819 | 0.275 | 0.483 | 0.479 |

## First force MAE when the coefficient is stale or withheld

| Training μ | Policy | Current (N) | Stale (N) | Missing (N) |
|---|---|---:|---:|---:|
| single | Numeric coefficient | 2.975 ± 0.844 | 2.698 ± 0.001 | 2.695 ± 0.003 |
| single | Executed law + small policy | 0.001 ± 0.001 | 2.698 ± 0.000 | 2.698 ± 0.000 |
| single | Qwen + coefficient text | 2.705 | 2.704 | 2.704 |
| single | Qwen + coefficient and law | 2.695 | 2.694 | 2.694 |
| varied | Numeric coefficient | 0.243 ± 0.044 | 2.701 ± 0.008 | 2.569 ± 0.041 |
| varied | Executed law + small policy | 0.083 ± 0.051 | 2.699 ± 0.038 | 2.699 ± 0.038 |
| varied | Qwen + coefficient text | 1.774 | 2.749 | 2.534 |
| varied | Qwen + coefficient and law | 1.819 | 2.706 | 2.534 |

A force gain of 1 is the physically correct first-tick change in force per change in μ, normalized by the block weight. A gain of 0 means the first force stayed constant across friction switches.
