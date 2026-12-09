# Frozen push ranking and live blueprint edits

The pilot run used NVIDIA H200 and completed in 42.9 seconds.

The same V10 planner, candidate mask, and V9 motor were used for all ranking comparisons. Training labels came from simulator branches.

| Split | Controller | Episodes | Goal success | Safety failures | Difference from nominal |
| --- | --- | ---: | ---: | ---: | --- |
| disturbance | nominal | 200 | 43.5% | 0.0% | — |
| disturbance | compiled | 200 | 43.5% | 0.0% | +0.0% [-6.0%, +5.5%] |
| live_edit | nominal | 80 | 90.0% | 0.0% | — |
| live_edit | compiled | 80 | 82.5% | 2.5% | -7.5% [-13.8%, -2.5%] |

Paired 95% intervals resample scenes and training seeds. Pilot intervals reflect only scene variation.
See `summary.json` for ranking regret, settling times, and edit diagnostics.
