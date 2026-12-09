# Frozen push ranking and live blueprint edits

The pilot run used CPU and completed in 23.5 seconds.

The same V10 planner, candidate mask, and V9 motor were used for all ranking comparisons. Training labels came from real simulator branches. The lexical control used the same candidate generator and network size as its compiled counterpart.

| Split | Controller | Episodes | Goal success | Safety failures | Difference from nominal |
| --- | --- | ---: | ---: | ---: | --- |
| disturbance | nominal | 200 | 43.5% | 0.0% | — |
| disturbance | compiled | 200 | 40.5% | 0.0% | -3.0% [-9.0%, +3.0%] |
| live_edit | nominal | 80 | 90.0% | 0.0% | — |
| live_edit | compiled | 80 | 83.8% | 2.5% | -6.2% [-12.5%, -1.2%] |

Paired 95% intervals resample scenes and training seeds. Pilot intervals reflect only scene variation. See `summary.json` for ranking regret, settling times, and edit diagnostics.
