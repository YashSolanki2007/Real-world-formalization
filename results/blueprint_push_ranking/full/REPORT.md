# Frozen push ranking and live blueprint edits

The full run used NVIDIA H200 and completed in 293.0 seconds.

The same V10 planner, candidate mask, and V9 motor were used for all ranking comparisons. Training labels came from simulator branches.

| Split | Controller | Episodes | Goal success | Safety failures | Difference from nominal |
| --- | --- | ---: | ---: | ---: | --- |
| disturbance | nominal | 200 | 43.5% | 0.0% | — |
| disturbance | compiled | 600 | 41.0% | 0.0% | -2.5% [-8.7%, +3.7%] |
| disturbance | source | 600 | 40.3% | 0.0% | -3.2% [-9.2%, +3.0%] |
| disturbance | compiled_small | 600 | 42.2% | 0.0% | -1.3% [-7.3%, +4.5%] |
| disturbance | compiled_large | 600 | 39.7% | 0.0% | -3.8% [-9.7%, +2.0%] |
| disturbance | compiled_quarter_data | 600 | 40.2% | 0.0% | -3.3% [-9.0%, +2.3%] |
| disturbance | source_quarter_data | 600 | 41.3% | 0.0% | -2.2% [-8.3%, +3.8%] |
| live_edit | nominal | 320 | 89.4% | 0.0% | — |
| live_edit | compiled | 960 | 87.5% | 0.6% | -1.9% [-4.1%, +0.3%] |
| live_edit | source | 960 | 89.6% | 0.1% | +0.2% [-1.8%, +2.2%] |
| live_edit | compiled_small | 960 | 87.2% | 0.6% | -2.2% [-4.4%, -0.1%] |
| live_edit | compiled_large | 960 | 88.4% | 0.3% | -0.9% [-3.3%, +1.4%] |
| live_edit | compiled_quarter_data | 960 | 87.6% | 0.8% | -1.8% [-4.1%, +0.4%] |
| live_edit | source_quarter_data | 960 | 89.3% | 0.0% | -0.1% [-1.8%, +1.6%] |
| coordination | nominal | 200 | 91.5% | 0.0% | — |
| coordination | compiled | 600 | 95.3% | 0.0% | +3.8% [+1.0%, +6.8%] |
| coordination | source | 600 | 92.3% | 0.0% | +0.8% [-2.7%, +4.2%] |
| coordination | compiled_small | 600 | 94.7% | 0.0% | +3.2% [+0.5%, +6.2%] |
| coordination | compiled_large | 600 | 95.5% | 0.0% | +4.0% [+1.0%, +7.0%] |
| coordination | compiled_quarter_data | 600 | 92.5% | 0.0% | +1.0% [-2.7%, +4.7%] |
| coordination | source_quarter_data | 600 | 90.7% | 0.0% | -0.8% [-4.5%, +2.8%] |
| coupled_edit | nominal | 72 | 73.6% | 0.0% | — |
| coupled_edit | compiled | 216 | 83.3% | 0.0% | +9.7% [+0.5%, +19.4%] |
| coupled_edit | source | 216 | 75.5% | 0.0% | +1.9% [-6.5%, +10.2%] |
| coupled_edit | compiled_small | 216 | 82.9% | 0.0% | +9.3% [+0.5%, +18.5%] |
| coupled_edit | compiled_large | 216 | 83.8% | 0.0% | +10.2% [+1.4%, +19.4%] |
| coupled_edit | compiled_quarter_data | 216 | 82.4% | 0.0% | +8.8% [+0.0%, +18.1%] |
| coupled_edit | source_quarter_data | 216 | 78.2% | 0.0% | +4.6% [-3.7%, +13.7%] |
| blocked | nominal | 48 | 33.3% | 0.0% | — |
| blocked | compiled | 144 | 33.3% | 0.0% | +0.0% [+0.0%, +0.0%] |
| blocked | source | 144 | 33.3% | 0.0% | +0.0% [+0.0%, +0.0%] |
| blocked | compiled_small | 144 | 33.3% | 0.0% | +0.0% [+0.0%, +0.0%] |
| blocked | compiled_large | 144 | 33.3% | 0.0% | +0.0% [+0.0%, +0.0%] |
| blocked | compiled_quarter_data | 144 | 33.3% | 0.0% | +0.0% [+0.0%, +0.0%] |
| blocked | source_quarter_data | 144 | 33.3% | 0.0% | +0.0% [+0.0%, +0.0%] |

Paired 95% intervals resample scenes and training seeds. Pilot intervals reflect only scene variation.
The lexical control used the same candidate generator and network size as its compiled counterpart. Matched representation comparisons at both data budgets are in `summary.json`.
See `summary.json` for ranking regret, settling times, and edit diagnostics.
