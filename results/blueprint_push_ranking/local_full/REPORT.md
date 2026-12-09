# Frozen push ranking and live blueprint edits

The full run used CPU and completed in 180.5 seconds.

The same V10 planner, candidate mask, and V9 motor were used for all ranking comparisons. Training labels came from simulator branches.

| Split | Controller | Episodes | Goal success | Safety failures | Difference from nominal |
| --- | --- | ---: | ---: | ---: | --- |
| coordination | nominal | 200 | 91.5% | 0.0% | — |
| coordination | compiled | 600 | 95.7% | 0.0% | +4.2% [+1.3%, +7.1%] |
| coordination | source | 600 | 92.0% | 0.0% | +0.5% [-3.2%, +4.0%] |
| coordination | compiled_small | 600 | 95.2% | 0.0% | +3.7% [+1.0%, +6.7%] |
| coordination | compiled_large | 600 | 95.3% | 0.0% | +3.8% [+1.0%, +6.8%] |
| coordination | compiled_quarter_data | 600 | 93.7% | 0.0% | +2.2% [-1.5%, +6.0%] |
| coordination | source_quarter_data | 600 | 91.0% | 0.0% | -0.5% [-3.8%, +2.8%] |
| blocked | nominal | 48 | 33.3% | 0.0% | — |
| blocked | compiled | 144 | 33.3% | 0.0% | +0.0% [+0.0%, +0.0%] |
| blocked | source | 144 | 33.3% | 0.0% | +0.0% [+0.0%, +0.0%] |
| blocked | compiled_small | 144 | 33.3% | 0.0% | +0.0% [+0.0%, +0.0%] |
| blocked | compiled_large | 144 | 33.3% | 0.0% | +0.0% [+0.0%, +0.0%] |
| blocked | compiled_quarter_data | 144 | 33.3% | 0.0% | +0.0% [+0.0%, +0.0%] |
| blocked | source_quarter_data | 144 | 33.3% | 0.0% | +0.0% [+0.0%, +0.0%] |
| disturbance | nominal | 200 | 43.5% | 0.0% | — |
| disturbance | compiled | 600 | 40.2% | 0.0% | -3.3% [-9.3%, +3.0%] |
| disturbance | source | 600 | 42.5% | 0.0% | -1.0% [-6.7%, +5.0%] |
| disturbance | compiled_small | 600 | 42.2% | 0.0% | -1.3% [-7.5%, +4.8%] |
| disturbance | compiled_large | 600 | 40.8% | 0.0% | -2.7% [-8.6%, +3.5%] |
| disturbance | compiled_quarter_data | 600 | 40.3% | 0.0% | -3.2% [-8.8%, +2.4%] |
| disturbance | source_quarter_data | 600 | 42.7% | 0.0% | -0.8% [-6.5%, +4.7%] |
| live_edit | nominal | 320 | 89.4% | 0.0% | — |
| live_edit | compiled | 960 | 87.5% | 0.5% | -1.9% [-4.1%, +0.3%] |
| live_edit | source | 960 | 89.5% | 0.2% | +0.1% [-2.0%, +2.3%] |
| live_edit | compiled_small | 960 | 87.2% | 0.6% | -2.2% [-4.2%, -0.2%] |
| live_edit | compiled_large | 960 | 87.4% | 0.5% | -2.0% [-4.4%, +0.3%] |
| live_edit | compiled_quarter_data | 960 | 87.5% | 0.8% | -1.9% [-4.4%, +0.5%] |
| live_edit | source_quarter_data | 960 | 89.0% | 0.3% | -0.4% [-2.2%, +1.4%] |
| coupled_edit | nominal | 72 | 73.6% | 0.0% | — |
| coupled_edit | compiled | 216 | 84.3% | 0.0% | +10.6% [+1.4%, +20.4%] |
| coupled_edit | source | 216 | 76.4% | 0.0% | +2.8% [-6.0%, +12.0%] |
| coupled_edit | compiled_small | 216 | 83.3% | 0.0% | +9.7% [+0.9%, +19.0%] |
| coupled_edit | compiled_large | 216 | 83.3% | 0.0% | +9.7% [+0.9%, +19.0%] |
| coupled_edit | compiled_quarter_data | 216 | 81.5% | 0.0% | +7.9% [-1.4%, +17.4%] |
| coupled_edit | source_quarter_data | 216 | 77.8% | 0.0% | +4.2% [-4.4%, +13.4%] |

Paired 95% intervals resample scenes and training seeds. Pilot intervals reflect only scene variation.
The lexical control used the same candidate generator and network size as its compiled counterpart. Matched representation comparisons at both data budgets are in `summary.json`.
See `summary.json` for ranking regret, settling times, and edit diagnostics.
