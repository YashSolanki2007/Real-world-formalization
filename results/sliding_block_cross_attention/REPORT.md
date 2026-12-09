# Cross-attention for sliding-block physics blueprints

Each training observation was paired with two blueprints. Coulomb friction has constant magnitude while sliding, and linear drag scales with signed velocity. The laws match at +5 m/s. Both Qwen policies received formulas and coefficients as text. The pooled model used the final token. The cross-attention model let five observation tokens attend to all text tokens. Both policies predicted the full signed force end to end.

Training coefficients were 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70. Training target speeds were 3, 5, 7, 9 m/s. The withheld coefficient–target pairs were (0.20, 3), (0.40, 5), (0.60, 7), (0.70, 9). Observed velocity also varied around each target. Simulator history was matched on all first-action comparisons.

Reported values average both laws and all cases. The ± value is sample standard deviation across seeds. The direction metric excludes cases where the ideal rule edit moves the force by 0.1 N or less. The coefficient edit changes 0.15 to 0.82 while holding the rule and observation fixed.

| Policy | Trainable parameters | Seeds | Optimizer steps |
|---|---:|---:|---:|
| Observations only | 4,609 | 2 | 1,200 |
| Numeric coefficient + rule ID | 4,737 | 2 | 1,200 |
| Qwen, last token | 494,069,921 | 2 | 850 |
| Qwen, cross-attention | 494,074,433 | 2 | 850 |

## Held-out pairs of familiar coefficients and target speeds

| Policy | First force MAE (N) | First 0.5 s speed MAE (m/s) | Rule-edit force delta MAE (N) | Correct rule-edit direction | Coefficient-edit force delta MAE (N) | Rewritten equation force MAE (N) |
|---|---:|---:|---:|---:|---:|---:|
| Observations only | 2.443 ± 0.091 | 0.529 ± 0.029 | 2.256 ± 0.000 | 0.0% | 7.230 ± 0.000 | 2.443 ± 0.091 |
| Numeric coefficient + rule ID | 0.495 ± 0.021 | 0.267 ± 0.007 | 0.988 ± 0.043 | 100.0% | 1.233 ± 0.025 | 0.495 ± 0.021 |
| Qwen, last token | 0.267 ± 0.068 | 0.244 ± 0.001 | 0.431 ± 0.010 | 100.0% | 3.313 ± 1.701 | 0.422 ± 0.001 |
| Qwen, cross-attention | 0.613 ± 0.095 | 0.289 ± 0.011 | 1.080 ± 0.151 | 100.0% | 5.122 ± 1.563 | 0.634 ± 0.127 |

## New coefficients and target speeds inside the training range

| Policy | First force MAE (N) | First 0.5 s speed MAE (m/s) | Rule-edit force delta MAE (N) | Correct rule-edit direction | Coefficient-edit force delta MAE (N) | Rewritten equation force MAE (N) |
|---|---:|---:|---:|---:|---:|---:|
| Observations only | 1.981 ± 0.012 | 0.460 ± 0.015 | 1.390 ± 0.000 | 0.0% | 7.230 ± 0.000 | 1.981 ± 0.012 |
| Numeric coefficient + rule ID | 0.267 ± 0.001 | 0.249 ± 0.007 | 0.508 ± 0.001 | 97.1% | 0.935 ± 0.018 | 0.267 ± 0.001 |
| Qwen, last token | 0.511 ± 0.104 | 0.259 ± 0.014 | 0.315 ± 0.002 | 94.1% | 3.312 ± 1.702 | 0.476 ± 0.043 |
| Qwen, cross-attention | 0.429 ± 0.048 | 0.253 ± 0.005 | 0.269 ± 0.049 | 98.5% | 5.147 ± 1.534 | 0.406 ± 0.018 |

## Coefficients outside the training range

| Policy | First force MAE (N) | First 0.5 s speed MAE (m/s) | Rule-edit force delta MAE (N) | Correct rule-edit direction | Coefficient-edit force delta MAE (N) | Rewritten equation force MAE (N) |
|---|---:|---:|---:|---:|---:|---:|
| Observations only | 5.277 ± 0.026 | 0.953 ± 0.027 | 3.473 ± 0.000 | 0.0% | 8.106 ± 0.000 | 5.277 ± 0.026 |
| Numeric coefficient + rule ID | 1.061 ± 0.004 | 0.319 ± 0.002 | 2.123 ± 0.009 | 92.0% | 1.685 ± 0.031 | 1.061 ± 0.004 |
| Qwen, last token | 3.394 ± 1.063 | 0.643 ± 0.188 | 1.745 ± 0.327 | 96.0% | 3.664 ± 1.947 | 3.323 ± 1.031 |
| Qwen, cross-attention | 4.430 ± 0.565 | 0.818 ± 0.084 | 2.467 ± 0.263 | 100.0% | 5.803 ± 1.746 | 4.422 ± 0.573 |

## Exploratory unseen law

The mixed law is the mean of Coulomb friction and linear drag. Qwen saw its formula only at evaluation. The numeric controller received a midpoint rule ID as a convenient interpolation baseline. The table reports first force MAE in newtons.

| Policy | Held-out pairs | New coefficients and speeds | Extrapolation |
|---|---:|---:|---:|
| Observations only | 2.423 ± 0.119 | 1.901 ± 0.018 | 5.277 ± 0.026 |
| Numeric coefficient + rule ID | 0.242 ± 0.085 | 0.268 ± 0.154 | 0.189 ± 0.028 |
| Qwen, last token | 0.633 ± 0.133 | 0.738 ± 0.023 | 3.884 ± 0.848 |
| Qwen, cross-attention | 0.877 ± 0.265 | 0.853 ± 0.177 | 4.341 ± 0.304 |
