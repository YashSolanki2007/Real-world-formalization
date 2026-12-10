# V18 pilot · Qwen reasoning handoff

This initial diagnostic run produced repeated punctuation on 45 of 60 prompts. The other 15 replies hit the token budget before the requested command. The post-generation conditions below measure those incomplete outputs. The revised run is in [qwen_blueprint_handoff_retry](../qwen_blueprint_handoff_retry/REPORT.md).

A frozen Qwen2.5-1.5B-Instruct coach receives a separate world blueprint and speed objective. The coach runs once per configuration. The pilot caches either its structured answer, its last-token activation before generation, or its last-token activation after its written calculation with the final JSON removed. The text of the calculation itself can contain the numerical answer. A matched affine readout maps hidden features to an equilibrium motor command. All arms share the same learned feedback correction evaluated every 50 ms.

Motor command is applied force divided by mass, in m/s². The net acceleration at steady speed is zero. The simulation uses equal static and kinetic coefficients, 9.81 m/s² gravity and a 25 m/s² motor acceleration limit. The numeric-only gain is fitted on the same training coefficients as the latent adapters. The analytic relation is a scoring oracle and defines the demonstration labels. The test coach receives the current coefficient. The separate stale-control arm uses its cached activation from coefficient 0.30.

Training used six coefficients and 24 unique prompts. Evaluation used 12 prompts each for interpolation, extrapolation, and unseen masses. The motion and history are identical across coefficient edits. The three controller seeds reuse a single greedy teacher cache. These are simulated, low-dimensional supervised-control results.

## Qwen answer checks

| Split | Valid JSON | Force MAE among valid answers (N) | Motor acceleration MAE among valid answers (m/s²) |
|---|---:|---:|---:|
| train | 0/24 | — | — |
| interpolation | 0/12 | — | — |
| extrapolation | 0/12 | — | — |
| new_mass | 0/12 | — | — |

## Closed loop with shared feedback

Values average three feedback fits. First-action errors are in m/s². The rightmost metric is mean absolute speed error in m/s over the first half second across held-out coefficients at familiar masses. An invalid coach answer uses the training mean command.

| Interface | First action: interpolation | First action: extrapolation | First action: new mass and coefficient | First half-second speed error |
|---|---:|---:|---:|---:|
| Observations + fixed training-mean command | 1.3189 | 3.7496 | 1.8421 | 0.4577 |
| Numeric coefficient + fitted gain | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Qwen JSON answer | 1.3189 | 3.7496 | 1.8421 | 0.4577 |
| Qwen hidden state before calculation | 0.7097 | 1.9074 | 1.8807 | 0.2362 |
| Qwen hidden state after calculation | 1.1866 | 3.3884 | 2.1530 | 0.4131 |
| Post-calculation hidden state, generated numbers masked | 1.3188 | 3.7494 | 1.8425 | 0.4577 |
| Prompt with neutral extra text | 0.4796 | 1.7535 | 1.3989 | 0.2016 |
| Post-calculation hidden state, stale blueprint | 1.3507 | 3.8284 | 1.8421 | 0.4677 |
| Exact equilibrium command | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

## Learned policy predicts the full motor command

Each interface uses the same 1,537-parameter MLP and training draws. The policy learns from motor-command demonstrations. The previous observations are sampled independently from the current friction so they cannot identify the new coefficient on the first step. The latent inputs are eight principal components fitted on training contexts. The policy combines guidance and live observations in its learned layers. Metrics use the same units as above.

| Interface | First action: interpolation | First action: extrapolation | First action: new mass and coefficient | First half-second speed error |
|---|---:|---:|---:|---:|
| Observations only | 1.3180 | 3.7823 | 1.8412 | 0.4636 |
| Numeric coefficient | 0.0077 | 0.0372 | 0.0158 | 0.0053 |
| Qwen JSON answer | 1.3152 | 3.7858 | 1.8384 | 0.4637 |
| Qwen hidden state before calculation | 1.2257 | 2.3873 | 1.6363 | 0.3272 |
| Qwen hidden state after calculation | 2.5381 | 3.0065 | 9.4351 | 0.5050 |

The feedback network has 1,281 parameters. Each latent readout has 1,537 fitted parameters. The coach has 1,543,714,304 frozen parameters and ran on mps. Coach capture took 524.0 seconds end to end, including setup and recomputing the activations for the controls. This timing is for batched capture. A robot would pay for Qwen whenever it refreshes its guidance.

The number-masked and neutral conditions are diagnostic perturbations. The neutral text is approximately matched for length. The readout comparison does not establish that every useful hidden feature can be captured by a scalar or by a last-token affine map.
