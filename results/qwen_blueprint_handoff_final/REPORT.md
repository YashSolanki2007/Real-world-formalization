# V18 pilot · Qwen reasoning handoff

A frozen Qwen2.5-1.5B-Instruct coach receives a separate world blueprint and speed objective. The coach runs once per configuration. The pilot caches either its structured answer, its last-token activation before generation, or its last-token activation after its written calculation with the final JSON removed. The text of the calculation itself can contain the numerical answer. A matched affine readout maps hidden features to an equilibrium motor command. All arms share the same learned feedback correction evaluated every 50 ms.

Motor command is applied force divided by mass, in m/s². The net acceleration at steady speed is zero. The simulation uses equal static and kinetic coefficients, 9.81 m/s² gravity and a 25 m/s² motor acceleration limit. The numeric-only gain is fitted on the same training coefficients as the latent adapters. The analytic relation is a scoring oracle and defines the demonstration labels. The test coach receives the current coefficient. The separate stale-control arm uses its cached activation from coefficient 0.30.

Training used six coefficients and 24 unique prompts. Evaluation used 12 prompts each for interpolation, extrapolation, and unseen masses. The motion and history are identical across coefficient edits. The three controller seeds reuse a single greedy teacher cache. These are simulated, low-dimensional supervised-control results.

## Qwen answer checks

| Split | Valid JSON | Force MAE among valid answers (N) | Motor acceleration MAE among valid answers (m/s²) |
|---|---:|---:|---:|
| train | 24/24 | 0.1306 | 0.1026 |
| interpolation | 8/12 | 0.1732 | 0.0018 |
| extrapolation | 12/12 | 0.2586 | 0.2585 |
| new_mass | 10/12 | 0.4472 | 0.0043 |

## Closed loop with shared feedback

Values average three feedback fits. First-action errors are in m/s². The rightmost metric is mean absolute speed error in m/s over the first half second across held-out coefficients at familiar masses. The answer parser validates the two numeric fields in a tagged object or in an untagged object at the end of the reply. An invalid coach answer uses the training mean command.

| Interface | First action: interpolation | First action: extrapolation | First action: new mass and coefficient | First half-second speed error |
|---|---:|---:|---:|---:|
| Observations + fixed training-mean command | 1.3189 | 3.7496 | 1.8421 | 0.4577 |
| Numeric coefficient + fitted gain | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Qwen JSON answer | 0.6389 | 0.2585 | 0.3197 | 0.0810 |
| Qwen hidden state before calculation | 0.4923 | 2.7379 | 1.8627 | 0.2916 |
| Qwen hidden state after calculation | 0.5738 | 2.4148 | 1.1632 | 0.2698 |
| Post-calculation hidden state, generated numbers masked | 1.2514 | 3.4628 | 1.8556 | 0.4257 |
| Prompt with neutral extra text | 0.7878 | 2.8160 | 2.3297 | 0.3254 |
| Post-calculation hidden state, stale blueprint | 1.4389 | 3.9568 | 1.8421 | 0.4873 |
| Exact equilibrium command | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

## Learned policy predicts the full motor command

Each interface uses the same 1,537-parameter MLP and training draws. The policy learns from motor-command demonstrations. The previous observations are sampled independently from the current friction so they cannot identify the new coefficient on the first step. The latent inputs are eight principal components fitted on training contexts. The policy combines guidance and live observations in its learned layers. Metrics use the same units as above.

| Interface | First action: interpolation | First action: extrapolation | First action: new mass and coefficient | First half-second speed error |
|---|---:|---:|---:|---:|
| Observations only | 1.3208 | 3.7477 | 1.8440 | 0.4606 |
| Numeric coefficient | 0.0082 | 0.0371 | 0.0161 | 0.0052 |
| Qwen JSON answer | 0.7123 | 0.4920 | 0.5017 | 0.1099 |
| Qwen hidden state before calculation | 0.7099 | 2.2895 | 1.6484 | 0.2728 |
| Qwen hidden state after calculation | 0.8581 | 2.4586 | 1.5485 | 0.3012 |

The feedback network has 1,281 parameters. Each latent readout has 1,537 fitted parameters. The coach has 1,543,714,304 frozen parameters and ran on mps. Coach capture took 388.9 seconds end to end, including setup and recomputing the activations for the controls. This timing is for batched capture. A robot would pay for Qwen whenever it refreshes its guidance.

The number-masked and neutral conditions are diagnostic perturbations. The neutral text is approximately matched for length. The readout comparison does not establish that every useful hidden feature can be captured by a scalar or by a last-token affine map.
