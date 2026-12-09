# Panda arm blueprint transfer

The pilot ran with NVIDIA H200 for neural training and MuJoCo CPU physics.

The single-cube engineering gate passed 36/36 placements.

All policies used the same bounded Cartesian servo and state observations. The direct policy predicted commands from observations and numeric goals. The hybrid retained V10 candidate generation and learned to select the demonstrated candidate. The shared expert demonstrations used simulator branches to choose moves. At test time both learned controllers used observations only.

| Test | Controller | Neural parameters | Success | Safety failures | Trials |
| --- | --- | ---: | ---: | ---: | ---: |
| familiar | nominal | 0 | 100.0% | 0 | 48 |
| familiar | direct | 15,479 | 0.0% | 0 | 48 |
| familiar | hybrid | 15,387 | 100.0% | 0 | 48 |
| weighted | nominal | 0 | 100.0% | 0 | 12 |
| weighted | direct | 15,479 | 0.0% | 0 | 12 |
| weighted | hybrid | 15,387 | 100.0% | 0 | 12 |
| coupled | nominal | 0 | 25.0% | 0 | 12 |
| coupled | direct | 15,479 | 0.0% | 0 | 12 |
| coupled | hybrid | 15,387 | 25.0% | 0 | 12 |
| live_edit | nominal | 0 | 100.0% | 0 | 12 |
| live_edit | direct | 15,479 | 0.0% | 0 | 12 |
| live_edit | hybrid | 15,387 | 100.0% | 0 | 12 |

A live edit is triggered during measured pusher contact. Each controller starts that phase from the same simulator snapshot after a shared nominal prefix. An unavailable contact prefix counts as a failed trial.

Safety failures cover arm-table or unintended arm-object contact and dropped cubes at the sampled control steps. Success requires seven of the final eight goal checks and zero observed safety failures.

The JSON summary contains scene-paired estimates and three-seed intervals for the full run. Pilot intervals only sample scenes.
