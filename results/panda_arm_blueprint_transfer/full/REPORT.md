# Panda arm blueprint transfer

The full ran with NVIDIA H200 for neural training and MuJoCo CPU physics.

The single-cube engineering gate passed 36/36 placements.

All policies used the same bounded Cartesian servo and state observations. The direct controller predicted Cartesian commands. The direct push controller predicted the object and displacement without search, then used the shared geometric push procedure. The hybrid retained V10 candidate generation and learned to select the demonstrated candidate. The shared expert demonstrations used simulator branches to choose moves. The learned controllers used observations and goal inputs at test time.

| Test | Controller | Neural parameters | Success | Safety failures | Trials |
| --- | --- | ---: | ---: | ---: | ---: |
| familiar | nominal | 0 | 100.0% | 0 | 192 |
| familiar | direct | 15,479 | 13.4% | 56 | 576 |
| familiar | direct_push | 15,399 | 99.8% | 0 | 576 |
| familiar | hybrid | 15,387 | 100.0% | 0 | 576 |
| weighted | nominal | 0 | 100.0% | 0 | 48 |
| weighted | direct | 15,479 | 5.6% | 0 | 144 |
| weighted | direct_push | 15,399 | 100.0% | 0 | 144 |
| weighted | hybrid | 15,387 | 100.0% | 0 | 144 |
| coupled | nominal | 0 | 87.5% | 0 | 48 |
| coupled | direct | 15,479 | 0.0% | 18 | 144 |
| coupled | direct_push | 15,399 | 2.1% | 6 | 144 |
| coupled | hybrid | 15,387 | 84.0% | 0 | 144 |
| live_edit | nominal | 0 | 100.0% | 0 | 48 |
| live_edit | direct | 15,479 | 2.1% | 1 | 144 |
| live_edit | direct_push | 15,399 | 61.1% | 0 | 144 |
| live_edit | hybrid | 15,387 | 100.0% | 0 | 144 |

A live edit is triggered during measured pusher contact. Each controller starts that phase from the same simulator snapshot after a shared nominal prefix. An unavailable contact prefix counts as a failed trial.

Safety failures cover arm-table or unintended arm-object contact and dropped cubes at the sampled control steps. Success requires seven of the final eight goal checks and zero observed safety failures.

The JSON summary contains scene-paired estimates and three-seed intervals for the full run. Pilot intervals only sample scenes.
