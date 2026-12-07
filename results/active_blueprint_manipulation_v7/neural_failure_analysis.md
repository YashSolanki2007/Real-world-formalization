# Archived V6.1 neural failures

Four controllers, comprising three archived compiled weights and the classical reference, replayed the first six scenes of eight V6 groups. These included midpoint, weighted position, formation, the midpoint-to-weighted edit, an object-dependency edit, feasible and infeasible axis swaps, and familiar placement. There were 288 phase observations in total. The table limits the neural failure breakdown to the structural fixtures and structural edit.

| First observable bottleneck under the diagnostic rules | Failed phases |
| --- | ---: |
| Target contact without objective-aligned object motion | 36 |
| No aligned approach or target contact | 18 |
| Aligned approach without target contact | 18 |
| Objective-aligned movement was intermittent | 12 |
| Sustained aligned pushing followed by incomplete phase | 6 |

The most common outcome was target contact without object movement along the active objective gradient. Approach failures also appeared with and without alignment. Contact, command reversal, safety failure and off-target contact are logged separately. The same observation can be consistent with multiple underlying causes. Action traces alone cannot establish that the model internally interpreted the objective incorrectly or distinguish a representational failure from missing demonstration diversity. The deliberately incompatible axis restriction is kept as a negative control.

The verification compared a midpoint specification with its weighted replacement on the same 24 states and target geometry. The object-dependency flags were identical. Evaluated requirement values and their Jacobians distinguished both programs on all 24 states. The previous failures cannot be attributed to these two programs colliding in that part of the compiled representation.

[Archived failure-stage CSV](pretraining_failures.csv) · [Compiler verification](compiler_verification.json)
