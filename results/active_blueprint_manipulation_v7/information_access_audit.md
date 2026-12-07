# Information access

| Quantity | V6.1 learned policy | Direct classical reference | V7 added interface |
| --- | --- | --- | --- |
| Current and historical object poses, velocities, orientation, shape, regions | Network input | Public current state | Reused |
| Behavioral values, errors, known and validity flags, priorities, dependencies and sensitivities | Explicit per requirement | Explicit per requirement | Reused |
| Relative center geometry | Learned message edges include displacement, relative velocity and a radial gap | Explicit calculations | Observation-only center relations plus oriented surfaces |
| Direction of local improvement | Available implicitly from signed margins and Jacobians | Explicit aggregated violation-weighted descent | Explicit per requirement and object |
| Directional body support, contact normals, approach alignment, obstacle and neighbor clearance | Derivable from public pose and geometry | Directional support and alignment, with selected-target circling | Evaluated geometric relationships for every candidate |
| Pushing and approach switching | Learned motor policy | Hard-coded controller heuristics | B evaluates generic phase predicates and their prerequisites |
| Chosen object, exact waypoint, speed, continuous action | Network output | Deterministic expert decisions | Network output only |
| Mass, friction, future states, native pusher-object contacts | Unavailable to the controller | Unavailable to the direct controller | Unavailable to annotations |

The replay retains the original behavior-cloning target and original recent command history. The added formal evaluator receives only observation history, public geometry, behavioral records and positional Jacobians, and elapsed time since the active blueprint phase began. It never receives either teacher command array or the simulator trajectory. The existing pusher–obstacle event used by the V6 safety monitor is preserved. It is not used to annotate pusher–object contact. Native contact flags appear in post-hoc diagnostics only, where they distinguish geometric proximity from actual solver contact.
