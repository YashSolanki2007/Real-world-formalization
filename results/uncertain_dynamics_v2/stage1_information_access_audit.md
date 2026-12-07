# Information-access audit — Stage 1

The formal scorer accepts an immutable Observation and a parsed Program. It scores 51 possible observable event categories. The learned dynamics head supplies an action-conditional categorical distribution over those events. The dot product gives an exact one-step expected formal score for this representation.

The Observation contains public terrain and surface labels, visible object color and fragility, agent location, carried color, counts, and observed event flags. The neural model receives the same observable board and the preceding action/surface/outcome trace. Surface-to-physics mappings, episode disturbance profiles, and individual pickup difficulties live only inside the simulator.

The formal scorer has no world or Layout reference. Its process stages use visible target eligibility, contact, acquisition, and delivery. A three-bin local contact predicate only distinguishes the target cell and its first two Manhattan rings. The score contains no shortest-path distances. Event probabilities come from the neural model. When the policy has no dynamics model, scores cannot rank its primitive actions and it uses uniform selection.

Privileged simulator operations require an explicit data, execute, oracle, or test scope. The formal scope rejects a nested simulation scope and every guarded transition. The test injected a simulator call into an observable property and verified that the score invocation failed. The privileged oracle is a separate diagnostic with access to the movement distribution and BFS fields. Reported success uses the actual final simulator state.
