# V2 information-access audit

## Inference boundary

The primary scorer receives an immutable public observation, a typed strategy program and candidate event probabilities from the learned dynamics model. The scoring function accepts no simulator, hidden physics tuple, path planner, transition callback, or expert trajectory. Although the public observation carries an event ledger for auditing, the scorer itself uses current counts, visible target eligibility, contact and candidate event types. The neural history carries previous public action, surface label and actual observable event. No trainable forward pass reads the latent profile, surface-to-physics mapping, individual reliability, BFS distance, or exact outcome probabilities.

Movement probabilities and geometry-aware simulator transitions are guarded by a context variable. The only authorized callers are data generation, actual execution, a separately labeled oracle, and tests. Public or formal-context requests raise. The formal evaluator changes into the formal context, which rejects attempts to nest a simulator scope. A unit test injects an actual privileged step into a supplied observable property and confirms a loud rejection. The existing Layout is held inside the simulator and not exposed to the formal scorer. Physical transitions happen after action selection.

## Outcome representation

Each proposed action yields a learned distribution over 51 observable event categories. The first 36 are nine displacement values combined with collision and restricted-entry bits. The rest cover acquisition by color and fragility, delivery, placement, and damage. For each action, the score is the exact dot product of its predicted categorical probabilities and the formal values for each event. The abstraction groups observable violation types, order, acquisitions, deliveries and local progress buckets. Action and abstract KL references are detached, and fine-tuning of the policy heads cannot update the frozen dynamics backbone.

The approach predicate distinguishes the target cell and its first two geometric contact rings. It does not use BFS, a grid path, or an exact physical transition. Process stages are derived from observable eligibility, contact, carrying state, and remaining requirements. The goal, constraint and process terms are separately selectable. Fragile acquisition and damage are distinct observed events. A damage event sets an audit flag. Its later physical effects are outside this implementation.

The three-step diagnostic projects modal observable event outputs and asks the learned policy for greedy continuation actions. It adds discounted expected scores for the two continuation predictions. A confidence control uses the same number of model calls and projections with an entropy objective. The three-step result is approximate. It is not an exact expectation over all paths. The one-step calculation is exact for the categorical representation.

## Oracle and validation

The privileged oracle knows the actual latent movement mixture and shortest-path distances, and assigns a penalty to predicted collision and restricted-region risk. It remains a reactive diagnostic rather than an optimal stochastic planner. Its results are distinct from the primary hybrid. The non-privileged uniform policy, lightweight evaluator without an action model, learned dynamics with a uniform action prior, random dynamics, generic score, and numeric score controls share the public information boundary.

The final metric checks the simulator's actual collected counts and accumulated violations. Hypothetical success never stops an episode. Candidate forecasts are compared against independently generated actual transitions. The full-board policy is also stress-tested under a radius-two mask. Dataset generation and the oracle can inspect the simulator in their separate scopes. Validation chooses λ before test evaluation using reserved layouts, and test sweeps retain all tested strengths.
