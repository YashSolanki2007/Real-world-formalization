# Symbolic information audit

The original guidance adds the raw score returned as element 4 of Interpreter.reference to the network's action logits. The score is normalized by the reference temperature of 1 before addition. The smoothed reference PMF is computed by the original function but is unused in action selection. The sweep multiplies the original score by λ. All policies execute actions in the actual environment. The original goal-completion stop rule and formal audit apply to every policy.

| Information or operation | Use in full symbolic guidance |
| --- | --- |
| True environment state | Reads the exact agent location, individual object positions and colors, held object identity, deposit counts and trajectory violation flags. |
| Exact transition function | Recomputes all seven actual successor states at each decision and evaluates their invariant and ordering effects. |
| Shortest paths and BFS | Caches traversable shortest-path fields to the container and candidate objects. These fields exclude restricted squares when the strategy requires it. |
| Future-state simulation | Simulates each immediate successor. Shortest-path distances summarize multistep navigation to an eligible object and its delivery to the container. |
| Lookahead search | Scores a single action at a time with distance and feasibility heuristics. Object-delivery ordering beyond the explicit temporal constraints comes from these local decisions. |
| Expert trajectories | The scorer never reads demonstration actions or trajectories. Recorded expert actions provide the path-efficiency denominator and common diagnostic states. |
| Goal and reachability | Uses exact deposited counts, active ordered targets, initial counts for ALL, shortest-path reachability, and capacity to complete each target count. The evaluator uses exact goal completion to terminate each condition. |
| Information available to the network | The network sees categorical current and previous observations, previous action, initial position, and the strategy prompt. It can see terrain, object colors and deposit counts. The engine has the explicit transition kernel and path oracle, and can track object identity and cumulative violations that the tensor interface does not expose directly. |

The comparator called “symbolic only” bypasses the neural forward pass and greedily chooses the maximum original score. It is a reactive, BFS-backed planner. The original experiment's separate deterministic expert builds a delivery plan before execution. Both use the same physical environment, but the expert and the test-time scorer are different algorithms.

## Weaker conditions

- Level 0 uses zero external scores.
- Level 1 tests immediate collision, restricted entry, prohibited pickup, temporal order, and quantity overshoot. A violation costs 5 and a simultaneous ordering violation adds 5. Repeated immediate violations still receive the penalty. This level can inspect the candidate one-step physical transition and does not use a distance oracle.
- Level 2 adds the original immediate progress coefficients. A completed active deposit adds 2.4. Picking an active object adds 1.5 and picking any other object subtracts 1.6. Shortest-path potential, reachability penalties, and manipulation and stay preferences are absent.
- Level 3 directly calls the original scorer for all seven actions. Hard violations, ordering, reachability, shortest-path shaping, local progress, and manipulation and stay costs remain intact.

Levels 1–2 skip a score for the nearest-eligible selector. The original selector is defined using navigable shortest-path distance. The evaluator still verifies it in every condition. The weak scorers use physical and strategy fields only, and never access the verifier's precomputed nearest set, distance maps, reachability heuristics or expert choices.

## Computational cost

Let V and E be traversable grid vertices and edges, K be target colors, M be objects, and A be the seven primitive actions. A new BFS distance field costs O(V + E) time and O(V) storage. If B uncached fields are required during a score call, their combined cost is O(B(V + E)). On warm fields, the reference scans goal and object information per candidate action, costing O(A(KM + K²)) with constant-sized A and K in this environment. Distance fields make subsequent distance queries O(1). The reference also materializes a seven-action tensor, abstract successor partition, and PMF. These computations remain in the timing of the unchanged full function.

The rollout cache keys scores by exact layout object identity, strategy, full immutable state including violation flags, and capability level. Cache entries rely on deterministic transitions and fixed temperature. Rollout latency and cache hit rates are in the CSV files. The common-state benchmark in logit_scale.json repeatedly calls the full reference with score memoization bypassed and warm layout BFS maps. Its reported time is per actual reference call, and the policy benchmark records model encoding and device synchronization separately. Reported rollout times are wall time divided by the number of active action decisions in a batch.
