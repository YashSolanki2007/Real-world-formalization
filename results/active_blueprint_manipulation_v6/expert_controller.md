# Demonstration teacher

A contact-aware controller chooses an object from active geometric
requirements and approaches its push side using an exterior waypoint.
When it is aligned, it follows the required object displacement and slows
near the goal. The controller uses the same deterministic geometric margins
as the neural policies.

The privileged portfolio preserves successful contact-controller episodes.
It tries a short-horizon batched true-simulator planner on failures, then
selects the best realized trajectory for that episode. The simulator-only
contact lookahead is exclusive to this labeled expert. The analytical
reference uses nominal circular contact rollouts with hidden physics disabled.
The geometric and direct-gradient references are independently reported.
Training includes noisy applied commands and recovery labels at their actual
public observations. All failed demonstrations and evaluation feasibility
failures are retained in the ledger.
