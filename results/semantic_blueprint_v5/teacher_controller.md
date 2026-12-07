# Simulator and classical teachers

The state is two-dimensional position and velocity. At each 0.05 s control step
the simulator divides the sum of commanded force, external force, linear drag,
quadratic drag and regularized Coulomb friction by the mass. It integrates
velocity first and then position. The core training range uses linear drag,
randomized mass, persistent forces and intermittent pulses. Additional
nonlinear drag and shifted friction are introduced in held-out suites.

The privileged teacher uses ground-truth dynamics to cancel modeled resistance
and apply velocity feedback. The blueprint fixture generator derives jointly
feasible velocity objectives, including projected scalar quantities and
stationary equilibria for a fixed force coordinate. The teacher sees these
resolved goals. Classical feedback uses explicit blueprint information and
nominal defaults for missing physics. The estimation baseline additionally fits
mass, drag and external bias online from observed state transitions and forces.

The pretraining gate executes closed-loop physical trajectories and evaluates
the actual mandatory expressions through the typed interpreter. The first pilot
detected a generator discrepancy for fixed-axis nonlinear objectives. The
held-out nonlinear-definition family was normalized to two predicted axes
before the gate was rerun. Separate T5 suites examine fixed assignments.
The gate includes the declared objective families and some initial states that
also occur in the frozen test suite. The learner trains on independently
seeded physical trajectories.

Full-stage demonstrations include randomized bounded command noise and two
velocity impulses for a subset of episodes. Labels are recomputed from each
observed disturbed state. Each trajectory contains 120 transitions. The initial
part of the trajectory receives additional sampling to reduce dependence on
on-policy steady-state history.
