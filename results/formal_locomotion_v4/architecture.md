# Controller architecture

All supervised controllers receive a three-step history of seventeen standard
HalfCheetah observations, two foot-or-shin contact flags, and the previously
executed six-motor command. An elapsed-episode fraction completes the common
76-feature input. All variants predict six bounded actions with a two-hidden-layer
tanh MLP. Training-set feature normalization is stored in each checkpoint.

| Model | Additional inputs | Executed control |
| --- | --- | --- |
| A | Requested forward speed | Bounded neural output |
| B | Full program parameterization, including recovery settings | Bounded neural output |
| C | Executed target, phase, frequency, mode, positions, velocities and their tracking errors | Bounded neural output |
| D | Same condition as C | Fixed nominal PD plus bounded learned residual, clipped to motor bounds |
| E | Formal reference and observable state | Optimized deterministic tracking, stabilization and velocity feedback |
| F | Same condition as C from an independent numeric oscillator | Bounded neural output |
| G | Standard 17 HalfCheetah observations | Frozen SAC actor exported from the Stable-Baselines3 reference |
| PD | Formal joint references | Fixed nominal PD based on the declared control model |
| CPG | Same oscillator and gait family | Separately tuned bounded open-loop oscillator motor commands |

Completeness levels 0–5 are A, L1, L2, L3, C, and D. L1 exposes phase. L2 adds
the static gait parameterization with phase. L3 exposes phase, frequency, and
executed reference positions and velocities. C adds tracking errors and the
recovery flag. D delegates nominal torque control and learns the difference
between the teacher's motor command and the fixed PD command.

The conditioning pilot uses the same width and supervised draws while changing
how the condition enters the hidden activations. Selection uses closed-loop
validation. The independent numeric implementation uses the same width and
conditioning mechanism as C.
