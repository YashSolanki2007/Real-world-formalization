# Procedural teacher and classical reference development

The structured gait defines two reference signals per actuator joint, position
and analytic velocity. The nominal PD calculation uses the observed joint
position and velocity and divides desired torque by the fixed XML motor gear.
The teacher adds velocity-error thrust and pitch-rate feedback with a declared
recovery damping term. A controller always bounds the final motor command.

The initial mechanically motivated gait produced little or negative forward
motion. The bounded CMA-ES search optimized 22 real values for six reference
biases, six amplitudes, six phase offsets, frequency, two PD gains and the
feedback multiplier. It used 18 candidates per generation. Optimization
tickets used one nominal initial condition and, in the latter half of each
search, an additional shifted-physics ticket. Selection used a separate four-
ticket validation set including two shifted physics cases.

Low, medium and high selected requests were 1.15, 2.15 and 3.15 m/s. The
separate two-seed nominal teacher maturity check measured 1.15, 2.21 and
1.86 m/s respectively after excluding the initialization transient. A second
bounded fast-gait search did not beat the retained validation objective. The
teachers were kept as useful locomotion demonstrations with a known
high-speed fidelity limitation. Some training episodes use disturbed or
perturbed teacher states to teach recovery rather than perfect tracking.

The teacher ledger preserves candidate vectors, objectives, elapsed simulation
time and step counts. The original and refinement searches are in
teacher_search.jsonl and teacher_fast_refinement.jsonl. The final teacher
metadata records 32,953 evaluation episodes and 4,387,400 environment
control steps across search, selection and diagnostics. Because this includes
a previously interrupted search, the complete CPU allocation elapsed time is
best read from Slurm accounting. The saved teacher metadata reports 49.2
seconds of instrumented development across the successful executions.

The classical PD reference uses the selected teacher oscillator and its
original nominal PD gains. The independent open-loop CPG reference uses
a separately tuned sinusoidal command generator and interpolation among its
three validation-selected speed profiles. Its trials are budgeted separately
in cpg_search.jsonl, and only the final frozen configuration is evaluated on
the common test tickets.

The neural primary controllers update their parameters exclusively through
supervised regression against teacher actions, or teacher-minus-nominal
action targets in the residual controller. The pretrained SAC reference
was generated with reinforcement learning by the Stable-Baselines3 model zoo.

The recorded training labels have mean, median, and 90th-percentile
teacher-minus-nominal command L2 magnitudes of 0.305, 0.044, and 1.007.
The mean is 0.839 for requests above 2.8 m/s and 0.293 in the first five steps
after scheduled pushes. See demonstration_residual_profile.json.
