# GAIT_V4 language

A GAIT_V4 program is typed JSON. The root has the type tag, a real-parameter
mapping, target_speed, frequency, six joint_reference entries, mode, and repeat.
Parameters are defined in declaration order and may refer to previously declared
reals and PI. The arithmetic grammar supports finite numeric literals, identifiers,
unary signs, and addition, subtraction, multiplication and division. Expressions
are size-bounded and evaluated by a whitelist over a parsed syntax tree.

Each joint reference declares SIN, bias, amplitude and offset. The accepted joints
and radian ranges come from the installed MuJoCo XML. The verifier checks
bias ± amplitude for every joint and rejects undefined arithmetic, missing
or duplicate fields, nonfinite scalars, out-of-range parameters, and invalid
control-flow labels. Recovery scales amplitude down, so its envelope lies inside
the verified tracking envelope. The valid frequency is 0.35–3.6 Hz and the
repeat count is an integer between 1 and 2,000.

At each policy step, phase advances by 2π times active frequency times dt
modulo 2π. For each joint the position is bias plus amplitude times sine of
phase plus offset. Reference velocity is the corresponding analytic derivative
within the active mode. Recovery selects a bounded amplitude and frequency
multiplier when the observed absolute pitch exceeds the configured threshold or
root height falls below the configured threshold. The next condition preserves
the interpreter phase. At a program switch the runner blends gains and gait
values over 14 steps, with angular interpolation along the shortest arc.

The language verifies trajectory envelopes, state-access restrictions and bounded
execution. Realized contact, forward progress and torso stability are measured
from closed-loop physics. A verified reference can produce an unsuccessful rollout.
