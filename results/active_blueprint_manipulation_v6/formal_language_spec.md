# Formal language

The manipulation compiler extends the typed V5 AST and V5.2 prototype.
Objects and regions have stable IDs. Public POSITION, VELOCITY, ORIENTATION,
DISTANCE, NORM, DOT, vector arithmetic, axis selectors and Boolean expressions
compile into cached trees. Functions and named definitions bind lexically.
Multiline expressions and robot-action aliases are accepted. UNKNOWN names
are masked until a value is explicitly supplied through the source language.
In this experiment unknown physical context never receives an inferred or
privileged value through the interpreter.

REQUIRE specifies a terminal Boolean requirement. ALWAYS accumulates a
persistent failure from observed contact events or a false inequality.
EVENTUALLY latches the first observed satisfaction. UNTIL applies its held
condition before the first successful guard observation and latches that
transition. A conditional evaluates its active branch at every observation.
An edit replaces the program and starts a separately scored phase. FIX and
DELEGATE assign the two named axes and preserve fixed components inside the
actuator disk. PREFER contributes a soft relation and leaves success criteria
unchanged.

The continuous signed margin of a comparator determines violation. Exact
closed boundaries include equality. Strict comparators have a small positive
margin at the boundary. Non-differentiable ties have an explicit validity
flag. CONTACT between the circular pusher and the fixed circular obstacle
uses the observed substep event when available. Other contact formulas, when
present, use the declared public circular core geometry.
