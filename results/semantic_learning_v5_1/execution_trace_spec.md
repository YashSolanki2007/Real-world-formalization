# Execution trace and supervision

Each trace event records an operation, its static child links, literal
or computed target value, a Boolean type marker, lexical scope and its
execution rank. A conditional records its chosen branch. Its inactive branch
has no oracle value target. AND and OR short-circuit. Function entry, binding,
reference, return, and final answer are distinct events. The interpreter
memoizes already evaluated graph nodes, so a repeated reference observes the
same binding. Inference code consumes only the symbolic graph and input values.

Real targets use an 8-unit scaling and Smooth L1 regression. Boolean answers
and intermediate Boolean values use cross-entropy. Trace loss also supervises
operation type, active-event mask, branch choice and execution order. Losses are
averaged by each program's number of relevant positions and then across
programs. That makes long traces comparable with short programs in training.
Structure targets include which axes are fixed or delegated, clause priority,
presence of definitions and calls, nesting, conditionals and query locality.

Flat models predict a chronological trace from learned output queries. AST and
recursive models predict static-node trace readouts; oracle order is used only
to score the first wrong event. In the primary benchmark, recursive models
use their own predictions as child state. In the separately reported
teacher-forced diagnostic, the same frozen routed module is evaluated with
the exact values of its immediate children. W applies this local operand
supervision during training. Numeric trace errors and operator errors are
reported separately. The Qwen intermediate diagnostic scores constrained
selection of one queried trace value from verified choices.
