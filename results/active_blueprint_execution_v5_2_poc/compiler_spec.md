# Compiler and execution contract

The V5 typed parser checks expressions, scopes, function arity and declarations.
The proof-of-concept adapter accepts spatial aliases such as `velocity_x`,
converts scalar definition blocks into LET declarations and maps DELEGATE to
the V5 PREDICT form. Scalar bounds become a nonnegative hinge tracked at zero.
The compiler inlines function bodies with lexical bindings and retains explicit
operation, call, reference and binding nodes. Unknown declarations compile to
masked leaves. An unresolved operand propagates its mask, except when logic can
short-circuit or a known condition selects a different branch. Force at the
current prediction step is unknown unless an explicit fixed assignment yields
a value through the separate action interface.

The native evaluator runs bounded topologically ordered arrays. It uses double
precision internally and emits float features, including values, availability
masks, signed error, violation, tolerance and satisfaction. It propagates
first-order velocity derivatives by forward-mode dual arithmetic. Branch
derivatives use the selected branch, and min/max/absolute-value boundaries have
a documented selected or zero subgradient. Discrete satisfaction is scored
exactly. An independently differentiable Torch implementation cross-checks the
smooth derivatives. It does not rely on the physical dynamics model.

The executable bytecode excludes future observations, exact hidden parameters,
and expert actions. Only parameters explicitly declared in the current source
are visible as graph constants. Original V5 relation units use their published
physical interpretation. Other expression units are propagated as descriptive
tags, with complex dimensional combinations tagged mixed. V5 does not include a
temporal logic operator. The clock is a live public observation and mid-episode
edits replace the entire compiled program before the next action.
