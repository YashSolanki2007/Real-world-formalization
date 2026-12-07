# Compiler audit

The executed gate independently compares signed margins from the V5.2 prototype
and the V6 dual evaluator, then compares smooth velocity/position dependencies
against central perturbations. It verifies the midpoint fixture, algebraic
equivalence, object swaps, disjoint fixed-axis representations and unresolved
physical quantities. Results and tolerances are recorded in
[compiler_audit.json](compiler_audit.json).

The known mask remains false for an expression that depends on unknown mass.
Solver-visible masses are stored in the simulator case outside the public
policy batch. The syntax adapter binds quoted physical entity names and static
axes before evaluating arithmetic. Program-shape signatures erase literal
values and entity names while the execution graph retains them.
