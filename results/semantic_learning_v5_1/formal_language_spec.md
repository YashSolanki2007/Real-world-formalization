# Formal language and static graph

V5.1 shares V5's deterministic parser and typed abstract syntax tree. A program
may declare observations, parameters and functions, assign LET and FIX values,
delegate PREDICT coordinates, and define REQUIRE and PREFER clauses. QUERY,
QUERY_EDIT and EXPECT mark one or two outputs. Generated semantic benchmarks
use scalar and Boolean expressions. Function arity varies from one through
three formal arguments. Core operators include the four arithmetic primitives,
comparison, Boolean logic, ternary branches, abs, square, sqrt, min, max,
clamp, sin and cos.

A function closes over earlier lexical declarations. Function calls create
bindings that shadow enclosing declarations. Registration is ordered and
recursive declarations fail verification. Terms referring to nonexistent
names or wrong types fail before tokenization.

The graph compiler records symbolic operations, child links, references to
bindings, scope and expression depth. It expands declared function-call
structure into a bounded directed acyclic graph. It creates the same structure
regardless of a computed condition's value. Signed numeric literals are retained
in one continuous channel alongside symbol tokens. This is a lexical rewrite
of a literal sign; arbitrary expressions remain unevaluated.

Expression length, graph depth, node capacity and source size are bounded.
The oracle rejects division by zero, invalid square roots, reversed clamps,
nonfinite outputs and values outside the sampled numerical envelope. Exact
program overlap and canonical structural overlap are tracked separately.
