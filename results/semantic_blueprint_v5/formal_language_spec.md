# V5 formal language

A program is an ordered sequence of typed statements. Blank lines and lines
starting with # are ignored. OBSERVE declares position, velocity and time. The two
action fields force.x and force.y can then be designated with FIX or PREDICT.
An action program delegates or fixes each coordinate exactly once.

DEFINE f(a,b): expression declares a pure, nonrecursive function with lexical
binding. A next-line RETURN form is also accepted. Formal parameters default to
scalar and can be explicitly declared scalar, vector, or bool. LET binds the
value of an expression. PARAMETER binds a literal scalar or Boolean. DESCRIBE
introduces an evaluation-time relationship. The supported named relationship
slots are relation and acceleration. The function applied inside those slots is
defined compositionally and can use arbitrary valid identifiers.

REQUIRE TRACK(expression,target,tolerance) defines a mandatory objective.
PREFER TRACK adds a preference. PREFER MINIMIZE(expression,weight) and PREFER
MAXIMIZE(expression,weight) express soft preferences. TRACK's default
tolerance is 0.13 in the expression's units for this environment. QUERY,
EXPECT and QUERY_EDIT are typed semantic-task markers. Their interpretation
depends on the supervised query task.

Expressions use arithmetic +, -, *, /, powers through square, scalar
comparisons, Boolean and/or/not, ternary conditionals, vector access by .x/.y,
and calls to abs, sign, square, sqrt, norm, sin, cos, min, max, clamp, vec, and
dot. Multiplication accepts a scalar and a scalar or vector. Division uses a
scalar denominator. The parser rejects undefined names, invalid types,
wrong arity, cycles by declaration order, conflicting assignments, and
unbounded literals. Dynamic arithmetic domain errors are detected during
evaluation. Expression and source bounds, 256 tokens and an interpreter
operation budget bound execution.

The tokenizer serializes parsed syntax. It never computes the answer to a
query, resolves a velocity objective, evaluates a relationship, or supplies
an expert action to the formal neural policy.
