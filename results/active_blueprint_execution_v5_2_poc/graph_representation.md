# Graph representation

Each node has an operation, scalar/vector/Boolean type, unit tag, lexical
identifier, coordinate identity, literal, up to three dependencies, and a
declaration role. Dependency links preserve topological order. Reverse messages
are computed by aggregating consumer states along the same links. Padding is
masked. Expression literals and observed variables have distinct source types.

Dynamic channels contain two values, two component availability flags, the
two-by-two velocity Jacobian, and for TRACK clauses the target, signed error,
nonnegative violation, satisfaction, tolerance and a known-clause flag.
Parameters, fixed assignments, delegated axes, descriptions, preferences and
mandatory requirements have distinct node roles. Spatial axes remain separate
even when assigned the same numerical value. Randomly named functions use
canonical lexical identities and retain per-function argument bindings.

The training data contain no annotated optimal action inside a graph. The
expert force is only the target of behavioral cloning. Shuffling, corruption,
masking, deleting edge messages and removing identities leave the simulator and
true scoring program unchanged.
