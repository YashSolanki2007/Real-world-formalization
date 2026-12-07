# V5 architecture

Models C, D and E receive a bounded prefix serialization of the typed blueprint
AST. Four transformer layers encode a variable-length token sequence with a
padding mask. Numerical tokens retain their exact floating-point value and
enter a small embedding network through the value, signed log magnitude, sine,
and cosine. User-defined identifiers are allocated lexical IDs deterministically
from first occurrence. The student sees the structure and the equality pattern
of identifier references.

An MLP encodes the previous eight samples of position, velocity and executed
force. One observation query cross-attends to the formal sequence. The joined
representation feeds a bounded two-coordinate action head. A separate
task-conditioned attention head is used only to score the semantic training
and retention benchmarks. The entire trainable architecture is counted,
including that head. A uses physical history alone. B uses the same physical
history and a numeric representation with objective coefficients, types,
tolerances, targets, masks, specified dynamics and declared assignments. F adds
numerically resolved target velocities and, when present, the evaluated
force-relation descriptor. Its nominal fallback approximates missing physics.

C starts from scratch. D and E use the same semantic and physical update budgets.
D uses interpreter examples. E substitutes a fixed verified Qwen subset for
part of that dataset. All supervised motor updates use action error alone. Every
neural deployment uses the same regular force bounds. Deterministic FIX assignment
is a labeled diagnostic conducted separately from raw policy execution.
