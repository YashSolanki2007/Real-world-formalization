# Learned semantic architectures

A flat transformer reads the prefix token stream and its numerical
embeddings. Its answer and optional trace queries cross-attend to the final
sequence. For trace-supervised learning, predicted slots correspond to
chronological execution events. It receives no per-program answer order or
event value at inference.

The AST-aware transformer receives static node types, edge-derived context,
syntax depth, lexical scope, and the designated query nodes. Its trace head
reports at statically indexed graph nodes. Intermediate labels are absent at
inference. Declared relationships improve structural context but supply no
computed numerical answer.

The recursive neural interpreter evaluates a bounded graph in topological
order. Its shared operation-conditioned cell consumes child hidden states.
Numeric and Boolean predictions are reused as internal channels. Lexical
binding edges and named call expansion are component interfaces defined by
the parser. They expose no numeric evaluation.

The routed recursive variant isolates this effect further. The parser's
binding, reference and return edges route an existing child estimate. Learned
cells handle all mathematical and logical operations, including conditional
selection. Their weights have no exact operator implementation. The literal
and Boolean constants are supplied as input observations. Trainable numeric
heads use learned linear transforms and hidden residual networks. The
interpreter oracle is called exclusively for labels and independent checks.

The supervision comparisons hold the input architecture fixed. A/D/V use
final answers, B/E/H/R add trace targets, T adds structure targets to V, and
U combines both kinds of supervision. W adds a training-only auxiliary loss
for learned operators using exact upstream operands, with autonomous
execution for all primary evaluations.
Curriculum variants use the same architecture and optimizer budget. The
numerical representation ablation holds the flat-transformer setting fixed.
