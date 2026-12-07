# Semantic pretraining

The interpreter generated numeric, Boolean and paired counterfactual targets.
The semantic head predicts two masked outputs. Real values use an asinh scaling
for regression. Boolean targets use signed classes. Exact semantic accuracy
requires all requested real answers within 0.10 original units or the correct
Boolean class. The dataset includes arithmetic, logic, lexical binding,
dependencies, nesting, function composition, delegation, priority,
counterfactual editing, equivalence, inequality, target evaluation and
conditional execution.

Familiar and structural benchmarks have disjoint generation seeds from the
training pool. The structural benchmark changes expression trees and
compositions for expression-dependent tasks. The delegation, binding and
priority families retain simpler control structures. The physical T3, T4, T7
and T10 suites contain whole held-out blueprint families. Canonical identifier
renaming is a tokenizer property and is scored distinctly from algebraic
rewriting and independent statement reordering.

C, D, and E share the same downstream architecture. D and E receive identical
numbers of semantic examples and optimizer draws. E replaces a documented
subset with verified Qwen-selected labels. The semantic head is tested before
and after physical training. Only the action head, observation/fusion pathway,
and shared formal encoder receive action-loss gradients in physical training.
