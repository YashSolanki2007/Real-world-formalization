# Information access

Models C, D and E receive only the parsed blueprint tokens, continuous numeric
token channels, and eight-step observed position, velocity and force history.
The prefix tokenizer canonicalizes identifier equality and preserves syntax
without symbolic target evaluation. No external planner, objective solver,
action reranking, dynamic assignment, or future-state model influences primary
actions. Environment-side clipping is identical across neural models.

B receives numeric objective metadata for objective types expressible in its
schema. F additionally receives target solves and evaluated relation terms
available from the same authored blueprint and nominal estimates. Test
relationships have zero or limited physical training opportunities, including
for F. Only the privileged expert gets the ground-truth dynamics at its input.
Hidden truth is saved for post-hoc audit and shown in media with an explicit
evaluation-only label. A feedback reference can use explicitly declared dynamics.
The estimator reference adapts its physical fit from observations while leaving
all neural weights frozen.

Window histories are reconstructed from executed actions and observed states.
Checkpoints are locked during all structural edits and integrity is checked
before and after evaluation. Fixed assignment controls are separately marked,
and raw actions are evaluated before explicit assignment is applied.
