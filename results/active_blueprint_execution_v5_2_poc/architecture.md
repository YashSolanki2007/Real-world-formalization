# Active execution architecture

All variants use the existing V5 history of eight observations and previously
applied actions, including public two-dimensional position and velocity. The
trainable policy predicts the next two continuous force components. The control
environment, hidden parameters, disturbance schedule, action bounds and archived
demonstration labels are identical to V5.

A uses conventional ordered numerical relation rows, including current values,
targets, signed errors, public parameters, axis IDs and exact sensitivities.
B processes typed operators, constants and edges. C uses exactly evaluated
top-level declarations and requirements with graph message passing disabled.
D uses every computed intermediate value, with both incoming and outgoing
dependency aggregation. E adds exact velocity sensitivities. B through E share
their trainable parameter count and history encoder. The deterministic evaluator
is called inside the policy forward pass. Only graph structure and literal
parameters are cached.

Computed sensitivities are derivatives with respect to velocity. The network
still has to infer how bounded force affects velocity under hidden mass,
resistance and disturbances. Inference uses neither teacher actions nor
candidate-action simulation. Fixed action components are applied by the shared
deterministic interface, and their raw neural predictions are retained.

F is gated by the defined pilot competence thresholds. It starts with a frozen
E controller and predicts a normalized next-state displacement from public
history and the initial assigned action. A second exact graph execution uses
that learned state. A compact residual policy sees the original and forecast
graph values and applies one bounded refinement. Its transition loss uses
archived applied actions and measured next observations. That target is never
used at inference. The native execution branch is detached from the transition
gradient, and the generic physical prediction loss trains the transition model.
The shared evaluator also tests the initial action alone and a refinement
that receives the current graph in place of the future graph.
