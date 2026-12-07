# Architectures

A, C and D have the same object-centric neural architecture and parameter count.
A receives numerical relation slots. C receives exact final values and errors.
D adds mathematical sensitivities in variable-length records. Z removes signed
errors and violation values. Y removes dependency flags while preserving the
physical association of sensitivity components. B reads static syntax. E
reads the complete populated expression graph along with final values.
B and E include a larger graph encoder. All direct fits use the same shared
demonstrations and generic action MSE.

The physical encoder uses four observations, typed entity embeddings, relative
pair features and recent actual commands. The current state and formal
program are recombined inside every forward pass. The direct controller
performs one bound-preserving action prediction per interval.

F freezes a D seed, learns generic one-step and three-step physical transitions,
then executes the same specification on a three-step forecast under its initial
action. One learned residual actuator head consumes the forecast and current
records. H is a parameter-matched deeper direct controller. G is a separately
labeled candidate-search reference using the same learned physical forecast.
Every learned forecast branch consumes only public input observations.
