# Information access

All neural policies share public positions, velocities, orientation, angular
velocity, geometry, target regions, command history and recorded temporal
latches. The demonstrations expose observation, applied motor command and
expert target action as distinct arrays. Expert targets appear only on the
right side of the training loss. History holds past applied commands only.

Case hidden parameters and future disturbances are used by the actual
simulator after an action is selected. Compiled derivatives are exact
state-objective sensitivities. They contain no derivative through the
simulator and no oracle motor command. The classical portfolio is privileged.
G predicts its candidate futures with the learned world model. The causal
interventions change the input information and keep the scorer and simulator
fixed. Assignment enforcement is identical for classical and neural controls.
