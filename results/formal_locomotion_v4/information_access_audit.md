# Information access audit

The primary interpreter accepts an immutable observable feature record.
It does not receive a simulator, hidden mass/friction/strength/damping, goal
from a future timestep, teacher command, upcoming state, or actuator dynamics.
The simulator has access to these physics fields for evaluation and logging.
Trainable policies rely only on the common observations and their declared
conditions. The standard Gymnasium forward velocity included in the physical
observation is the instantaneous root velocity. Measured evaluation velocity is
simulated forward displacement divided by the control timestep.

Model C's input condition is supplied before the first network layer. Its
six outputs go directly into action-space clipping. Model D explicitly adds a
PD command computed with the nominal XML gear ratios. D's added command and
nonzero corrective targets are available for audit in the serialized dataset.
Classical variants and evaluation metrics use the same fixed actuator map. True
mechanical proxy work is computed with the simulator's actual motor torque and
joint velocities after the action and is only used for evaluation.

Closed-loop tests execute immutable snapshots. Fresh evaluation and rendering
environments receive separate seeded reset calls, while the optimizer samples
from its own isolated Torch generator. Dataset generation records future
observations and physics for offline inspection. These columns are excluded from
policy inputs. Evaluation GIFs and tests use actual simulator frames from the
current controller, and retained traces contain actions and resulting motion.
Frozen editing uses zero new demonstrations or parameter updates.
