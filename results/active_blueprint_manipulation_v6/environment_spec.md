# Environment

V6 reuses the V5.2 manipulation prototype's C++ tabletop impulse solver.
The arena measures 1.44 m by 1.06 m. Each 80 ms control interval contains
five 16 ms physics substeps. The policy sends a two-axis normalized velocity
command in a unit disk. The pusher tracks up to 0.72 m/s with finite inertia.
Objects move through normal and tangential contact impulses, gravity-plane
damping and external disturbances. The simulator represents disks and rigid
three-circle compounds. Contact offsets produce angular impulses, and the
obstacle and walls remain fixed.

Every state contains five named entities, each with two position and velocity
components, orientation and angular velocity. Public radii and compound spans
are visible. Hidden values include mass, linear and angular damping,
restitution, surface friction and spatially varying damping. Observation and
motor-noise fixtures use a repeatable random stream. The unfamiliar split
extends the mass, geometry and friction ranges. The disturbances apply
short additive external accelerations to objects.

The inherited checks reproduce deterministic contact, object-to-object impulse
propagation and off-center rotation. This is a two-dimensional contact model.
The measured contact distribution describes where the trained policy was tested.
