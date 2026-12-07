# Environmental formalization

The physical library extends the V6 blueprint with typed `ENV` declarations. A declaration binds a stable `vec2`, `scalar`, or `bool` field to a deterministic observation operator. The runtime caches parsed declarations and the V6 behavioral AST. It computes state-dependent values before each neural forward pass.

Each movable body in the native simulator comprises a disk or the union of three equal disks centered along the observed orientation at offsets `−span`, `0`, and `+span`. The nearest constituent center determines the signed pusher surface gap and the outwards pusher-to-object contact normal. This calculation uses the pusher’s known circular shape. Zero-length normals are masked. True native collision events depend on solver substeps and are separate from the geometric estimate `gap ≤ 0.012 m`.

For every requirement and object, the position components of the negative Jacobian of the signed constraint margin define a local improvement direction. Requirement-specific directions stay separate. A near-zero Jacobian or undefined approach vector masks direction-dependent alignment. Directional support is `radius + span × abs(body_axis · direction)`. The library also evaluates lateral offset, object-velocity projection, the contact-normal projection, closest obstacle and neighbor surface gaps, and table boundary clearance. No operation selects a body, waypoint or motor command.

The neural interface uses 21 environmental scalar channels after expanding vectors. Relative position is scaled by three before the common input transform. The exact field order and types are in [the executable physical library](programs/physical.blueprint).
