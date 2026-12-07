# Instruction semantics

The runtime reuses the V7 oriented compound-body surface gaps and contact normals. Geometrically estimated touch uses aligned approach, a distance bound and contact normal. Native solver contact events are used afterward for diagnostics. The existing V6 obstacle safety observation remains available through its own behavioral monitor.

| Instruction | Completion | Failure or timeout response |
| --- | --- | --- |
| `APPROACH` | Pusher is in the back-side corridor within the configured lateral and surface gap bounds. | Missing correction or worsening gap after 15 samples flags failure, subject to the instruction deadline. |
| `CONTACT` | Near surface with a compatible contact normal and aligned approach. | Loss of approach after four samples flags failure. |
| `PUSH` | Observed travel projected onto the entry direction reaches the bounded segment target, or active work is satisfied. | Lost alignment after four samples or inadequate displacement after 12 samples flags failure. |
| `REPOSITION` | A suitable approach returns or the surface gap increases by 0.04 metres after two samples. | Missing correction or deadline advances with failure. |
| `WAIT` | Its typed predicate becomes true. | Deadline advances with failure. |
| `STOP` | Absorbing bytecode state with no further movement requests. | The learned executor receives its idle conditioning. |

The active record contains operation, body, unit direction, bounded correction, objective error, oriented gap, alignment, elapsed samples, timeout, failure flag and program counter. The same motor network processes all operations. No interpreter operation produces a continuous motor command or exact contact waypoint. The matched classical executor uses the same records and applies the V6-style geometric motor rules. Both systems use the original post-executor enforcement.

The generic loop continues to observe after completion through bounded `WAIT`, so a later change can activate fresh work. At a benchmark edit, the executor clears the program counter, bound bodies and instruction progress and evaluates the new program and region values. V6 per-phase temporal and safety rules remain the scorer. The bounded replanning API can request a validated replacement only after an interpreter failure, with a default maximum of one request. The primary experiment makes no such requests.
