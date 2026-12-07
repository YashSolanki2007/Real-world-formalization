# Semantic interface comparison

V6.1 used behavior records and a learned object-interaction representation with position differences, velocities, circular radial gaps, and body span. V7 appends compact physical fields at the existing requirement-to-object binding projection. It preserves width 132, the observation and message layers, attention, summary, action head, semantic masks and fixed-axis enforcement.

Both V7 policies have 491,354 parameters, including 3,960 input-projection weights for the 30 added scalar slots. Configuration I receives the 21 environmental channels and zeros for the nine procedural channels. Configuration J receives identical environmental values and the nine evaluated procedural channels. Both remain within 1% of the 487,394-parameter V6.1 model. This isolates physical input availability at matched width, architecture and nominal parameter count across the two V7 policies.

Advantages may come from explicit knowledge supplied by the evaluator and from how the network uses that knowledge. None of the fields contains the selected contact target, a waypoint, predicted next state or expert motor recommendation.
