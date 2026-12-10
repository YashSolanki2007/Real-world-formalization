# V18 follow-up · editing the resistance law

The mass, gravity, target, coefficient and observations are matched within each dry/drag pair. Both laws have the same resistance at 5 m/s. The dry law holds it constant, and the drag law scales it by speed divided by 5 m/s. The controller is the original V18 Qwen-conditioned policy trained on dry friction. All three saved checkpoints are frozen. Each method uses the same scalar input channel and weights.

In every episode the last command and observed acceleration are those of the dry equilibrium. For drag episodes the law switches at the first simulated control tick, when the new cached guidance is already available. The pilot evaluates the response after a known edit apart from the time to recognize an edit or query Qwen.

The numeric baseline receives the same law as k, a reference speed and an exponent, and evaluates it explicitly. The exact-answer control instead finds equilibrium by stepping the simulator. They agree for these known simple laws. The current-Qwen condition uses Qwen's output, with the preceding dry command as a fallback for missing answers.

| Guidance | Dry speed MAE | Drag speed MAE | Drag speed MAE where holding force changes | Direction of guidance change correct |
|---|---:|---:|---:|---:|
| Old dry-friction guidance, exact before the swap | 0.0066 | 0.1770 | 0.2340 | 0/9 |
| Qwen with the old dry blueprint | 0.0066 | 0.1770 | 0.2340 | 0/9 |
| Qwen with the current blueprint | 0.0066 | 0.0656 | 0.0197 | 9/9 |
| Numeric law and coefficient, evaluated directly | 0.0066 | 0.0148 | 0.0177 | 9/9 |
| Exact steady-speed command from the simulator | 0.0066 | 0.0148 | 0.0177 | 9/9 |

Speed MAE is in m/s over the first half-second, starting at the requested speed. The last column examines only paired cases whose exact commands change. The direction is evaluated before the learned controller acts.

For dry, Qwen supplied a number in 12/12 cases, and its handoff was within 0.02 m/s² in 12/12 cases including fallbacks. Handoff MAE was 0.0000 m/s².
For drag, Qwen supplied a number in 12/12 cases, and its handoff was within 0.02 m/s² in 7/12 cases including fallbacks. Handoff MAE was 0.2953 m/s².

Coach: `FirstPrinciples/quark-q8:latest` (Q8_0), Ollama 0.40.21, with thinking disabled. Structured completion was needed in 0/24 cases. The size-escalation criteria require the right change direction in at least 8/9 cases, a command within 0.02 m/s² in at least 10/12 drag cases, and speed MAE at or below 0.050 m/s in the edited cases. This run fell short of those criteria.
