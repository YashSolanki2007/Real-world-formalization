# V18 follow-up · constrained Qwen output

The frozen Qwen checkpoint received the same blueprint and JSON-only prompt in both new decoding conditions. The grammar allows two nonnegative decimals below 100, with up to six fractional digits, or an explicit unknown response. It masks disallowed tokens before greedy selection. Both conditions use the same cases.

Qwen generated 60 complete-input prompts and 4 probes with the coefficient withheld in 174.4 seconds on mps. The saved V18 motor controller checkpoints were loaded as-is. Any reply with no usable command uses the original training-mean command. The exact-answer arm substitutes the simulator's correct JSON at the same handoff, with the same validation, normalization, and downstream weights.

| Guidance | Valid numbers | Explicit unknown | Invalid response | Command within 0.02 m/s² | First action MAE¹ (m/s²) | First 0.5 s speed MAE¹ (m/s) |
|---|---:|---:|---:|---:|---:|---:|
| Original V18 Qwen (earlier prompt and parser) | 54/60 | 0 | 6 | 44/60 | 0.6022 | 0.1099 |
| Free decoding (raw JSON required) | 0/60 | 0 | 60 | 0/60 | 2.5343 | 0.4600 |
| Free decoding (Markdown fence removed) | 60/60 | 0 | 0 | 3/60 | 2.1784 | 0.3949 |
| JSON-constrained decoding | 60/60 | 0 | 0 | 8/60 | 1.1520 | 0.2088 |
| Original V18 calculation, constrain missing handoffs only | 60/60 | 0 | 0 | 48/60 | 0.3048 | 0.0559 |
| Exact answer substituted | 60/60 | 0 | 0 | 60/60 | 0.2325 | 0.0431 |

¹ Control metrics average the same three checkpoints over held-out coefficients at familiar masses, starting at target speed. Answer counts in the table cover the complete-input prompts, including training contexts.

When the coefficient was withheld, free decoding explicitly abstained on 0/4 probes and constrained decoding abstained on 0/4. Valid JSON only establishes the shape of the reply. The exact-answer conditions isolate the effect of guidance quality on a fixed, learned downstream controller. This environment uses a simulated physics transition and does not include a separate learned dynamics model.

The repair condition preserved the numbers from 54 original replies. For the other 6, it supplied Qwen's cached arithmetic text and constrained only the final JSON continuation. The repair step had no access to the exact answer.
