# V32 | When does a physical model help?

**Fitted physics helped most when feedback arrived late.** With 175 ms of extra force-feedback delay, the original observer passed 42/168 cart trials. A short-horizon controller using nominal physics passed 143, and the same planning approach with fitted dynamics passed 163. Neither planner needed an LLM. The two planners differed on 28 trials, with 24 wins and four losses for the fitted version.

**The evidence for language-based discovery is narrower.** Qwen occasionally supplied a useful missing mathematical feature that could be shared between controllers. Ordinary numerical search with extra common functions did better on the same exploratory tests. Strict zero-shot composition remained unresolved, and the library failed to transfer to a MuJoCo contact task.

![Delay and transfer comparisons](v32.png)

## 1. Prediction without corrective feedback

On V31's 168 fresh cases, each model saw the same initial history for forecasting and the same future commands. No future observations entered the forecast. The results below are mean absolute velocity errors in m/s at each horizon. The active method fitted its equations using a separate probe trajectory, then replayed the recorded passive history to initialize the matched forecast.

| Predictor | 25 ms | 100 ms | 250 ms | 500 ms | 1 s |
|---|---:|---:|---:|---:|---:|
| Constant recent acceleration | .082 | .293 | .528 | .748 | 1.201 |
| Nominal cart dynamics | .045 | .166 | .360 | .543 | .591 |
| Stored terms with fresh coefficients | .004 | .016 | .034 | .056 | .070 |
| Full local fit on passive motion | .001 | .005 | .011 | .023 | .045 |
| Full fit after active probing | .005 | .020 | .043 | .058 | .086 |

The exact simulator equations predicted all 168 cases to numerical precision, a consistency check. The local search had a substantial advantage from design. I supplied a 70-term library with approximate forms for all seven V31 mechanisms. It knew the nominal dynamics and could infer mass from acceleration. These results establish performance within that family. They do not establish open-ended physics discovery.

## 2. Control with delayed information

Every row used the same 168 test deployments, 40 Hz frozen motor and success threshold. The speed error had to average below 0.20 m/s in the last half-second of each of three one-second target holds. The fitted methods observed 96 transitions before control. All additional delays started after identification. The following table delays only the estimated opposing force. Position and velocity remain current.

| Successful trials /168 | 0 ms | 25 ms | 75 ms | 175 ms |
|---|---:|---:|---:|---:|
| V31 local observer | 160 | 155 | 123 | 42 |
| Extrapolated force correction | 160 | 159 | 155 | 113 |
| Stored features, refit and observer | 165 | 164 | 158 | 152 |
| Full local fit and observer | 166 | 166 | 156 | 144 |
| Nominal model predictive control (MPC) | 168 | 168 | 162 | 143 |
| Fitted physics and MPC | 168 | 168 | 168 | 163 |
| True physics and inverse control | 168 | 168 | 168 | 168 |

The MPC implementation considered five bounded constant commands over six future ticks, replanning each tick. It knew the target schedule. Nominal MPC already recovered much of the loss. Fitted MPC passed 52, 55 and 56 of 56 cases across the three histories at 175 ms. The archive controller had lower average speed error at that delay, 0.067 versus 0.078 m/s, despite fewer passes. The two metrics reward different behavior.

- **Separate channels.** With all motion measurements and residuals delayed 175 ms, nominal state propagation plus the observer passed 22/168 and the refitted archive passed 149. With 175 ms actuator delay alone, the corresponding counts were 21 and 145. These tests used inverse control and propagated the state through the known command history. The 163/168 MPC result applies only to the force-delay test.
- **Delayed program availability.** With 75 ms force delay, waiting 0, 175, 500 or 3,000 ms for the local fit gave 156, 164, 163 and 123 passes. Average speed error increased from 0.077 to 0.174 m/s over that range. An observer kept running during the wait. This simulates a delayed handoff, without modeling actual network or per-request inference times.
- **Timing and failures.** Local median fitting times were about 4.1 ms for full search and 1.2 ms from the archive. Average simulated loop time was about 84 microseconds per tick for fitted MPC on the Mac, including plant simulation. These are offline timings. One full-fit trial, 17-110, mistook a surface and mechanical play combination for strong quadratic drag plus friction. At 175 ms it clipped 98/120 commands. A separate guard disabled 28 of 168 fits, removed clipping and lowered mean error, but cut passes from 144 to 131. The MPC bounds its plans before execution.
- **What drove the gain.** At 175 ms the V31 feature set passed 81 trials under V32's fitting and control rules. V32's full library passed 144. Removing its thermal terms dropped it to 111. On the 42 heat cases the corresponding scores were 6, 37 and 4. The more specialized prior matters.

[Delay table](latency.csv) · [Matched changes](paired.csv) · [Forecasts](forecasts.csv) · [Ablations](ablation.csv) · [Guard and task change](followup.csv)

## 3. Active experiments and memory

Three streams of 100 unlabeled trials each had 80 writable encounters followed by 20 with both models off and the archive frozen. The observer received 75 ms of extra force delay. Probe choice used the first 48 ticks. Each experiment lasted 24 ticks and was followed by 24 ticks of ordinary motion. Only the final fit and future tracking determined what could persist. The same time budget applied to passive identification.

| Strategy on 240 writable encounters | Passes | One-second forecast error | Identification speed error | 4B / 27B requests |
|---|---:|---:|---:|---:|
| Passive motion | 240 | .017 | .238 | 0 / 0 |
| Fixed reversal | 227 | .065 | .331 | 0 / 0 |
| Numerical disagreement | 230 | .046 | .392 | 0 / 0 |
| Selective hybrid | 230 | .048 | .388 | 86 / 0 |
| Ask 27B every time | 226 | .077 | .296 | 0 / 240 |

The numerical probe sought disagreement under motion bounds. It increased absolute mechanical work from 4.57 to 6.72 J on average. The 4B model proposed a positive push in all 240 responses. No new LM-authored term entered the original hybrid library. Its escalation threshold never fired for 27B on these 240 cases. The low call count therefore provides no evidence of falling teacher dependence over time. The 240/240 passive result is specific to the easier original stream.

On the **30 locked unseen pairs**, the hybrid archive averaged from the start without selection or refitting passed **0/30**. With local term selection and refitting from 2.4 seconds of motion it passed **22/30** without the observer. Adding feedback gave **27/30**, against 24/30 with the observer alone. Unrestricted numerical search on these pairs gave 30/30 with feedback. On 30 familiar singles the archive plus feedback and the observer alone both passed all 30. Refitted terms alone passed 27. In snapshot tests the archive's one-second pair prediction error fell from 0.502 to 0.115 m/s after it encountered the two new component families. Stored terms increased from zero to an average of 13 per stream.

[Stream and costs](stream.csv) · [Phases](phases.csv) · [Repeated archive tests](snapshots.csv) · [Stored equations](archives.json)

## 4. Exploratory discovery and sharing

A follow-up used 90 cases outside the original menu, including one-way resistance, a two-stage lag and a cubic spring. At 175 ms force delay, local active search passed 72 and the hybrid passed 73, with 65 small and 32 teacher requests. The hybrid's one-second forecast error was 0.336 m/s versus 0.271 for the local active strategy. These matched comparisons tested each program on the same passive starts.

I then replayed those 90 discovery encounters sequentially. A controller could save a new term only after success on the actual post-probe trajectory. Two streams accepted a 4B history term, and one also accepted the 27B suggestion `abs(v)`. Combining velocity and its absolute value with equal gains implements one-way resistance because `max(0,v) = (v + abs(v))/2`. The third stream found neither term.

On **180 additional trials** with new coefficients and starts, half also combining each extra mechanism with viscous drag, I disabled both models. Each method had the same 2.4-second passive calibration window. No writes were allowed.

| Available features | Successes | Mean one-second error |
|---|---:|---:|
| Original numerical library | 128/180 | .374 m/s |
| Add each stream's own accepted discoveries | 152/180 | .324 m/s |
| Share the union across all three controllers | 166/180 | .275 m/s |
| Add only absolute velocity by hand | 166/180 | .275 m/s |
| Expand local search with common unary functions, squares and cubes | 179/180 | .261 m/s |

All 38 extra passes from pooling occurred on clutch cases. The expanded comparison and extra test families were designed after seeing the earlier results. The added powers cover the cubic spring exactly. These are exploratory findings on simulated controllers of the same kind. The results support reusable equations and do not show that language models are necessary to obtain them.

[New mechanisms](novel.csv) · [Frozen transfer](reuse.csv) · [Model usage](usage.csv)

## 5. Where transfer stopped

Changing the cart task to include a braking interval gave 152/168 with refitted archive features versus 62/168 with the observer at 175 ms. A separate MuJoCo experiment gave the carriage a new position controller and a separate slider to push through contact. Across 60 randomized physical settings the existing fit check rejected every candidate. All methods fell back to the observer and passed 19/60 at zero additional delay, 14/60 at 75 ms and 9/60 at 175 ms. This is a failure of transfer to contact dynamics.

**Recommendation.** Keep local predictive control as the baseline. Focus the next experiment on detecting contact onset and release, and compare a simple contact model against open-ended proposals with identical observation budgets. Hold back new geometries and materials until the controller is frozen. The cart results justify investing in prediction. They offer little evidence that additional language-model calls by themselves would fix contact.

[MuJoCo results](mujoco.csv) · [Code and replay](../../v32/README.md) · [Design](protocol.md) · [Tests](tests.txt) · [Audit](audit.txt) · [Hyak jobs](jobs.txt) · [Checksums](SHA256SUMS)

All trials were simulations. The Mac performed simulation and scoring. Four Hyak H200 jobs produced 660 cached replies using frozen Qwen3.5-4B and Qwen3.8-27B. No hosted inference or training was used. Requests in policy comparisons are response lookups, and all inference timing in the control tests is simulated. The 168 cases repeat the V31 benchmark. Three independent stream histories, overlapping cases and the chosen analytical forms limit generalization.
