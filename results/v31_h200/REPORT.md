# V31 | What did the robot learn without device labels?

**The archive helped on revisits. It transferred poorly to new combinations.** On the same 30 familiar-device tests, local selection and refitting rose from 2 successes with an empty library to 21 with the final library. On 30 unseen pairs it reached 6. Averaging the stored corrections without any identification passed zero pairs.

The most effective controller in the study used a simple estimate of the unexplained force after each movement. It passed 160 of 168 fresh trials without an LLM or an archive. That is evidence for rapid feedback control. It leaves open the research question of how to learn reusable physical concepts.

![Held-out archive tests and local observer sensitivity](v31.png)

## What we tested

Three independent streams each contained 100 unlabeled simulated cart deployments. The first 80 per stream allowed learning. The last 20 locked the library and disabled both language models. There were five initial mechanisms, shifts in strength, ten first-round pairings, two additional mechanisms, revisits, and ten held-out pairings. The seven mechanisms were spatial friction, payload, speed-dependent drag, motor heating, mechanical play, a relaxing surface and a periodic rail. These are stylized mathematical models. No mechanism labels or descriptions entered the controller or prompts.

The nominal motor and both Qwen models stayed frozen. The controller could store multiple versions of an equation and introduce a scalar hidden state with an update rule per term. Each adaptive method observed the same unassisted 96 ticks (2.4 seconds), then continued without resetting. The pass threshold was below 0.20 m/s mean tracking error in each of three half-second scoring windows during the next three seconds. The controller had known nominal dynamics and clean position and velocity readings. The observer experiments additionally used noisy acceleration. This is a different benchmark from V30, which supplied device identities.

## Main comparison

| Controller | Passed /240 | Trials at actuator limit | 4B requests | 27B requests |
|---|---:|---:|---:|---:|
| Frozen motor | 8 | 0 | 0 | 0 |
| Recursive least squares | 86 | 59 | 0 | 0 |
| Local equation search without hidden state | 77 | 16 | 0 | 0 |
| Local search with hidden state | 127 | 39 | 0 | 0 |
| 4B after simple fitting, revised prompt | 44 | 17 | 147 | 0 |
| 27B after simple fitting, revised prompt | 49 | 19 | 0 | 136 |
| 27B every deployment, revised prompt | 50 | 21 | 0 | 240 |
| Hybrid with edits discarded each episode | 119 | 34 | 11 | 11 |
| **Persistent hybrid, original prompt** | **127** | **39** | **9** | **9** |
| Persistent hybrid, revised prompt | 127 | 40 | 9 | 8 |

The persistent hybrid tried reuse, basic terms, numerical search, 4B and finally 27B. The two hybrids with the original prompt differed only in memory. Storing edits won 13 paired cases and lost five, a net gain of eight. Local hidden-state features won 58 and lost eight versus static search. The original hybrid and stateful numerical search used identical programs on all 300 deployments. The hybrid recorded 87 accepted versions across three histories, none from a language model. Those versions included refitted coefficients and represented only 28 distinct term strings counted separately within each stream.

**The hybrid's 52.9% pass rate hides serious failures.** Its mean absolute tracking error was 0.578 m/s versus 0.371 for the frozen motor. Some plausible fits became unstable after the target changed. In 39 trials the combined motor command exceeded its bound and was clipped. Passing a short validation sequence did not guarantee reliable closed-loop behavior.

### Why calling the larger model more often had little effect

Of 113 original hybrid failures, 104 passed the initial equation checks and never reached 27B. Of those 104, 59 failed in the first scoring window and the other 45 failed later. An exploratory replay gave 27B proposals from the revised prompt a chance on all 104 using the same prior archives and measurements. Three passed, including two with a new term. Reconsidering prior and basic terms alone passed two. This comparison changes the proposal pool and uses hindsight to select cases. It measures missed opportunities with these prompts.

The original prompt elicited many answers that used the unknown motor command directly. With optional output labels normalized, 12/240 4B responses and 114/240 27B responses had at least one usable expression. Explicit syntax and command restrictions raised those counts to 240 and 239. The revised prompt also supplied examples. The 4B model repeated one example, x times v, on 191 trials. Better formatting alone produced no additional hybrid successes. It caused one extra trial with clipping.

The original hybrid consumed nine teacher responses across 240 unlocked episodes, 3.75%. It used zero in both the first 30 and the 30 revisits, with calls concentrated on new mechanisms and pairings. The proposed 90% decline over a lifetime cannot be established from a zero starting rate. The 96.25% reduction relative to asking 27B on every deployment measures a policy difference.

## Reuse with both language models disabled

These are the same 60 matched held-out deployments scored with three different policies. Retrieval can use 2.4 seconds of measurements to choose a stored program. Refitting can also rescale or recombine up to two stored features.

| Frozen archive policy | Familiar devices | Previously unseen pairs |
|---|---:|---:|
| Average stored corrections from tick zero, no identification | 4/30 | 0/30 |
| Select stored equation and coefficients | 20/30 | 0/30 |
| Select and locally refit | 21/30 | 6/30 |

Only the first row is the strict no-calibration test. The average is a simple fixed policy for environments with no identifying cue. Its failure does not rule out a better policy. Even the feedback-assisted row fell well short of the proposed 95% retention target. Each checkpoint used copies of the archive. Test results never influenced later writes. See [the checkpoint table](retention.csv).

## Exploratory follow-up | Correcting error during motion

A local disturbance observer estimates the opposing load after each step from applied force, known spring and damping, and measured acceleration. It averages that estimate with the previous correction and adds the result to the next command. A separate watchdog can switch off an unreliable blueprint. These tests used no new model calls. The main archive was held fixed for the follow-up, with each original episode replayed from its own saved decision.

| Controller | Original 240 | Locked 60 | Fresh 168 | Fresh mean error |
|---|---:|---:|---:|---:|
| Blueprint | 127 | 27 | 52 | 0.4680 m/s |
| Blueprint with watchdog | 106 | 22 | 41 | 0.3512 m/s |
| Observer alone | 233 | 57 | **160** | 0.0776 m/s |
| Watchdog, blueprint and observer | 233 | 57 | 159 | **0.0659 m/s** |

The observer alone passed 27/30 locked pairs and 30/30 revisits. This is continuous adaptation using measured feedback. On the 168 additional trials the observer passed all 42 singles and 118/126 pairs. All eight misses involved heating. The additional trials used new starting conditions and load strengths across all seven singles and 21 pairs, with two repeats per stream. They reuse the same underlying physical mechanisms. The combined system reduced mean error by 15% on this set, winning one case over the observer and losing two. Neither observer variant clipped a command.

**Latency is the key limitation.** The estimate already uses the previous tick. With baseline acceleration noise, another 25, 75 and 175 milliseconds of delay reduced successes from 160 to 155, 123 and 42 out of 168. Raising acceleration noise from 0.025 to 2 m/s² with no extra delay reduced success to 118. The current benchmark assumes access to acceleration estimates and nominal plant parameters. It does not establish physical robot performance, hardware timing or arbitrary mechanism discovery.

**Next test.** Keep the observer as the baseline. Give an explicit thermal model and the learned library the same delayed feedback, then measure their ability to predict upcoming load changes before the correction arrives. Hold out complete mechanisms, report clipping alongside tracking, and require any large-model proposal to improve future predictions on fresh trajectories.

## Reproducibility

- [Implementation and commands](../../v31/README.md), [evaluation plan](protocol.md), [original results](summary.csv), [revised prompt results](summary-explicit.csv), [matched comparisons](paired.csv), [per-phase scores](groups.csv), [archives](archives.json).
- [Original model usage](usage.csv), [revised usage](usage-explicit.csv), [routing replay](routing.csv), [observer](feedback.csv) and [noise and delay](sensitivity.csv).
- [Hyak jobs](jobs.txt), [tests](tests.txt), [audit](audit.txt), [checksums](SHA256SUMS). Jobs 644543 and 644544 were canceled during startup to restrict prompts to the fitting partition. The four completed H200 jobs generated 960 counterfactual responses in total, covering two prompt designs, two model sizes and 240 unlocked cases. The policy counts in the table describe which cached responses the controller consumed. All model inference ran on Tillicum with local Qwen3.5-4B and Qwen3.8-27B weights. Simulation and scoring ran on the Mac. No external inference service was used.
- The audit verified the two full sets of 240 prompts and response keys, all 6,000 scored replay trajectories, the write histories and the locked test gates. The 6,000 include repeated baselines across prompt designs. There are only three independent histories. The revised prompt, routing, snapshots, observer and sensitivity analyses are exploratory.
