# V30 | Can the robot repair its own blueprint during inference?

**Yes, in this cart simulation.** The frozen controller could reuse a verified equation after one encounter, including after a change in its coefficient. Local equation search solved most of the recoverable cases. Language models helped on one type of brake in the retry experiment and added zero passes over local search in the moving experiment.

**Recommendation** — keep equations and their fitted coefficients separately. Refit coefficients locally when prediction error rises, search for a new equation if that fails, and limit the larger model to unresolved cases. Check its suggestion on fresh measurements before saving it. Keep previous coefficients under a separate version so the system can return to a familiar regime. V30 stored only the latest version and suffered when the old regime returned.

## What changed during inference

The motor, Qwen3.5-4B and Qwen3.8-27B stayed frozen. An external program adds predicted load to the motor's commanded force. Only that program and its scale can change. The experiment used the local Mac and Hyak Tillicum H200s, with no hosted model API. The 27B model serves as the larger teacher here. These results do not measure what a larger frontier model could do.

Each of three independent runs visited twelve named devices six times in shuffled order. At visit four, each device's load strength changed without warning. Two loads could be represented by the four initial terms and ten required new expressions. The code supplied the nominal cart physics, sensors, descriptions, device identity and expression grammar. The search algorithm has domain knowledge, including several useful nonlinearities and constants. The comparison measures complete systems with different compute budgets. All results are descriptive, with only three independent histories and many repeated devices.

## 1. Recovery with a calibration fixture

Every episode opened with a two-second attempt using the stored blueprint or the bare motor. A tracking miss, excessive residual force or clipping could trigger up to two diagnostic rounds with 24 noisy one-step measurements each. Half were used to fit, six to validate and six to confirm. An accepted candidate got a fresh attempt from the same initial state. Storage required accurate tracking, no clipping and low residual force. Tracking success required mean absolute speed error under 0.20 m/s in both scoring windows.

| Strategy | First pass /216 | After round 1 | Final /216 | 4B requests | 27B requests |
|---|---:|---:|---:|---:|---:|
| A · Motor alone | 29 | 29 | 29 (13.4%) | 0 | 0 |
| B · Refit and initial terms | 53 | 65 | 66 (30.6%) | 0 | 0 |
| N · 4B then 27B, discard edits | 29 | 140 | 147 (68.1%) | 258 | 243 |
| E · 27B after every first attempt | 104 | 134 | 136 (63.0%) | 0 | 313 |
| **F · Proposed selective 4B then 27B** | **115** | **153** | **156 (72.2%)** | **160** | **157** |
| G · Local equation search | 136 | 187 | 187 (86.6%) | 0 | 0 |
| J · Search then 27B | 140 | 191 | 191 (88.4%) | 0 | 68 |
| K · 4B, search, then 27B | 142 | 192 | 193 (89.4%) | 91 | 65 |

F, G, J and K try B first. F was the planned main method. K had the highest observed score among practical variants and is exploratory. K recovered 51 misses using 125 diagnostic rounds and 61 retries. It finished with 157/180 passes on the ten missing laws, compared with 151/180 for G and 120/180 for F. The simulator oracle passed 216/216. Full results for all 12 methods are in [summary.csv](summary.csv).

**Memory mattered.** In F, saving edits raised first passes from 29 to 115 compared with N, and cut teacher requests from 243 to 157. Both could recover after failure, which narrowed the gap to nine final passes. In F the teacher proposed `z * v` for the pressure brake in run 17. The solver fitted a gain of 2.223 and the controller could then evaluate that equation locally.

**Where language helped.** K won six matched cases over G and lost none. All six involved position-dependent damping. K stored 61 edits, including three from 4B and one from 27B. The single teacher edit, `abs(x) * v`, covered run 43's position brake. The initial tracking test happened to pass, but unexplained force triggered diagnosis. That edit allowed four later passes that G missed. Local refitting changed its coefficient from 2.733 to 3.985 after the shift. The remaining two gains over G were also on this device type. This concentration limits the evidence for a broader advantage.

**Count interpretation.** Hyak generated 1,296 counterfactual responses and 12 description-only responses. The table counts only requests each policy consumed in replay. Each second-round feedback prompt used its own model's earlier draft. The moving experiment below made actual conditional calls. In a separate exploratory reshuffle of the same data, limiting J to two teacher requests per device per run used 16 requests versus 66 at the maximum budget. Both scored 191/216. This budget needs confirmation on fresh streams.

![First attempts and local calibration](adaptation.png)

## 2. What transferred without feedback?

Cold starts were difficult. At the first encounter K passed 4/36 before any update and 31/36 after recovery. By visit three it passed 33/36 immediately. The unannounced change dropped that to 11/36 on visit four, recovering to 32/36 after updates. Asking 27B for a complete formula from the apparatus description alone also yielded 4/36 on first encounters. Only eight of twelve descriptions produced a parseable proposal, with the bare motor as fallback.

With both models disabled and K's final library locked, fresh starts gave the following results.

| Evaluation | Frozen equations and values | Same equations with a local scale refit |
|---|---:|---:|
| Last load strengths | 263/288 (91.3%) | 261/288 (90.6%) |
| Original strengths restored | 91/288 (31.6%) | 245/288 (85.1%) |
| Previously unseen strengths | 22/288 (7.6%) | 235/288 (81.6%) |
| Six unseen pairs of known devices | 119/144 (82.6%) | Untested |

The new strengths deliberately moved in the opposite direction from the earlier change. Stale values performed worse than the bare motor (48/288) and caused clipping in 25 episodes. The exploratory refit estimated one multiplier using four noisy consecutive transitions, 100 ms of simulated motion. It eliminated clipping on these 288 trials. This is feedback-based adaptation. It assumes a known nominal plant and access to sufficiently accurate observations. Simulated time excludes computation.

Only the frozen column measures first-try reuse on these tests. Pairs had known identities, additive effects and familiar coefficients. Eighteen of the 25 failed pairs combined the gap-dependent damper with the spring with slack. The test suite differs from V29, so its percentages cannot establish a gain over V29's 75.6%.

![Unseen pairs with the library locked](transfer.png)

## 3. Recovery during motion without resetting

A separate four-second trial used the same starts, two intervention opportunities at one and two seconds, and only motion measured up to each opportunity. The tracker was scored from 2.5 to 3 seconds and from 3.5 to 4 seconds. The simulator paused for language inference. Independent devices were batched. These scores answer a different question from the two-second retry experiment.

| Strategy | First window /216 | Late passes /216 | 27B requests | Teacher edits applied | Trials with clipping |
|---|---:|---:|---:|---:|---:|
| Motor alone | 49 | 86 | 0 | 0 | 0 |
| Refit and initial terms | 95 | 111 | 0 | 0 | 9 |
| Then 27B | 135 | 179 | 90 | 22 | 2 |
| Then local equation search | 159 | 204 | 0 | 0 | 2 |
| Then search followed by 27B | 159 | 204 | 10 | 0 | 2 |

Local search passed **94.4%** by the late windows. With search first, every teacher proposal was rejected. All 216 action traces matched local search exactly in the same runtime. Teacher-only escalation helped compared with the initial terms. No 4B model ran in this test. The ten fallback prompts took 6.14 seconds summed across inference batches, excluding startup. This test cannot establish real-time control on physical hardware.

## Audit and reproduction

- [Protocol](protocol.json), [code and reproduction guide](../../v30/README.md), [saved blueprints](blueprints.json), [per-device and visit counts](groups.csv), [paired results](paired.csv), [calibration](calibration.csv), [budget replay](budget.json) and [moving trials](online.csv).
- [Hyak jobs](jobs.txt), [31 passing tests](hyak-tests.txt), [portable audit](validation.txt), [matched-runtime replay](slurm-643939.log) and [checksums](SHA256SUMS). The original moving run 643920 used a velocity delay one tick too short. Run 643925 and the corrected simulations replace it throughout. Probe data did not depend on that history and the model prompts were rechecked.
- The underlying data are simulated. No physical robot was tested and no weights were retrained. Future evaluation should hold out entire mechanisms, vary sensor noise and delay, and measure the cost of pausing or continuing motion during inference.
