# V33 | What did the robot actually need?

**A firm grip and a short slide calibration solved 411 of 420 simulated tasks (97.9%).** The same controller without calibration solved 372 (88.6%). On 210 additional scenes with the original pad material, the results were 204 (97.1%) and 183 (87.1%). No model was needed for either controller. Lower pad friction broke the grasp rule. A simple slip response recovered performance on a separate manipulation test.

[Simulation replays](visuals/README.md) · [Reproduce](../../v33/README.md) · [Scores](metrics.csv) · [Recovery](repair_metrics.csv) · [Scene and action records](trials.jsonl)

![Manipulation success and demonstration curves](results.png)

## Can a teacher help after failure?

We replayed six streams of 70 tasks with independent memories, one per gripper and seed. Each started from the nominal blueprint. On the first failure of a goal type, the policy had one chance to pick a reusable edit. A retry had to succeed before an edit could be stored. Subsequent uses recomputed the parameter for each object. The menu offered a sliding probe, a weighing probe and an adjusted wrist path for a pivot. The retry used a reset copy. A given edit could be attempted only once per round.

| Recovery strategy | First attempt including memory | With retries | Extra attempts | 4B / 27B calls | Saved edits | Later uses |
|---|---:|---:|---:|---:|---:|---:|
| No recovery | 313 | 313 | 0 | 0 / 0 | 0 | 0 |
| 4B | 339 | 344 | 15 | 15 / 0 | 5 | 42 |
| 27B | 392 | 403 | 15 | 0 / 15 | 11 | 96 |
| 4B then 27B | 392 | 403 | 22 | 15 / 10 | 11 | 96 |
| Hand-written rule | 393 | 406 | 15 | 0 / 0 | 13 | 106 |
| Try the menu in order | 393 | 406 | 29 | 0 / 0 | 13 | 106 |

The cascade reached **93.3% on first attempts with memory and 96.0% including retries**. The 27B branch fired on 10/420 episodes (2.4%). The 4B model always selected a tap. The 27B model selected grip correction on every heavy-carry failure and missed all three pivot failures. The cascade used 160.9 simulated seconds of probes across the stream. The rule used 145.7 s and solved three additional cases. Both models saw the same original failure evidence. The second model received no information from the first retry.

This is a post hoc experiment on 15 distinct failure prompts. The 96 reuses are applications of 11 saved edits, not independent reasoning trials. The gate limits calls to one round per signature even if the proposed repair fails. The edit set and rule were constructed with knowledge of the failure categories. Both models were run for all prompts on Hyak. Branch counts describe what would have been consumed online, without any measurement of real-time latency. There was no retraining or discovery of a new physical law.

## What drove success?

| Controller | Main rig / 210 | Fourth rig / 210 | All / 420 | Calibration probes |
|---|---:|---:|---:|---:|
| Nominal rules | 161 | 152 | 313 | 0 |
| Tracking MPC | 157 | 158 | 315 | 0 |
| Firm grip | 191 | 181 | 372 | 0 |
| Firm grip + tap | 208 | 203 | 411 | 60 |
| Tap + weigh | 208 | 203 | 411 | 240 |
| True parameters | 205 | 203 | 408 | 0 |
| All three source gains | 206 | 204 | 410 | 240 |
| Pivot gain alone | 209 | 205 | 414 | 240 |

- The nominal grasp succeeded on 1/60 heavy carries. A firmer grip recovered all 59 misses. A tap before a slide raised success from 17 to 56 of 60. Four slide misses and five door misses remained. All five other tasks passed 60/60. The two 411-case controllers agreed on every outcome. They gained 99 successes and lost one relative to nominal.
- The tap took 1.56 s. A weighing probe took 1.18 s. The firm strategy reduced total calibration from 306 to 93.6 simulated seconds. A tap requires movement and a reset, so this result is probe-assisted. The average absolute friction error was 0.0059 over 59 valid estimates. One reverted to nominal. Mean absolute mass error was 1.6 g on 180 ideal wrist measurements.
- Across 180 grasps, mean integrated pad normal force fell from 17.56 to 9.03 N·s during task execution with weight calibration. The weighing probe added 10.32 N·s. The simulator has no damage model.
- The known-parameter controller also has servo and release errors. Its development-tuned release gain differs from nominal. A small advantage over this reference is compatible with imperfect contact control.
- Each donor rig selected a scalar from five candidates on 24 scenes. Transfer used three scalars and shared hand-authored equations, with no donor trajectories or weights sent to the recipient. On the fourth rig the pivot adjustment gained two doors and the slide adjustment lost one slide. The single best adjustment was identified after comparing results. Pooling did not establish a general advantage.

## Demonstrations and composition

| Successful demos per training seed | 0 | 5 | 25 | 100 | 500 |
|---|---:|---:|---:|---:|---:|
| Fixed physics | 46.9% | 69.3% | 77.6% | 78.1% | 79.0% |
| Randomized physics | 46.9% | 60.0% | 76.4% | 77.6% | 81.2% |

Each cell covers the same 420 tasks. Six banks used 3,000 successful demonstrations and recorded 37 preceding failures across the accepted prefixes. The learned baseline clones high-level skill and parameter choices with five nearest neighbors. The zero-demo fallback always pushes. Stacking was excluded from cloning demonstrations and explicitly implemented in the planner. Randomized cloning with 500 demos still landed 32/60 stacks via other skills. This comparison cannot quantify an 80% sample saving against a fully trained end-to-end policy. Engineered skills, source trials and calibration interactions are separate costs.

On [60 extra slide-then-stack scenes](joined.json), the robot had to stop the block at an intermediate target, then reposition its hand and stack the same block on a movable support without resetting the scene between steps. Both nominal and firm-only control achieved 18/60. Firm plus tap and full calibration each achieved **56/60 (93.3%)**. All successful slides also stacked. The true-parameter reference scored 55/60 and pooled gains 51/60. This was a manually prescribed sequence of known skills. Zero-probe performance on that sequence fell below 60%.

## Direct language model planning

Three-letter action codes yielded 420 invalid 4B responses and 307 invalid 27B responses. With a post hoc plain-language menu all responses parsed. The 4B model completed 230/420 and 27B completed 314/420. Neither requested calibration. Terminal success can occur even when a different motion is chosen, especially on the guided drawer. The verifier compares proposals with the full deterministic answer. Its fallback guarantees the same plan as calibrated rules. With a per-stream cache the named hybrid would consult 27B 36 times (8.6%) and still need deterministic fallback on 30 of those. The high verified score cannot be credited to model reasoning.

## Stress test and independent validation

After the main comparison, we froze the existing controllers and tested 210 fresh scenes on the fourth gripper. The 90 grasp scenes were also repeated under three changes. The friction coefficient here is at the **pads**, separate from floor friction. We added slip feedback after seeing the failures.

| Pad friction | Mass multiplier | Firm / 90 | Weigh / 90 | Slip feedback / 90 | Fixed maximum / 90 |
|---|---:|---:|---:|---:|---:|
| 1.25 | 1.0 | 90 | 90 | 90 | 90 |
| 1.25 | 1.5 | 90 | 90 | 90 | 90 |
| 0.45 | 1.0 | 68 | 0 | 90 | 90 |
| 0.45 | 1.5 | 60 | 0 | 90 | 90 |

Weight alone could not predict the required grip when the pads became slippery. The new rule tightens the gripper when the object drops more than 0.9 mm relative to the hand. **On 180 further unseen grasp scenes** with pad friction sampled from 0.33–0.75 and mass scaled by 1–1.5, a fixed firm grip passed 138. Maximum closure and slip feedback each passed 180. With 0.5 mm sensor noise and 60 ms extra delay together, feedback still passed 180 and averaged 39.2 N·s of contact-gated actuator effort versus 62.95 at maximum closure, a 37.7% reduction. Only the relative displacement signal was perturbed. The effort measure differs from the pad normal force calculation above. [Stress](stress.json) · [Slip response](reflex.json) · [New material validation](noise.json)

## Scope and next decision

The simulator used a seven-joint Panda with custom fingers, exact goal predicates and geometry, rigid blocks, simplified drawer and door mechanisms and fixed approach poses. Every method had scripted low-level motion. The three source rigs and recipient are parameter variants of the same arm. There was no real robot, image perception, free-form plan synthesis or cross-embodiment test. Results cover three main seeds. The 420 episodes include repeated task types and use two different grippers. The stress conditions reuse matched objects and should be reported separately.

The next useful test is whether a teacher can add a missing rule on fresh mechanisms when the correct edit is absent from the menu. Compare with deterministic search under equal retry and probe budgets. Keep the slip controller local, enforce a force limit and evaluate fragile objects before drawing hardware conclusions.
