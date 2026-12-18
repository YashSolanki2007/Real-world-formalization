# V29 · Can a robot stop asking its teacher?

**Yes for repeated effects in this simulator. Transfer to unfamiliar combinations depends on what the library can express.** The original program-writing approach failed. A follow-up that let the models choose among evaluated laws reached 99.3% success using a 0.5B local model and 24 routed 27B teacher calls across 1,500 episodes. A deterministic selector given exactly the same choices and errors reached 99.9% with no language model.

![Acquisition curves](learning.png)

The results support reusing executable equations and updating their parameters. They do not establish that an LM is needed to select from a known equation family, that the robot can discover arbitrary new physics, or that a single intervention will be enough in the field.

## Experimental record

I ran 27,800 counterfactual prompt completions on UW Hyak Tillicum H200s, then replayed decisions and scored simulated trajectories locally. This count includes comparisons, unused responses and text-memory translations. A **routed call** is one the policy actually consumed in replay. Only the separate local pilot queried models sequentially on demand. No external inference API was used.

- The original comparison used frozen Qwen2.5-Instruct 3B and 7B. Additional local sizes were 0.5B and 1.5B. The larger open-weight teacher was Hyak's Qwen3.8-27B with thinking disabled. The 27B run changes model generation and inference stack, so it does not isolate parameter count.
- Each of three seeds (17, 29, 43) ran 500 episodes, starting with an empty library. Every block of ten contains each effect once in random order. Parameters and initial states change. This deliberately high recurrence favors reuse.
- The task is simulated velocity tracking. The fixed V28 neural controller supplies the nominal action. The runtime adds fitted loads, or solves for an impulse in the collision case. It executes one second at 40 Hz or one impact. Passing requires mean absolute velocity error below 0.24 over the last 20 ticks, or 0.15 for impact. These are task thresholds, not physical safety guarantees.
- The ten effects were sliding resistance, incline, viscous damping, quadratic drag, linear and cubic springs, breakaway resistance, collision loss, coupling and a pendulum-like sine torque. These are reduced systems on a shared carriage, joint or impulse interface. The underlying carriage already has nominal spring and damping terms. The learned program explains the additional load.
- Each case makes **24 separate calibration probes** available. The model sees ten measurements and a brief apparatus description. The verifier fits nonnegative scales on twelve probes and checks two separate groups of six. It requires RMSE at most 0.14 in the output unit on all three groups, and coefficients strictly between 0 and 25. Noise has standard deviation 0.035. This is probe-assisted adaptation. The probes are independent simulator fixtures, including direct threshold measurements for the latch. One stream of 1,500 episodes budgets 36,000 probe records.
- The executable language is deliberately restricted to sums of at most three terms from 80 normalized primitives, including signed powers, two sines and a normal-force factor. Compiled terms are stored separately by output unit. Primitive definitions, sensor binding and the correction algorithm are supplied by us. The models do not write arbitrary code.
- The runtime checks stored terms first, then requests one local proposal and, on rejection, one teacher proposal. A failed proposal falls back to the motor. Successful, unclipped local or teacher programs can enter memory after execution. This is a calibration-triggered intervention before the scored rollout. There is no mid-trajectory rescue or second physical attempt. There are no neural weight updates.
- After acquisition, the teacher and library writes are disabled for all deployable systems. The always-teacher reference is reported separately. Held-out tests include 360 two- or three-effect mixtures, 180 repeats with new parameters and 120 powers (1.7 and 2.4) absent from acquisition but available in the grammar. Tests reuse the same frozen library independently.

[Protocol](protocol.json) · [Run and reproduction notes](../../v29/README.md) · [All counts by seed](counts.csv) · [Paired wins and losses](paired.csv) · [Mixture breakdown](composition.csv)

## Original experiment and follow-ups

| Strategy with local 3B | Stream passed / 1,500 | Teacher calls | Single effects / 180 | New mixtures / 360 |
|---|---:|---:|---:|---:|
| Frozen motor | 331 | 0 | 40 | 4 |
| Write expressions, 7B teacher | 496 | 1,317 | 63 | 4 |
| Write expressions, 27B teacher | 1,169 | 487 | 140 | 144 |
| Choose fitted laws, 7B teacher | 1,480 | 6 | 180 | 214 |
| Choose fitted laws, 27B teacher | 1,489 | 6 | 180 | 216 |
| Choose fitted laws, no teacher | 1,477 | 0 | 180 | 214 |
| Numerical minimum among the same six choices + memory | 1,499 | 0 | 180 | 221 |
| Greedy numerical search of all 80 primitives | 1,486 | 0 | 180 | 92 |
| Correct plant loads supplied | 1,500 | 0 | 180 | 360 |

**Why the first approach failed.** Only 3 of the 2,322 local 3B free responses parsed under the exact grammar, and none passed the full fit checks on the acquisition stream. The prompt contained a D2 example. Both 3B and 7B often copied or recombined it. The 27B teacher returned 1,499 syntactically valid expressions in 1,500 opportunities, but the admitted terms still missed several mechanisms. Under this prompt, the 27B system's calls fell from 126 to 90 per 300 episodes in the first and last windows. It repeatedly needed help on effects for which it never acquired an adequate rule.

**Exploratory change after inspecting the syntax failures.** I fitted single-term candidates on the first ten measurements, showed the six best distinct feature vectors in random order with their fit errors, and requested a letter. This changed both the output format and the information supplied. The selection task only permits one new term at a time. Composition uses an independent numerical search over acquired terms. A memoryless single-choice model cannot output a complete multi-term mixture in one call.

| Local Qwen | No teacher, with library | 7B + library | 27B + library | 27B calls with library | 27B calls without library |
|---|---:|---:|---:|---:|---:|
| 0.5B | 1,361 | 1,483 | 1,490 | 24 | 1,143 |
| 1.5B | 1,390 | 1,487 | 1,494 | 23 | 1,073 |
| 3B | 1,477 | 1,480 | 1,489 | 6 | 172 |

The 0.5B + 27B library solved 129 additional matched cases over the 0.5B library alone and lost none. It used 22 of its 24 calls within the first ten episodes of the three runs combined. The remaining episodes still require state measurements, calibration and numerical computation. The first and last 100-episode windows used 23 and 1 calls respectively. Across the three seeds, successes were 500, 491 and 499. The small differences between the larger systems depend on only three acquisition histories. No statistical superiority is claimed.

For the 3B and 7B pairing, the teacher receives the local draft's validation result. The 27B writing teacher receives the same diagnostic. In the 27B choice comparison and smaller-local-size choice runs the teacher sees the same options as the local model, independently of its draft. All teacher responses are gated by the same verifier.

## What should persist?

The following comparison uses the 3B selector with 27B assistance. Branches A–M have the same episode schedule. The always-teacher reference C remains connected during its mixture comparison.

| Branch | Stream passed | Teacher calls | New mixtures passed |
|---|---:|---:|---:|
| A · Nominal motor | 331 | 0 | 4 |
| B · Local single choice | 1,333 | 0 | 4 |
| C · Always use teacher single choice | 1,482 | 1,500 | 4 |
| D · Fixed linear velocity and displacement terms | 557 | 0 | 48 |
| E · Escalate without memory | 1,458 | 172 | 4 |
| F · Replay the first successful action for that apparatus | 205 | 4 | 4 |
| G · Retrieve English descriptions and translate back to terms | 1,417 | 88 | 81 |
| H · Replay a complete correction with original coefficients | 1,445 | 142 | 4 |
| I · Compose terms while retaining their first coefficients | 1,437 | 145 | 5 |
| J · Compose terms and refit coefficients | 1,489 | 6 | 216 |
| K · Acquire and refit with the local model alone | 1,477 | 0 | 214 |
| L · Greedy positive sparse fit over full dictionary | 1,486 | 0 | 92 |
| M · Supplied true dynamics | 1,500 | 0 | 360 |

F holds the stored command for the entire rollout. Its low call count comes at the cost of many failures. G uses a template rendering and a 3B reverse translation, cached once per term. Just 48/80 reverse translations parsed. Its performance conflates memory format and translation quality. D and L run numerically without model calls.

For J, disabling every LM after acquisition while keeping the same numerical fitting yielded the same 216/360 mixtures. A separate **no-new-probe** branch used the apparatus names to bind the last successful single-effect programs. It passed 272/360 mixtures and 153/180 retention cases. That branch receives a stronger structural hint than greedy retrieval. The difference shows how often the conservative verification and search procedure rejects useful combinations.

## Why mixtures failed

![Transfer comparison](transfer.png)

For the 3B + 7B selection library, replacing greedy composition with a joint search of up to three stored terms improved the same 360 tests from 214 to 278. Of the 82 remaining failures, 81 involved friction on an incline. The training friction trials were flat, so both candidate laws made exactly the same predictions.

- The flat law used the sign of velocity multiplied by a coefficient.
- The general law also multiplies by the cosine of slope, accounting for normal load.

The shortlist deduplicated identical probe predictions, keeping the simpler term on flat trials. Once the plane tilts, reusing that term can fail the verifier. This exposes a limitation of the data and candidate construction. More repetitions on flat surfaces cannot distinguish these laws.

### Repair and independent retest

After inspecting that pattern, I let the 3B + 7B library see up to 24 additional mixed calibration episodes per seed. On a rejected fit, the selected method proposed additions. A new term was admitted only after a checked fit and successful unclipped execution. I froze the resulting libraries and scored 360 additional states with new parameters and probes. These are fresh draws from the same eight mixture families, no longer entirely new families.

| Repair method | Requests or searches | Passed / 360 |
|---|---:|---:|
| No change | 0 | 278 |
| 3B selects an addition | 16 | 304 |
| 7B selects an addition | 11 | 331 |
| 27B selects an addition | 16 | 304 |
| 27B writes an expression | 19 | 278 |
| Numerical expansion from 80 terms | 4 | 359 |
| All 80 terms available from the beginning | 0 expansions | 359 |

The search counted four expansions attempted across three runs. Each run acquired the slope-aware friction term. One also acquired a sine term. The full dictionary already includes the actual terms by construction. The result measures identification within that dictionary. The models did not discover a previously unrepresented law. [Repair history and test rows](repair.json) · [Same-shortlist numerical control](numeric.json)

## Live local pilot

Separately, I ran 50 sequential simulations on the Mac using locally installed Qwen3 4B and 8B via Ollama. These are the last 50 cases of the seed-29 stream, starting with empty memory. They are a protocol check, not independent replication. The teacher ran only after local rejection. I disabled both models for 24 additional compound tests using joint subset search.

| Format | Local requests | Actual teacher requests | Stream passed | Both models disabled |
|---|---:|---:|---:|---:|
| Short free reply | 12 | 12 | 48/50 | 18/24 |
| Constrained choice | 10 | 5 | 50/50 | 18/24 |

The initial local model used its four-token cap on prose in every request. With an enumerated output and an eight-token cap, five local and five teacher choices built the library. The remaining 40 episodes used neither model. The constrained run spent about 36 seconds in actual language-model requests, including loading. The simulation paused for each decision. This is not real-time motor control. [Local pilot](live.json) · [Constrained pilot](live-enum.json)

## Faults and transfer checks

For the 3B + 7B choice library, I injected a sign reversal, a 55% coefficient reduction or a missing term in 90 matched single-effect deployments. Corrupted programs passed 28/90. Independent calibration detected all 90 and restoring the last validated expressions with refitting passed 90/90. The clean library was available for rollback. This did not test recovery after permanent deletion or demonstrate detection of arbitrary corruption.

A [separate calibration check](guards.json) detected all 63 exponent changes on applicable power terms. Restricting the first term to positive outputs changed predictions in 81 of 90 cases. The monitor flagged precisely those 81. The remaining nine cases used a nonnegative collision input, so the rule edit had no observable effect.

The bridge checks use a separate V28 two-link arm motor and a one-dimensional simulated pusher making unilateral contact with a moving object. I supplied a speed-to-joint or speed-to-contact binding and refitted each coefficient on 24 measurements. Only the functional form transferred.

| Shift | Frozen motor | 3B + 7B choice library | 3B + 27B writing library | True dynamics reference |
|---|---:|---:|---:|---:|
| Arm joint damping | 15/60 | 60/60 | 60/60 | 60/60 |
| Arm payload | 8/60 | 8/60 | 8/60 | 60/60 |
| Pushing against drag | 21/60 | 60/60 | 60/60 | 60/60 |

Payload changes both inertia and gravity torque. The speed-only adapter rejected its fits on all 60 payload trials. These reduced tests do not establish full mobile manipulation, autonomous sensor binding or Go1 transfer. [Bridge results](bridge.json)

## Decision

The original program-writing experiment missed the intervention and transfer goals. In the selection study, memory and estimation cleared the teacher-call and retention targets. The 3B + 27B mixture result was 60.0%, short of the 85% target. One training episode in this variant required actuator clipping. No command exceeded the runtime bound. The study did not measure hardware safety. Full-course Go1 testing remains gated.

I would give numerical search the first attempt whenever the candidate family is tractable. The most informative next experiment would omit the correct law from the dictionary entirely, require a teacher to extend it, and test whether a targeted measurement can distinguish that extension from an equally accurate alternative on the original data.

[Learning curves](learning.png) · [Transfer chart](transfer.png) · [Job receipts](jobs.txt) · [40 passing tests](tests.txt) · [Acquired rules and seed-level results](choice-large-3B-summary.json) · [Original 3B/7B results](open-3B-summary.json)
