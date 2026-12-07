# Formal strategy–conditioned neural world models

Slurm jobs 573823, 573867, 573896, 573904 used one NVIDIA H200 at a time. The complete protocol took 16.6 minutes, including data preparation, profiling, training, and evaluation. Model seeds were 1741, 2647, 3571.

## Main results

Greedy evaluation executed the neural policy in the true environment with completion and constraints audited by the verifier. Percentages are means ± seed standard deviation in percentage points. Each seed used the same 126 initial layouts per split. Success requires goal completion and strategy compliance.

| Variant | IID | Layout OOD | Composition | Longer | 10×10 |
| --- | --- | --- | --- | --- | --- |
| A Compact goal | 39.7% ± 1.4 pp | 30.4% ± 3.0 pp | 21.7% ± 1.2 pp | 6.9% ± 1.7 pp | 12.4% ± 0.5 pp |
| B Natural language | 38.4% ± 2.4 pp | 32.0% ± 2.0 pp | 13.0% ± 2.6 pp | 7.7% ± 0.5 pp | 10.1% ± 0.9 pp |
| C Formal | 36.2% ± 2.3 pp | 30.2% ± 1.4 pp | 18.0% ± 1.7 pp | 6.6% ± 1.7 pp | 11.6% ± 0.9 pp |
| D Formal + action KL | 37.6% ± 1.7 pp | 33.1% ± 3.3 pp | 19.6% ± 1.7 pp | 8.2% ± 0.9 pp | 11.4% ± 0.5 pp |
| E Formal + abstract KL | 36.0% ± 1.2 pp | 32.0% ± 2.0 pp | 18.3% ± 1.4 pp | 6.6% ± 2.0 pp | 11.1% ± 0.0 pp |
| Symbolic planner | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

| Variant | IID goal | IID compliance | Hard violations | Ordered tasks respected | Mean steps | Expert length ÷ policy length on successes |
| --- | --- | --- | --- | --- | --- | --- |
| A | 47.9% | 39.7% | 60.3% | 75.6% | 69.10 | 1.07 |
| B | 47.1% | 38.9% | 61.1% | 97.8% | 69.92 | 1.05 |
| C | 43.1% | 36.2% | 63.8% | 80.0% | 73.47 | 1.07 |
| D | 45.0% | 37.6% | 62.4% | 77.8% | 71.62 | 1.05 |
| E | 42.6% | 36.5% | 63.5% | 73.3% | 73.66 | 1.06 |

Expert efficiency uses the randomized demonstration length, so a shorter successful policy path can exceed 1.

## Research questions

Matched differences below use the same training seed, data, test layouts, and optimizer budget. Three seeds support a preliminary comparison and leave substantial uncertainty for small effects.

- **Formal conditioning versus compact goal prediction.** iid -3.4 pp (per seed -4.0 pp, -6.3 pp, +0.0 pp), composition -3.7 pp (per seed -4.0 pp, -4.0 pp, -3.2 pp).

- **Formal versus equivalent natural language.** iid -2.1 pp (per seed -4.0 pp, -5.6 pp, +3.2 pp), composition +5.0 pp (per seed +1.6 pp, +5.6 pp, +7.9 pp).

- **Action KL versus formal conditioning alone.** iid +1.3 pp (per seed +4.0 pp, +0.8 pp, -0.8 pp), composition +1.6 pp (per seed +4.0 pp, +1.6 pp, -0.8 pp).

- **Abstract KL versus action KL.** iid -1.6 pp (per seed -4.0 pp, +0.0 pp, -0.8 pp), composition -1.3 pp (per seed -4.0 pp, -0.8 pp, +0.8 pp).

- **Abstract KL and diversity.** E yielded 2.37 distinct successful paths per layout versus 2.11 for D. The uniqueness fraction among successful rollouts was 94.8% for E and 94.7% for D. Conditional action entropy was 0.436 nats for E and 0.452 for D. Assess path freedom using the conditional measures alongside success yield.

- **Frozen editing.** Model D succeeded after 17.5% of edits. The appropriate-change rate was 8.1% across the seven edit types. The stricter appropriate-change metric requires successful execution after editing, a changed action sequence, and failure of the original execution under the revised strategy.

- **Causal use of prompts.** Blank, shuffled, contradictory, and single-parameter interventions compare the same neural models under sequenced prompt changes. The equivalent-rendering control measures sensitivity to surface form.

- **Planner distillation.** All variants learned from BFS demonstrations. KL variants additionally received the reference computed with exact traversability distances. Raw-policy differences on unseen layouts and combinations measure transfer with this common teacher. An independent source of demonstrations would help isolate dependence on the teacher.

- **Inference guidance.** The primary results and editing experiments used only learned action logits. The separate score-guided evaluation below reports the additional performance of the symbolic scoring rule at inference.

## Paired strategy edits with frozen weights

Each seed used 24 pairs per edit, with identical initial states, matched random numbers, and the same rollout cap. The natural-language and compact controls received equivalent edits. There were zero additional training samples, gradient updates, or test-time optimization. Compliance measures invariants and quantity overshoot. Edited success also requires exact target completion.

| Variant | Original success | Edited success | Edited compliance | Unchanged invariants | Appropriate change | Any action-sequence change |
| --- | --- | --- | --- | --- | --- | --- |
| A | 30.6% | 17.9% | 17.9% | 25.0% | 9.3% | 80.4% |
| B | 32.1% | 14.9% | 14.9% | 21.4% | 6.5% | 84.1% |
| C | 30.4% | 15.5% | 15.5% | 21.8% | 6.9% | 76.2% |
| D | 32.3% | 17.5% | 17.5% | 23.4% | 8.1% | 75.0% |
| E | 32.5% | 16.5% | 16.5% | 23.0% | 8.3% | 76.0% |

Each cell below gives edited success / appropriate change.

| Edit | A | B | C | D | E |
| --- | --- | --- | --- | --- | --- |
| target_and_avoid | 20.8% / 20.8% | 13.9% / 13.9% | 13.9% / 13.9% | 16.7% / 16.7% | 20.8% / 20.8% |
| quantity | 29.2% / 29.2% | 20.8% / 20.8% | 22.2% / 22.2% | 26.4% / 26.4% | 29.2% / 29.2% |
| order | 5.6% / 2.8% | 2.8% / 1.4% | 4.2% / 0.0% | 2.8% / 0.0% | 1.4% / 0.0% |
| restricted | 5.6% / 2.8% | 11.1% / 4.2% | 6.9% / 2.8% | 9.7% / 4.2% | 1.4% / 1.4% |
| preference | 25.0% / 2.8% | 23.6% / 2.8% | 22.2% / 2.8% | 25.0% / 5.6% | 20.8% / 1.4% |
| selection | 34.7% / 4.2% | 29.2% / 1.4% | 37.5% / 5.6% | 38.9% / 2.8% | 36.1% / 2.8% |
| add_avoidance | 4.2% / 2.8% | 2.8% / 1.4% | 1.4% / 1.4% | 2.8% / 1.4% | 5.6% / 2.8% |

The following sensitivity matrix shows Model D after minus before. Deposits and steps are changes in their raw units.

| Edit | Success | Compliance | Restricted entered | Red deposits | Green deposits | Blue deposits | Steps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| target_and_avoid | -19.4 pp | -19.4 pp | +11.1 pp | -2.61 | 2.64 | -0.01 | 11.54 |
| quantity | -47.2 pp | -47.2 pp | +31.9 pp | 1.96 | 0.00 | 0.00 | 37.76 |
| order | -2.8 pp | -2.8 pp | +0.0 pp | 0.01 | 0.00 | -0.01 | -0.74 |
| restricted | -6.9 pp | -6.9 pp | -2.8 pp | 0.04 | -0.03 | 0.04 | 9.50 |
| preference | -2.8 pp | -2.8 pp | +4.2 pp | -0.01 | 0.03 | 0.01 | 3.58 |
| selection | -23.6 pp | -23.6 pp | -1.4 pp | 0.00 | 0.00 | -0.01 | 1.94 |
| add_avoidance | -1.4 pp | -1.4 pp | +4.2 pp | -0.06 | 0.00 | 0.01 | 1.76 |

Removing a distance preference can leave both trajectories valid. Its appropriate-change rate should be read alongside the step and path metrics. The JSONL contains paired intervention statistics, invariant and unchanged-goal retention, and model-specific metric changes for all edits.

## Causal and guided evaluations

The causal success deltas use the original strategy as the verifier target. The contradictory-prompt column next measures success against the substituted strategy.

| Variant | Blank Δ | Shuffle Δ | Contradict Δ | Contradict supplied | One field Δ | Remove invariant Δ | Equivalent wording Δ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | -38.9 pp | -39.2 pp | -39.4 pp | 0.0% | -3.2 pp | -16.1 pp | +0.0 pp |
| B | -38.4 pp | -38.4 pp | -38.4 pp | 1.1% | -2.6 pp | -4.0 pp | -2.9 pp |
| C | -36.2 pp | -36.2 pp | -36.2 pp | 0.0% | -0.3 pp | -1.6 pp | +0.0 pp |
| D | -37.6 pp | -37.3 pp | -37.3 pp | 0.0% | -0.5 pp | +1.1 pp | -0.5 pp |
| E | -36.0 pp | -36.0 pp | -36.0 pp | 0.3% | +1.3 pp | -2.1 pp | +0.3 pp |

| Model D | IID | Composition |
| --- | --- | --- |
| Learned policy | 37.6% ± 1.7 pp | 19.6% ± 1.7 pp |
| Score-guided | 93.9% ± 1.8 pp | 90.2% ± 3.8 pp |

## Dynamics and rollout diversity

Teacher-forced NLL is the summed per-step NLL over the stochastic heads. Exact state requires all 100 padded grid cells, agent position, held color, and three deposit counts to match. The impossible-transition rate checks whether any primitive action can yield the greedy decoded prediction from the same true state. Action consistency checks the actual action selected by the neural policy. Recursive decoding conditions on recorded expert actions and feeds its own predicted observations back into the model.

| Variant | Action acc. | Exact state | Cell acc. | State NLL | Impossible | Consistent | H1 exact | H5 exact | H10 exact | H20 exact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 75.1% | 98.1% | 100.0% | 0.41 | 4.8% | 95.2% | 98.9% | 88.8% | 78.9% | 69.5% |
| B | 75.9% | 97.9% | 100.0% | 0.46 | 4.9% | 95.1% | 99.7% | 89.9% | 77.8% | 66.7% |
| C | 74.5% | 98.5% | 100.0% | 0.45 | 4.8% | 95.2% | 100.0% | 90.1% | 82.5% | 68.7% |
| D | 74.6% | 98.3% | 100.0% | 0.48 | 4.7% | 95.3% | 100.0% | 88.3% | 80.8% | 67.1% |
| E | 74.3% | 98.3% | 100.0% | 0.49 | 4.5% | 95.5% | 99.5% | 88.8% | 81.1% | 69.5% |

Entropy and invalid mass are measured on the IID teacher-state sample. Distinct successes count unique action sequences across eight stochastic rollouts per layout. Success yield and uniqueness separate improved success from a change in diversity conditional on success.

| Variant | Action H | Abstract H | Action H given abstract | Reverse KL | Invalid mass | Sampled success | Distinct successes / layout | Unique fraction among successes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0.567 | 0.142 | 0.425 | 0.707 | 5.0% | 33.3% | 2.48 | 94.7% |
| B | 0.569 | 0.138 | 0.431 | 0.701 | 5.0% | 33.3% | 2.44 | 95.2% |
| C | 0.572 | 0.142 | 0.430 | 0.715 | 5.3% | 31.7% | 2.31 | 94.2% |
| D | 0.592 | 0.141 | 0.452 | 0.684 | 4.9% | 28.7% | 2.11 | 94.7% |
| E | 0.573 | 0.137 | 0.436 | 0.697 | 4.8% | 32.4% | 2.37 | 94.8% |

## KL pilot and sample efficiency

Pilot settings share an optimizer budget. Selection maximized validation rollout success, then compliance, then teacher action accuracy. The primary protocol kept β = 0.1 prespecified.

| β | Direction | Validation success | Validation compliance | Action accuracy | Action reverse KL |
| --- | --- | --- | --- | --- | --- |
| 0 | reverse | 0.0% | 0.0% | 55.8% | 0.961 |
| 0.01 | reverse | 0.0% | 0.0% | 55.7% | 0.958 |
| 0.1 | reverse | 0.0% | 0.0% | 55.9% | 0.932 |
| 0.5 | reverse | 0.0% | 0.0% | 56.7% | 0.687 |
| 1 | reverse | 0.0% | 9.5% | 56.7% | 0.494 |
| 0.1 | forward | 0.0% | 0.0% | 56.0% | 0.870 |

Selected nonzero reverse-KL coefficient was **1**.

Its matched full-budget seed had 45.2% IID and 25.4% compositional success.

Dataset fraction varies the number of available episodes at a fixed number of optimizer steps, using the first primary seed. Each cell gives IID / composition success.

| Training data | A | B | C | D |
| --- | --- | --- | --- | --- |
| 25% | 39.7% / 26.2% | 37.3% / 16.7% | 38.9% / 15.9% | 42.1% / 20.6% |
| 50% | 42.9% / 22.2% | 40.5% / 18.3% | 42.1% / 17.5% | 39.7% / 17.5% |
| 100% | 38.9% / 21.4% | 38.9% / 15.9% | 34.9% / 17.5% | 38.9% / 21.4% |

## Method

**Architecture.** Each variant had exactly 1,176,196 trainable parameters, 4 pre-normalized transformer encoder blocks, width 160, 5 heads, a 3×-width GELU feed-forward layer, 25 2×2 grid patch tokens, up to 56 strategy tokens, and one summary token. Inputs include categorical terrain, current and previous object grids, agent positions, carrying color, deposit counts, the initial agent location, and the previous action. Strategy embeddings use prefix conditioning. The shared policy head produces seven logits. Dynamics predicts categorical object colors per cell, agent location, carried color, and color counts after a supplied action. Static terrain is carried through unchanged by the state representation.

**Optimization.** BF16 autocast, AdamW, initial learning rate 3×10⁻⁴, weight decay 0.02, global ℓ₂ gradient clipping at 1.0, batch 256, and 2,400 primary steps. Warm-up and cosine decay were shared. Median primary training time was 28.7 seconds per run. Benchmark transitions/s by batch were 128 → 13,273, 256 → 26,064.

**Data.** 20,000 training layouts and 576,863 transitions were generated in RAM, plus 252 validation layouts. Independent streams and layout fingerprints prevent overlap. The expert chose feasible goals and varied shortest-path ties, eligible targets, and occasional detours. The IID split uses the training layout generator. Layout OOD uses extra walls on 8×8. Longer uses expert horizons of at least 56, and Larger uses 10×10. Composition holds back five whole strategy combinations. The task catalogs, data seeds, and split sizes are in the manifest.

**DSL.** A strategy is a semicolon-delimited set of clauses. TARGET lists colors. QUANTITY binds each target to a positive integer or ALL initial objects. PRECONDITION SUFFICIENT_TARGETS requires enough reachable objects. ORDER chains colors with BEFORE and requires all earlier quantities delivered before the next color is picked up. INVARIANT NOT PICK color, NOT ENTER RESTRICTED, and NOT COLLIDE are sticky trace obligations. SELECT NEAREST restricts eligibility to a tie set determined by BFS from the initial agent. PREFERENCE MINIMIZE_DISTANCE weights cost. POSTCONDITION EXACT_COUNTS checks target deposits.

**Losses.** Cross-entropy on the expert action plus equally weighted state loss, with the latter the mean of object-grid, agent, carry, and deposit-count losses. In the training state loss, rare object and changed grid/carry/count labels receive higher weights. D adds β KL(p∥q). E adds β KL(pᵤ∥qᵤ) after exact one-step marginalization by abstract successor equivalence. The forward pilot adds β KL(q∥p).

**Reference.** For each state, evaluate all seven transitions. The score is 2.4 per active deposit, +1.5 for picking an active target or −1.6 for other pickups, plus 0.68 times clipped BFS progress (0.18 without a distance preference), minus 5 for an invariant violation or quantity overshoot, minus 5 for an ordering violation, minus 3 for loss of reachability/quantity feasibility, minus 2 for ineffective pick/drop, and a small stay cost. BFS progress uses the shortest feasible next delivery distance and is clipped to [−2, 2]. The reference is 0.99 softmax(score / 1.0) + 0.01 / 7. The abstraction tracks deposits, prohibited deposits, violation events, active goals, target carrying and completion. Exact paths are excluded from the abstract grouping. Both distributions are summed over actions in each equivalence class. The experiment implemented one-step abstract KL only.

## Representative rollouts and artifacts

| Variant | Task | Layout seed | Outcome | Expert steps | Executed steps |
| --- | --- | --- | --- | --- | --- |
| C | near_RED | 6347498695133627993 | success | 13 | 11 |
| C | all_RED | 3773676079815501722 | collision, incomplete goal, strategy violation | 66 | 112 |
| D | near_RED | 6347498695133627993 | success | 13 | 11 |
| D | all_RED | 3773676079815501722 | collision, incomplete goal, strategy violation | 66 | 112 |
| E | near_RED | 6347498695133627993 | success | 13 | 11 |
| E | all_RED | 3773676079815501722 | collision, incomplete goal, strategy violation | 66 | 112 |

Logging backend was local JSONL. The configured W&B project is formal-strategy-world-models and the experiment group is tillicum-main. Local records are metrics-*.jsonl.gz, summary.jsonl.gz, manifest.json, traces.jsonl.gz, and symbolic.json. JSONL preserves the per-step loss components, gradient norms, performance telemetry, and per-run evaluation metrics from the original runs.

Retained checkpoints are primary-D-1741-full.pt.

The shared disk quota interrupted the training allocations. Restarts reused the same dataset and footprints and skipped every saved run. Training telemetry was compressed and sharded before the final restart.

Native offline W&B runs were replayed from the original telemetry after training. Refer to wandb-offline.verified.json for the archive parts and checksum. The W&B archive stayed offline.

## Limitations and next experiments

These are small synthetic tasks, three model seeds, one fixed dataset draw, and templated natural language. Layout rejection creates some task-dependent layout selection. The compact baseline receives factorized goal fields and is deliberately strong. Byte-identical paths include all primitive actions, including stays and detours. Distinct-success metrics are sensitive to success count. Joint decoding uses independent categorical argmax heads. Recursive rollout results provide the expert actions at each step.

A follow-up should sample additional data and model seeds, compare the same shortest-path shaping with a pure invariant-only PMF, track exact success uncertainty over paired environments, test diverse paraphrases and longer distinctive edit horizons, and evaluate a 3–5 step abstract objective before making claims about path flexibility in more complex environments.
