# V7 · Environmental and procedural formalization

On held-out expressions, the V6.1 compiled controller scored **16.4%**, environmental formalization scored **17.8%**, and environmental plus procedural formalization scored **15.8%**. On the frozen midpoint-to-weighted edit, the two V7 controllers scored **0.0%** and **0.0%**.

## Frozen performance

| Controller | Parameters | Familiar | Held-out expressions | Structural edit | Numerical edit | Feasible axis swap | Dependency swap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V6 compiled | 261,170 | 94.8% | 16.9% | 0.0% | 72.2% | 75.0% | 58.3% |
| V6.1 scaled numerical | 1,019,954 | 93.9% | 10.3% | 0.0% | 68.1% | 56.9% | 55.6% |
| V6.1 scaled compiled | 487,394 | 95.5% | 16.4% | 0.0% | 62.5% | 41.7% | 63.9% |
| V7 environmental | 491,354 | 95.5% | 17.8% | 0.0% | 70.8% | 40.3% | 58.3% |
| V7 environmental + procedural | 491,354 | 93.9% | 15.8% | 0.0% | 65.3% | 38.9% | 54.2% |
| Contact-aware classical | 0 | 97.4% | 87.5% | 100.0% | 70.8% | 100.0% | 66.7% |

Each neural entry averages the same three independent seeds. All entries use the 744 original V6 episodes. Every phase must satisfy its mandatory clauses on at least seven of its last eight observations, with persistent safety failures.

| Paired comparison | Familiar | Held-out expressions | Structural edit |
| --- | ---: | ---: | ---: |
| V7 environmental minus V6.1 scaled compiled | +0.0 pp (95% CI -2.5 to +2.4) | +1.4 pp (95% CI -2.2 to +5.3) | +0.0 pp (95% CI +0.0 to +0.0) |
| V7 environmental + procedural minus V7 environmental | -0.9 pp (95% CI -2.5 to +0.9) | -1.9 pp (95% CI -7.5 to +2.5) | +0.0 pp (95% CI +0.0 to +0.0) |
| V7 environmental + procedural minus V6.1 scaled compiled | -0.9 pp (95% CI -3.4 to +1.8) | -0.6 pp (95% CI -4.7 to +3.3) | +0.0 pp (95% CI +0.0 to +0.0) |
| V7 environmental + procedural minus Contact-aware classical | -2.0 pp (95% CI -3.8 to -0.3) | -71.7 pp (95% CI -80.0 to -62.5) | -100.0 pp (95% CI -100.0 to -100.0) |

The intervals use the original paired bootstrap over training seeds and physical scene clusters. An interval can collapse when all matched outcomes are equal in the observed fixture.

| Controller | Midpoint | Weighted position | Formation | Alignment | Conditional | Edited phase alone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V6.1 scaled compiled | 0.0% | 0.0% | 4.2% | 77.8% | 0.0% | 0.0% |
| V7 environmental | 0.0% | 0.0% | 0.0% | 88.9% | 0.0% | 0.0% |
| V7 environmental + procedural | 0.0% | 0.0% | 0.0% | 79.2% | 0.0% | 0.0% |
| Contact-aware classical | 100.0% | 100.0% | 66.7% | 95.8% | 75.0% | 100.0% |

## Where manipulation breaks down

This small replay subset covers midpoint, weighted position, formation and both halves of the structural edit. A phase can contact a relevant object without moving it along the objective. The table uses actual simulator contact events for diagnosis and local objective gradients for judging motion. These labels describe observable behavior.

| Controller | Phase observations | Aligned approach | Target contact | Productive contact | Sustained pushing | First contact incidental |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V6.1 scaled compiled | 90 | 60.0% | 60.0% | 20.0% | 6.7% | 0.0% |
| V7 environmental | 90 | 70.0% | 17.8% | 3.3% | 0.0% | 0.0% |
| V7 environmental + procedural | 90 | 66.7% | 6.7% | 0.0% | 0.0% | 0.0% |
| Contact-aware classical | 30 | 100.0% | 100.0% | 100.0% | 56.7% | 0.0% |

## Inference interventions

Thirty preselected episodes for seed 1741. Masked inputs are zeroed. Corruption flips specified directional fields and perturbs clearances. Incorrect association rotates which movable body supplies radius and span to the new evaluator. The existing V6 observations, rollout, scorer and fixed-axis enforcement are preserved. For J, masking environmental outputs retains the intact procedural outputs, so the test isolates the direct environmental channels. These comparisons measure sensitivity to inference-time interventions. Same-state command changes use the same observed history and are measured before fixed-axis enforcement.

| Controller | Intervention | Correct success | Intervened success | Same-state action MAE |
| --- | --- | ---: | ---: | ---: |
| V7 environmental | environment mask | 40.0% | 3.3% | 0.137 |
| V7 environmental | environment corrupt | 40.0% | 6.7% | 0.164 |
| V7 environmental | wrong geometry | 40.0% | 40.0% | 0.009 |
| V7 environmental + procedural | environment mask | 26.7% | 0.0% | 0.151 |
| V7 environmental + procedural | environment corrupt | 26.7% | 10.0% | 0.256 |
| V7 environmental + procedural | wrong geometry | 26.7% | 23.3% | 0.011 |
| V7 environmental + procedural | procedure mask | 26.7% | 26.7% | 0.073 |

## Physical robustness and control latency

| Controller | Unfamiliar dynamics | Impulses | Observation noise | Motor error | Extrapolated target | Median control time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V6.1 scaled compiled | 90.3% | 70.8% | 94.4% | 88.9% | 90.3% | 0.501 |
| V7 environmental | 91.7% | 79.2% | 97.2% | 88.9% | 98.6% | 0.654 |
| V7 environmental + procedural | 90.3% | 68.1% | 93.1% | 93.1% | 97.2% | 0.718 |
| Contact-aware classical | 91.7% | 79.2% | 100.0% | 87.5% | 91.7% | — |

Control timing is the mean of the three batch-one CPU medians. It covers observation history, deterministic execution, neural inference and the enforced action. It uses the existing familiar placement fixture and a warm cache. The simulated control period is 80 ms.

## Research conclusions

1. **Missing physical knowledge.** The original interface supplied poses, shape, goals and sensitivities. The new fields make oriented surface gaps and normals, direction-dependent approach, projected motion, and per-object clearance explicit.
2. **Environmental formalization.** The paired change in held-out success from V6.1 is +1.4 pp (95% CI -2.2 to +5.3).
3. **Additional procedural knowledge.** Adding the preconditions and phase relations changes held-out success by -1.9 pp (95% CI -7.5 to +2.5).
4. **Frozen edits.** On midpoint-to-weighted edits, environmental and procedural variants achieved 0.0% and 0.0%. Their edited-phase-only success was 0.0% and 0.0%.
5. **Use of formal inputs.** The seed-1741 interventions above show which input changes alter the frozen controller’s rollout success. They apply to a small sample and can produce inputs outside the training distribution.
6. **Capacity and data.** Both new designs keep width 132 and use the same 5,162 trajectories and 536,848 transitions. They add 3,960 input-projection weights to V6.1 and match each other at 491,354 parameters.
7. **Language.** The existing behavior language already distinguishes the frozen expressions. The physical extension adds typed observable relations and a finite phase rule library. The experiment leaves the value of richer language constructs open.
8. **Remaining failures.** The scene-matched audit distinguishes approach, contact and productive movement. The unchanged replay cannot identify a causal effect of data diversity. The midpoint and weighted-position compiler check found distinct evaluated records and sensitivities on all 24 tested states.
9. **Classical reference.** Its held-out result was 87.5% and its frozen edit result was 100.0%. It explicitly ranks objects, constructs an approach waypoint and switches to a push. Those expert decisions are absent from the learned inputs.
10. **Neural execution.** The action head learns continuous commands from the original cloning target. The frozen V7 evaluations used zero candidate-planning steps. V7 supplies measurements and predicates while the existing executor enforces exact fixed-axis commands.

Both learned variants fell below the original 70% held-out competency threshold for a parameter-efficiency claim.

Six fits ran serially on one H200 for **14.0 GPU-minutes** in job 585511. Each fit stopped after 10,000 optimizer updates. This study launched no follow-on fits.

![Training and validation curves across the three seeds](plots/learning-curves.png)

## Artifacts

- [Classical controller audit](classical_controller_audit.md), [pre-training failure analysis](neural_failure_analysis.md), [information access](information_access_audit.md), and [compiler verification](compiler_verification.json)
- [Environmental library](environmental_formalization_spec.md), [procedural library](procedural_formalization_spec.md), and [interface comparison](semantic_interface_comparison.md)
- [Per seed](per_seed.csv), [paired effects](paired_differences.csv), [full episode ledger](physical_metrics.csv), [physical robustness](physics_robustness.csv), [stage diagnostics](failure_stages.csv), and [causal diagnostics](causal_effects.csv)
- [Training metrics](training_metrics.csv), [latency](inference_latency.csv), [compute](compute_accounting.csv), [frozen checkpoints](checkpoint_manifest.json), and [reproduction](reproduce.md)
- [v61 versus environmental](media/v61-versus-environmental.mp4), [environmental versus procedural](media/environmental-versus-procedural.mp4), [frozen midpoint to weighted edit](media/frozen-midpoint-to-weighted-edit.mp4), [approach and contact](media/approach-and-contact.mp4)
- [Verified offline W&B archive](wandb/offline.tar.gz)
