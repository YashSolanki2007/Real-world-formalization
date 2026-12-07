# V5.2 proof of concept · Active blueprint execution

Among the three-seed neural variants, executed final values led on new static expressions at **77.1%**. Populated graphs with sensitivities reached **55.6%** on that suite and **34.7%** on mid-episode equation changes. Raw graphs scored 5.8% and 0.0% on those same suites.

The study reused 12,000 V5 training trajectories and 1.44 million physical transitions, verified by replay and SHA-256. All neural policies use only generic behavior cloning unless explicitly labeled interleaved. The privileged feasibility reference confirmed 816 of 816 test episodes. The main rates below use the confirmed-feasible episodes. Slurm charged 0.631 H200-hours across the recorded allocations.

## Frozen closed-loop results

Episode success requires at least 95% exact mandatory satisfaction over the scored portion of every phase. V5 tolerances and settling windows were preserved. The new linear objectives use a 0.13 tolerance in their declared units. The nonlinear energy objective uses 0.16 and the balance inequality uses a 0.10 m/s separation limit.

| Controller | Parameters | Familiar | V5 topology | New expressions | Mid-episode structure | Axis swap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Numerical relations | 174,146 | 100.0% | 61.1% | 72.5% | 36.1% | 16.7% |
| Raw graph | 175,074 | 47.2% | 17.1% | 5.8% | 0.0% | 0.0% |
| Executed final values | 175,074 | 95.8% | 92.6% | 77.1% | 5.6% | 77.8% |
| Populated graph | 175,074 | 98.6% | 81.9% | 24.8% | 1.4% | 0.0% |
| Populated + sensitivities | 175,074 | 100.0% | 90.7% | 55.6% | 34.7% | 20.8% |
| Interleaved | 278,344 | 100.0% | 91.7% | 84.0% | 83.3% | 0.0% |
| Generic gradient feedback | 0 | 95.8% | 94.4% | 88.2% | 100.0% | 100.0% |
| V5 estimator | 0 | 95.8% | 94.4% | — | — | — |
| Privileged expert | 0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

The V5 topology suite uses T3, T4 and T7. The new-expression suite spans weighted sums, subtraction, energy, balance, conditional relations, and a dot product. Five of its six families introduce a strictly new objective tree. The remaining weighted sum changes the coefficients of a familiar tree.

| Paired comparison | V5 topology | New expressions | Mid-episode structure |
| --- | ---: | ---: | ---: |
| D minus B | +64.8 pp (95% interval +47.4 to +81.0) | +19.0 pp (95% interval -0.7 to +40.2) | +1.4 pp (95% interval +0.0 to +8.3) |
| D minus C | -10.6 pp (95% interval -24.5 to +0.5) | -52.3 pp (95% interval -74.3 to -25.7) | -4.2 pp (95% interval -15.3 to +2.8) |
| E minus D | +8.8 pp (95% interval -1.4 to +19.0) | +30.8 pp (95% interval +11.1 to +53.5) | +33.3 pp (95% interval +0.0 to +75.0) |
| E minus C | -1.9 pp (95% interval -12.5 to +8.3) | -21.5 pp (95% interval -62.5 to +6.0) | +29.2 pp (95% interval -4.2 to +70.8) |
| E minus A | +29.6 pp (95% interval +13.4 to +46.3) | -16.9 pp (95% interval -55.6 to +7.9) | -1.4 pp (95% interval -18.1 to +15.3) |
| F minus E | +2.8 pp (95% interval +0.0 to +6.9) | +4.2 pp (95% interval +1.4 to +7.6) | +4.2 pp (95% interval -16.7 to +25.0) |

The archived V5 executed-conditioning checkpoints replayed on the same original topology suite scored 76.4% with assignment enforcement. The archived models support the original V5 suite. The independent V5.2 numerical relations baseline can express all new test objectives.

## Research questions

1. **Dynamic values.** D minus B on static new expressions was +19.0 pp (95% interval -0.7 to +40.2). The comparison matches architecture size, observations, labels, update budget and fixed-axis execution.
2. **Graph structure.** D minus C was -52.3 pp (95% interval -74.3 to -25.7) on new static expressions and -4.2 pp (95% interval -15.3 to +2.8) on edited equations. C sees exact top-level values through the same-sized controller. The broader A baseline also receives exact relational values and sensitivities in conventional numeric rows.
3. **New definitions.** D’s per-family scores were weighted 11.1%, subtract 11.1%, energy 20.8%, balance 0.0%, branch 58.3%, dot 47.2%. Paired structural and numerical traces report the actual targets, settling times, and overshoot.
4. **Sensitivities.** E minus D on static new definitions was +30.8 pp (95% interval +11.1 to +53.5). Removing sensitivities from frozen E gave 49.5%, compared with 55.6% with its trained inputs. These are derivatives of the formal objective with respect to observed velocity.
5. **Interleaving.** Interleaved F scored 84.0% on static new expressions and 83.3% on definition edits. On the edit suite, its initial-only action scored 79.2% and replacing the forecast with the current graph scored 83.3%. The interleaving table compares predicted next states and refined actions against measured closed-loop transitions. In the single-seed held-out demonstration audit, action MSE moved from 0.0105 to 0.0067 N² and the learned one-step velocity MAE was 0.0102 m/s.
6. **Language execution.** 4,096 expression programs matched V5 oracle values to at most 3.6e-07, and 1,366 velocity sensitivities matched Torch autodiff. Unknown force operands stayed masked. Both swapped axes had separate representations. D’s raw fixed force error averaged 0.268 N and enforced assignment error was 2.58e-06 N on the fixed-axis switch suite.
7. **Capacity.** D uses 175,074 neural parameters, compared with 1,741,010 for the archived V5 executed numerical policy. The compact fits share the archived demonstration pool and use 16,000 optimizer updates per core fit. The original V5 run allowed 3,200 physical updates. The measured improvement on a shared physical benchmark establishes a smaller successful model at this budget. A lower demonstration requirement remains unmeasured.
8. **Causal utilization.** D’s mid-episode success under matched interventions was normal 1.4%, final only 51.4%, shuffled 0.0%, incorrect 0.0%, no edges 0.0%, no identity 15.3%, irrelevant 0.0%. Deterministic evaluator parity on equivalent rewrites was 0 maximum discrepancy over shared states. D’s paired actions still differed by 0.027 N on average.
9. **Latency.** Median D end-to-end single-episode latency on this machine was 0.373 ms, including 0.013 ms for deterministic execution. The V5 simulator uses a 50 ms step.
10. **Transfer.** The study tests neural use of formal computation in the V5 force domain. Generic classical feedback scored 88.2% on new expressions. The across-seed edit results and axis-swap performance support another targeted force-domain test before contact-rich manipulation.

## Resistance, robustness and edit tracking

E scored 97.2% on hidden familiar physics, 81.9% on unfamiliar physics, and 6.9% under disturbances. In V5’s resistance-edit suite, E scored 97.2% with the correct published equation, 94.4% with the equation absent, and 97.2% with the incorrect equation. This benchmark changes the physical knowledge made available in the source. It measures a separate effect from changing a behavioral expression of unchanged observations.

E scored 87.5% on the original numerical benchmark combining extrapolation and within-episode target changes. The episode tables retain each requested value, achieved value, first directed response time, settling time, and signed-direction overshoot. The y-axis drift field records the change in settled velocity across phases for checking locality in edits with an unchanged y-axis target.

## Artifacts

- [Per-seed results](per_seed_results.csv), [paired intervals](paired_differences.csv), [causal effects](causal_effects.csv), and [inference timing](inference_latency.csv)
- [Deterministic checks](deterministic_execution_tests.csv), [dataset manifest](dataset_manifest.json), and [checkpoint manifest](checkpoint_manifest.json)
- [Physical outcomes](physical_metrics.csv), [edited definitions](structural_edits.csv), [dynamic delegation](dynamic_delegation.csv), and [interleaving](interleaved_execution.csv)
- [Synchronized media](media/), [plots](plots/), and [reproduction commands](reproduce.md)
- [Verified native offline W&B](wandb/offline.tar.gz)
