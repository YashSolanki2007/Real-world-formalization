# V5.1 compositional formal-language semantics

V5.1 completed 45 main fits. The highest macro accuracy in the main matrix across the eight structural suites was **34.7%** for **Routed / local operator supervision**, with **1,730,554 parameters** and **3 training seeds** in that configuration. The flat answer-only control scored 26.0%. The strongest three-seed configuration was **Routed / local operator supervision** (34.7% structural, 65.6% IID).

The benchmarks score exact Boolean answers and numeric answers within 0.10 absolute units. The scale-aware results allow the larger of 0.10 or 5% of target magnitude. Structural suite averages include all examples in each designated distribution. Strict novelty results include only examples whose canonical expanded AST shape was absent from training. These are finite benchmark measurements of learned execution.

The eight structural suites contain 3,744 programs, with 3,060 strict novel AST cases. Across these suites the leading fit group scored 11.0% on numeric queries and 87.8% on Boolean queries. A constant zero/false predictor scored 19.7% across the same suites.

The semantic gate for downstream physical grounding remained unmet. No physical-control training was performed. Accounted Slurm allocations consumed 2.952 aggregate H200-hours, including development, the audit, Qwen, pilots and retries. The matched-example core pools had 998,991 unique training records and the included effects tables resample matched programs and training seeds.

## Matched results and capacity

| Architecture | Parameters | Seeds | IID | Structural | Strict novel AST | Unseen composition | Depth |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Routed / local operator supervision / small / hybrid | 1,730,554 | 3 | 65.6% | 34.7% | 24.5% | 37.6% | 32.8% |
| Routed / combined / small / hybrid | 1,730,554 | 3 | 58.4% | 31.6% | 21.6% | 39.0% | 27.6% |
| Routed / structure / small / hybrid | 1,730,554 | 1 | 66.0% | 30.0% | 20.8% | 27.6% | 24.6% |
| Routed / answer / small / hybrid | 1,730,554 | 3 | 60.9% | 29.5% | 19.4% | 30.8% | 27.7% |
| Routed / trace / small / hybrid | 1,730,554 | 3 | 58.3% | 29.0% | 19.2% | 31.7% | 29.6% |
| Flat / trace / small / sign | 1,454,136 | 1 | 81.4% | 28.0% | 15.6% | 26.5% | 28.2% |
| AST / trace / small / hybrid | 1,546,600 | 3 | 76.9% | 27.9% | 16.9% | 29.2% | 29.3% |
| Recursive / trace / small / hybrid | 1,578,090 | 3 | 57.2% | 27.5% | 17.7% | 30.5% | 26.9% |
| Flat / trace / small / token | 1,469,320 | 1 | 76.9% | 27.4% | 16.1% | 28.8% | 27.4% |
| Flat / trace / small / hybrid | 1,469,960 | 3 | 77.4% | 27.3% | 15.9% | 26.6% | 28.4% |
| AST / answer / small / hybrid | 1,546,600 | 3 | 69.4% | 27.1% | 16.5% | 28.3% | 28.3% |
| Flat / trace / small / normalized | 1,454,136 | 1 | 83.5% | 26.9% | 14.6% | 24.6% | 28.6% |
| Flat / trace / small / continuous | 1,453,976 | 1 | 86.5% | 26.7% | 15.1% | 26.3% | 28.8% |
| Flat / answer / small / hybrid | 1,469,960 | 3 | 66.5% | 26.0% | 15.9% | 26.1% | 26.9% |
| AST / trace / 10m / hybrid | 11,555,464 | 1 | 61.3% | 23.5% | 14.8% | 26.3% | 20.3% |
| Routed / curriculum / small / hybrid | 1,730,554 | 3 | 40.9% | 18.5% | 12.6% | 18.5% | 18.9% |
| AST / curriculum / small / hybrid | 1,546,600 | 3 | 26.4% | 16.7% | 12.6% | 15.7% | 15.6% |
| Flat / curriculum / small / hybrid | 1,469,960 | 3 | 29.1% | 15.5% | 11.7% | 12.5% | 17.6% |
| Recursive / curriculum / small / hybrid | 1,578,090 | 3 | 27.6% | 15.3% | 11.2% | 15.0% | 14.2% |

## Training syntax diversity

The primary training pool contained 93 expanded AST shapes after canonicalizing names and literal values. A matched three-seed AST trace re-fit increased the shape count to 264,712 at 998,991 examples. This follow-up was selected after the training shape audit. The broader recipe changes topology, operator combinations and dependency chains. It excludes the original benchmark's strictly held-out AST signatures before training.

Structural macro accuracy moved from 27.9% to 25.5%, an effect of -2.4 percentage points (95% bootstrap interval -3.7 to -1.1). With varied syntax, the strict novel score was 15.9% and composition was 26.6%.

![Frozen accuracy for the three-seed syntax comparison](plots/21-training-syntax-diversity.png)

[Paired syntax-diversity results](syntax_diversity_paired.csv)

## Compatible original V5 benchmark

The bridge replays 989 compatible exact-query programs from the original V5 structural benchmark. The full V5.1 benchmark above uses a different suite. The original V5 E accuracy over that original full suite was 38.4%.

| Study | Model | Capacity group | Numeric input | Seeds | Exact accuracy |
| --- | --- | --- | --- | ---: | ---: |
| V5 | D | small | original | 3 | 21.6% |
| V5 | E | small | original | 3 | 22.2% |
| V5.1 | B | small | continuous | 1 | 14.8% |
| V5.1 | B | small | hybrid | 3 | 17.4% |
| V5.1 | B | small | normalized | 1 | 15.7% |
| V5.1 | B | small | sign | 1 | 17.1% |
| V5.1 | B | small | token | 1 | 15.8% |
| V5.1 | D | small | hybrid | 3 | 17.0% |
| V5.1 | E | 10m | hybrid | 1 | 18.5% |
| V5.1 | E | small | hybrid | 3 | 17.7% |
| V5.1 | H | small | hybrid | 3 | 21.6% |
| V5.1 | R | small | hybrid | 3 | 21.5% |
| V5.1 | U | small | hybrid | 3 | 18.8% |
| V5.1 | W | small | hybrid | 3 | 22.9% |
| V5.1 varied syntax | E | small | hybrid | 3 | 19.5% |

## Audit and research questions

1. **V5 implementation.** The original encoder achieved 99.6% on 256 fixed elementary programs after 4,250 updates. The audited dataset had 116,333 distinct tokenized program/task rows from 250,000 entries. The numeric sign channel got only nonnegative literal values because minus was serialized separately. Padding-invariance and gradient checks passed. The V5.1 serializer retains signed literals and exact duplicate records are removed.
2. **Execution-trace supervision.** Matched structural effects with 95% bootstrap intervals were B minus A +1.3 pp (+0.5 to +2.1), E minus D +0.7 pp (-0.9 to +2.3), R minus V -0.5 pp (-3.2 to +3.2).
3. **Structural targets.** Matched structural effects were U minus T -1.9 pp (-3.3 to -0.6), U minus R +2.6 pp (-0.3 to +5.6), T minus V -1.2 pp (-2.2 to -0.1), W minus U +3.1 pp (-4.0 to +7.8). Targets cover fixed and delegated variables, statement priority, call depth and edit locality. Parser-supplied binding links are shared by the routed controls. Single-seed ablations estimate uncertainty across test programs only.
4. **Curriculum.** At the 95% prerequisite, the maximum unlocked levels across seeds were C 3, F 2, G 2, S 2. The corresponding matched structural effects were C minus B -11.7 pp (-13.1 to -10.5), F minus E -11.2 pp (-12.4 to -9.9), G minus H -12.2 pp (-14.6 to -9.9), S minus R -10.5 pp (-13.4 to -7.2).
5. **Flat versus AST-aware.** Flat trace B scored 27.3%, and AST trace E scored 27.9%. The paired table controls fitted seeds and test programs.
6. **Recursive execution.** Recursive H depth accuracy was 26.9%, routed R was 29.6%, and AST E was 29.3% at the roughly matched small sizes. The routed variant delegates only lexical transfer and keeps operators learned.
7. **Difficult operations.** The leading fit's lowest structural task-family scores were conditional 1.6%, complex 5.3%, dependency 6.7%, composition 7.5%. For routed R on depth and composition, isolated learned operation accuracy with exact operands versus autonomous operands was ADD 35.2% versus 22.1%, MUL 49.2% versus 42.8%, DIV 33.3% versus 33.3%, IF 31.2% versus 15.5%. With the extra operator loss, autonomous operation accuracy was ADD 27.9%, MUL 52.9%, DIV 53.8%, IF 20.3%. The exact-operand scores diagnose operator errors under correct inputs.
8. **Smallest strong model.** The top configuration in the main matrix used 1,730,554 parameters. All frozen fits fell below the joint competency threshold for strict novelty, composition and depth.
9. **Capacity.** For AST trace E with seed 1741 and matched updates, structural accuracy was 1,546,600 parameters at 29.0%, 11,555,464 parameters at 23.5%. Larger capacity used the same optimizer settings and remains a single-seed diagnostic. The frozen structural suite informed the decision about a further increase. The moderate increase changed structural accuracy by -5.5 points and composition by -4.1 points. The scaling protocol stopped at that result.
10. **Unseen definitions.** The best structural group achieved 37.6% on the compositional suite.
11. **Frozen structural edits.** The best group answered both versions correctly on 4.3% of authored definition, dependency and locality pairs. The numerical edit delta was accurate on 73.5% of pairs and both absolute outputs were correct on 0.9%. In a separate one-way edit that fixed the sole remaining unknown, both delegation states were identified on 0.0% and both query versions were correct on 65.3%. The graph encoding mapped 39 of 39 delegation switches with different target states to identical inputs. The graph models cannot distinguish those label pairs without an axis-aware declaration input.
12. **Equivalence.** The top group answered both equivalent programs correctly on 2.6% of primary pairs. The supplemental exact-pair breakdown was algebraic rewrite 5.6%, extra definition 1.9%, independent reorder 9.3%, renaming 9.3%. Renaming is canonicalized in preprocessing, so its consistency primarily tests the serializer.
13. **Qwen teacher.** Exact-option accuracy for final answers moved from 44.6% to 46.5% with worked examples. The corresponding queried intermediate-step scores were 37.8% and 39.3%. Paired 95% intervals for worked-example gains were answer -1.2 to +5.1 pp, trace -1.7 to +4.9 pp. Uniform option selection would score 29.2% in expectation.
14. **Distillation.** These Qwen results give limited support for generating more training data with this prompt and model. The interpreter supplied all exact student labels.
15. **Cost.** Optimizer-interval wall time summed to 7,476.6 seconds across the main fits. It includes batching and device updates. The compute ledger records CPU generation, interpreter worker time and Qwen inference separately. Main structural comparisons use matched update and draw budgets. The single-seed approximate matched-time structural check gave A 25.8% at 84 s, B 27.2% at 83 s, D 26.5% at 84 s, E 27.6% at 84 s, H 25.9% at 86 s, R 23.7% at 86 s.
16. **Physical retention.** The semantic gate for downstream physical grounding remained unmet. No physical-control training was performed.
17. **V5.2 evidence.** Preserve the typed parser and lexical routing as transparent experimental controls. Compare autonomous execution with isolated operator competence before coupling either model to physics. Use the oracle with a frozen neural residual as an explicit hybrid baseline if guaranteed program execution is a downstream requirement.

Numerical extrapolation on the matched flat trace seed gave token 30.1%, continuous 33.1%, sign 32.5%, normalized 31.2%, hybrid 32.1%. The holdout puts the varied magnitudes outside their training range. Per-example errors and scale-aware scores are in the numerical table.

## Artifacts

- [Dataset manifest](dataset_manifest.json), [split audit](split_audit.json) and [checkpoint manifest](checkpoint_manifest.json)
- [Architecture comparison](architecture_comparison.csv), [task results](task_family_metrics.csv) and [paired differences](architecture_paired_differences.csv)
- [Frozen edits](counterfactual_edits.csv), [trace failure analysis](execution_failure_analysis.csv) and [Qwen diagnostic](qwen_teacher_evaluation.csv)
- [Operator diagnosis](teacher_forced_diagnostic.csv), [equivalence by rewrite](equivalence_rewrite_breakdown.csv) and [oracle cross-check](oracle_validation.json)
- [Early trace errors and final outcomes](trace_cascade_summary.csv)
- [Qwen by task](qwen_task_breakdown.csv), [numerical extrapolation](numerical_generalization.csv) and [data and teacher costs](data_and_teacher_accounting.csv)
- [Matched-time structural benchmark](matched_compute_structural.csv)
- [One-way delegation edits](one_way_delegation_edits.csv) and [before-and-after example](trace_examples/edit-before-and-after.png)
- [Delegation input alias audit](delegation_input_aliases.csv)
- [Scientific plots](plots/) and [annotated trace examples](trace_examples/)
- [V5 implementation audit](v5_implementation_audit.md) and [reproduction](semantic_training_procedure.md)
- [Verified native W&B offline archive](wandb/offline.tar.gz)
