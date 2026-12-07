# V5 semantic blueprint execution

18 trained fits and 3 classical references were evaluated in the two-dimensional force-control simulator. The primary matrix contains three independent training seeds for every variant.

D and E reached 0.381 and 0.384 held-out structural semantic accuracy before physical training. Their frozen structural tracking-success rates were 0.000 and 0.000, versus 0.000 for C.

The models shared 12,000 demonstrations with 1,440,000 transitions. D and E each had 250,000 semantic examples per fit. Accounted Slurm allocations totaled 0.577 H200-hours, including the pilot, teacher runs and retries.

## Measurements

Rates are fractions. T1 and T2 score mandatory specification satisfaction after settling. Structural success averages T3, T4 and T7. The table uses raw neural actions.

| Model | Seeds | Parameters | Semantic structure pre → post | T1 satisfaction | T2 satisfaction | Structural success |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| A Observation only | 3 | 1,711,826 | — → — | 0.003 | 0.000 | 0.000 |
| B Numeric conditioning | 3 | 1,741,010 | — → — | 0.985 | 0.733 | 0.599 |
| C Formal scratch | 3 | 1,667,524 | 0.229 → 0.220 | 0.081 | 0.000 | 0.000 |
| D Interpreter pretraining | 3 | 1,667,524 | 0.381 → 0.232 | 0.080 | 0.000 | 0.000 |
| E Qwen distillation | 3 | 1,667,524 | 0.384 → 0.242 | 0.068 | 0.000 | 0.000 |
| F Executed conditioning | 3 | 1,741,010 | — → — | 0.952 | 0.714 | 0.742 |
| expert  | — | 0 | — → — | 1.000 | 1.000 | 1.000 |
| feedback  | — | 0 | — → — | 0.841 | 0.664 | 0.631 |
| estimator  | — | 0 | — → — | 0.965 | 0.871 | 0.952 |

## Numerical and frozen-edit targets

| Model | Familiar axes within 5% | Extrapolated axes within 10% | T10 correct | T10 absent | T10 wrong |
| --- | ---: | ---: | ---: | ---: | ---: |
| B | 0.601 | 0.810 | 0.951 | 0.951 | 0.951 |
| C | 0.089 | 0.060 | 0.055 | 0.078 | 0.033 |
| D | 0.083 | 0.048 | 0.019 | 0.039 | 0.018 |
| E | 0.060 | 0.077 | 0.014 | 0.028 | 0.014 |
| F | 0.619 | 0.845 | 0.913 | 0.369 | 0.659 |

## Predefined criteria

A six-second episode uses 0.05 s control steps. Mandatory tracking tolerances are 0.13 m/s for most objectives. The composition suite uses 0.16 in declared expression units. Main steady-state statistics use ticks 50–119. Three-stage edits use the second half of each segment. A tracking success requires at least 95% mandatory satisfaction after settling. Fixed-assignment success also requires at least 95% of actions within 0.05 N of the assigned value.

The expert gate covered 416 episodes. Failed case IDs are recorded in the gate file. Performance is measured with the held-out simulator state and truly executed bounded commands.

## Research questions

1. **Unseen semantics.** D reached 0.381 and E 0.384 on held-out expression structures. The overall accuracy scores numeric outputs within 0.10 and Boolean outputs by exact class.
2. **Retention after behavioral cloning.** D ended at 0.232 and E at 0.242 on the same semantic benchmark. Semantic heads receive no rehearsal updates during action training.
3. **Value of Qwen.** Qwen/Qwen2.5-7B-Instruct provided 7092 verified answers from 15000 attempts. E replaced 7,000 interpreter rows per fit. D and E used the same total semantic examples and optimizer draws. A statistically reliable structural-success gain over D remains unestablished.
4. **Transfer into physical execution.** The paired comparison yielded no established structural-success gain over C.
5. **Quantitative attainment.** D and E familiar velocity MAE were 0.636 and 0.636 m/s. The numeric tracking CSV includes requested and achieved quantities, steady-state absolute/relative errors, and per-segment settling and overshoot.
6. **New definitions.** T3 tracking success was 0.000 for C, 0.000 for D, and 0.000 for E. T10 changes the relationship statement while holding physics fixed.
7. **Dynamic delegation.** E raw fixed-command MAE was 0.640 N. The deterministic assignment control scored E tracking satisfaction 0.141. Compare remaining-axis tracking and raw compliance separately.
8. **Equivalent programs.** E mean action discrepancy for equivalent mathematical rewrites was 0.749 N per step. Canonical identifier renaming is implemented in the tokenizer.
9. **Information use.** Blueprint and observation interventions retain common simulator initialization. For each intervention the report records both the initial same-state action delta and the closed-loop change.
10. **Hidden dynamics.** E unfamiliar-physics satisfaction was 0.012. The robustness tables also include observed, partially specified, hidden and disturbed variants.
11. **Conventional numeric controller.** Its familiar satisfaction was 0.985 and structural success was 0.599. The comparison has the same data and physical optimizer draws.
12. **Executed blueprint controller.** Its familiar satisfaction was 0.952 and structural success was 0.742. The audit documents its externally evaluated and nominal-physics information.
13. **Training compute.** Summed measured semantic pretraining time was 229.8 seconds. Physical optimization and evaluation, Qwen generation, data generation and Slurm allocations have separate records.
14. **Efficiency.** The primary study controls physical sample and optimizer budgets. Capacity or sample substitution would require a dedicated matched-performance sweep. Cached single-action CPU timing and one-time compilation costs are in inference_efficiency.csv.
15. **Failure modes.** The preserved rollouts show tracking errors and failures at new objectives. The CSVs distinguish raw failure to honor an assigned force, residual error after an assignment, and transfer under unseen physics.
16. **Hypothesis assessment.** The main evidence is the paired structural-success result in paired_statistics.csv. Interpret semantic exactness, physical success, and intervention behavior as separate outcomes.

## Artifacts

- [Recorded rollouts](media/) and [training progression](training_progress/)
- [Study plots](plots/) and [per-seed metrics](per_seed_metrics.csv)
- [Expanded-tree split audit](split_audit.json), [inference timing](inference_efficiency.csv), and [Slurm allocations](slurm_accounting.tsv)
- [Dataset manifest](dataset_manifest.json) and [checkpoint manifest](checkpoint_manifest.json)
- [Semantic metrics](semantic_metrics.csv), [paired results](paired_statistics.csv), and [compute accounting](compute_accounting.csv)
- [Matched fixed-assignment counterfactuals](fixed_assignment_counterfactuals.csv) and [infeasible action-limit diagnostics](infeasible_diagnostics.csv)
- [Architecture](architecture.md), [language](formal_language_spec.md), and [information access](information_access_audit.md)
- [Frozen structural conditioning ablations](structural_conditioning_ablations.csv)
- [Verified native W&B archive](wandb/offline.tar.gz)
