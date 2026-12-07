# Neural and symbolic contributions

Slurm job 573960 completed 45 configurations in 2.1 minutes on one NVIDIA H200. Every trained-policy evaluation used the retained frozen checkpoint. Model D seed 1741 was the only trained checkpoint in the source directory. All three seeds were used for the random-initialization control.

## Final comparison

Violations are shown for IID episodes. Strategy-edit success uses the original seven edit types and shared random numbers. D is a single retained seed and the random neural control is averaged across three initializations. The same episodes were used for every comparable condition.

| Configuration | IID | Compositional | Strategy edit | IID violations |
| --- | --- | --- | --- | --- |
| Uniform random | 0.0% | 0.0% | 0.0% | 99.2% |
| Symbolic only | 100.0% | 100.0% | 50.0% | 0.0% |
| Random neural + symbolic | 33.3% | 23.3% | 30.4% | 0.0% |
| Model A only | Unavailable | Unavailable | Unavailable | Unavailable |
| Model A + symbolic | Unavailable | Unavailable | Unavailable | Unavailable |
| Model B only | Unavailable | Unavailable | Unavailable | Unavailable |
| Model B + symbolic | Unavailable | Unavailable | Unavailable | Unavailable |
| Model C only | Unavailable | Unavailable | Unavailable | Unavailable |
| Model C + symbolic | Unavailable | Unavailable | Unavailable | Unavailable |
| Model D only | 38.1% | 21.4% | 17.3% | 61.9% |
| Model D + symbolic | 92.9% | 87.3% | 87.5% | 2.4% |
| Model E only | Unavailable | Unavailable | Unavailable | Unavailable |
| Model E + symbolic | Unavailable | Unavailable | Unavailable | Unavailable |

## Contribution estimates

Differences are descriptive. Brackets are paired 95% percentile bootstrap intervals from 5,000 draws over evaluation episodes. Edit draws are stratified by edit type. All effects for the trained policy are conditional on its retained seed. The alternate interaction replaces the uniform-random control with a zero-logit argmax control so all four cells use the same primary greedy selection rule.

| Split | Neural contribution | Symbolic contribution | Interaction | Greedy-tie interaction |
| --- | --- | --- | --- | --- |
| iid | -7.1 pp [-11.9 pp, -3.2 pp] | +54.8 pp [+46.0 pp, +63.5 pp] | -45.2 pp [-54.0 pp, -36.5 pp] | -45.2 pp [-54.0 pp, -36.5 pp] |
| composition | -12.7 pp [-19.0 pp, -7.1 pp] | +65.9 pp [+57.1 pp, +73.8 pp] | -34.1 pp [-42.9 pp, -26.2 pp] | -34.1 pp [-42.9 pp, -26.2 pp] |
| edit | +37.5 pp [+30.4 pp, +44.0 pp] | +70.2 pp [+63.7 pp, +76.8 pp] | +20.2 pp [+11.3 pp, +28.6 pp] | +20.2 pp [+11.3 pp, +28.6 pp] |

The KL contribution under guidance requires trained, same-seed D and C checkpoints. The C checkpoint was unavailable.

Constraint-only factorial interactions with the same common-case bootstrap were iid +43.7 pp [+34.9 pp, +52.4 pp], composition +41.3 pp [+32.5 pp, +49.2 pp], edit +49.4 pp [+42.3 pp, +56.5 pp]. This contrasts the neural model with and without explicit violation penalties, while the symbolic side has no access to the BFS score.

## Symbolic capability and strategy editing

Cells give IID / compositional / edited success at λ = 1 for guidance levels 1–3. Level 0 uses λ = 0.

| Level | Uniform base | Model D |
| --- | --- | --- |
| 0 | 0.0% / 0.0% / 0.0% | 38.1% / 21.4% / 17.3% |
| 1 | 0.0% / 0.0% / 0.0% | 81.7% / 62.7% / 66.7% |
| 2 | 0.0% / 0.0% / 0.0% | 81.7% / 65.1% / 71.4% |
| 3 | 100.0% / 100.0% / 50.0% | 92.9% / 87.3% / 87.5% |

| Condition | Original success | Edited success | Unchanged invariants retained | Appropriate change | Any change |
| --- | --- | --- | --- | --- | --- |
| D only | 33.9% | 17.3% | 23.8% | 9.5% | 76.8% |
| Symbolic only | 67.9% | 50.0% | 94.0% | 31.5% | 73.8% |
| D + constraints | 80.4% | 66.7% | 85.1% | 37.5% | 83.9% |
| D + progress | 79.2% | 71.4% | 83.9% | 43.5% | 84.5% |
| D + full | 94.0% | 87.5% | 93.5% | 53.0% | 84.5% |

| Edit | Symbolic success | D guided success | Symbolic appropriate change | D guided appropriate change |
| --- | --- | --- | --- | --- |
| target_and_avoid | 41.7% | 87.5% | 41.7% | 87.5% |
| quantity | 33.3% | 100.0% | 33.3% | 100.0% |
| order | 95.8% | 87.5% | 95.8% | 87.5% |
| restricted | 37.5% | 83.3% | 29.2% | 75.0% |
| preference | 0.0% | 79.2% | 0.0% | 4.2% |
| selection | 100.0% | 83.3% | 20.8% | 12.5% |
| add_avoidance | 41.7% | 91.7% | 0.0% | 4.2% |

| Same edit pairs | Sampled success | Greedy success | Greedy appropriate change |
| --- | --- | --- | --- |
| Symbolic only | 50.0% | 100.0% | 57.1% |
| D only | 17.3% | 28.0% | 15.5% |
| D + constraints | 66.7% | 71.4% | 36.9% |
| D + full | 87.5% | 88.7% | 48.2% |

The greedy control holds the same edit suites and λ values fixed. It isolates the effect of action selection from differences in neural and symbolic score entropy.

Appropriate change requires success after editing, a different action sequence, and failure of the original sequence if checked under the edited strategy. Invariant retention checks only applicable invariants shared by both prompts. Both original and edited policy rolls use the same layout and sampled uniform draws.

## Original-protocol reproducibility and cost

The original seed-1741 D checkpoint was stored in FP16 and was evaluated again with BF16 autocast. Original D-only IID / composition were 38.9% / 21.4%; follow-up results were 38.1% / 21.4%. Original seed-1741 guided results were 92.9% / 87.3%; the follow-up at λ = 1 was 92.9% / 87.3%. The original and follow-up rollout functions were compared on the saved weights directly.

| Split | Guidance | Exact action and state trajectories | Measured decisions/s |
| --- | --- | --- | --- |
| iid | λ = 0 | 126/126 | 21,176 |
| iid | λ = 1 | 126/126 | 6,833 |
| composition | λ = 0 | 126/126 | 26,503 |
| composition | λ = 1 | 126/126 | 8,000 |

| Condition | IID μs/decision | Neural μs | Symbolic μs (cached) | IID action entropy | Distinct paths / layout |
| --- | --- | --- | --- | --- | --- |
| D only | 42.41 | 34.22 | 0.00 | 0.59 | 2.61 |
| Symbolic only | 7.57 | 0.00 | 1.68 | 1.41 | 4.44 |
| D + constraints | 74.47 | 50.37 | 11.46 | 0.51 | 6.22 |
| D + full | 76.19 | 59.93 | 1.91 | 0.35 | 6.83 |

Timings are amortized over batched active decisions and include input assembly and synchronized neural forwards. The full-reference benchmark uses common expert states, bypasses the score cache, and uses warmed BFS maps. The lexical labels “greedy” and “random” in the tables refer to normal split selection. All edit and diversity conditions sample from the scored action distribution.

| Model/seed | Split | Neural centered RMS | Symbolic centered RMS | Symbolic/neural | Uncached scorer μs |
| --- | --- | --- | --- | --- | --- |
| U/None | iid | 0.000 | 1.640 | — | 84.0 |
| U/None | composition | 0.000 | 1.848 | — | 84.4 |
| R/1741 | iid | 0.659 | 1.640 | 2.488 | 87.0 |
| R/1741 | composition | 0.637 | 1.848 | 2.900 | 91.4 |
| R/2647 | iid | 0.403 | 1.640 | 4.066 | 99.5 |
| R/2647 | composition | 0.427 | 1.848 | 4.326 | 90.8 |
| R/3571 | iid | 0.539 | 1.640 | 3.043 | 85.3 |
| R/3571 | composition | 0.539 | 1.848 | 3.428 | 88.1 |
| D/1741 | iid | 3.421 | 1.640 | 0.479 | 84.4 |
| D/1741 | composition | 3.409 | 1.848 | 0.542 | 87.7 |

## Answers

1. **Symbolic-only execution.** The unchanged scoring function reached 100.0% on the original compositional layouts. The published 90.2% was a three-seed hybrid average.

2. **Trained neural contribution.** Adding the retained D checkpoint changed compositional success by -12.7 pp [-19.0 pp, -7.1 pp] and edited success by +37.5 pp [+30.4 pp, +44.0 pp].

3. **KL under guidance.** The controlled D-minus-C effect is unavailable because the trained Model C checkpoint was absent. Comparing D with random weights separately tests trained policy quality.

4. **Guidance strength.** The complete sweep covers λ = 0, 0.1, 0.25, 0.5, 1, 2, 5, and 10. Isolating whether KL shifts the needed strength requires unguided and guided sweeps on same-seed C and D checkpoints.

5. **Constraints alone.** D with constraint-only scores achieved 62.7% on unseen combinations and 66.7% on edits. The goal-progress condition reached 65.1% and 71.4%.

6. **Complementarity.** Constraint-only guidance produced a compositional interaction of +41.3 pp [+32.5 pp, +49.2 pp]. With the full scorer, the greedy setting favored the symbolic-only policy on both main splits. The sampled edit regime showed a different pattern. All of these interactions are descriptive and depend on the decision rule and success ceiling.

7. **Planner capability.** The score uses a simulator, pathfinding and feasibility checks. The full symbolic policy plans reactively with a one-step action search and precomputed distance fields. The separate expert remains the explicitly planned upper-bound policy.

8. **Task challenge.** The full scorer alone solved 100.0% of compositional episodes with greedy decisions. The benchmark permits exact simulation and BFS, so this setting does not require both components for high success.

9. **Next experiment.** Hold inference guidance at level 1 and test learned navigation on partial observations or tasks with dynamics the symbolic engine cannot query. Save all matched seeds and evaluate trained C and D again so the contribution of training-time KL is identifiable under the same inference budget.

## Reproduction and artifacts

Run from the project root. The output must be a new folder.

    job=$(sbatch --parsable followup.slurm --output results/neural_symbolic_ablation_reproduction)
    sbatch --dependency=afterok:$job followup_finalize.slurm results/neural_symbolic_ablation_reproduction

The canonical comparison is in metrics.csv. per_seed_metrics.csv contains every measured condition, guidance_sweep.csv the complete guidance grid, and symbolic_capability_ablation.csv the weaker score conditions. The simulator inputs and privileged information are documented in symbolic_information_audit.md. Episode hashes, paired bits, exact parameters and timings are kept in the compressed policy records.

The sweep benchmark and rollout traces are saved locally. Representative outcomes found: symbolic-only-success, neural-only-success, hybrid-failure-symbolic-success, counterfactual-original, counterfactual-edited, symbolic-only-failure, hybrid-only-success. A missing demonstration category means no matching case was found in the stored comparable rollouts. The supplemental examples are labeled by their sampling rule.

Native offline W&B archives are indexed by wandb-offline.verified.json.
