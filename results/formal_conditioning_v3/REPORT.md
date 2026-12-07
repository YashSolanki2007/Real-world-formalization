# Executable formal program conditioning

V3 completed 97 trained configurations on one NVIDIA H200 at a time. The primary comparison includes four capacities, four architectures, and seeds 1741, 2647, 3571. Training job 574538 ran for 17.4 minutes. Evaluation job 574592 ran for 8.0 minutes.

The training pool contains 20,000 demonstrations and 492,053 transitions. Primary policies used 2,000 AdamW updates and batch size 256. Structured conditioning won the validation-only pilot. An early run without the common object-marker channel was cancelled and preserved separately. All results below use the corrected common observation.

## Model capacity and sample requirements

The final IID suite balances familiar single-color and ordered multicolor programs. The earlier validation pilot used the prespecified simple tasks. The bootstrap resamples paired episode indices, averages the three fitted seeds, and holds the trained weights fixed. The CSVs report seed standard deviations separately. The prespecified noninferiority margin was 2 percentage points.

| Split | Nominal tier | A compact | B tokens | C AST | D executed |
| --- | --- | --- | --- | --- | --- |
| iid | 100K | 6.9% | 2.1% | 4.2% | 68.1% |
| iid | 500K | 5.6% | 6.2% | 5.6% | 79.2% |
| iid | 1000K | 8.3% | 8.3% | 6.2% | 84.7% |
| iid | 5000K | 6.9% | 8.3% | 5.6% | 89.6% |
| composition | 100K | 0.0% | 0.0% | 0.0% | 68.8% |
| composition | 500K | 1.4% | 2.8% | 2.1% | 79.9% |
| composition | 1000K | 0.7% | 0.0% | 2.8% | 84.0% |
| composition | 5000K | 1.4% | 0.7% | 2.1% | 88.2% |

The smallest executed model had 98,061 weights, and the largest compact model had 4,964,757. That measured pair differs by **50.6× in parameters**. Paired D-minus-A success was +61.1 pp [+47.9 pp, +72.9 pp] on deterministic IID layouts and +67.4 pp [+55.6 pp, +78.5 pp] on deterministic compositions. The pair is separate from the target-threshold substitution factor.

| Threshold split | Target | Minimum tested A | Minimum tested D | Capacity factor | Paired noninferiority |
| --- | --- | --- | --- | --- | --- |
| iid | 20.0% | Unreached | 98,061 | — | — |
| iid | 30.0% | Unreached | 98,061 | — | — |
| iid | 40.0% | Unreached | 98,061 | — | — |
| iid | 50.0% | Unreached | 98,061 | — | — |
| iid | 60.0% | Unreached | 98,061 | — | — |
| iid | 70.0% | Unreached | 476,877 | — | — |
| composition | 20.0% | Unreached | 98,061 | — | — |
| composition | 30.0% | Unreached | 98,061 | — | — |
| composition | 40.0% | Unreached | 98,061 | — | — |
| composition | 50.0% | Unreached | 98,061 | — | — |
| composition | 60.0% | Unreached | 98,061 | — | — |
| composition | 70.0% | Unreached | 476,877 | — | — |

Minimum values are measured on the tested grid and use point estimates to find candidates. The paired CI check indicates which candidate reaches noninferiority against its matched comparator. The grid leaves factors undefined when one family never reaches the target. These are exploratory across multiple thresholds.

| Threshold split | Target | Minimum tested A demos | Minimum tested D demos | Data factor | Paired noninferiority |
| --- | --- | --- | --- | --- | --- |
| iid | 20.0% | Unreached | 500 | — | — |
| iid | 30.0% | Unreached | 500 | — | — |
| iid | 40.0% | Unreached | 500 | — | — |
| iid | 50.0% | Unreached | 500 | — | — |
| iid | 60.0% | Unreached | 1000 | — | — |
| iid | 70.0% | Unreached | 2500 | — | — |
| composition | 20.0% | Unreached | 500 | — | — |
| composition | 30.0% | Unreached | 500 | — | — |
| composition | 40.0% | Unreached | 500 | — | — |
| composition | 50.0% | Unreached | 500 | — | — |
| composition | 60.0% | Unreached | 1000 | — | — |
| composition | 70.0% | Unreached | 2500 | — | — |

Sample subsets are prefixes of the same randomized episode stream. The primary learning curves use fixed optimizer draws at every subset size, so decreasing the number of unique demonstrations increases their reuse. The isolated-primitive arm replaces every fourth minibatch with isolated operations at the same update and draw budget.

## Compositions, controls, and physical uncertainty

| Matched tier control | IID | Held-out composition | Held-out arguments | Held-out physics |
| --- | --- | --- | --- | --- |
| A · primary | 5.6% | 1.4% | 9.7% | 0.0% |
| B · primary | 6.2% | 2.8% | 6.2% | 0.0% |
| C · primary | 5.6% | 2.1% | 8.3% | 0.0% |
| D · primary | 79.2% | 79.9% | 94.4% | 27.1% |
| N · numeric | 77.8% | 81.2% | 95.1% | 25.7% |
| H · learned_hierarchy | 5.6% | 0.7% | 6.9% | 0.0% |
| L · extra_features | 75.7% | 77.8% | 91.0% | 20.8% |
| D · token_baseline | 81.2% | 76.4% | 96.5% | 28.5% |
| D · primitive | 79.9% | 79.2% | 97.9% | 26.4% |

| Disturbance | Compact A | Executed D | Privileged oracle | D − A with paired 95% CI |
| --- | --- | --- | --- | --- |
| 0.0% | 1.4% | 79.9% | 100.0% | +78.5 pp [+68.8 pp, +87.5 pp] |
| 10.0% | 0.7% | 54.9% | 79.2% | +54.2 pp [+41.7 pp, +66.7 pp] |
| 20.0% | 1.4% | 39.6% | 50.0% | +38.2 pp [+26.4 pp, +50.7 pp] |
| 30.0% | 1.4% | 25.0% | 56.2% | +23.6 pp [+13.9 pp, +33.3 pp] |
| 40.0% | 0.0% | 15.3% | 39.6% | +15.3 pp [+7.6 pp, +24.3 pp] |
| 30.0% · unfamiliar | 0.0% | 27.1% | 45.8% | +27.1 pp [+17.4 pp, +38.2 pp] |
| 30.0% · independent | 0.7% | 28.5% | 35.4% | +27.8 pp [+17.4 pp, +38.9 pp] |

On unfamiliar physics at the 500K tier, paired D-minus-A, D-minus-B, and D-minus-C success changes were A +27.1 pp [+17.4 pp, +38.2 pp], B +27.1 pp [+17.4 pp, +38.2 pp], C +27.1 pp [+17.4 pp, +38.2 pp].

The privileged oracle uses exact latent V2 movement mixtures and shortest-path fields for the active subgoal. It is a reactive upper reference and incurs stochastic failures. V2 used a different task catalog, so relative noise sensitivity against its scorer cannot be identified from historical percentages.

## Frozen program editing

| Model and regime | Physics | Original | Edited | Intended change | Shared invariants retained |
| --- | --- | --- | --- | --- | --- |
| A · primary | seen | 9.4% | 8.7% | 5.2% | 31.6% |
| A · primary | unfamiliar | 8.3% | 5.2% | 4.2% | 14.2% |
| B · primary | seen | 10.4% | 9.7% | 5.9% | 29.2% |
| B · primary | unfamiliar | 7.3% | 6.6% | 5.2% | 15.6% |
| C · primary | seen | 10.8% | 10.1% | 6.2% | 26.4% |
| C · primary | unfamiliar | 7.3% | 6.9% | 5.2% | 15.3% |
| D · primary | seen | 65.6% | 67.4% | 37.2% | 69.8% |
| D · primary | unfamiliar | 44.4% | 49.7% | 28.5% | 54.5% |
| N · numeric | seen | 66.0% | 67.0% | 37.5% | 70.1% |
| N · numeric | unfamiliar | 44.8% | 49.7% | 28.1% | 54.5% |
| H · learned_hierarchy | seen | 10.4% | 11.5% | 8.0% | 35.4% |
| H · learned_hierarchy | unfamiliar | 6.9% | 5.6% | 3.5% | 10.1% |

The paired edit table records bootstrap intervals for edited success, intended changes, and shared-constraint retention. The branch edit also changes the restriction clause. Alpha-renaming provides a separate equivalence check.

Each frozen pair uses the same physical layout and per-step random numbers. Intended change requires a successful edited rollout and failure when replaying the original actions against the revised program. A semantically equivalent branch or spelling edit can preserve success without needing a change in behavior.

## Dependence on the operation and its arguments

| Intervention | OOD composition success | Paired change from original |
| --- | --- | --- |
| null | 0.0% | -27.1 pp [-38.2 pp, -17.4 pp] |
| shuffle | 0.0% | -27.1 pp [-38.2 pp, -17.4 pp] |
| operation | 0.0% | -27.1 pp [-38.2 pp, -17.4 pp] |
| argument | 0.0% | -27.1 pp [-38.2 pp, -17.4 pp] |
| pc | 0.0% | -27.1 pp [-38.2 pp, -17.4 pp] |
| equivalent | 27.1% | +0.0 pp [+0.0 pp, +0.0 pp] |

Interventions corrupt the supplied conditions before the forward pass. The original program and verifier determine the task. Removal and corruption are distribution shifts, while alpha-renaming preserves program meaning. Destination, order, branch and retry edits separately exercise program changes. Numeric scheduling provides comparable subgoals through a fixed delivery controller. The learned hierarchy has operation and target label supervision and predicts both fields at inference.

## Cost and predictive uncertainty

For the small-D/large-A pair the estimated training arithmetic ratio A/D is 46.2×. Measured training wall time was 10.2 s for A and 11.0 s for D for the first retained seed. Forward FLOPs count recurrent, dense, convolutional and attention arithmetic. The training estimate multiplies forward arithmetic by three and excludes CPU preprocessing and optimizer overhead.

| Batch | Large A µs/action | Small D µs/action | Measured A/D speed |
| --- | --- | --- | --- |
| 1 | 1571.8 | 1786.0 | 0.88× |
| 32 | 72.0 | 84.4 | 0.85× |

Synchronized end-to-end decision timing includes the interpreter, tensor construction, neural forward, and action selection. One-time parsing and verification are reported separately. The microbenchmark uses initial states; the full rollout telemetry records actual compute, task wall time, and forward batches. Batch-size-1 overhead includes GPU synchronization and transfer.

| Model | IID action NLL | IID entropy (nats) | OOD action NLL | OOD entropy (nats) | OOD action ECE |
| --- | --- | --- | --- | --- | --- |
| A | 0.585 | 0.583 | 0.645 | 0.676 | 0.029 |
| B | 0.582 | 0.588 | 0.648 | 0.698 | 0.027 |
| C | 0.587 | 0.581 | 0.648 | 0.686 | 0.027 |
| D | 0.304 | 0.311 | 0.331 | 0.330 | 0.031 |

These cross-entropies and predictive entropies are finite-model estimates. They cannot identify true conditional mutual information or prove a parameter requirement analytically.

## Extended training and a stronger compact baseline

This separate seed-1741 diagnostic trains A, D and the learned hierarchy for 8,000 updates, and trains S at both budgets. S receives spatial masks for all objects and bins compatible with outstanding counts. It still learns the active request, target, phase and movement. This checks whether the early compact baseline saturated or benefited from better goal visibility. O and G receive unordered color-by-bin goals. G additionally receives invariants. These deliberately reduced-information arms test knowledge completeness.

| Model | Parameters | Updates | IID | Held-out compositions | Held-out physics |
| --- | --- | --- | --- | --- | --- |
| O | 476,877 | 2000 | 6.2% | 0.0% | 0.0% |
| G | 476,877 | 2000 | 8.3% | 0.0% | 0.0% |
| A | 4,964,757 | 8000 | 25.0% | 4.2% | 0.0% |
| S | 4,964,757 | 2000 | 58.3% | 12.5% | 6.2% |
| S | 4,964,757 | 8000 | 62.5% | 25.0% | 4.2% |
| D | 98,061 | 8000 | 81.2% | 87.5% | 31.2% |
| H | 511,219 | 8000 | 12.5% | 2.1% | 0.0% |

| S optimizer steps | Paired seed-1741 split | 98K D at 2,000 steps | 4.96M spatial S | D minus S |
| --- | --- | --- | --- | --- |
| 2000 | iid | 64.6% | 58.3% | +6.2 pp [-10.4 pp, +22.9 pp] |
| 2000 | composition | 66.7% | 12.5% | +54.2 pp [+37.5 pp, +70.8 pp] |
| 2000 | composition · unfamiliar physics | 18.8% | 6.2% | +12.5 pp [+2.1 pp, +25.0 pp] |
| 8000 | iid | 64.6% | 62.5% | +2.1 pp [-14.6 pp, +18.8 pp] |
| 8000 | composition | 66.7% | 25.0% | +41.7 pp [+25.0 pp, +58.3 pp] |
| 8000 | composition · unfamiliar physics | 18.8% | 4.2% | +14.6 pp [+6.2 pp, +25.0 pp] |

The 8,000-step arms are supplemental. Primary substitution estimates keep their original fixed training budget.

## Research conclusions

1. **Neural capacity.** The smallest D outperformed the largest A on deterministic composition by +67.4 pp [+55.6 pp, +78.5 pp]. This supports capacity substitution for the tested implementation and training budget.

2. **Factor.** A crossed none of the prespecified 20–70% targets on the primary curves. The threshold-defined factor is therefore unavailable. The measured smaller-model comparison establishes a gap, without identifying the minimum size at which A could close it.

3. **Data.** At the 500K tier, D with 500 demonstrations reached 56.2% deterministic compositional success. A with 20,000 reached 1.4% at the same update budget. A threshold data factor remains unmeasured.

4. **Training compute.** Parameter matching, arithmetic estimates and observed seconds are reported separately. The same number of optimizer batches was used for the primary comparisons.

5. **Inference latency.** The batch-one cost was 1786 μs for small D and 1572 μs for large A, including condition generation and synchronized action selection. This measures latency for the tested pair; a matched-threshold latency factor requires enough overlap in achieved performance.

6. **Complete vs executed.** B and C expose whole programs while D exposes executed state and arguments. Their matched-capacity rows identify the contribution of this extra computed information under the common budget.

7. **AST vs tokens.** Compare C against B at each tier. The token-conditioned active-operation baseline additionally separates tokenization from online interpretation.

8. **Dependence.** The matched-observation probability changes and full-rollout corruption controls measure sensitivity to operation, binding and interpreter state.

9. **Composition.** The held-out suite combines familiar physical primitives into new repetitions, orderings, nested sequences and branch forms. The separate argument suite examines selector, color and bin combinations.

10. **Editing.** Executed conditioning reached 49.7% sampled edited-task success under unfamiliar physics. Intended change and shared invariant retention appear above. All weights stay frozen.

11. **Unfamiliar physics.** The stochastic sweep includes independent movement mixtures and held-out physical parameters. Both policies still act from public histories.

12. **Executable semantics vs subgoals.** The numeric scheduler exposed comparable active subgoals. The DSL policy's paired deterministic-composition difference against it was -1.4 pp [-4.2 pp, +1.4 pp]. The comparison supports delegated execution as the operative mechanism and leaves an advantage specific to the DSL unestablished.

13. **Hierarchy.** The learned hierarchy used the same demonstrations with operation and target supervision. The matched executed policy led by +79.2 pp [+69.4 pp, +88.2 pp] on deterministic compositions.

14. **Delegated decisions.** The interpreter binds a target by a declared observable selector, advances sequence and loop instructions, dispatches branches, tracks releases, and retries an incomplete operation.

15. **Remaining execution.** Primitive movement, path choice, avoiding collisions, dealing with stochastic slip and carry failures, and releasing at the intended tile remain neural responsibilities.

16. **Limits.** The language covers bounded delivery tasks with restricted control flow. The CARRYING branch is tested directly under both custody states, while most benchmark rollouts begin empty-handed and enter its acquisition arm. Unseen physical operations and continuous residual control require separate tests. The results rely on privileged training labels and an 8×8 benchmark. Syntactic and abstract validity leave physical execution open.

## Reproduction and evidence

Run from the project root. The source files document the task grammar, public data boundary, architecture, and training protocol.

    t=$(sbatch --parsable v3_train.slurm --output results/formal_conditioning_v3_reproduction)
    e=$(sbatch --parsable --dependency=afterok:$t v3_eval.slurm --output results/formal_conditioning_v3_reproduction)
    x=$(sbatch --parsable --dependency=afterok:$e v3_extended.slurm results/formal_conditioning_v3_reproduction)
    sbatch --dependency=afterok:$x v3_finalize.slurm results/formal_conditioning_v3_reproduction

The output directory contains checksum-verified checkpoints, the dataset and split manifests, raw paired episode metrics, example annotations, full rollout traces with neural distributions, and the artifact verification record.

The native W&B archive is indexed in wandb-offline.verified.json.
