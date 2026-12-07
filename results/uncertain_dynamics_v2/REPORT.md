# Uncertain dynamics V2

Completed training and evaluation on one H200 at a time. Training job 574167 used 2.8 minutes of program wall time and evaluation job 574181 used 4.8 minutes. Preserved 3 final bundles and 3 intermediate bundles. Each final bundle stores the shared dynamics core and all six policy heads as FP32 tensors.

Training used 20,000 demonstrations and 858,361 transitions. The matched core-plus-policy model had 4,148,010 parameters. Model seeds were 1741, 2647, 3571. Per-seed validation selected guidance λ values 0.25, 2.0, 5.0. The detached-KL policy variants used β = 0.1.

## Main results

Greedy controls execute in the simulator. Shown here are compositional layouts at 30% movement disturbance with unseen physics mixtures. The edit column reports paired sampled edits on the same physics family. The full sweep and per-seed results are in the CSVs.

| Configuration | Success | Goal completion | Violation rate | Sampled edits |
| --- | --- | --- | --- | --- |
| Uniform actions | 0.0% | 0.0% | 100.0% | — |
| Formal only, no dynamics | 0.0% | 0.0% | 100.0% | — |
| A · Compact goals | 17.4% | 66.7% | 82.6% | 32.8% |
| B · Natural language | 6.2% | 36.8% | 91.7% | 20.0% |
| C · Formal policy | 12.5% | 54.9% | 86.8% | 22.2% |
| D · Action KL | 13.2% | 54.2% | 85.4% | 22.2% |
| Abstract KL policy | 13.2% | 53.5% | 86.1% | — |
| Reduced imitation + KL | 13.2% | 52.8% | 85.4% | — |
| F · Learned dynamics + goal | 12.5% | 55.6% | 86.8% | — |
| G · Learned dynamics + constraints | 13.9% | 55.6% | 84.7% | 25.0% |
| Process, no invariants | 17.4% | 70.1% | 81.9% | — |
| H · Process + invariants | 20.1% | 66.0% | 79.9% | 30.6% |
| I · Process + action KL | 20.1% | 64.6% | 79.2% | 31.1% |
| Process + abstract KL | 20.1% | 66.0% | 78.5% | 31.7% |
| Uniform prior + learned dynamics | 2.1% | 2.1% | 6.2% | — |
| J · Privileged BFS oracle | 27.1% | 81.2% | 66.7% | 46.7% |

## Paired environmental uncertainty sweep

Rows share layouts, per-step randomness, and model seeds within a comparison. The bootstrap resamples paired episode indices, holding the fitted seeds fixed. Seed variation is separately recorded in the CSVs. The learned-dynamics factorial interaction uses hybrid minus neural minus uniform-with-learned-dynamics plus uniform.

| Noise | IID raw | IID hybrid | Composition raw | Composition hybrid | Hybrid gain, 95% paired CI | Learned-dynamics interaction |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0% | 61.8% | 72.9% | 36.8% | 54.2% | +17.4 pp [+10.4 pp, +25.0 pp] | +15.3 pp [+6.2 pp, +24.3 pp] |
| 10.0% | 50.7% | 56.2% | 25.0% | 39.6% | +14.6 pp [+7.6 pp, +22.2 pp] | +13.2 pp [+5.6 pp, +21.5 pp] |
| 20.0% | 29.2% | 34.0% | 18.8% | 27.1% | +8.3 pp [+1.4 pp, +15.3 pp] | +6.9 pp [-0.7 pp, +14.6 pp] |
| 30.0% | 22.9% | 25.0% | 9.7% | 14.6% | +4.9 pp [+0.7 pp, +9.7 pp] | +3.5 pp [-2.1 pp, +9.0 pp] |
| 40.0% | 18.1% | 21.5% | 5.6% | 12.5% | +6.9 pp [+2.8 pp, +12.5 pp] | +6.9 pp [+2.8 pp, +12.5 pp] |

## Research questions

1. **Complementarity under uncertainty.** On unseen physics, the neural policy, process hybrid, and uniform-prior learned-dynamics policy reached 12.5%, 20.1%, and 2.1% respectively. The paired interaction across five disturbance levels is reported above.

2. **Strong standalone comparison.** On unseen physics the hybrid gained +7.6 pp [+2.8 pp, +13.2 pp] over the formal-only policy and +2.8 pp [-2.8 pp, +8.3 pp] over the compact policy. The compact and natural-language controls use the same latent backbone.

3. **Capability.** From the intermediate to final checkpoints, raw success changed from 4.2% to 12.5%, and the hybrid gain changed from +7.6 pp to +7.6 pp. This measures training progress within one architecture and does not establish scaling to 15M–75M parameters.

4. **Uncertainty.** Compositional gains at the endpoints were +17.4 pp at zero disturbance and +6.9 pp at 40%. Interpret the full curve with episode intervals.

5. **Lightweight guidelines.** The constraints-only hybrid reached 13.9% on unseen physics. Its scores came from predicted event outcomes and observable predicates.

6. **Process versus constraints.** Adding the abstract process to constraints changed unseen-physics success by +6.2 pp. Process-only performance was 17.4%.

7. **Replacing simulator access.** The learned-guidance implementation used no simulator in its scoring path. Its 20.1% success compares with 27.1% for the privileged diagnostic, which itself can fail under stochastic execution.

8. **Use of predictions.** Guidance using the trained world model reached 20.1%; the same scorer using random dynamics reached 11.8%. A uniform action prior with learned dynamics reached 2.1%. These isolate prediction quality and the learned action prior.

9. **Model error.** At matched compute, the random-dynamics and confidence controls reached 11.8% and 11.8%. The archived failed rollout shows a predicted event differing from the observed event when such a case was found. That example alone does not identify the cause of failure.

10. **Raw KL compliance.** The raw action-KL violation rate was 85.4% compared with 86.8% for cross-entropy only on unseen physics.

11. **Guidance dependence.** The guided gain was +6.9 pp for action KL versus +7.6 pp for the cross-entropy policy at the validation-chosen λ. The complete seven-strength sweeps are retained and test outcomes were not used to select λ.

12. **Abstract KL and diversity.** Among successful sampled trials, the fraction with unique action sequences was 100.0% for abstract KL and 100.0% for action KL. Read these together with successful-trial yield in diversity.csv.

13. **Frozen editing.** On unseen physics, raw and guided edited-task success were 22.2% and 30.6%. The guided policy made an appropriate change in 20.0% and retained shared constraints in 35.0%. Editing used zero demonstrations and zero gradient updates.

14. **Formal text, semantics, and compute.** The equivalent numeric score “goal + invariants + process” reached 20.1% versus 20.1% for the formal evaluator. It recombines the same public predicate terms and is a conformance control rather than a second source of knowledge. The compact, natural-language, and formal policy heads compare representation while sharing the trained core.

15. **Evidence for complementarity.** The most informative contrasts are paired changes against raw, uniform-prior learned dynamics, and random dynamics on the same states, plus any gains in observed recovery and held-out edits.

16. **Evidence against.** Null or negative comparisons, any remaining oracle gap, and low sampled editing success limit a claim of reliable cooperation. The results concern this synthetic observable-event architecture.

## Dynamics and protocol

Unseen-physics one-step event NLL averaged 0.892 with one history entry, 0.880 with 32, and 0.884 after shuffling. The diagnostic varies usable history at inference on a shared model trained with multiple context lengths. The 3- and 5-step diagnostics recursively decode modal events under recorded actions.

The movement-noise parameter is the probability of selecting a disturbance mode instead of intended movement. Conditional modes are stall, left slip, right slip, and overstep. Episode-specific hidden profiles and terrain-specific mappings determine the conditional mixture. Hidden object difficulty controls transient pickup failure and fragile interactions can raise an observable damage event. Zero noise gives deterministic transitions.

The predictor estimates a joint distribution over 51 observable displacement and interaction events, not a distribution over arbitrary hidden object states. The formal engine enumerates these learned events exactly for one-step expectation. The three-step control uses modal projections and unguided learned continuation actions for each first-action branch. Its matched control uses model confidence for the same number of branches. The risk variant subtracts the standard deviation of formal score, rather than generic observation uncertainty.

Training mixed expert, recovery, and randomized actions. Trajectories were regenerated in memory from the laid-out seeds. The expert used privileged shortest paths for labels only. Held-out composition tasks and novel physics mixtures were excluded from training. For partial observation, an unseen-layout stress test masks the board outside radius two without fine-tuning a separate policy.

Intermediate checkpoints represent an earlier stage of joint training and include optimizer state for resume. The final heads share a frozen physical representation. Action and abstract KL references and physics probabilities are detached in policy training. The reduced-imitation head uses 0.45 times the action loss. This staged study leaves larger-size scaling, on-policy distillation and LunarLander as future experiments.

## Independent noise and high-success capability controls

The movement comparator preserves the 30% disturbance rate and the population-average disturbance-mode weights. In its independent condition the weights are fixed to the population mean on every surface. The contrast removes the persistent and terrain-specific movement profile while retaining stochastic draws; pickup difficulty stays unchanged. The same layouts, seeds and trained checkpoints are used.

| Movement mechanism | History 1 NLL | History 32 NLL | Unguided success | Hybrid success |
| --- | --- | --- | --- | --- |
| persistent_hidden_profile | 0.896 | 0.851 | 16.0% | 24.3% |
| independent_draws | 0.908 | 0.905 | 5.6% | 11.1% |

The IID capability extension uses the same formal score with either the compact-goal or formal policy head. Each hybrid is paired with its own standalone head.

| Checkpoint | Disturbance | Policy head | Standalone | Hybrid | Gain |
| --- | --- | --- | --- | --- | --- |
| intermediate | 0.0% | A | 49.3% | 57.6% | +8.3 pp |
| intermediate | 0.0% | C | 45.8% | 59.7% | +13.9 pp |
| intermediate | 10.0% | A | 41.7% | 45.8% | +4.2 pp |
| intermediate | 10.0% | C | 34.7% | 43.8% | +9.0 pp |
| final | 0.0% | A | 70.1% | 76.4% | +6.2 pp |
| final | 0.0% | C | 61.8% | 72.9% | +11.1 pp |
| final | 10.0% | A | 52.1% | 57.6% | +5.6 pp |
| final | 10.0% | C | 47.2% | 54.2% | +6.9 pp |

## Artifacts and reproduction

The output directory contains the six matched seed/stage checkpoints and checksum manifest, paired episode records, calibration, policy/edit tables, plots, and representative actual trajectories. The Stage 1 archive is retained separately.

    trained=$(sbatch --parsable v2_train.slurm --output results/uncertain_dynamics_v2_reproduction)
    evaluated=$(sbatch --parsable --dependency=afterok:$trained v2_eval.slurm --output results/uncertain_dynamics_v2_reproduction)
    sbatch --dependency=afterok:$evaluated v2_finalize.slurm results/uncertain_dynamics_v2_reproduction

A verified native offline W&B archive is indexed in wandb-offline.verified.json.
