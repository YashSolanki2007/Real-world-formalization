# V6 · Active formal blueprints for robotic manipulation

The three-seed compiled policy achieved **94.8% on familiar manipulation** and **16.9% on held-out mathematical expressions**. The information-matched numerical controller scored 95.3% and 0.6%. The contact-aware classical controller scored 97.4% and 87.5%.

The main dataset contains 5,162 successful demonstrations, 536,848 transitions and 448,169 unique state/action pairs. Any contact occurred in 7.7% of training steps and object-object contact in 1.3%. The fitted study consumed 0.519 aggregate H200-hours, including pilot and optional fits recorded in Slurm.

The pretraining compiler gate matched 848 independent values and 6,656 finite-difference components. The largest derivative discrepancy was 0.00013. The familiar expert gate ranged from 95.0% to 100.0% by task. Expert failures remain in the episode ledger.

## Frozen closed-loop success

Every phase must satisfy all mandatory clauses in at least seven of its last eight observations. Temporal safety failures are persistent within each phase. The same physical scenes, disturbances and blueprints serve each controller. These percentages include the full task sets.

| Controller | Neural parameters | Familiar | Held-out expressions | Structural edits | Numerical edits | Feasible axis swap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Numerical relations | 261,170 | 95.3% | 0.6% | 0.0% | 69.4% | 18.1% |
| Executed final values + errors | 261,170 | 77.8% | 17.2% | 0.0% | 23.6% | 1.4% |
| Compiled semantics + sensitivities | 261,170 | 94.8% | 16.9% | 0.0% | 72.2% | 75.0% |
| Raw formal structure | 275,274 | 50.0% | 20.8% | 0.0% | 0.0% | 0.0% |
| Complete execution trace | 275,274 | 96.9% | 16.7% | 0.0% | 75.0% | 29.2% |
| Evaluated final values without signed error | 261,170 | 77.1% | 13.3% | 0.0% | 33.3% | 0.0% |
| Sensitivity interface without dependency flags | 261,170 | 95.8% | 32.5% | 0.0% | 70.8% | 95.8% |
| Interleaved refinement | 409,420 | 95.8% | 15.0% | 0.0% | 79.2% | 45.8% |
| Matched-capacity deeper direct | 405,354 | 97.9% | 15.0% | 0.0% | 75.0% | 0.0% |
| Learned-model formal MPC | 288,888 | 56.8% | 6.7% | 0.0% | 37.5% | 45.8% |
| Random neural weights | 261,170 | 2.1% | 1.7% | 0.0% | 0.0% | 0.0% |
| Geometric pushing | 0 | 49.5% | 50.0% | 66.7% | 8.3% | 4.2% |
| Contact-aware classical | 0 | 97.4% | 87.5% | 100.0% | 70.8% | 100.0% |
| Direct objective gradient | 0 | 0.0% | 8.3% | 0.0% | 0.0% | 79.2% |
| Analytical contact MPC | 0 | 42.7% | 66.7% | 58.3% | 29.2% | 100.0% |
| Privileged expert portfolio | 0 | 97.9% | 90.8% | 100.0% | 79.2% | 100.0% |

A, C and D use three independent training seeds. B, E, Y, Z, F and H are single-seed diagnostics. G shares F's learned forecast and D action proposal. Bootstrap intervals resample paired physical scene clusters and training seeds.

| Paired effect | Familiar | Held-out expressions | Structural edits |
| --- | ---: | ---: | ---: |
| D minus A | -0.3 pp (-2.1 to +1.4) | +16.4 pp (+9.7 to +23.3) | +0.0 pp (+0.0 to +0.0) |
| D minus C | +12.1 pp (+7.2 to +17.9) | -0.3 pp (-4.7 to +4.4) | +0.0 pp (+0.0 to +0.0) |
| D minus B | +34.5 pp (+25.3 to +43.8) | -5.0 pp (-12.5 to +2.5) | +0.0 pp (+0.0 to +0.0) |
| D minus E | -1.2 pp (-2.4 to -0.3) | -0.8 pp (-2.5 to +0.0) | +0.0 pp (+0.0 to +0.0) |
| D minus Y | -0.6 pp (-2.4 to +1.2) | -16.7 pp (-24.2 to -10.0) | +0.0 pp (+0.0 to +0.0) |
| D minus Z | +10.1 pp (+5.4 to +15.2) | +2.5 pp (-4.2 to +9.2) | +0.0 pp (+0.0 to +0.0) |
| F minus H | -1.2 pp (-3.0 to +0.6) | +0.0 pp (-2.5 to +2.5) | +0.0 pp (+0.0 to +0.0) |

## Research questions

1. **Contact-rich direct execution.** The compact D policy has 261,170 parameters and scores 94.8% on familiar tasks. The pilot scored 85.0% and triggered the matched larger-data replication.
2. **New mathematical objectives.** Frozen D scores 16.9% across midpoint, weighted position, formation, alignment and conditional specifications. The new three-event ordering suite scores 40.3%.
3. **Sensitivity information.** D minus C on held-out expressions is -0.3 pp (-4.7 to +4.4). The frozen intervention rates are bad gradient 4.2%, incorrect 0.0%, missing 0.8%, no gradient 0.6%, swapped dependencies 0.0%.
4. **Compact records and complete traces.** At the common diagnostic seed, D minus E on held-out expressions is -0.8 pp (-2.5 to +0.0). E has 275,274 parameters. Matched-capacity Y removes dependency flags and Z removes signed errors and violation features.
5. **Neural contribution.** Random weights score 2.1% on familiar scenes. Contact-aware classical control scores 97.4% and direct goal-gradient control scores 0.0%. The interaction and history ablations share the learned weights and physical scenes.
6. **Blueprint contribution.** The matched relational baseline A receives the same numerical fields, sensitivities and object associations. D minus A on new expressions is +16.4 pp (+9.7 to +23.3). Values corrupted in the network input leave the executable scoring program unchanged.
7. **Frozen edits.** D achieves 0.0% on the midpoint-to-weighted edit and 58.3% on the object-dependency swap. Recorded values, thresholds, settling, overshoot and unaffected-object motion are in the edit tables.
8. **Dynamic delegation.** Feasible-axis episodes score 75.0%; deliberately misaligned restrictions score 0.0%. Raw fixed-axis MAE is 0.0982 and executable assignment MAE is 0 in command units. Enforcement is deterministic.
9. **Unknown physics.** D scores 93.1% under unfamiliar physical properties, 79.2% with impulses, 94.4% with observation noise, and 84.7% with imperfect motor execution.
10. **Interleaving.** On frozen structural edits, initial-only success was 0.0%, current-only 0.0%, predicted physical state only 0.0%, with a re-executed forecast 0.0%, and with a shuffled forecast 0.0%. These are single-seed results.
11. **Capacity.** Preregistered efficiency gate requires 85% familiar and 70% held-out expression success. The main D fit averaged 94.8% and 16.9%. The matched comparisons use the same pool and optimization budget within each architecture comparison.
12. **Demonstration efficiency.** Nested data experiments follow the preregistered competence threshold. The report makes a sample-efficiency claim only if a smaller training pool reaches the same measured threshold.
13. **Latency.** D uses 0.476 ms per single control forward on the local CPU, including 0.089 ms for dynamic execution. The simulator has an 80 ms control step.
14. **Transfer.** Contact geometry, frozen mathematical edits and the ablations establish capabilities for the two-dimensional system. The measured manipulation failures, uncertainty under physics changes and classical reference results govern the next transfer decision.

## Artifacts

- [Paired comparisons](paired_differences.csv), [per-seed results](per_seed.csv), [all physical episodes](physical_metrics.csv) and [compute accounting](compute_accounting.csv)
- [Compiler audit](compiler_audit.md), [environment](environment_spec.md), [semantic interface](semantic_interface_spec.md) and [reproduction commands](reproduce.md)
- [Main dataset manifest](main_data/dataset_manifest.json), [checkpoints](checkpoint_manifest.json), [figures](plots/) and [simulator videos](media/)
- [Verified W&B offline archive](wandb/offline.tar.gz)
