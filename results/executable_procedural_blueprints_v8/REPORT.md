# V8 · Executable procedural blueprints

The frozen verified neural executor achieved **18.9%** on held-out expressions and **0.0%** on the midpoint-to-weighted edit. The matched classical executor used the same program and instruction interpreter and reached **89.2%** and **95.8%**. Qwen produced executable programs for **7/9** selected task descriptions.

## Frozen controller results

| Controller | Motor parameters | Familiar | Held-out expressions | Structural edit | Numerical edit | Feasible axis swap | Dependency swap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V6.1 scaled numerical | 1,019,954 | 93.9% | 10.3% | 0.0% | 68.1% | 56.9% | 55.6% |
| V7 environmental | 491,354 | 95.5% | 17.8% | 0.0% | 70.8% | 40.3% | 58.3% |
| V7 environmental + procedural | 491,354 | 93.9% | 15.8% | 0.0% | 65.3% | 38.9% | 54.2% |
| V8 verified + neural | 497,030 | 96.7% | 18.9% | 0.0% | 75.0% | 63.9% | 65.3% |
| V8 Qwen + neural (subset) | 497,030 | 66.7% | 20.0% | — | 83.3% | — | — |
| V8 verified + classical | 0 | 98.4% | 89.2% | 95.8% | 70.8% | 100.0% | 62.5% |
| Original contact-aware classical | 0 | 97.4% | 87.5% | 100.0% | 70.8% | 100.0% | 66.7% |

Verified systems and archived references use the full 744-episode V6 benchmark. Qwen uses six preselected scenes per task across nine descriptions. Its table row includes rejected programs as failed trials. A dash indicates that the suite was outside the Qwen generation subset. Neural rates average the original three training seeds.

| Paired comparison | Familiar | Held-out expressions | Structural edit |
| --- | ---: | ---: | ---: |
| V8 verified neural minus V7 environmental | +0.7 pp (95% CI -0.7 to +2.2) | +1.1 pp (95% CI -1.9 to +3.6) | +0.0 pp (95% CI +0.0 to +0.0) |
| V8 verified neural minus V7 environmental + procedural | +1.6 pp (95% CI +0.2 to +3.2) | +3.1 pp (95% CI -2.5 to +9.2) | +0.0 pp (95% CI +0.0 to +0.0) |
| V8 verified neural minus V8 verified + classical | -1.0 pp (95% CI -2.6 to +0.3) | -70.3 pp (95% CI -78.3 to -61.1) | -95.8 pp (95% CI -100.0 to -87.5) |
| V8 verified neural minus Original contact-aware classical | -0.4 pp (95% CI -1.5 to +0.6) | -68.6 pp (95% CI -76.9 to -59.2) | -100.0 pp (95% CI -100.0 to -100.0) |

Paired bootstrap intervals resample matched physical scene clusters and the three motor seeds following V6. The table reports raw means. Paired estimates give shared scene clusters equal weight.

| Controller | Midpoint | Weighted position | Formation | Alignment | Conditional | Edited phase alone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V7 environmental | 0.0% | 0.0% | 0.0% | 88.9% | 0.0% | 0.0% |
| V7 environmental + procedural | 0.0% | 0.0% | 0.0% | 79.2% | 0.0% | 0.0% |
| V8 verified + neural | 0.0% | 0.0% | 5.6% | 88.9% | 0.0% | 0.0% |
| V8 verified + classical | 100.0% | 100.0% | 66.7% | 100.0% | 79.2% | 95.8% |
| Original contact-aware classical | 100.0% | 100.0% | 66.7% | 95.8% | 75.0% | 100.0% |

## Language generation

The installed **Qwen3-8B** Instruct-capable checkpoint used Q4_K_M quantization and had **8,190,735,360 parameters**. There was no cached Qwen2.5-7B-Instruct checkpoint in the authorized project directory. This run made **13 calls** for 9 descriptions, including 4 repairs. The compiler accepted 9 first responses. The complete release gate accepted 7 initially and 7 after repairs.

| Generation task | Attempts | Syntax/type valid | Constraints preserved | Objective correct | Procedure issues an instruction | Executed |
| --- | ---: | --- | --- | --- | --- | --- |
| familiar/place_a | 1 | yes | yes | yes | yes | yes |
| familiar/avoid | 3 | yes | no | no | yes | no |
| familiar/separate | 1 | yes | yes | yes | yes | yes |
| numerical_edit/place_a | 1 | yes | yes | yes | yes | yes |
| structural/midpoint | 1 | yes | yes | yes | yes | yes |
| structural/weighted | 1 | yes | yes | yes | yes | yes |
| structural/formation | 1 | yes | yes | yes | yes | yes |
| structural/alignment | 1 | yes | yes | yes | yes | yes |
| structural/conditional | 3 | yes | yes | no | yes | no |

Accepted outputs contained **1 distinct procedure body**. 7/7 reproduced the generic procedure from the training-family prompt examples. This tests generation of new mathematical sections and reuse of a known procedure. The run provides no evidence of useful new procedure synthesis.

The independent validator compares signed mandatory margins and rule types on perturbed public states. It requires the same fixed axes and throughout-episode safety obligations, consistent mathematical objectives, and reachable physical instructions. The obstacle program supplied a terminal condition where the request required continuous avoidance. The conditional program’s final repair required B in both branches. Rejected programs have no rollout and still count in all-requested success. The probe is finite.

| Same Qwen-requested scenes | Across all requested tasks | Conditional on valid Qwen programs |
| --- | ---: | ---: |
| Verified handwritten | 53.1% | 54.0% |
| Qwen-generated | 42.6% | 54.8% |

Paired Qwen minus verified over all requested episodes was -3.2 pp (95% CI -6.9 to +1.4). The same comparison conditional on valid generation was +1.1 pp (95% CI +0.0 to +5.6).

## Instruction execution and failure stages

Approach completion uses interpreter records. Target contacts use native simulator events only after rollout. Productive contact requires projected object speed above 0.025 m/s. Sustained pushing requires three consecutive productive contact samples on the same target. Timeout rates divide expired physical instructions by issued physical instructions.

| Executor | Suite | Approach completed | Target contacted | Productive contact | Sustained pushing | Physical instruction timeouts |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| V8 verified + neural | familiar | 98.0% | 100.0% | 100.0% | 86.8% | 0.4% |
| V8 verified + neural | structural | 20.1% | 57.5% | 49.7% | 31.4% | 31.4% |
| V8 verified + neural | structural edit | 1.4% | 72.2% | 52.8% | 19.4% | 37.9% |
| V8 verified + classical | familiar | 99.2% | 100.0% | 100.0% | 93.8% | 0.1% |
| V8 verified + classical | structural | 89.4% | 100.0% | 100.0% | 84.2% | 0.0% |
| V8 verified + classical | structural edit | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% |

On the same observed state at the existing edit tick, changing the objective altered the selected correction by an average **0.105 m** and changed the neural command by a mean absolute **0.248** normalized units over 6 preselected scenes for seed 1741. The benchmark phase reset discards stale instruction state and applies the existing V6 safety-history rule. This edit made zero language-model calls.

| Frozen instruction intervention | Correct success | Intervened success | Same-state action MAE |
| --- | ---: | ---: | ---: |
| instruction mask | 25.0% | 4.2% | 0.104 |
| bad object | 25.0% | 25.0% | 0.168 |
| bad operation | 25.0% | 12.5% | 0.114 |

The instruction interventions use 24 matched episodes and one retained seed. They change only network input. A change in commands establishes dependence on the input. Rollout success is reported separately.

## Physical robustness

| Controller | Unfamiliar physics | Impulses | Observation noise | Motor noise | Extrapolated target |
| --- | ---: | ---: | ---: | ---: | ---: |
| V7 environmental | 91.7% | 79.2% | 97.2% | 88.9% | 98.6% |
| V7 environmental + procedural | 90.3% | 68.1% | 93.1% | 93.1% | 97.2% |
| V8 verified + neural | 91.7% | 79.2% | 95.8% | 91.7% | 95.8% |
| V8 verified + classical | 91.7% | 79.2% | 100.0% | 95.8% | 91.7% |
| Original contact-aware classical | 91.7% | 79.2% | 100.0% | 87.5% | 91.7% |

## Compute and latency

Motor training used **13.9 allocated H200-minutes**. Hyak completed the original job, but the stream disconnected after the first checkpoint was received. The two missing seeds were repeated at identical settings using durable Slurm jobs. The reported total includes all allocations. Exactly three frozen fits enter the comparison.

Local Qwen generation took **186.8 s** wall time, including **177.0 s** of measured prefill and decoding on the local GPU. The average cost was 20.75 s per requested description, including repairs. Across the 126 actually executed neural rollouts of 104 control ticks each, it amortized to 14.25 ms per executed tick. This is a cost accounting average. Generation runs before the first action.

| Executor | Interpreter (ms) | Environmental processing + motor (ms) | Neural forward (ms) | Observation to enforced command (ms) |
| --- | ---: | ---: | ---: | ---: |
| V8 verified + neural | 0.266 | 0.734 | 0.542 | 1.041 |
| V8 verified + classical | 0.190 | 0.052 | — | 0.264 |

Latency is batch-one local CPU timing, averaged across seed medians after warmup. The simulated interval is 80 ms.

## Research conclusions

1. Compared with V7 environmental conditioning, executable instruction decomposition changed held-out success by +1.1 pp (95% CI -1.9 to +3.6).
2. The same neural executor achieved 18.9% across held-out objectives and 0.0% on midpoint.
3. A frozen definition edit changed the selected correction and action on identical observed histories. Full edit success was 0.0%.
4. Pretrained Qwen generated 7 programs that passed the complete gate. It reused the prompt procedure in 7 accepted programs.
5. The language model ran only during initialization and repair. The exact same validated program was reused across scenes and seeds.
6. The motor model learned actions conditioned on generic operation and body fields. The stage metrics quantify how successfully those actions made contact and moved objects in novel tasks.
7. The matched classical executor achieved 89.2% on held-out objectives with the same interpreter, which isolates the physical executor as a substantial source of the observed gap.
8. The interpreter evaluates requirements and Jacobians, computes bounded object corrections, selects eligible bodies, and advances typed instructions. The neural executor generates continuous commands.
9. The 497,030-parameter motor reached 96.7% familiar and 18.9% held-out success against the 85% and 70% thresholds. The language model is a separately counted component.

![Matched motor training and validation curves](plots/learning-curves.png)

## Artifacts

- [Language](formal_language_spec.md), [instruction semantics](instruction_semantics_spec.md), [interpreter source](interpreter_source/interpreter.py), [annotation audit](training_annotation_audit.md), and [verification](program_verification.json)
- [Qwen prompts and raw programs](qwen/generation_records.json), [task metrics](qwen/task_metrics.csv), [verified seed 1741 trace](instruction_traces/verified-1741.npz), and [same-state edit diagnostics](structural_edit_same_state.csv)
- [Per-seed results](per_seed_metrics.csv), [paired intervals](paired_differences.csv), [all episodes](physical_episodes.csv), [latency](inference_latency.csv), [compute](compute_accounting.csv), and [frozen checkpoints](checkpoint_manifest.json)
- [verified procedure](media/verified-procedure.mp4), [frozen midpoint to weighted edit](media/frozen-midpoint-to-weighted-edit.mp4), [neural versus matched classical](media/neural-versus-matched-classical.mp4), [qwen generated procedure](media/qwen-generated-procedure.mp4)
- [Verified offline W&B archive](wandb/offline.tar.gz) and [reproduction commands](reproduce.md)
