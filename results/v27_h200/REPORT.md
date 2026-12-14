# V27 · Physics-grounded representations for frozen small language models

The matched study used 105 held-out states, five physical systems and three scenario seed groups. Each model saw the same underlying observations. The motor for each system was trained once by supervised nominal imitation and then frozen. There was no policy optimization during evaluation. The report and raw files use one-step acceleration error for block, incline and spring, post-impact cart speed error for impact, and shoulder angular acceleration error for the articulated arm.

The comparison divides each method's MAE by the frozen motor MAE within each family, then averages families equally. Lower is better. The 200 ms experiment executes a frozen state-feedback motor with the selected first-tick command difference held as a bounded force or torque offset. Impact evaluates one collision event. The deterministic inverse recomputes its correction each tick.

## Model size and input representation

| Method | 0.5B | 1.5B | 3B | 7B |
|---|---:|---:|---:|---:|
| A · Raw + environment | 1.000 | 1.000 | 0.985 | 1.001 |
| B · Symbolic equations | 1.000 | 1.000 | 1.470 | 1.042 |
| C · Evaluated numbers | 1.000 | 0.957 | 0.931 | 0.361 |
| D · Typed physical representation | 1.000 | 1.000 | 1.471 | 0.775 |
| E · Typed + pre/post physics | 1.000 | 0.979 | 1.549 | 0.775 |
| F · Pre/post + discrepancy memory | 1.000 | 1.000 | 1.472 | 0.811 |
| G · Deterministic inverse | 0.200 | 0.200 | 0.200 | 0.200 |
| H · Frozen nominal motor | 1.000 | 1.000 | 1.000 | 1.000 |
| I · Pre/post without abstract context | 1.000 | 1.000 | 1.655 | 0.852 |
| J · Pre/post with wrong physics | 1.000 | 1.000 | 1.966 | 1.199 |
| K · Raw + calculator products | 1.000 | 1.000 | 1.032 | 1.016 |
| L · Pre/post with a missing relationship | 1.000 | 0.980 | 1.851 | 0.979 |
| N · Pre/post with a coefficient edit | 1.000 | 0.978 | 1.575 | 0.975 |
| Gm · Deterministic inverse + memory | 0.006 | 0.006 | 0.006 | 0.006 |

| Method | 0.5B | 1.5B | 3B | 7B |
|---|---:|---:|---:|---:|
| 200 ms error · A | 1.000 | 1.000 | 0.990 | 1.001 |
| 200 ms error · C | 1.000 | 0.962 | 0.946 | 0.433 |
| 200 ms error · D | 1.000 | 1.000 | 1.411 | 0.825 |
| 200 ms error · E | 1.000 | 0.978 | 1.451 | 0.825 |
| 200 ms error · F | 1.000 | 1.000 | 1.410 | 0.807 |
| 200 ms error · G | 0.188 | 0.188 | 0.188 | 0.188 |
| 200 ms error · H | 1.000 | 1.000 | 1.000 | 1.000 |
| 200 ms error · Gm | 0.009 | 0.009 | 0.009 | 0.009 |

## Matched model-size gaps

The reported intervals resample paired scenarios and seed groups within each family. A negative gap favors the smaller model's grounded input. The operational proximity margin is 0.10 units on the normalized scale. This is a descriptive margin.

| Comparison | Error gap | Paired 95% interval |
|---|---:|---:|
| 0.5B grounded vs 7B Raw + environment | -0.001 | [-0.004, +0.000] |
| 0.5B grounded vs 7B Typed + pre/post physics | +0.225 | [+0.099, +0.376] |
| 1.5B grounded vs 7B Raw + environment | -0.022 | [-0.087, +0.000] |
| 1.5B grounded vs 7B Typed + pre/post physics | +0.204 | [+0.052, +0.366] |
| 3B grounded vs 7B Raw + environment | +0.548 | [+0.144, +0.992] |
| 3B grounded vs 7B Typed + pre/post physics | +0.775 | [+0.340, +1.289] |

## Qwen 3B physical outcomes

| System | Unit | H original | A raw | C evaluated | D typed | E pre/post | F memory | G math | G + memory |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| block | m/s² | 0.656 | 0.648 | 0.788 | 1.776 | 1.783 | 1.725 | 0.278 | 0.000 |
| incline | m/s² | 11.667 | 10.850 | 11.080 | 10.385 | 10.127 | 8.769 | 0.350 | 0.000 |
| spring | m/s² | 3.064 | 3.006 | 2.206 | 2.672 | 2.652 | 2.659 | 0.298 | 0.000 |
| impact | m/s | 0.377 | 0.388 | 0.295 | 0.388 | 0.388 | 0.420 | 0.053 | 0.010 |
| arm | rad/s² | 2.683 | 2.683 | 2.683 | 4.985 | 6.085 | 5.353 | 0.821 | 0.004 |

Physical command changes establish behavioral sensitivity. In the table below each comparison uses the same measured inputs and initial state. The wrong-physics edit changes force signs or restitution inside the model. It never changes the simulated plant.

| Intervention | Changed commands vs E | Normalized first-step MAE |
|---|---:|---:|
| Typed physical representation | 21/105 | 1.471 |
| Pre/post + discrepancy memory | 44/105 | 1.472 |
| Pre/post without abstract context | 51/105 | 1.655 |
| Pre/post with wrong physics | 65/105 | 1.966 |
| Pre/post with a missing relationship | 57/105 | 1.851 |
| Pre/post with a coefficient edit | 64/105 | 1.575 |

A change is counted when it exceeds 0.05 in the physical command's own units. A reported equation dependency is provenance for the executable computation. The LLM's decision may use that evidence to a different degree. The motor applies valid bounded corrections. Preservation, abstention and invalid responses retain or restore the original command as documented in the raw records.

In 42/92 changed 3B pre/post decisions, the command matched a supplied target or predicted outcome number within 0.001 while differing from the inverse command by more than 0.1 in actuator units. The count identifies numerical matches consistent with mixing command and outcome quantities.

## Structured validity, action changes, and prediction

| Model | E valid | E changed | First-step E world-model prediction MAE (normalized) |
|---|---:|---:|---:|
| 0.5B | 105/105 | 0/105 | 0.204 |
| 1.5B | 7/105 | 1/105 | 0.204 |
| 3B | 105/105 | 92/105 | 0.204 |
| 7B | 105/105 | 36/105 | 0.203 |

## Computation

| Size | Parameters | Batch decode p50 (s) | Peak allocated (GiB) |
|---|---:|---:|---:|
| 0.5B | 494,032,768 | 0.71 | 2.01 |
| 1.5B | 1,543,714,304 | 0.44 | 4.92 |
| 3B | 3,085,938,688 | 0.84 | 8.47 |
| 7B | 7,615,616,512 | 1.26 | 18.44 |

## Go1 escalation

The predefined simpler-system gate fell short. 0/5 families cleared both first-step improvement thresholds. The arm improved -126.8% versus the nominal motor. The four continuous systems improved -55.6% jointly over short feedback rollouts. The 3B matched structured validity was 100.0%.

## Fresh command-interface follow-up

These 60 new scenarios use the same frozen motors. Raw and grounded selectors receive identical commands with randomized labels. The grounded selector also sees evaluated outcomes and goal errors. The wrong-physics selector receives the same commands and different predicted outcomes. The outcome-aware oracle selects only from the shared candidate set and uses post-execution ground truth offline.

| Interface | 0.5B | 1.5B | 3B | 7B |
|---|---:|---:|---:|---:|
| Raw command selection | 0.478 | 0.284 | 0.402 | 0.525 |
| Grounded command selection | 0.502 | 0.359 | 0.184 | 0.109 |
| Wrong-physics command selection | 0.473 | 0.506 | 0.537 | 0.593 |
| Grounded with observable discrepancy | 0.640 | 0.421 | 0.208 | 0.043 |
| Free scalar with explicit unit and command key | 1.000 | 0.979 | 0.935 | 0.196 |
| Deterministic minimum predicted goal error | 0.115 | 0.115 | 0.115 | 0.115 |
| Deterministic selection with observed discrepancy | 0.006 | 0.006 | 0.006 | 0.006 |
| Offline oracle within candidates | 0.006 | 0.006 | 0.006 | 0.006 |
| Original motor | 1.000 | 1.000 | 1.000 | 1.000 |

| Input | Wrong physics changed choices | Grounding changed choices vs raw |
|---|---:|---:|
| 0.5B | 2/60 | 5/60 |
| 1.5B | 18/60 | 18/60 |
| 3B | 25/60 | 25/60 |
| 7B | 45/60 | 49/60 |

| Grounded choice compared with 7B grounded choice | Gap | Paired 95% interval |
|---|---:|---:|
| 0.5B | +0.392 | [+0.210, +0.623] |
| 1.5B | +0.250 | [+0.092, +0.465] |
| 3B | +0.074 | [-0.004, +0.174] |

The secondary choice interface cleared the same control gate on fresh states. It achieved 5/5 threshold wins, +87.7% arm improvement, and +71.5% short feedback-rollout improvement.

The saved-state pilot uses a damped one-leg inverse Jacobian to translate a commanded vertical toe displacement into bounded edits of three joint targets. The other legs retain their original commands. Each simulator branch restores the identical initial pose and velocity and applies a single corrected tick. The original V24 policy controls the remaining 500 ms horizon.

| Go1 variant | Modified | Mean toe deficit (mm) | Falls at 500 ms |
|---|---:|---:|---:|
| H | 0/56 | 19.63 | 23 |
| A | 21/56 | 18.92 | 22 |
| E | 16/56 | 18.90 | 22 |
| G | 32/56 | 18.34 | 22 |
| random | 16/56 | 19.59 | 22 |

Qwen returned a single exact option letter in 112 responses. The JSON-only score preserved all commands. The main Go1 table accepts an exact bare enum letter and retains the original model text and strict score.

Grounding improved the observed deficit by 0.72 mm (3.7%) versus V24 and by 0.02 mm versus raw option selection. The result fell short of the 1 mm and 5% full-course gate.

## Artifacts

- [Reproduction](../../v27/README.md)
- [Model-size comparison](plots/model-size.png)
- [Command-interface follow-up](plots/command-interfaces.png)
- [Verified model versions](verified-models.json)
- [Per-system and physics-edit plots](plots/systems-and-edits.png)
- [Go1 pilot plot](plots/go1-pilot.png)
- [Go1 pilot records](go1-scores.json)
- [Preregistered gate](protocol.json)
- [Example executable blueprint](blueprints/block-base.phys)
- [Slurm receipt](slurm.tsv)
- [Nominal policy gates](nominal-fit.json)
