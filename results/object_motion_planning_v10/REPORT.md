# V10 · Object-motion planning and contact prediction

The two-move planner reached **91.5%** on 200 locked coordination scenes, up from **52.5%** with V9 contact feedback. On the disturbance set, nominal two-move planning reached **43.5%** and the observation-history predictor reached **44.0%**. All systems shared the V9 feedback motor.

| Controller | Coordination | Disturbance | Coupled edits | Original structural edit | Obstacle violation on disturbance set |
| --- | ---: | ---: | ---: | ---: | ---: |
| V9 contact feedback | 52.5% | 38.5% | 61.1% | 100.0% | 0.0% |
| V10 one-move nominal | 91.5% | 40.5% | 70.8% | 100.0% | 0.0% |
| V10 two-move nominal | 91.5% | 43.5% | 72.2% | 100.0% | 0.0% |
| Two-move + immediate recovery | 91.5% | 43.5% | 72.2% | 95.8% | 0.0% |
| Two-move without command filter | 91.5% | 44.0% | 72.2% | 100.0% | 1.0% |
| Contact model · current observations | 82.0% | 45.5% | 75.9% | 95.8% | 0.0% |
| Contact model · observation history | 79.3% | 44.0% | 74.5% | 95.8% | 0.0% |
| Contact-stress model · current observations | 71.2% | 39.8% | 49.5% | 77.8% | 0.0% |
| Contact-stress model · observation history | 76.0% | 37.7% | 55.1% | 81.9% | 0.0% |

Coordination and disturbance each have 200 locked scenes, split evenly across four objective families. Coupled edits use 72 scenes. Composition fixtures have verified geometric endpoints, and the study measures closed-loop reachability separately. The original regression suite evaluates 504 episodes across familiar, structural, structural edit, axis swap, and robustness suites. Learned rows average the three frozen model seeds. Paired confidence intervals resample scenes and, when applicable, training seeds.

## What changed coordination

One move versus V9 changed coordination by **+39.0 pp (95% CI +32.0 to +46.5)**. Two moves versus one changed it by **+0.0 pp (95% CI -2.5 to +2.5)**, and changed disturbed task success by **+3.0 pp (95% CI -0.5 to +7.0)**. The planner compares public-state object corrections, applies a bounded geometric prediction, and replans at procedural boundaries. It uses no simulator calls for candidate scoring. It executes the first move of the selected sequence.

| Coordination objective | V9 | One move | Two moves | Contact history |
| --- | ---: | ---: | ---: | ---: |
| formation | 80.0% | 94.0% | 94.0% | 88.7% |
| anchor b | 10.0% | 92.0% | 96.0% | 43.3% |
| center and separation | 100.0% | 100.0% | 100.0% | 100.0% |
| two links | 20.0% | 80.0% | 76.0% | 85.3% |

The decision traces retain the previous predicted and current realized goal error at the next planning event, along with the bound object, candidate count and per-requirement margins. The maximum actual candidate budget was 30 predictions per event.

## Physical response, disruption and safety

Under disturbance, early replanning changed nominal success by +0.0 pp (95% CI +0.0 to +0.0). The history model changed success by +0.5 pp (95% CI -4.8 to +5.5) against its matched nominal planner and by -1.5 pp (95% CI -5.8 to +2.8) against the current-observation model. The proposed recovery target was a gain of at least five points over matched nominal planning with no additional violations.

A separate edit diagnostic switches the task while V9 is actually pushing in contact. Both arms use the same V9 motion before the edit. Edited-phase success was 17/24 for V9 and 21/24 for the two-move planner. This intervention scores the new phase, since the old task was interrupted.

- **Initial.** 12,000 training and 3,000 calibration pushes. Productive contact occurred in 99.4% of training pushes. The history model's mean calibration displacement error was 24.3 mm. The nominal displacement model's calibration error was 30.6 mm.
- **Contact-stress follow-up.** 12,000 training and 3,000 calibration pushes. Productive contact occurred in 72.3% of training pushes. The history model's mean calibration displacement error was 37.5 mm. The nominal displacement model's calibration error was 42.4 mm.

The first response collection rarely lost productive contact. The matched follow-up added off-axis starts, obstacles and opposing disturbances at the same sample and model budget. It was an exploratory repeat on the same frozen benchmark. The learned scalar uncertainty is an estimate of expected displacement error. It does not certify coverage under distribution shift.

The disturbance set had **0.0%** safety failures with the V9 command filter and **1.0%** with that filter disabled. Both comparators retained the same predicted geometric clearance test and exact fixed-axis assignments. These are empirical simulator results.

On the exact same 200 states with the same latent physical parameters, the two-move planner succeeded at 94.0% before adding the impulse schedule and 43.5% with the impulses. This isolates the shock effect from the wider shape and physical parameter distribution in the disturbance cohort.

The exact disjoint-region check correctly identified **32/32** contradictory goal pairs and issued **0/16** false certificates on overlapping controls. Certified episodes issued zero motor commands. Other budget-exhausted scenes report that the planner found no admissible move within its search.

## Language without task-family labels

Qwen handled 64 unambiguous requests and 16 ambiguity probes in each mode across 32 batched model calls. Each program was evaluated on 2,048 public-state probes, with separate checks for rule kinds and fixed axes. The finite test supports equivalence on these probes. It does not certify arbitrary natural-language intent.

| Language representation | Correct supported requests | Syntactically valid requests | Ambiguous requests clarified |
| --- | ---: | ---: | ---: |
| V9 task forms | 16/64 (25.0%) | 31/64 | 14/16 |
| V10 compositional grammar | 45/64 (70.3%) | 50/64 | 11/16 |

The six preselected translated task descriptions represented 36 closed-loop episodes. Generated programs succeeded on **18/36** requested trials, with **18/36** reaching execution. The matched handwritten programs succeeded on **33/36**. Incorrect translations remained in the denominator. Language generation stayed outside the physical control loop.

## Compute and artifacts

All motor evaluations and compact model training ran locally on CPU using the original simulator. Models each have 29,688 parameters. The timing probe uses single-scene runs and measures planning events separately from the 80 ms simulator control interval.

| Controller | Median batch-one planning event | p95 batch-one planning event |
| --- | ---: | ---: |
| V10 one-move nominal | 0.64 ms | 0.73 ms |
| V10 two-move nominal | 1.26 ms | 1.29 ms |
| Contact model · observation history | 1.39 ms | 1.50 ms |

- [Per-seed results](per_seed_metrics.csv), [paired effects](paired_differences.csv), [event accounting](planning_accounting.csv), [same-scene impulse controls](same_scene_impulse_controls.csv), [training inventory](training/model_inventory.json), and [compute](compute_accounting.csv)
- [Scene lock](protocol/scene_lock.json), [language prompts and outputs](language/generations.json), [robot execution of generated programs](language/physical_rollouts.json), [edits during contact](evaluation/contact_interruptions.json), and [blocked fixtures](evaluation/blocked.json)
- [formation anchored object](media/formation-anchored-object.mp4), [coupled blueprint edit](media/coupled-blueprint-edit.mp4), [nominal vs learned prediction](media/nominal-vs-learned-prediction.mp4)
- [Reproduction commands](reproduce.md)
