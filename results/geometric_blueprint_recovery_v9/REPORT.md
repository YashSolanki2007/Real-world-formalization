# V9 · Geometric execution and contact recovery

The formal program now issues a geometric waypoint, movement normal and bounded displacement. Its approach and contact operations use deterministic feedback. Each failure has a bounded recovery branch and a push can enter only when the observed contact precondition holds. A small optional motor network supplies push corrections in the object frame.

## Frozen V8 stage swaps

| Classical stage substitution | Familiar | Held-out expressions | Midpoint-to-weighted edit |
| --- | ---: | ---: | ---: |
| None | 96.7% | 18.9% | 0.0% |
| Approach only | 98.3% | 53.9% | 11.1% |
| Contact only | 96.5% | 58.1% | 0.0% |
| Approach and contact | 98.1% | 75.0% | 59.7% |

The substitutions change only commands issued for the named operations. All three archived neural motors and the V8 interpreter stay frozen. The two-stage swap justifies prioritizing the geometric approach and contact.

## V9 results

### Original 744 scenes

| Controller | Familiar | Held-out expressions | Structural edit | Numerical edit | Feasible axis swap |
| --- | ---: | ---: | ---: | ---: | ---: |
| V9 geometric feedback | 99.0% | 90.8% | 95.8% | 91.7% | 100.0% |
| V9 contact-feedback reference | 99.0% | 95.0% | 100.0% | 87.5% | 100.0% |
| V9 geometry + frozen V8 push | 96.9% | 68.1% | 55.6% | 66.7% | 83.3% |
| V9 learned push · archived states | 98.8% | 95.0% | 100.0% | 95.8% | 100.0% |
| V9 learned push · recovery states | 99.0% | 95.6% | 97.2% | 93.1% | 100.0% |

Recovery versus archived-state training changed held-out success by +0.6 pp (95% CI +0.0 to +2.2). Archived-state learned push versus geometric feedback changed held-out success by +4.2 pp (95% CI +1.1 to +8.1). Archived-state learned push versus the contact-feedback reference changed it by +0.0 pp (95% CI -2.5 to +2.5).

### 744 new scenes from a held-out seed

| Controller | Familiar | Held-out expressions | Structural edit | Numerical edit | Feasible axis swap |
| --- | ---: | ---: | ---: | ---: | ---: |
| V9 geometric feedback | 99.5% | 91.7% | 100.0% | 95.8% | 100.0% |
| V9 contact-feedback reference | 99.5% | 93.3% | 100.0% | 100.0% | 100.0% |
| V9 geometry + frozen V8 push | 98.3% | 61.4% | 54.2% | 86.1% | 87.5% |
| V9 learned push · archived states | 100.0% | 94.2% | 100.0% | 100.0% | 100.0% |
| V9 learned push · recovery states | 99.7% | 92.8% | 100.0% | 97.2% | 100.0% |

Recovery versus archived-state training changed held-out success by -1.4 pp (95% CI -4.0 to +0.0). Archived-state learned push versus geometric feedback changed held-out success by +2.5 pp (95% CI +0.0 to +5.8). Archived-state learned push versus the contact-feedback reference changed it by +0.8 pp (95% CI +0.0 to +2.5).

The additional scene split uses seed 8472139, shares the original task families, and has zero exact physical-scene overlap with the original test and data-generation scenes. Models were frozen before evaluation. Paired intervals use the V6 bootstrap on shared physical scene clusters and neural seeds.

## Recovery training

Each fit used 13,361 shared archived push frames and 6,144 extra frames drawn from either the archived replay or push states visited in closed loop. The recovery pool came from 3,780 training-split trajectories, and 1,785 selected frames met the slow-motion or poor-contact filter. Both treatments use the same public-state teacher, parameter count, three seeds, optimizer draws and 2,400-update budget. The model has 14,498 parameters. All training ran locally on CPU.

## Language intake

The local Qwen probe used 5 calls. A generic union schema ran first. The previously rejected tasks were then retried with the task family supplied by the caller. That family and any mandatory constraints live in the verified task entry point. Qwen supplies the object, region, branch or weight fields. The compiled DSL retains mandatory avoidance and fixed axes. This probe does not test automatic task-family selection.

| Task | Final validation | Physical success |
| --- | --- | ---: |
| familiar/avoid | passed | 6/6 |
| structural/weighted | passed | 6/6 |
| structural/conditional | passed | 3/6 |

The obstacle guard filters closing commands from public geometric clearance. Fixed axes are enforced after the filter. Closed-loop obstacle safety still depends on physical dynamics and sensing, so it is scored from simulator outcomes.

## Artifacts

- [Per-seed physical results](per_seed_metrics.csv), [paired differences](paired_differences.csv), [compute](compute_accounting.csv), [replay manifest](training/pool.json), and [guarded procedure](programs/guarded.procedure)
- [Typed generation attempts](language/typed_generation.json), [generated-program rollouts](language/physical_rollouts.csv), and [reproduction commands](reproduce.md)
- [editable controller](media/editable-controller.mp4), [learned push comparison](media/learned-push-comparison.mp4)
