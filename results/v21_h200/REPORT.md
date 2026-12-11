# Executable formal blueprints for compositional control

## Design

A typed DSL resolves selectors and schedules closed-loop skills. The instructor maps grounded geometric subgoals to physical commands, and the executor turns those commands into bounded actions. The physical-only models trained on sampled states and commands, separate from all evaluation programs. A separate simulator evaluator scores the final objects and contents of the gripper. Object colors are structured oracle attributes.

```mermaid
flowchart LR
    Source[Typed task program] --> VM[DSL runtime]
    Scene[Structured perception] --> VM
    VM --> Instructor[Instructor]
    Instructor --> Executor[Motor policy]
    Executor --> Sim[Continuous simulator]
    Sim --> Scene
    Sim --> Check[Independent final-state checker]
```

## Primary results

For each method the means and approximate 95% t intervals summarize the three seeds. Each seed has a disjoint scene bank. Physical obstacles and velocity disturbances are scored separately from semantic generalization. The task policies were evaluated frozen. The t interval collapses when all three seeds have identical success rates. These intervals describe the observed seeds and provide limited information about new scenes.

| System | Deployed neural params | Semantic success (95% CI) | New nested selectors | New skill compositions | Structural tasks | Obstacle | Disturbance |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · End-to-end neural | 27,032 | 1.2% [0.0%, 6.5%] | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| B · Neural hierarchy | 32,733 | 1.2% [0.0%, 6.5%] | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| C · Static Python + classical motor | 0 | 100.0% [100.0%, 100.0%] | 100.0% | 100.0% | 100.0% | 66.7% | 100.0% |
| D · DSL + classical instructor + neural motor | 5,701 | 100.0% [100.0%, 100.0%] | 100.0% | 100.0% | 100.0% | 66.7% | 100.0% |
| E · DSL + learned instructor and motor | 11,530 | 100.0% [100.0%, 100.0%] | 100.0% | 100.0% | 100.0% | 66.7% | 100.0% |
| F · DSL with learned target selection | 28,503 | 39.5% [16.4%, 62.7%] | 26.7% | 0.0% | 26.7% | 66.7% | 100.0% |
| G · DSL + classical control | 0 | 100.0% [100.0%, 100.0%] | 100.0% | 100.0% | 100.0% | 66.7% | 100.0% |

E, D, and G had identical task outcomes. In this benchmark a learned instructor gave no success-rate improvement over the classical instructor. G achieved the same result with zero learned parameters. The experiment demonstrates reuse of trained motor skills under new symbolic programs.

## Diagnostics and efficiency

| System | Familiar | Unseen positions | Unseen colors | Relational | Longer sequences | Mean task time | Contacts with obstacles/bounds |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0.0% | 0.0% | 0.0% | 5.6% | 0.0% | 48.7 s | 9985 |
| B | 6.7% | 0.0% | 0.0% | 0.0% | 0.0% | 44.1 s | 947 |
| C | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 6.5 s | 169 |
| D | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 6.5 s | 170 |
| E | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 6.6 s | 169 |
| F | 80.0% | 100.0% | 33.3% | 27.8% | 0.0% | 5.9 s | 0 |
| G | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 6.5 s | 169 |

Grasp metrics below use pickup episodes. Placement error includes failed placement tasks. Navigation and reach errors use the last goal distance recorded for each skill in a task.

| System | Grounding | Any grasp on pickup | Correct grasp on pickup | Placement error | Navigation error | Reach error | Timeouts |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | — | 11.1% | 1.9% | 3.980 m | — | — | 57/87 |
| B | 10.3% | 3.7% | 1.9% | 4.012 m | — | — | 40/87 |
| C | 100.0% | 100.0% | 100.0% | 0.134 m | 0.063 m | 0.068 m | 1/87 |
| D | 100.0% | 100.0% | 100.0% | 0.143 m | 0.067 m | 0.069 m | 1/87 |
| E | 100.0% | 100.0% | 100.0% | 0.157 m | 0.072 m | 0.044 m | 1/87 |
| F | 42.5% | 100.0% | 42.6% | 2.046 m | 0.072 m | 0.043 m | 3/87 |
| G | 100.0% | 100.0% | 100.0% | 0.134 m | 0.063 m | 0.068 m | 1/87 |

Primitive completion and valid transitions are counted from the interpreter trace. Transition validity checks whether each recorded transition belongs to the declared skill graph. The command columns measure mean absolute deviation from proportional-control reference values during rollouts. Grounding accuracy uses the full sequence of reported targets, except the unordered set in the repeat task.

| System | Navigate | Reach | Grasp | Carry | Release | Valid transitions | Instructor command MAE | Motor action MAE | Success given completed primitives¹ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C | 111/111 | 111/111 | 111/111 | 56/57 | 56/56 | 445/445 | 0.003 | 0.000 | 100.0% |
| D | 111/111 | 111/111 | 111/111 | 56/57 | 56/56 | 445/445 | 0.003 | 0.027 | 100.0% |
| E | 111/111 | 111/111 | 111/111 | 56/57 | 56/56 | 445/445 | 0.016 | 0.027 | 100.0% |
| F | 117/117 | 117/117 | 117/117 | 63/63 | 63/63 | 477/477 | 0.017 | 0.028 | 44.0% |
| G | 111/111 | 111/111 | 111/111 | 56/57 | 56/56 | 445/445 | 0.003 | 0.000 | 100.0% |

¹ The interpreter reported completion. An independent final-state check can still fail after a wrong selection.

| System | Interpreter per step | Perception per step | Instructor per prediction | Executor per step |
|---|---:|---:|---:|---:|
| A | 0.0 µs | 11.4 µs | 58.4 µs | 0.0 µs |
| B | 0.0 µs | 12.8 µs | 65.1 µs | 1.9 µs |
| C | 1.7 µs | 11.2 µs | 9.9 µs | 4.1 µs |
| D | 1.7 µs | 11.2 µs | 9.5 µs | 3.7 µs |
| E | 1.7 µs | 13.7 µs | 4.3 µs | 3.6 µs |
| F | 7.8 µs | 10.1 µs | 3.8 µs | 3.1 µs |
| G | 1.7 µs | 11.1 µs | 9.7 µs | 4.1 µs |

Per-step costs divide batch wall time by active environments and measure throughput on the local CPU. A's end-to-end prediction appears in the instructor column. F's interpreter time includes neural ranking. Slurm training used a single H200 in each job. Archived W&B runs and GPU samples are retained with model artifacts.

- `gpu.csv` sampled 99 GPU observations with 30.3% mean utilization including startup and validation.
- `gpu-baselines.csv` sampled 51 GPU observations with 40.3% mean utilization including startup and validation.
- Slurm job 613746 took 00:01:46 and reported completed.
- Slurm job 613777 took 00:01:00 and reported completed.

| System E capacity | Trainable/deployed params | Samples per model per seed | Semantic success | Estimated generalization gap |
|---|---:|---:|---:|---:|
| Width 64 | 11,530 | 3,481,600 | 100.0% | 0.0% |
| Width 128 | 39,434 | 3,481,600 | 100.0% | 0.0% |

| Training | Seeds with receipts | Total task demonstrations | Total simulator transitions for training | Total optimizer wall time |
|---|---:|---:|---:|---:|
| Physical skills (all capacities) | 3 | 0 | 0 | 94.8 s |
| A | 3 | 240 | 17,487 | 18.2 s |
| B | 3 | 240 | 17,487 | 17.2 s |
| F | 3 | 240 | 17,487 | 11.5 s |

Physical skill targets come from hand-designed proportional experts evaluated against sampled physical inputs. They incur synthetic supervision, listed above per model, and zero simulator transitions during training. A, B, and F see task-level expert demonstrations. Their data and parameter budgets differ, so neural-vs-symbolic scores describe this protocol rather than an equal-data capacity comparison.

## Sample budget and familiar program checks

| System E capacity | Samples per stage per seed | Semantic success (95% CI) |
|---|---:|---:|
| Width 64 | 348,160 | 91.4% [68.2%, 100.0%] |
| Width 64 | 1,740,800 | 100.0% [100.0%, 100.0%] |
| Width 64 | 3,481,600 | 100.0% [100.0%, 100.0%] |
| Width 128 | 348,160 | 98.8% [93.5%, 100.0%] |
| Width 128 | 1,740,800 | 100.0% [100.0%, 100.0%] |
| Width 128 | 3,481,600 | 100.0% [100.0%, 100.0%] |

The primary program strings were disjoint from the neural training strings. To measure syntax shift separately, A and B also received the exact training syntax for four familiar tasks on held-out scenes. This is a diagnostic for the strength of the neural baselines under their own training protocol.

| System | Familiar exact-template successes | Same tasks with primary syntax |
|---|---:|---:|
| A | 0/12 | 0/12 |
| B | 0/12 | 1/12 |

Both neural task baselines failed on familiar templates. They cannot establish a general advantage over a competent neural policy at comparable capacity. F tests target selection more directly because it shares the physical stack with E.

## Edits and failure analysis

Both versions met the independent goal for 21/21 paired edits from identical scenes.
The live edit was applied at the reach boundary on tick 43. Original goal met **True**. Edited goal met **True**.

- **A** · Success given correct grounding unavailable. Failures timeout (56), stopped (30).
- **B** · Success given correct grounding 0.0%. Failures stopped (46), timeout (40).
- **C** · Success given correct grounding 98.9%. Failures Carry failed to finish. (1).
- **D** · Success given correct grounding 98.9%. Failures Carry failed to finish. (1).
- **E** · Success given correct grounding 98.9%. Failures Carry failed to finish. (1).
- **F** · Success given correct grounding 100.0%. Failures independent goal failed (47), RepeatUntil exhausted its iteration budget. (3).
- **G** · Success given correct grounding 98.9%. Failures Carry failed to finish. (1).

The implementation demonstrates execution for these authored task families with oracle perception. Physics includes a continuous rotary/prismatic arm and simple geometric grasp constraints. The physical controller is local and can fail when a wall blocks a path. Training draws and test programs do not establish generalization to arbitrary physical mechanisms or real robots.

## Artifacts

- [Reproduction instructions](../../v21/README.md)
- [DSL reference](../../v21/DSL.md)
- [Training curves](plots/training-curves.png)
- [Generalization plot](plots/generalization.png)
- [Raw evaluation](evaluation.json)
- [Per-split uncertainty](scores.json)
- [failure](videos/failure.gif)
- [fixed repeat](videos/fixed-repeat.gif)
- [live edit](videos/live-edit.gif)
- [nearest farthest](videos/nearest-farthest.gif)
- [red blue](videos/red-blue.gif)
- [single sequence](videos/single-sequence.gif)
- [training progression](videos/training-progression.gif)
- [zone a b](videos/zone-a-b.gif)
