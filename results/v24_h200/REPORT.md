# V24 · Executable blueprints for Unitree Go1

The robot is the articulated 12-actuator MuJoCo Playground Go1. Training changes joint targets through the official position-actuation interface. The typed runtime selects the active skill and grounds a geometric target. The networks see current physical state and the local goal or command.

On flat 20-skill courses, the single-controller DSL system scored 20/20 and the staged PPO system scored 19/20. They used 46,116 and 44,718 deterministic-path neural parameters, respectively. The single controller learned from teacher-labeled simulator interactions with dataset aggregation. The staged system used a separate PPO curriculum. This is a practical comparison at similar deployed sizes with different supervision.

## Skill gates

The gates require 95% success separately on Move, Turn and Stand and 90% on the four-skill familiar composition. Long-course results use frozen checkpoints. The evaluation reports failures even when a controller misses a gate.

| Run | Move | Turn | Stand | Four-skill transitions | Qualified |
|---|---:|---:|---:|---:|---:|
| [direct-17/gate-C](direct-17/gate-C.json) | 29/30 | 27/30 | 0/30 | 4/30 | No |
| [direct-dagger-17/gate-C](direct-dagger-17/gate-C.json) | 30/30 | 30/30 | 30/30 | 30/30 | Yes |
| [direct-long-17/gate-C](direct-long-17/gate-C.json) | 30/30 | 23/30 | 30/30 | 23/30 | No |
| [direct-student-17/gate-C](direct-student-17/gate-C.json) | 30/30 | 10/30 | 30/30 | 6/30 | No |
| [instructor-17/gate-E-gain035](instructor-17/gate-E-gain035.json) | 30/30 | 30/30 | 30/30 | 30/30 | Yes |
| [instructor-17/gate-E](instructor-17/gate-E.json) | 30/30 | 30/30 | 30/30 | 22/30 | No |
| [motor-17/gate-final](motor-17/gate-final.json) | 0/24 | 2/24 | 24/24 | 0/24 | No |
| [motor-17/gate-intermediate](motor-17/gate-intermediate.json) | 0/18 | 1/18 | 18/18 | 0/18 | No |
| [pilot/gate-4m](pilot/gate-4m.json) | 0/8 | 0/8 | 8/8 | 0/8 | No |
| [pilot/gate-8m](pilot/gate-8m.json) | 0/14 | 0/14 | 14/14 | 0/14 | No |
| [ppo-instructor-17/gate-E-gain035](ppo-instructor-17/gate-E-gain035.json) | 30/30 | 30/30 | 30/30 | 29/30 | Yes |
| [ppo-instructor-17/gate-E](ppo-instructor-17/gate-E.json) | 30/30 | 30/30 | 30/30 | 30/30 | Yes |
| [reference/gate](reference/gate.json) | 24/24 | 24/24 | 24/24 | 24/24 | Yes |
| [student-17/gate-D](student-17/gate-D.json) | 30/30 | 30/30 | 30/30 | 30/30 | Yes |
| [student-w192/gate-D](student-w192/gate-D.json) | 24/24 | 24/24 | 24/24 | 24/24 | Yes |
| [student-w40/gate-D](student-w40/gate-D.json) | 24/24 | 22/24 | 24/24 | 18/24 | No |
| [student-w64/gate-D](student-w64/gate-D.json) | 24/24 | 22/24 | 24/24 | 22/24 | No |
| [student-w96/gate-D](student-w96/gate-D.json) | 24/24 | 24/24 | 24/24 | 24/24 | Yes |
| [tracking-17/gate-final](tracking-17/gate-final.json) | 30/30 | 30/30 | 30/30 | 30/30 | Yes |
| [tracking-17/gate-intermediate](tracking-17/gate-intermediate.json) | 23/24 | 24/24 | 24/24 | 20/24 | No |

## Frozen course composition

Cells are successful courses over total courses.

| Run | 1 | 2 | 4 | 6 | 8 | 10 | 15 | 20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [C direct-dagger-17 (flat_terrain)](direct-dagger-17/course-C.json) | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| [C direct-dagger-17 (rough_terrain)](direct-dagger-17/course-rough-C.json) | 12/14 | 12/14 | 11/14 | 12/14 | 10/14 | 10/14 | 7/14 | 8/14 |
| [E instructor-17 (flat_terrain)](instructor-17/course-E.json) | 20/20 | 20/20 | 20/20 | 20/20 | 18/20 | 19/20 | 14/20 | 16/20 |
| [G instructor-17 (flat_terrain)](instructor-17/course-Python.json) | 20/20 | 20/20 | 20/20 | 20/20 | 18/20 | 19/20 | 14/20 | 16/20 |
| [E instructor-17 (rough_terrain)](instructor-17/course-rough-E.json) | 5/14 | 4/14 | 3/14 | 0/14 | 0/14 | 0/14 | 0/14 | 1/14 |
| [E ppo-instructor-17 (flat_terrain)](ppo-instructor-17/course-E.json) | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 19/20 | 20/20 | 19/20 |
| [E ppo-instructor-17 (rough_terrain)](ppo-instructor-17/course-rough-E.json) | 13/14 | 13/14 | 6/14 | 6/14 | 4/14 | 1/14 | 1/14 | 0/14 |
| [D reference (flat_terrain)](reference/course-D.json) | 14/14 | 14/14 | 14/14 | 14/14 | 14/14 | 14/14 | 14/14 | 14/14 |
| [D student-17 (flat_terrain)](student-17/course-D.json) | 20/20 | 20/20 | 18/20 | 19/20 | 20/20 | 18/20 | 17/20 | 16/20 |
| [D student-17 (rough_terrain)](student-17/course-rough-D.json) | 5/14 | 4/14 | 3/14 | 0/14 | 1/14 | 0/14 | 0/14 | 0/14 |
| [D student-w96 (flat_terrain)](student-w96/course-D.json) | 20/20 | 20/20 | 18/20 | 20/20 | 19/20 | 18/20 | 19/20 | 16/20 |
| [D tracking-17 (flat_terrain)](tracking-17/course-D.json) | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 19/20 | 18/20 | 18/20 |
| [D tracking-17 (rough_terrain)](tracking-17/course-rough-D.json) | 14/14 | 14/14 | 7/14 | 6/14 | 2/14 | 2/14 | 1/14 | 0/14 |
| [B learned transition manager](task-pilots-calibrated/qualified-heldout.json) | 20/20 | 20/20 | 20/20 | 18/20 | 17/20 | 18/20 | 7/20 | 9/20 |

The dashed traces use the per-skill gate rate raised to the course length. The gate completed at ceiling for several models, so the independence reference can overstate long-course reliability. The four-step gate covers only a subset of pairwise transitions.

| Run | Familiar | Higher speed and longer dwell | Geometry shift | Reverse composition | Branch and repeat | Paired edits | Live edits | Mean skills completed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C direct-dagger-17 (flat_terrain) | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 4/4 | 3/3 | 100.0% |
| C direct-dagger-17 (rough_terrain) | 7/14 | 10/14 | 12/14 | 9/14 | 14/14 | 4/4 | 3/3 | 83.3% |
| E instructor-17 (flat_terrain) | 20/20 | 20/20 | 18/20 | 17/20 | 20/20 | 4/4 | 3/3 | 96.6% |
| G instructor-17 (flat_terrain) | 20/20 | 20/20 | 18/20 | 17/20 | 20/20 | 4/4 | 3/3 | 96.6% |
| E instructor-17 (rough_terrain) | 3/14 | 1/14 | 6/14 | 1/14 | 6/14 | 1/4 | 1/3 | 28.4% |
| E ppo-instructor-17 (flat_terrain) | 20/20 | 19/20 | 20/20 | 20/20 | 20/20 | 2/4 | 3/3 | 99.1% |
| E ppo-instructor-17 (rough_terrain) | 11/14 | 8/14 | 6/14 | 3/14 | 13/14 | 3/4 | 1/3 | 69.7% |
| D reference (flat_terrain) | 14/14 | 14/14 | 14/14 | 14/14 | 14/14 | 4/4 | 3/3 | 100.0% |
| D student-17 (flat_terrain) | 19/20 | 20/20 | 19/20 | 18/20 | 20/20 | 4/4 | 3/3 | 97.1% |
| D student-17 (rough_terrain) | 3/14 | 1/14 | 1/14 | 1/14 | 8/14 | 1/4 | 1/3 | 29.4% |
| D student-w96 (flat_terrain) | 20/20 | 18/20 | 19/20 | 17/20 | 20/20 | 4/4 | 3/3 | 97.4% |
| D tracking-17 (flat_terrain) | 19/20 | 20/20 | 20/20 | 20/20 | 20/20 | 4/4 | 3/3 | 99.4% |
| D tracking-17 (rough_terrain) | 5/14 | 4/14 | 8/14 | 2/14 | 13/14 | 2/4 | 3/3 | 67.7% |

The higher-speed eval uses explicit 0.93–1.10 m/s setpoints. Those speeds lie within the PPO motor curriculum's range and above most of the compact student's demonstration speeds.
The all-PPO stack's speed edit from 0.4 to 0.8 m/s changed observed mean cruise speed from 0.39 to 0.78 m/s. Its 180-degree turn and inserted-waypoint pair both included a fall. All three live edits passed.
The all-PPO stack's speed edit from 0.4 to 0.8 m/s changed observed mean cruise speed from 0.39 to 0.78 m/s. Its 180-degree turn and inserted-waypoint pair both included a fall. All three live edits passed.

## Task policy diagnostics

| Pilot | Task policy | Parameters | Familiar successes | Qualified |
|---|---|---:|---:|---:|
| [task-pilots](task-pilots/task-pilots.json) | A | 30,853 | 0/32 | No |
| [task-pilots](task-pilots/task-pilots.json) | B | 29,497 | 19/32 | No |
| [task-pilots-calibrated](task-pilots-calibrated/task-pilots.json) | A | 30,853 | 0/32 | No |
| [task-pilots-calibrated](task-pilots-calibrated/task-pilots.json) | B | 29,497 | 30/32 | Yes |

On matched 20-skill scenes, E solved 16/20 and B solved 9/20. The paired outcomes included 8 E-only successes and 1 B-only successes. Both used the same frozen instructor, gain and motor. B learned when to advance along a typed flat program tape, with fixed instruction ordering and deterministic waypoint grounding. This probes learned transition timing, with general learned task interpretation left open.

## Independent transition checks

Cells show completion of the second skill given independent completion of the first, using different layouts from the main courses.

| Method | Move→Move | Move→Turn | Move→Stand | Turn→Move | Turn→Turn | Turn→Stand | Stand→Move | Stand→Turn | Stand→Stand | 20-skill transition-product reference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [C direct-dagger-17](direct-dagger-17/transitions-C.json) | 14/14 | 14/14 | 14/14 | 14/14 | 14/14 | 14/14 | 14/14 | 14/14 | 14/14 | 100.0% |
| [E ppo-instructor-17](ppo-instructor-17/transitions-E.json) | 14/14 | 14/14 | 14/14 | 14/14 | 14/14 | 14/14 | 14/14 | 14/14 | 14/14 | 100.0% |
| [D tracking-17](tracking-17/transitions-D.json) | 14/14 | 14/14 | 14/14 | 14/14 | 14/14 | 14/14 | 14/14 | 14/14 | 14/14 | 100.0% |

The transition-product estimate treats the measured pairwise success rates as independent and maps Face to Turn. Longer courses can accumulate history, large rotations and layout error that two-skill episodes miss.

## Physical and compute diagnostics

| Run | Falls | Mean command tracking error (m/s) | Mean yaw-rate MAE (rad/s) | Mean work proxy (J) | Mean duration (s) | Inference per active tick | Interpreter per active tick |
|---|---:|---:|---:|---:|---:|---:|---:|
| direct-17/gate-C | 1 | 0.263 | 0.680 | 272.430 | 3.752 | 6.2 µs | 2.9 µs |
| direct-dagger-17/course-C | 0 | 0.220 | 0.102 | 330.888 | 9.431 | 5.4 µs | 2.7 µs |
| direct-dagger-17/course-rough-C | 46 | 0.215 | 0.192 | 305.682 | 7.929 | 8.5 µs | 2.8 µs |
| direct-dagger-17/gate-C | 0 | 0.096 | 0.069 | 109.049 | 3.200 | 6.5 µs | 2.7 µs |
| direct-dagger-17/transitions-C | 0 | 0.175 | 0.074 | 102.195 | 3.382 | 11.9 µs | 2.9 µs |
| direct-long-17/gate-C | 0 | 0.083 | 0.228 | 107.238 | 4.189 | 6.1 µs | 2.7 µs |
| direct-student-17/gate-C | 1 | 0.099 | 0.369 | 92.720 | 5.251 | 7.0 µs | 3.0 µs |
| instructor-17/course-E | 18 | 0.125 | 0.093 | 352.863 | 7.224 | 8.4 µs | 2.9 µs |
| instructor-17/course-Python | 18 | 0.125 | 0.093 | 352.863 | 7.224 | 9.3 µs | 3.0 µs |
| instructor-17/course-rough-E | 159 | 0.311 | 0.711 | 204.610 | 2.782 | 21.1 µs | 3.1 µs |
| instructor-17/gate-E-gain035 | 0 | 0.065 | 0.061 | 116.704 | 2.703 | 10.2 µs | 2.9 µs |
| instructor-17/gate-E | 8 | 0.093 | 0.113 | 117.317 | 2.453 | 10.6 µs | 3.0 µs |
| motor-17/gate-final | 0 | 0.388 | 0.263 | 29.512 | 6.143 | 3.9 µs | 2.4 µs |
| motor-17/gate-intermediate | 0 | 0.375 | 0.307 | 5.909 | 6.212 | 4.8 µs | 2.5 µs |
| pilot/gate-4m | 0 | 0.373 | 0.439 | 5.144 | 6.225 | 9.3 µs | 2.5 µs |
| pilot/gate-8m | 0 | 0.374 | 0.296 | 5.349 | 6.226 | 4.8 µs | 2.3 µs |
| ppo-instructor-17/course-E | 5 | 0.145 | 0.098 | 442.504 | 7.000 | 9.5 µs | 3.0 µs |
| ppo-instructor-17/course-rough-E | 100 | 0.163 | 0.198 | 310.211 | 4.555 | 31.2 µs | 4.8 µs |
| ppo-instructor-17/gate-E-gain035 | 1 | 0.053 | 0.079 | 136.351 | 2.581 | 9.5 µs | 3.0 µs |
| ppo-instructor-17/gate-E | 0 | 0.065 | 0.088 | 143.839 | 2.602 | 10.0 µs | 2.9 µs |
| ppo-instructor-17/transitions-E | 0 | 0.108 | 0.083 | 132.598 | 2.238 | 19.9 µs | 3.2 µs |
| reference/course-D | 0 | 0.098 | 0.065 | 336.661 | 7.863 | 17.0 µs | 3.3 µs |
| reference/gate | 0 | 0.058 | 0.055 | 111.113 | 2.811 | 14.4 µs | 2.7 µs |
| student-17/course-D | 16 | 0.103 | 0.083 | 341.886 | 7.678 | 6.4 µs | 3.1 µs |
| student-17/course-rough-D | 162 | 0.263 | 0.633 | 208.638 | 3.026 | 13.0 µs | 3.1 µs |
| student-17/gate-D | 0 | 0.059 | 0.057 | 113.890 | 2.805 | 7.1 µs | 3.1 µs |
| student-w192/gate-D | 0 | 0.059 | 0.055 | 110.496 | 2.776 | 7.4 µs | 2.7 µs |
| student-w40/gate-D | 8 | 0.074 | 0.081 | 127.287 | 2.810 | 4.8 µs | 2.8 µs |
| student-w64/gate-D | 4 | 0.067 | 0.070 | 111.428 | 2.716 | 6.1 µs | 2.6 µs |
| student-w96/course-D | 16 | 0.101 | 0.079 | 336.217 | 7.689 | 4.9 µs | 2.8 µs |
| student-w96/gate-D | 0 | 0.058 | 0.057 | 109.953 | 2.774 | 6.4 µs | 2.9 µs |
| tracking-17/course-D | 5 | 0.085 | 0.088 | 406.120 | 7.777 | 6.2 µs | 2.9 µs |
| tracking-17/course-rough-D | 101 | 0.105 | 0.160 | 273.807 | 4.664 | 10.2 µs | 2.9 µs |
| tracking-17/gate-final | 0 | 0.046 | 0.073 | 134.826 | 2.697 | 6.8 µs | 3.1 µs |
| tracking-17/gate-intermediate | 5 | 0.063 | 0.110 | 137.958 | 2.674 | 9.4 µs | 3.2 µs |
| tracking-17/transitions-D | 0 | 0.059 | 0.070 | 121.417 | 2.507 | 13.8 µs | 3.2 µs |

| Training run | Actor parameters | Current-stage simulator interactions | Training seconds |
|---|---:|---:|---:|
| direct-17 | 47,760 | 18,022,400 | 67.2 |
| direct-dagger-17 | 47,760 | 450,560 | 7.1 |
| direct-long-17 | 47,760 | 225,280 | 5.5 |
| direct-student-17 | 47,760 | 83,200 | 3.5 |
| instructor-17 | 3,940 | 12,124,160 | 66.2 |
| motor-17 | 42,392 | 30,146,560 | 132.9 |
| pilot | 42,392 | 8,028,160 | 182.5 |
| ppo-instructor-17 | 3,940 | 12,124,160 | 55.5 |
| student-17 | 42,392 | 83,200 | 3.3 |
| student-w192 | 88,152 | 83,200 | 3.9 |
| student-w40 | 6,224 | 83,200 | 1.3 |
| student-w64 | 13,016 | 83,200 | 1.5 |
| student-w96 | 25,656 | 83,200 | 1.9 |
| tracking-17 | 42,392 | 72,007,680 | 144.8 |

| Frozen course run | Motor params | Instructor params | Direct params | Active mean-path params |
|---|---:|---:|---:|---:|
| direct-dagger-17/course-C | 0 | 0 | 46,116 | 46,116 |
| direct-dagger-17/course-rough-C | 0 | 0 | 46,116 | 46,116 |
| instructor-17/course-E | 40,844 | 3,874 | 0 | 44,718 |
| instructor-17/course-Python | 40,844 | 3,874 | 0 | 44,718 |
| instructor-17/course-rough-E | 40,844 | 3,874 | 0 | 44,718 |
| ppo-instructor-17/course-E | 40,844 | 3,874 | 0 | 44,718 |
| ppo-instructor-17/course-rough-E | 40,844 | 3,874 | 0 | 44,718 |
| student-17/course-rough-D | 40,844 | 0 | 0 | 40,844 |
| student-w96/course-D | 24,492 | 0 | 0 | 24,492 |
| tracking-17/course-D | 40,844 | 0 | 0 | 40,844 |
| tracking-17/course-rough-D | 40,844 | 0 | 0 | 40,844 |
- direct-17 recorded 37 GPU samples, 37.9% mean utilization and 1,259 MiB sampled peak memory.
- instructor-17 recorded 36 GPU samples, 25.1% mean utilization and 1,259 MiB sampled peak memory.
- motor-17 recorded 74 GPU samples, 32.4% mean utilization and 1,257 MiB sampled peak memory.
- pilot recorded 99 GPU samples, 12.1% mean utilization and 1,191 MiB sampled peak memory.
- ppo-instructor-17 recorded 31 GPU samples, 29.4% mean utilization and 1,291 MiB sampled peak memory.
- tracking-17 recorded 76 GPU samples, 73.5% mean utilization and 1,291 MiB sampled peak memory.
- direct-17/gate-C · stand timeout (54), turn timeout (5), fall (1)
- direct-long-17/gate-C · turn timeout (14)
- direct-student-17/gate-C · turn timeout (36), move timeout (7), fall (1)
- instructor-17/gate-E · fall (8)
- motor-17/gate-final · move timeout (48), turn timeout (22)
- motor-17/gate-intermediate · move timeout (36), turn timeout (17)
- pilot/gate-4m · move timeout (16), turn timeout (8)
- pilot/gate-8m · move timeout (28), turn timeout (14)
- ppo-instructor-17/gate-E-gain035 · fall (1)
- student-w40/gate-D · fall (8)
- student-w64/gate-D · fall (4)
- tracking-17/gate-intermediate · fall (5)

### H200 accounting

- Slurm job 622549 finished with `COMPLETED` in 00:03:28.
- Slurm job 622558 finished with `COMPLETED` in 00:02:36.
- Slurm job 622566 finished with `COMPLETED` in 00:02:37.
- Slurm job 622571 finished with `COMPLETED` in 00:01:17.
- Slurm job 622572 finished with `COMPLETED` in 00:01:18.
- Slurm job 622574 finished with `COMPLETED` in 00:01:06.

## Jump feasibility

The actuator-only pilot obtained genuine takeoff on 16/16 held-out starts and a stable landing on 0/16. The benchmark therefore retains the core skill set. The pilot uses an open-loop crouch and extension, and provides no evidence about a trained jump policy.

- [Jump sweep and held-out outcomes](dynamics/jump-pilot.json)

## Scope

Move is a single locomotion skill with forward and reverse commands. Turn controls yaw and Stand requests neutral stabilization for a specified duration. Separate walk and trot labeling needs gait-specific validation. Fall recovery remains unevaluated here.

The public reference is a published third-party joystick actor. Its full training cost predates V24. Distilled variants use additional teacher supervision. Any comparison between those variants and PPO-only controllers must account for the warm start.

These runs use one primary training seed with multiple held-out scenes. The task comparisons cover a learned transition pilot and a handwritten Python task-list baseline with matched physical checkpoints. The A pilot failed its familiar gate. A competent model-based whole-body baseline is still missing. The rough terrain results are a test of transfer from flat-terrain training.

- [Reproduction and source](../../v24/README.md)
- [Course length plot](course-length.png)
