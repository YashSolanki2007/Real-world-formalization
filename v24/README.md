# V24 · Go1 programmable whole-body control

V24 uses the Unitree Go1 from [MuJoCo Playground v0.2.0](https://github.com/google-deepmind/mujoco_playground/tree/124a73fa3303f75a62f8fe04d329b829ed0ebdfb). This is the tagged release with the original Go1 joystick environments and Brax PPO. The tag resolves to `124a73fa3303f75a62f8fe04d329b829ed0ebdfb`. The asset commit is [MuJoCo Menagerie 1b86ece](https://github.com/google-deepmind/mujoco_menagerie/tree/1b86ece576591213e2b666ebf59508454200ca97). Hyak uses Python 3.11, JAX 0.7.2 with its CUDA 12 backend, Brax 0.14.2, MuJoCo and MJX 3.6.0, and Warp 1.11.0. The first pilot uses MJX-JAX. Subsequent GPU runs use MJX-Warp. Final sweeps use native MuJoCo and the same model and actuator map.

The task design follows V21's typed local requests and independent checks. V23 showed that robustness to simulated disturbances depends strongly on the controller and perturbation. No compatible V22 implementation was present. V24 centers on nominal composition first, with a separate rough-terrain shift.

```mermaid
flowchart LR
    Text[Typed program] --> Runtime[Select active skill and ground goal]
    Runtime --> Instructor[Geometric command with optional learned correction]
    Sensor[Go1 proprioception] --> Instructor
    Instructor --> Motor[Neural joint executor]
    Sensor --> Motor
    Motor --> PD[Official joint position actuators]
    PD --> World[MuJoCo contacts and articulated dynamics]
    World --> Runtime
    World --> Sensor
    World --> Eval[Independent execution checks]
```

## Language

```text
let destination = A;
Sequence(Move(destination, PREDICT), Face(B), Move(B, 0.60), Repeat(2, Stand(0.75)))
```

| Operation | Meaning |
|---|---|
| `Move(point [, speed])` | Follow a world-frame XY waypoint. Positive speed is forward, negative speed is reverse, and `PREDICT` delegates speed. Values are in m/s. Local feedback tapers speed near the goal and during large heading errors. |
| `Face(point)` | Turn toward a named waypoint. The heading is measured at activation. |
| `Turn(degrees)` | Turn relative to the heading at activation, in the interval from -180 to 180 degrees. |
| `Stand(seconds)` | Keep a neutral stable body posture for a continuous dwell from 0.25 to 5 seconds. |
| `If(IsStanding(), a, b)` | Branch once on measured height, orientation, and velocity at the current tick. |
| `Sequence(...)`, `Repeat(count, ...)` | Execute in order or expand a bounded repeat. The compiler caps expanded programs at 64 skills. |

Walk and trot share one locomotion model and are represented as `Move`. Variable body height, distinct gait modes, jumping and fall recovery are outside the scored core skill set. Physical requests use a relative XY and yaw error, plus the active mode and any speed override. Instructor E conditions its bounded corrections on a 52-value vector. The 48-value executor input contains body-frame linear velocity and gyro, gravity direction, joint offsets and velocities, prior motor output and desired forward, lateral and yaw velocity. Native evaluation preserves the official action-observation timing. The actor emits 12 normalized joint offsets, multiplied by 0.5 rad and added to the nominal stance. The simulator integrates five 4 ms substeps per 20 ms action. Neural inference uses deterministic mean actions.

## Training and comparison

The motor PPO uses the official joystick tracking, posture, action regularization and contact terms. Its command stream changes during training episodes, independently of each complete evaluation program. The narrower curriculum samples forward velocity within ±1.16 m/s, lateral within ±0.30 m/s and yaw rate within ±1.20 rad/s. The final tracking pilot increases linear and angular tracking weights to 3.5 and 1.8 and reduces posture reward to 0.22. The motor is frozen during the instructor runs. Instructor PPO samples stand, turn and move subgoals from independent initial conditions and uses goal progress, command tracking, stable arrival and fall penalties. The instructor scales commands proposed by geometric feedback. A literal speed disables the learned speed correction. Residual gains of 1 and 0.35 were compared at the validation gate. Course checkpoints are locked after that validation.

The supplementary compact student imitates joint actions from the public [Weeble Go1 policy export](https://github.com/mottopanikeiku/weeble/blob/ed467f4f13209f52f2de2eb21c579ea6abe99667/policies/go1-walk-s0.json) on actual primitive rollouts. The teacher comes with older independent training. Its costs are excluded from V24 allocator totals and relevant to any compute comparison. The benchmark identifiers are C for a direct goal-conditioned neural motor, D for geometric control plus the neural motor, E for the learned instructor plus the neural motor, and G for authored Python task lists using the same E weights and low-level lifecycle. A and B are neural task-policy pilots trained on familiar flat four-skill trajectories. B uses a neural progress decision and a sequential program index, with the same frozen E controllers. It is a narrower task manager than a general learned program interpreter.

## Reproduce

Fetch the two pinned source trees, with the Menagerie asset folder under the Playground package. The Go1 XML needs only the `unitree_go1` subtree for these runs.

```bash
git clone --branch v0.2.0 https://github.com/google-deepmind/mujoco_playground.git playground
git clone https://github.com/google-deepmind/mujoco_menagerie.git playground/mujoco_playground/external_deps/mujoco_menagerie
git -C playground/mujoco_playground/external_deps/mujoco_menagerie checkout 1b86ece576591213e2b666ebf59508454200ca97
python3 -m venv env
env/bin/pip install ./playground 'jax[cuda12]==0.7.2' 'brax==0.14.2' 'mujoco==3.6.0' 'mujoco-mjx==3.6.0' 'warp-lang==1.11.0' pytest matplotlib wandb
export PYTHONPATH="$PWD/playground"
env/bin/python -B -m pytest -q -p no:cacheprovider tests/test_v24.py
```

Use `jax==0.7.2` without the CUDA extra for native CPU evaluation. Hyak commands and budgets below are sequential. Use the same output paths to resolve warm starts.

```bash
sbatch v24/h200.sh runs/pilot --steps 8000000 --envs 2048 --batch 128 --episode 360 --width 128 --evals 3
sbatch v24/h200.sh runs/motor-17 --steps 30000000 --envs 4096 --minibatches 16 --batch 256 --episode 400 --width 128 --evals 3 --warm runs/pilot/actor.pkl --core --impl warp
sbatch v24/h200.sh runs/tracking-17 --steps 72000000 --envs 4096 --minibatches 16 --batch 256 --episode 400 --width 128 --evals 4 --core --tracking --impl warp --warm runs/motor-17/actor.pkl
sbatch v24/h200.sh runs/ppo-instructor-17 --kind instructor --motor runs/tracking-17/actor.pkl --width 32 --steps 12000000 --envs 4096 --batch 256 --episode 300 --evals 3 --impl warp
```

The matching CPU evaluation verifies that weights stay frozen and rejects a course run unless the selected checkpoint and residual gain meet the core and transition gates. Gate scenes and course scenes have separate random seeds.

```bash
env/bin/python -B -m v24.benchmark --motor runs/tracking-17/actor.pkl --out runs/tracking-17/gate-final.json --count 30
env/bin/python -B -m v24.benchmark --motor runs/tracking-17/actor.pkl --stage course --gate runs/tracking-17/gate-final.json --out runs/tracking-17/course-D.json --count 20
env/bin/python -B -m v24.report --root runs
```

For the other experimental routes, see `v24.distill --help`, `v24.task_baselines --help`, and the flags in every PPO run receipt. The complete artifact summary is in the [V24 report](../results/v24_h200/REPORT.md).
