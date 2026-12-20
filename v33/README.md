# V33 | Contact manipulation and failure-triggered edits

[Results](../results/v33/REPORT.md) · [Matched scores](../results/v33/metrics.csv) · [Recovery scores](../results/v33/repair_metrics.csv) · [Tests](../tests/test_v33.py)

Run from the project root. Use a copy to preserve the original receipts and logs. Simulation used Python 3.9, NumPy 2.0.2, MuJoCo 3.3.7, Matplotlib 3.9.4 and pytest. No external inference API is used.

## Local replay with stored completions

```bash
python3 -B -m v33.logic
python3 -B -m v33.named
python3 -B -m v33.data
python3 -B -m v33.library
python3 -B -m v33.study
python3 -B -m v33.combine
python3 -B -m v33.effort
python3 -B -m v33.repair
python3 -B -m v33.replay
python3 -B -m v33.metrics
python3 -B -m v33.stress
python3 -B -m v33.reflex
python3 -B -m v33.noise
python3 -B -m pytest -q tests/test_v33.py
```

The study compares exact input digests against the GPU receipts. Differences in simulator versions can change contact outcomes and therefore change the recovery packets.

## Repeat GPU inference on Hyak

Copy v33 and results/v33/messages*.json under a working directory on Tillicum. Launch from that directory. For a fresh study, run the first four jobs before v33.study, then generate the repair packets and launch the last two. Copy the corresponding qwen*.json receipts back before scoring. These jobs consume Hyak allocation.

```bash
sbatch v33/h200.sh 4
sbatch v33/h200.sh 27
sbatch v33/h200.sh 4 -named
sbatch v33/h200.sh 27 -named
sbatch v33/h200.sh 4 -repair
sbatch v33/h200.sh 27 -repair
```

[Generator](generate.py) uses one H200 per job, greedy vLLM, offline Qwen3.5-4B and Qwen3.8-27B, seed 33, thinking disabled and at most 48 generated tokens. Every proposal is computed for paired comparisons. Call rates of gated policies are simulated consumption of these receipts. Batch time excludes loading and does not estimate single-request latency.

## Simulator and policies

- [Arena](arena.py) uses the seven arm joints, inertial model and collision meshes from [MuJoCo Menagerie Panda](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/franka_emika_panda), copied from the V11 asset cache. The bundled [license](panda/LICENSE) applies. The XML is transformed in memory to remove visual meshes and add two sliding pads, a desk and task bodies. Rigs 0 through 3 vary pad mass from 35 to 59 g and pad half-length from 13 to 16 mm. All are variants of the same arm.
- [Control](control.py) runs a Cartesian servo with damped inverse Jacobian, bias compensation, joint limits, 2 ms integration and 20 ms commands. The object is never attached to a finger. Sliding tracks contacts at substeps. All methods start above the object. Reached positions, contact and settling determine success. End error must be below 16 mm and mean net speed over the final 100 ms below 35 mm/s. Sliding requires over 18 mm of free travel with last contact before 82% of the target. Lifting requires sustained bilateral contact. Carrying and stacking require over 60 mm rise and a released object. The support must remain within 15 mm, with final vertical separation within 4 mm of the expected value. Door angle error must also be below 0.1 rad. The door and drawer are simplified one-joint mechanisms.
- [Goal description](logic.py) exposes exact geometry, visible track and terminal conditions. The deterministic planner maps them to scripted skills. Slide release speed uses the square root of twice the estimated deceleration times 35% of path length. Pinch closure in metres is 0.0004 plus 0.005 times mass in kg, capped at 0.016. Nominal mass is 0.12 kg and friction is 0.27. The firm ablation closes by 3.5 mm. The known-property reference uses true mass, friction and radius and a development-tuned 1.04 release gain. It is a feasible reference, with residual control errors.
- [Probe](probe.py) fits a quadratic to observed free motion after a tap or estimates load from vertical contact forces on both pads during a short lift. The latter is an ideal tared sensor. Missing estimates revert to defaults. Measurements use a matched scene followed by reset. [Effort](effort.py) sums both pads' normal forces at controller ticks. Its impulse is an exposure proxy, with no model of damage.
- [Data](data.py) generates six banks of 500 successful trajectories, one per distribution and seed. Stored traces consist of tip xyz, object xyz, jaw positions, contact mask, first load joint velocity and position, Cartesian command xyz and grip setpoint. The zero-demo fallback always pushes. [Cloning](clone.py) uses inverse-distance voting over five nearest scenes and regresses active plan parameters from neighbors with the winning skill. It cannot invent a new skill label. It may still satisfy a different goal physically. [MPC](predict.py) shares the nominal planner and shoots three tracking gains in a nominal MuJoCo model from the measured state every 60 ms. It optimizes tracking error and joint speed over three ticks. It does not optimize task order, contact schedule or grasp force.
- [Source study](library.py) selects three scalar gains independently. Each source executes five candidate settings on 24 scenes. Failures rank first, then terminal error with an extra squeeze penalty on lifts. Only the winning scalars pass to the fourth rig. [Study](study.py) memoizes identical commands within each scene. [Composition](combine.py) keeps the live object, gripper and movable support between slide and stack and uses measured position to plan the second step. The intermediate target is 107 mm before the plinth.
- [Recovery](repair.py) sends the first nominal failure per goal signature, seed and rig to both models. [Replay](replay.py) allows one correction round per signature. A successful retry stores the edit, and later episodes recompute the numeric parameters from current measurements. A failed round leaves the nominal program unchanged. An irrelevant edit leaves its commands unchanged. Its probe cost is still charged. Retry rollouts reuse the corresponding matched simulation after reset. No model weights are updated.

## Post hoc validation

[Stress](stress.py) uses seeds 113, 127 and 151 with matched material and mass changes for three grasp tasks. [Slip feedback](reflex.py) reads the relative vertical motion of gripper and object each control tick. It increases the initial 3.5 mm closure by 3 mm whenever relative drop since the previous adjustment exceeds 0.9 mm. The cap is 12.5 mm. [Validation](noise.py) freezes this rule on seeds 341, 379 and 433. The sensor receives Gaussian noise of 0.5 mm standard deviation and/or three extra ticks of delay. Startup holds the first reading until the queue fills. These perturbations affect this scalar only. Logged effort for these two studies is time-integrated absolute jaw actuator force while contact is detected at control ticks. This differs from the contact normal force in effort.json.
