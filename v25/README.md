# V25 · Editable physical equations for Go1 control

V25 uses the V24 goal-conditioned controller, the same typed task interpreter, MuJoCo Playground v0.2.0, the same Go1 foot-contact model, and the same 12 joint position targets. The independently editable physics program evaluates mathematical expressions over measured state and proposed actions. A learned residual can correct designated predictions. The scorer chooses a bounded perturbation of the original motor output every third control tick. The physical environment only executes the chosen action.

```mermaid
flowchart LR
    Task[Task blueprint] --> Goal[V24 grounded objective]
    Goal --> Motor[Frozen V24 motor]
    Motor --> Actions[Seven bounded candidates]
    Physics[Physics blueprint] --> Compiler[Typed expression compiler]
    Obs[Common sensed values] --> Compiler
    Actions --> Compiler
    Compiler --> Residual[Learned correction and uncertainty]
    Residual --> Score[Objective and stability score]
    Goal --> Score
    Score --> MuJoCo[Selected joint targets]
    MuJoCo --> Obs
```

## Physics syntax

```text
INPUT mass[kg]
INPUT velocity[m/s]:2
INPUT acceleration[m/s^2]:2
INPUT dt[s]
EXACT momentum[kg*m/s]:2 = mass * velocity
EXACT kinetic_energy[kg*m^2/s^2] = .5 * mass * norm(velocity)^2
APPROXIMATE next_velocity[m/s]:2 = velocity + dt * acceleration + ?
UNKNOWN unknown_contact[m/s] = ?
```

Input and output units use SI dimensions for length, time, and mass. Shape suffixes such as `:2` and `:2x2` define vectors and matrices. Values can reference prior or later equations. Cycles, incompatible arithmetic, undefined names, unbounded expansion, and arbitrary Python calls fail compilation. Expressions include scalar arithmetic, powers, comparisons, selection, vector literals, indexing, dot products and matrix-vector products. A local function uses `def name(a,b) = expression`. The executable graph runs in NumPy or JAX and supports batching and differentiation.

`EXACT` executes the expression directly. `APPROXIMATE` executes a known base and adds the learned correction. `UNKNOWN` routes the entire quantity to the predictor. Inputs can still have measurement error. Propagated model uncertainty comes from a separately trained predictive scale and is checked against measured coverage.

The set encoder shares the same weights across prediction records. Records carry the quantity identifier, standardized numerical value, validity, uncertainty, and whether correction is required. The canonical output vocabulary covers body speed, yaw rate, tilt, foot clearance, and stance-foot slip. Exact terrain angle and support margin are auxiliary records. An unfamiliar output may be evaluated by the DSL, but its semantics are left outside the controller's existing vocabulary. The fall and completion tests use the original V24 interpreter.

## Physics and training

The sensors are V24 proprioception, ray-based terrain height at the base and probe locations, kinematic foot locations, stance contacts, relative terrain geometry, and finite differences. The friction module approximates traction using observed stance counts and acceleration to produce nominal-load and demand proxies. No controller reads the simulator's friction coefficient. Support margin uses base position projected into the axis-aligned bounding box of currently supporting feet. It is a soft indicator. Clearance subtracts ray-measured local ground height and nominal foot radius from toe height. Slip is the stance-foot horizontal velocity proxy. The physics programme never writes state and candidate actions are scored without simulator branches after training.

Training labels come from executing all seven candidates from the same native MuJoCo training snapshot for 20 and 60 ms. Training states are independent local goals with varied transitions. No evaluation course enters model fitting. Models receive 3,600 contexts per mixed seed or 1,200 sampled flat contexts per seed. There are 21 branch transitions per context, plus the behavior rollout used to generate those contexts. The validation set uses seed 707 and final prediction test uses seed 901. Residual losses combine normalized mean-square error, Gaussian predictive loss, and an auxiliary candidate-score loss. The editable model samples ten approximation profiles, with missing modules and coefficient variation. The unseen gravity-projection term is excluded from all fitting profiles.

The fully learned dynamics predictor has the same architecture and data as the residual predictor. E, F, G and the analytical-only comparison use the same score and action candidates. B, C and D use learned candidate logits in the same score units via the fixed training temperature. A is the unchanged V24 control path. All other variants preserve the motor weights. B gets all of the underlying observations. C adds evaluated math, D adds residual-corrected math, E searches using fully learned dynamics, F searches using fixed math plus residuals, and G searches using editable math plus residuals.

The exact rough surface is the fixed official V24 MJX Go1 heightfield and associated texture. The pinned XML uses `scene_mjx_feetonly_rough_terrain.xml` and the bundled `assets/hfield.png` with a size of `10 10 .05 1.0`. The fixed PNG supplies the relief. Initial XY offsets, headings, waypoints and task parameters vary by seed. The spawn convention is unchanged so the V24 result can be reproduced. Mild and steep planes rise along x at 6 and 13 degrees. A supplemental run tests a 9-degree plane. Low friction uses 0.19. Periodic strips have coefficient 0.18. The combined terrain uses an 8-degree base plane and the strips. The mixed fitting subset includes flat, 6-degree and flat 0.30-friction worlds. Geometry probes and contact observations are shared with the raw baseline. Label generation and evaluation use native MuJoCo, with a separate CUDA validation of the 128-lane MJX-Warp path.

## Reproduce

Use the exact V24 environment in [its reproduction instructions](../v24/README.md). The lock file is in the V25 results directory. No packages are installed into a previous experiment. Set `PYTHONPATH` to the pinned Playground source for the native and CUDA Python processes.

```bash
python -B -m pytest -q -p no:cacheprovider tests/test_v25.py
for seed in 17 29 43; do
  python -B -m v25.data --seed "$seed" --out "data/$seed.npz" --count 1200
done
python -B -m v25.data --seed 901 --out data/901.npz --count 420 --groups flat mild steep uneven low patches combined
python -B -m v25.data --seed 707 --out data/calibration.npz --count 320 --groups flat mild low_train
V25_RUNTIME=/path/to/pinned/v24 sbatch v25/h200.sh
python -B -m v25.calibrate --data data/calibration.npz --out physics
python -B -m v25.audit --models models --data data/901.npz --physics-file physics/calibrated.phys --out predictions.json
python -B -m v25.benchmark --models models --out core --count 25 --film --resume
```

The overlay and report consume benchmark folders under one results root. An independent editable file can be supplied as `--physics-file equations.phys` with a single variant and a fresh output directory. The SHA-256 of the blueprint source and every policy or residual checkpoint is saved in the evaluation record. For the held-out structure comparison use `--variants G G:structural` with the same seeds and scene counts. To test task edits instead, pass `--edit`.

```bash
python -B -m v25.benchmark --models models --out edits --terrains uneven --count 15 --lengths 4 20 \
  --variants G G:numeric G:improved G:removed G:structural G:new_combo G:unfamiliar G:wrong F F:structural P --film
python -B -m v25.benchmark --models models --out calibrated --terrains uneven --count 15 --lengths 4 20 \
  --variants G:calibrated --physics-file physics/calibrated.phys
python -B -m v25.toy --out toy.json
python -B -m v25.media --root .
python -B -m v25.report --root .
```

The H200 training archive contains W&B offline runs, learning curves, weight checkpoints, resumable optimization state, and GPU samples. [Scientific report](../results/v25_h200/REPORT.md)
