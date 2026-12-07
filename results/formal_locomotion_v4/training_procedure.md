# Training and reproduction

Run commands from the authorized Hyak project directory. The core study uses a
single H200 allocation with serial controller training in the same process.
Evaluation, training and artifact jobs can be chained by Slurm afterok dependencies.
The checked-in v4_runtime.sh points temporary data, EGL caches, and Python packages
to the V4 results directory. Gymnasium 1.2.2, MuJoCo 3.3.7, Pillow, imageio-ffmpeg,
and cma are installed in the project runtime. The pretrained SAC file must be
present as rl-zoo-sac-original.zip and is sourced from the published SB3 model.

```bash
cd /gpfs/projects/mathai/permuformer2/yash_data/real-wrld-f
teacher=$(sbatch --parsable v4_teacher.slurm)
refine=$(sbatch --parsable --dependency=afterok:"$teacher" v4_refine.slurm)
smoke=$(sbatch --parsable --dependency=afterok:"$refine" v4_smoke.slurm)
train=$(sbatch --parsable --dependency=afterok:"$smoke" v4_train.slurm results/formal_locomotion_v4 --render-every-epochs 5 --extend-levels)
test=$(sbatch --parsable --dependency=afterok:"$train" v4_eval.slurm)
sbatch --parsable --export=ALL,V4_TRAINING_JOB="$train",V4_EVAL_JOB="$test" --dependency=afterok:"$test" v4_finalize.slurm
```

Existing completed runs are checksum-checked and reused by training. Resume
checkpoints include model, optimizer, per-run CUDA sampling generator, completed
epochs and metric history. Keep the original results directory intact when
repeating teacher search. Use the serialized dataset or exactly matching run
protocol for a resumed model.

The full shared dataset is 600 demonstrations of 200 control steps per episode.
The validation behavior-cloning split has 50 separate demonstrations. Data
sweeps use nested prefixes of the same train split. Per-run optimizer schedules
sample with replacement, using 80 batches of 256 per epoch for 20 epochs. AdamW
starts at 0.0016 with a cosine multiplier approaching 0.25, weight decay 0.001,
L2 gradient-norm clipping at 2, and BF16 CUDA autocast for the network. Test
evaluation uses immutable float32 snapshots.

All models use the same training task distribution, environment seeds, joint
layout, observations, history, teacher labels, action perturbations and push
demonstrations. Randomized physics uses mass [0.8, 1.2], floor friction
[0.7, 1.3], actuator strength [0.8, 1.2], and damping [0.8, 1.2]. Environment
initialization uses Gymnasium's seeded reset. A separate validation suite is
evaluated every epoch. Held-out test tickets use disjoint seeds.

Every primary checkpoint scheduled for recording uses three evaluation tickets
and immutable controller weights in a dedicated EGL environment. The first
validation ticket in each of nominal, unfamiliar physics and dynamic editing
provides the recording. Each GIF shows 100 actual frames at 10 fps. Previous
best checkpoints are kept under epoch-specific aliases. Final aliases point
to the underlying final epoch files. Capture and GIF encoding times are
recorded separately. Encoding overlaps frame capture within the epoch. A short-lived rendering
process isolates the EGL context from the trainer. If the native renderer
exits, capture restarts from the same immutable checkpoint. Existing GIFs
are kept.
