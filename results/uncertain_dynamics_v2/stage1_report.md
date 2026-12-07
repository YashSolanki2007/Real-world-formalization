# Uncertain dynamics V2 — Stage 1

Slurm job 574144 ran a single-H200 smoke test. The 491,082-parameter recurrent model trained for 420 steps on 15,893 transitions from 420 uncertain gridworld episodes. It processed 42,184 training examples per second. The simulator and checkpoint-loading assertions passed. The smoke checkpoint was round-tripped in RAM.

| New-layout evaluation | 1-transition NLL | 32-transition NLL | 32 minus 1, episode bootstrap 95% CI |
| --- | ---: | ---: | --- |
| Seen physics family | 1.6686 | 1.6535 | −0.0145 [−0.0212, −0.0084] |
| Unseen physics family | 1.6687 | 1.6597 | −0.0090 [−0.0142, −0.0040] |

Shuffling history raised NLL to 1.6769 and 1.6779. On unseen physics, the 32-transition collision Brier score was 0.0620 and event accuracy was 57.7%. Calibration did not improve on every measure. These measurements concern the joint observable transition-event distribution on two 74-episode suites.

On 32 held-out pilot rollouts, all learned and lightweight controls had zero verified successes. The privileged diagnostic achieved 8 successes and reached the goal in 21 episodes. The pilot cannot establish an execution benefit, policy reliability, a KL benefit, or complementarity. Its purpose was to verify the simulator, information boundary, and learnability of the physics.

## Storage and reproduction

The approved mathai GPFS fileset reported 0 free bytes. A durable 1 MiB probe failed with EDQUOT. Primary training is pending because its checkpoints require durable space. No previous result was overwritten. The smoke result and checksum-verified source were small enough to preserve.

From the repository root, on an allocated H200, run:

    PYTHONDONTWRITEBYTECODE=1 /gpfs/software/miniforge3/25.3.1-3/envs/pytorch/bin/python -B results/uncertain_dynamics_v2/reproduce_stage1.py

The full comparison and offline W&B replay require storage for the primary run artifacts.
