# V28 · Zero-shot physical adaptation through executable blueprints

The broad matched evaluation covers 540 held-out physical contexts in 5 systems. Three independently fitted nominal motor banks stay frozen. The task target, physical initial state, and actual simulator are held fixed within each paired stale-versus-updated comparison. The H200 runs frozen Qwen. Numerical control executes compiled programs each 25 ms tick in simulation.

The nominal motor receives ordinary state and target velocity. Its training uses one physical configuration per system. Unfamiliar dynamics are reserved for test. All control errors refer to observed velocities. The first tick uses acceleration error for continuous systems and post-contact velocity error for impact. The cart collision is a discrete event. The cubic spring uses a common one-second horizon, which keeps the ideal reference inside the shared actuator limits. Other continuous reset trials use two seconds. The arm uses internal RK4 integration at shorter physical substeps while the actuator still updates every 25 ms. All arm conditions, including the nominal baselines, were scored with that integrator after the first scoring pass exposed numerical instability under high torque. The earlier feedback snapshot uses a single coarse tick.

## Updated versus stale blueprint, original motor bank

| System | Nominal MAE | Changed plant, original A | Stale K | Updated F | Deterministic H | Recovered fraction | F − K, paired 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| block | 0.155 | 0.787 | 0.826 | 0.731 | 0.022 | 8.8% | -0.095 [-0.253, +0.009] |
| spring | 0.068 | 0.140 | 0.205 | 0.188 | 0.041 | -66.9% | -0.017 [-0.121, +0.076] |
| impact | 0.000 | 0.828 | 0.828 | 0.580 | 0.000 | 30.0% | -0.248 [-0.329, -0.174] |
| arm | 1.217 | 1.280 | 1.400 | 1.656 | 0.067 | — | +0.256 [-0.297, +1.611] |
| coupled | 0.142 | 0.256 | 0.296 | 0.304 | 0.022 | -42.7% | +0.008 [-0.050, +0.098] |

Negative paired differences favor the updated blueprint. Intervals resample paired scenes and the three independent seed groups. A recovered fraction describes only tasks with observed degradation exceeding both 0.05 and 15% of nominal MAE. The arm error is in rad/s. Other units are m/s.

## Controls, validity, and runtime

| Mechanism | Mean normalized MAE | Successes | Initial valid | Executed | Fallback | Mean modified ticks | Median numerical µs/tick |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · Original frozen motor | 1.000 | 159/540 | 540/540 | 540/540 | 0 | 0.0% | 3.4 |
| B · Raw abstract description | 1.301 | 149/540 | 443/540 | 443/540 | 0 | 37.8% | 3.7 |
| C · Symbolic equations | 1.181 | 156/540 | 412/540 | 412/540 | 0 | 25.4% | 3.7 |
| D · Evaluated physics with numeric output | 2.561 | 141/540 | 341/540 | 341/540 | 0 | 34.8% | 3.7 |
| R · Raw with typed grammar | 3.122 | 104/540 | 540/540 | 540/540 | 0 | 98.7% | 20.9 |
| E · Updated executable program | 3.660 | 83/540 | 513/540 | 513/540 | 0 | 93.9% | 26.1 |
| F · Updated program + verification | 1.092 | 149/540 | 513/540 | 289/540 | 229 | 52.9% | 15.1 |
| G · Incomplete physics + observed feedback | 1.252 | 150/540 | 515/540 | 325/540 | 194 | 57.9% | 18.3 |
| H · Deterministic inverse | 0.092 | 540/540 | 540/540 | 540/540 | 0 | 100.0% | 60.9 |
| I · Physics choice, V27 style | 0.742 | 246/540 | 540/540 | 540/540 | 0 | 63.1% | 5.6 |
| J · Wrong equation structure | 1.397 | 119/540 | 524/540 | 279/540 | 247 | 51.1% | 14.7 |
| K · Stale nominal physics | 1.153 | 141/540 | 523/540 | 256/540 | 269 | 44.8% | 5.4 |
| L · No nominal description | 1.349 | 135/540 | 510/540 | 343/540 | 174 | 62.4% | 16.4 |
| P · One missing effect | 1.066 | 150/540 | 515/540 | 346/540 | 172 | 62.3% | 16.2 |
| Q · Multiple missing effects | 1.229 | 134/540 | 524/540 | 276/540 | 251 | 49.8% | 14.6 |
| W · Wrong coefficients | 1.510 | 138/540 | 520/540 | 329/540 | 195 | 60.4% | 15.9 |
| Hm · Deterministic incomplete inverse + feedback | 0.156 | 530/540 | 540/540 | 540/540 | 0 | 100.0% | 59.2 |

A verifier scores the predicted result of the generated correction before deployment. It can request one revision. Clear modeled regressions may preserve the original motor. The deterministic inverse is a separate control. Relative to the original motor, the normalized metric weights each physical family equally.

| Generated program | Mean change magnitude | Mean program characters | Revision requests | Clipped ticks | Invalid runtime ticks |
|---|---:|---:|---:|---:|---:|
| R | 3.250 | 36.2 | 0/540 | 226 | 0 |
| E | 6.155 | 71.3 | 0/540 | 2034 | 0 |
| F | 1.048 | 79.7 | 484/540 | 74 | 0 |
| G | 1.135 | 78.2 | 460/540 | 260 | 0 |
| J | 1.366 | 66.8 | 485/540 | 139 | 0 |
| K | 0.660 | 74.1 | 449/540 | 58 | 0 |
| L | 1.152 | 66.2 | 460/540 | 174 | 0 |
| P | 1.246 | 71.1 | 468/540 | 120 | 0 |
| Q | 0.868 | 69.9 | 419/540 | 98 | 0 |
| W | 1.483 | 67.7 | 486/540 | 489 | 0 |

The token grammar completed 4684/4860 initial typed programs. 176/176 incomplete outputs reached the decoding token cap. The dimensional compiler also validates the emitted program before execution.

Magnitude is the Euclidean norm in the system's own actuator units. It is logged per system in the raw output; pooled values describe actuator changes and are not physical comparisons between force and torque.

## Composition and correction outcomes

| System | Composed contexts | Original MAE | Stale MAE | Updated MAE | F helps / harms vs A | New physics dependencies |
|---|---:|---:|---:|---:|---:|---:|
| block | 36 | 1.369 | 1.424 | 1.251 | 7 / 2 | 4/36 |
| spring | 36 | 0.126 | 0.136 | 0.142 | 3 / 5 | 6/36 |
| impact | 36 | 0.780 | 0.779 | 0.580 | 21 / 0 | 11/36 |
| arm | 36 | 1.032 | 1.044 | 1.068 | 2 / 5 | 0/36 |
| coupled | 36 | 0.325 | 0.368 | 0.339 | 5 / 11 | 5/36 |

The last column counts compiled references to evaluated dynamics, including predicted motion. Independent stale, inaccurate, and omitted-relationship interventions establish whether changing those computations changes actual behavior.

## First-action prediction and nominal competence

| System | Nominal success | Original first error | Updated first error | Updated prediction error |
|---|---:|---:|---:|---:|
| block | 54/108 | 2.843 | 2.561 | 0.000 |
| spring | 92/108 | 0.481 | 0.466 | 0.000 |
| impact | 108/108 | 0.828 | 0.580 | 0.000 |
| arm | 8/108 | 6.686 | 6.216 | 0.742 |
| coupled | 69/108 | 0.803 | 0.723 | 0.000 |

## Matched model-size comparison

| Qwen checkpoint | Shared episodes | Raw B | Raw grammar R | Evaluated numeric D | Updated F | Stale K |
|---|---:|---:|---:|---:|---:|---:|
| 0.5B | 252 | 1.000 | 7.435 | 1.000 | 1.048 | 1.111 |
| 1.5B | 252 | 1.000 | 3.354 | 1.000 | 1.134 | 1.195 |
| 3B | 252 | 1.330 | 2.777 | 1.827 | 0.956 | 1.174 |
| 7B | 252 | 2.383 | 2.299 | 3.522 | 1.003 | 1.021 |

| Paired contrast on the same cases | Normalized MAE gap | 95% interval |
|---|---:|---:|
| 0.5B F vs 7B B | -1.335 | [-2.959, -0.564] |
| 0.5B F vs 7B F | +0.044 | [-0.551, +0.363] |
| 1.5B F vs 7B B | -1.249 | [-2.989, -0.164] |
| 1.5B F vs 7B F | +0.131 | [-0.542, +0.824] |
| 3B F vs 7B B | -1.428 | [-3.035, -0.661] |
| 3B F vs 7B F | -0.048 | [-0.639, +0.263] |

| Size | Frozen LLM parameters | Largest motor parameters | Combined deployed parameters | Median H200 batch decode (s) | Peak allocated GiB | Mean generated tokens |
|---|---:|---:|---:|---:|---:|---:|
| 0.5B | 494,032,768 | 878 | 494,033,646 | 0.89 | 3.89 | 24.4 |
| 1.5B | 1,543,714,304 | 878 | 1,543,715,182 | 1.23 | 8.37 | 23.8 |
| 3B | 3,085,938,688 | 878 | 3,085,939,566 | 2.92 | 13.41 | 27.3 |
| 7B | 7,615,616,512 | 878 | 7,615,617,390 | 2.69 | 25.59 | 26.5 |

## Repeated live environment changes

All runs start with nominal operation. The first transition changes the incline. At the second event, mass, friction, and drag change on the same incline. The second comparison branches from the same end state of the updated first-event trace, after one shared observed tick. The controller retains its original action path while measured language generation delay is replayed. This is simulated latency replay.

| Event | Method | Episodes | Tracking MAE (m/s) | Final 0.5 s MAE (m/s) | Median decode (s) | Mean modified ticks |
|---|---|---:|---:|---:|---:|---:|
| first | A | 12 | 3.114 | 7.795 | 0.00 | 0.0 |
| first | K | 12 | 3.024 | 7.467 | 0.92 | 43.4 |
| first | F | 12 | 2.189 | 4.938 | 0.92 | 46.6 |
| first | H | 12 | 0.005 | 0.000 | 0.00 | 120.0 |
| second | A | 12 | 4.734 | 5.139 | 0.00 | 0.0 |
| second | K | 12 | 3.558 | 2.981 | 0.94 | 53.8 |
| second | F | 12 | 4.431 | 5.082 | 0.94 | 39.4 |
| second | G | 12 | 3.774 | 3.206 | 1.11 | 51.6 |
| second | G_previous | 11 | 4.138 | 4.483 | 1.11 | 41.9 |
| second | G_related | 12 | 3.280 | 2.285 | 1.11 | 51.0 |
| second | H | 12 | 1.974 | 0.450 | 0.00 | 117.8 |

The replay selects an illustrative trajectory with a visible adaptation. At 2.48 s the local target was 1.08 m/s. The original motor reached 6.52 m/s while the updated branch reached 1.20 m/s under the generated program `u0 SET u0 - mass * predicted0 + mass * target_a0`. The paired table includes the entire cohort.

## Offline Go1 correction authority

The coordinated-action oracle tested 19 bounded joint-target candidates per saved state and resumed the original motor after one tick. Over 64 states, falls changed from 23 to 19 within 500 ms. The oracle reads actual future outcomes during its offline search. It estimates what the action interface could achieve.

The full-course gate fell short. The paired oracle and the two coupled simpler systems are all required under the stated protocol.

## Swap the blueprint while holding the generated program fixed

This block intervention runs the same authored F program twice. Only the referenced values and dynamics inside its executable environment graph change. For verified fallbacks both runs preserve the motor.

The stale blueprint changed the first issued command by at least 0.05 N in 10/108 matched cases. Mean tracking MAE was 0.731 m/s with the current blueprint and 0.859 m/s with the stale blueprint.

## Artifacts

- [Protocol](protocol.json)
- [Reproduction](../../v28/README.md)
- [System and model-size plots](plots/systems-and-scale.png)
- [Held-out effects](plots/block-composition.png)
- [Grammar and runtime](plots/validity-and-overhead.png)
- [H200 latency plot](plots/inference-latency.png)
- [Live transition plot](plots/live-transitions.png)
- [Simulation recording](transitions.mp4)
- [Incorrect physics replay](incorrect-physics.mp4)
- [Example executable blueprint](blueprints/block-complete.phys)
- [Go1 oracle records](go1-oracle.json)
- [Motor fitting receipts](nominal-fit.json)
- [Competent motor-bank receipts](stable-nominal-fit.json)
