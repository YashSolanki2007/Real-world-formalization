# Panda model scaling and table friction

The study used Apple GPU (MPS) for fitting and MuJoCo on CPU for closed-loop rollouts.

The hybrid ranks moves from the V10-style planner. Direct policies predict the object, displacement, or stop command from numeric goals and the same public observations. All methods share the same push executor. All learned methods imitate choices from the same successful expert demonstrations.

| Test | Controller | Parameters | Success | Safety failures | Trials |
| --- | --- | ---: | ---: | ---: | ---: |
| familiar | nominal | 0 | 100.0% | 0 | 192 |
| familiar | hybrid | 15,135 | 100.0% | 0 | 576 |
| familiar | direct_15k | 15,207 | 100.0% | 0 | 576 |
| familiar | direct_150k | 152,995 | 100.0% | 0 | 576 |
| familiar | direct_1m | 999,331 | 100.0% | 0 | 576 |
| familiar | direct_10m | 10,003,900 | 100.0% | 0 | 576 |
| weighted | nominal | 0 | 100.0% | 0 | 48 |
| weighted | hybrid | 15,135 | 100.0% | 0 | 144 |
| weighted | direct_15k | 15,207 | 100.0% | 0 | 144 |
| weighted | direct_150k | 152,995 | 100.0% | 0 | 144 |
| weighted | direct_1m | 999,331 | 95.8% | 0 | 144 |
| weighted | direct_10m | 10,003,900 | 97.9% | 0 | 144 |
| coupled | nominal | 0 | 89.6% | 0 | 48 |
| coupled | hybrid | 15,135 | 89.6% | 0 | 144 |
| coupled | direct_15k | 15,207 | 0.7% | 1 | 144 |
| coupled | direct_150k | 152,995 | 9.7% | 10 | 144 |
| coupled | direct_1m | 999,331 | 9.0% | 1 | 144 |
| coupled | direct_10m | 10,003,900 | 6.2% | 0 | 144 |
| live_edit | nominal | 0 | 100.0% | 0 | 48 |
| live_edit | hybrid | 15,135 | 100.0% | 0 | 144 |
| live_edit | direct_15k | 15,207 | 45.1% | 0 | 144 |
| live_edit | direct_150k | 152,995 | 64.6% | 0 | 144 |
| live_edit | direct_1m | 999,331 | 72.2% | 2 | 144 |
| live_edit | direct_10m | 10,003,900 | 64.6% | 0 | 144 |
| friction_reference | nominal | 0 | 100.0% | 0 | 64 |
| friction_reference | hybrid | 15,135 | 100.0% | 0 | 192 |
| friction_reference | direct_15k | 15,207 | 99.5% | 0 | 192 |
| friction_reference | direct_150k | 152,995 | 100.0% | 0 | 192 |
| friction_reference | direct_1m | 999,331 | 100.0% | 0 | 192 |
| friction_reference | direct_10m | 10,003,900 | 99.5% | 0 | 192 |
| friction_low | nominal | 0 | 100.0% | 0 | 64 |
| friction_low | hybrid | 15,135 | 100.0% | 0 | 192 |
| friction_low | direct_15k | 15,207 | 100.0% | 0 | 192 |
| friction_low | direct_150k | 152,995 | 100.0% | 0 | 192 |
| friction_low | direct_1m | 999,331 | 99.5% | 0 | 192 |
| friction_low | direct_10m | 10,003,900 | 99.5% | 0 | 192 |
| friction_high | nominal | 0 | 100.0% | 0 | 64 |
| friction_high | hybrid | 15,135 | 100.0% | 0 | 192 |
| friction_high | direct_15k | 15,207 | 98.4% | 0 | 192 |
| friction_high | direct_150k | 152,995 | 99.0% | 0 | 192 |
| friction_high | direct_1m | 999,331 | 98.4% | 0 | 192 |
| friction_high | direct_10m | 10,003,900 | 98.4% | 0 | 192 |

The friction interventions change the cube-table contact coefficient. Initial positions, object masses, and goals are shared within each friction trio. The contact-history inputs record the previous push requested displacement, observed displacement, selected object, contact, and duration.

| Controller | Median decision latency | p95 decision latency |
| --- | ---: | ---: |
| nominal | 0.591 ms | 0.618 ms |
| hybrid | 0.743 ms | 0.765 ms |
| direct_15k | 0.043 ms | 0.045 ms |
| direct_150k | 0.045 ms | 0.046 ms |
| direct_1m | 0.052 ms | 0.055 ms |
| direct_10m | 0.670 ms | 0.711 ms |

Timing uses one CPU thread, warm batch-one decisions, and shared simulator states. It includes geometric candidate generation where applicable and excludes physical execution.

The JSON summary records scene-paired intervals, mean completion steps among successful trials, and the 10M trigger decision. The fixed demonstration budget makes this a capacity comparison at that data budget.
