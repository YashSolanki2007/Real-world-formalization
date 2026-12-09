# Formal knowledge transfer in a visual world model

A NumPy simulator generated four antialiased 64 × 64 grayscale frames and 20 future states per trajectory at 0.05 s per step. A model received the frames, future actions and, where applicable, a numerical context or a declarative formal program. The model predicted position and velocity through a learned action-conditioned recurrence. The simulator's equations generated supervision and reference trajectories.

Each counterfactual family shared images, initial state and actions. The images depict coasting before the intervention. Friction-only training used four distinct friction settings and a fifth scenario with the first coefficient and a different mass. Structural training paired programs with different interactions. All model types saw the same data and visual auxiliary supervision.

The simulator uses kinetic friction, a static threshold 1.15 times the kinetic limit and an exact dry-friction step. It subdivides other interacting forces into eight substeps. A fixed bounded camera map keeps the block observable. Color, dimensions and background are sampled independently. Initial position is uniform from −2.4 to 2.4 m. Initial velocity ranges from −3 to 3 m/s, with 20% of starts exactly at rest.

Training friction values were 0.10, 0.20, 0.30 and 0.40. The mass grid was 1.25, 2.00, 2.75, 3.50 and 4.25 kg. Training action magnitudes were 0, 3, 6, 14, 18 and 22 N, with either sign and four consecutive five-step segments. The force interpolation set uses magnitudes 8–12 N and the extrapolation set uses 24–30 N. Each data split has disjoint family IDs generated from a fixed seed schedule starting at 20261208. Each fit uses only its own training subset for normalization. A fixed validation set selects the checkpoint by prediction MSE. The independent test sets are used for reporting.

The shared visual encoder uses four stride-2 convolutions with 24, 40, 64 and 128 channels and produces 16 spatial tokens of width 128. The graph encoder has 48-dimensional type, symbol and continuous-value features and three directed, relation-conditioned message-passing layers, including explicit reverse edge types. Cross-attention uses four heads and all knowledge tokens. A 128-wide GRU rolls forward given the action sequence. It predicts both state variables on every step without teacher forcing. A separate visual head recovers the current state during training.

All full comparisons use 600 AdamW updates, 16 families per batch, and the same learning rate, validation schedule and shared visual architecture. Model F and model G add the explicit pairwise counterfactual loss at weight 1. All models use visual loss at weight 0.1. Models differ in parameter count because of their conditioning modules. Training fractions use nested complete families per seed and a fixed update budget. The three-seed standard deviation follows ±. Selected tables give 95% Student-t intervals across seeds in brackets, with nonnegative lower bounds for RMSE.

| Model | Conditioning | Trainable parameters | Pilot 20-step ID velocity RMSE (m/s) |
|---|---|---:|---:|
| A | Images and actions | 506,532 | 1.612 |
| B | Numeric values | 524,580 | 0.438 |
| C | Flat formal tokens | 521,588 | 0.694 |
| D | Graph + concatenation | 540,500 | 1.045 |
| E | Graph + attention | 606,804 | 1.525 |
| F | Graph + attention + CF loss | 606,804 | 0.847 |
| G | Numeric values + CF loss | 524,580 | 0.513 |
| H | Flat formal tokens + attention | 587,892 | 1.456 |

## Prediction and parameter transfer

### In-distribution position RMSE (m)

| Model | 1 steps | 5 steps | 10 steps | 20 steps |
| --- | ---: | ---: | ---: | ---: |
| A | 0.179 ± 0.060 | 0.236 ± 0.037 | 0.422 ± 0.053 | 0.980 ± 0.058 |
| B | 0.150 ± 0.014 | 0.174 ± 0.025 | 0.219 ± 0.033 | 0.435 ± 0.057 |
| C | 0.135 ± 0.018 | 0.150 ± 0.022 | 0.214 ± 0.020 | 0.429 ± 0.029 |
| D | 0.155 ± 0.040 | 0.183 ± 0.058 | 0.234 ± 0.075 | 0.432 ± 0.080 |
| E | 0.137 ± 0.022 | 0.197 ± 0.040 | 0.335 ± 0.094 | 0.795 ± 0.240 |
| F | 0.132 ± 0.020 | 0.160 ± 0.032 | 0.219 ± 0.039 | 0.424 ± 0.062 |
| G | 0.133 ± 0.043 | 0.141 ± 0.037 | 0.184 ± 0.036 | 0.342 ± 0.055 |
| H | 0.174 ± 0.028 | 0.187 ± 0.029 | 0.290 ± 0.022 | 0.570 ± 0.071 |

### In-distribution velocity RMSE (m/s)

| Model | 1 steps | 5 steps | 10 steps | 20 steps |
| --- | ---: | ---: | ---: | ---: |
| A | 0.508 ± 0.108 | 0.883 ± 0.108 | 1.107 ± 0.085 | 1.586 ± 0.051 |
| B | 0.325 ± 0.072 | 0.345 ± 0.071 | 0.376 ± 0.114 | 0.547 ± 0.075 |
| C | 0.304 ± 0.013 | 0.328 ± 0.024 | 0.378 ± 0.039 | 0.537 ± 0.024 |
| D | 0.339 ± 0.098 | 0.338 ± 0.076 | 0.365 ± 0.062 | 0.502 ± 0.067 |
| E | 0.445 ± 0.114 | 0.709 ± 0.244 | 0.875 ± 0.316 | 1.258 ± 0.516 |
| F | 0.348 ± 0.062 | 0.353 ± 0.041 | 0.362 ± 0.046 | 0.488 ± 0.037 |
| G | 0.249 ± 0.014 | 0.252 ± 0.024 | 0.269 ± 0.024 | 0.363 ± 0.043 |
| H | 0.456 ± 0.111 | 0.548 ± 0.105 | 0.613 ± 0.109 | 0.795 ± 0.106 |

### Friction interpolation position RMSE (m)

| Model | 1 steps | 5 steps | 10 steps | 20 steps |
| --- | ---: | ---: | ---: | ---: |
| A | 0.187 ± 0.059 | 0.240 ± 0.038 | 0.410 ± 0.031 | 0.904 ± 0.050 |
| B | 0.141 ± 0.016 | 0.164 ± 0.031 | 0.211 ± 0.039 | 0.380 ± 0.027 |
| C | 0.126 ± 0.021 | 0.140 ± 0.018 | 0.194 ± 0.013 | 0.366 ± 0.005 |
| D | 0.151 ± 0.041 | 0.174 ± 0.065 | 0.221 ± 0.074 | 0.368 ± 0.070 |
| E | 0.141 ± 0.023 | 0.208 ± 0.034 | 0.332 ± 0.089 | 0.708 ± 0.259 |
| F | 0.132 ± 0.024 | 0.166 ± 0.031 | 0.220 ± 0.040 | 0.393 ± 0.070 |
| G | 0.132 ± 0.038 | 0.143 ± 0.027 | 0.174 ± 0.031 | 0.301 ± 0.058 |
| H | 0.181 ± 0.028 | 0.196 ± 0.017 | 0.274 ± 0.023 | 0.493 ± 0.046 |

### Friction interpolation velocity RMSE (m/s)

| Model | 1 steps | 5 steps | 10 steps | 20 steps |
| --- | ---: | ---: | ---: | ---: |
| A | 0.491 ± 0.077 | 0.818 ± 0.040 | 1.072 ± 0.075 | 1.415 ± 0.026 |
| B | 0.302 ± 0.064 | 0.316 ± 0.065 | 0.344 ± 0.080 | 0.461 ± 0.046 |
| C | 0.267 ± 0.014 | 0.281 ± 0.014 | 0.328 ± 0.035 | 0.446 ± 0.060 |
| D | 0.308 ± 0.089 | 0.298 ± 0.064 | 0.318 ± 0.059 | 0.411 ± 0.085 |
| E | 0.437 ± 0.119 | 0.679 ± 0.242 | 0.832 ± 0.363 | 1.101 ± 0.515 |
| F | 0.360 ± 0.070 | 0.352 ± 0.033 | 0.341 ± 0.045 | 0.444 ± 0.059 |
| G | 0.237 ± 0.008 | 0.246 ± 0.022 | 0.249 ± 0.030 | 0.317 ± 0.036 |
| H | 0.439 ± 0.120 | 0.505 ± 0.118 | 0.533 ± 0.104 | 0.667 ± 0.101 |

### Friction extrapolation position RMSE (m)

| Model | 1 steps | 5 steps | 10 steps | 20 steps |
| --- | ---: | ---: | ---: | ---: |
| A | 0.174 ± 0.056 | 0.250 ± 0.030 | 0.495 ± 0.046 | 1.075 ± 0.071 |
| B | 0.208 ± 0.061 | 0.229 ± 0.047 | 0.265 ± 0.024 | 0.388 ± 0.069 |
| C | 0.181 ± 0.017 | 0.164 ± 0.004 | 0.217 ± 0.006 | 0.335 ± 0.011 |
| D | 0.181 ± 0.053 | 0.205 ± 0.052 | 0.277 ± 0.027 | 0.482 ± 0.070 |
| E | 0.140 ± 0.029 | 0.229 ± 0.039 | 0.427 ± 0.100 | 0.897 ± 0.239 |
| F | 0.135 ± 0.023 | 0.174 ± 0.016 | 0.277 ± 0.029 | 0.538 ± 0.120 |
| G | 0.143 ± 0.023 | 0.151 ± 0.036 | 0.183 ± 0.036 | 0.279 ± 0.015 |
| H | 0.212 ± 0.049 | 0.229 ± 0.042 | 0.342 ± 0.066 | 0.594 ± 0.152 |

### Friction extrapolation velocity RMSE (m/s)

| Model | 1 steps | 5 steps | 10 steps | 20 steps |
| --- | ---: | ---: | ---: | ---: |
| A | 0.504 ± 0.106 | 1.093 ± 0.160 | 1.455 ± 0.164 | 1.748 ± 0.217 |
| B | 0.542 ± 0.079 | 0.391 ± 0.046 | 0.384 ± 0.035 | 0.477 ± 0.194 |
| C | 0.284 ± 0.041 | 0.436 ± 0.055 | 0.466 ± 0.046 | 0.459 ± 0.042 |
| D | 0.309 ± 0.051 | 0.445 ± 0.062 | 0.537 ± 0.092 | 0.707 ± 0.189 |
| E | 0.482 ± 0.133 | 0.961 ± 0.294 | 1.234 ± 0.423 | 1.556 ± 0.486 |
| F | 0.346 ± 0.047 | 0.564 ± 0.134 | 0.681 ± 0.214 | 0.796 ± 0.229 |
| G | 0.288 ± 0.065 | 0.276 ± 0.032 | 0.278 ± 0.053 | 0.366 ± 0.091 |
| H | 0.435 ± 0.120 | 0.673 ± 0.107 | 0.762 ± 0.142 | 0.865 ± 0.199 |

### Mass interpolation position RMSE (m)

| Model | 1 steps | 5 steps | 10 steps | 20 steps |
| --- | ---: | ---: | ---: | ---: |
| A | 0.177 ± 0.046 | 0.208 ± 0.045 | 0.343 ± 0.029 | 0.762 ± 0.032 |
| B | 0.138 ± 0.017 | 0.164 ± 0.026 | 0.214 ± 0.029 | 0.379 ± 0.038 |
| C | 0.129 ± 0.018 | 0.149 ± 0.016 | 0.217 ± 0.010 | 0.381 ± 0.007 |
| D | 0.154 ± 0.040 | 0.183 ± 0.054 | 0.239 ± 0.063 | 0.404 ± 0.080 |
| E | 0.138 ± 0.023 | 0.201 ± 0.039 | 0.316 ± 0.072 | 0.640 ± 0.162 |
| F | 0.132 ± 0.028 | 0.161 ± 0.037 | 0.216 ± 0.045 | 0.407 ± 0.087 |
| G | 0.130 ± 0.043 | 0.138 ± 0.038 | 0.171 ± 0.039 | 0.306 ± 0.043 |
| H | 0.183 ± 0.025 | 0.209 ± 0.025 | 0.310 ± 0.033 | 0.547 ± 0.075 |

### Mass interpolation velocity RMSE (m/s)

| Model | 1 steps | 5 steps | 10 steps | 20 steps |
| --- | ---: | ---: | ---: | ---: |
| A | 0.468 ± 0.060 | 0.695 ± 0.053 | 0.843 ± 0.037 | 1.170 ± 0.014 |
| B | 0.310 ± 0.062 | 0.342 ± 0.074 | 0.372 ± 0.069 | 0.490 ± 0.059 |
| C | 0.297 ± 0.011 | 0.347 ± 0.005 | 0.390 ± 0.006 | 0.499 ± 0.085 |
| D | 0.325 ± 0.073 | 0.366 ± 0.042 | 0.390 ± 0.029 | 0.513 ± 0.021 |
| E | 0.421 ± 0.100 | 0.618 ± 0.165 | 0.723 ± 0.218 | 0.957 ± 0.335 |
| F | 0.340 ± 0.079 | 0.375 ± 0.082 | 0.410 ± 0.094 | 0.555 ± 0.136 |
| G | 0.244 ± 0.020 | 0.264 ± 0.017 | 0.267 ± 0.020 | 0.333 ± 0.037 |
| H | 0.441 ± 0.108 | 0.571 ± 0.105 | 0.627 ± 0.126 | 0.741 ± 0.182 |

### Mass extrapolation position RMSE (m)

| Model | 1 steps | 5 steps | 10 steps | 20 steps |
| --- | ---: | ---: | ---: | ---: |
| A | 0.185 ± 0.048 | 0.407 ± 0.017 | 1.156 ± 0.015 | 3.369 ± 0.027 |
| B | 0.226 ± 0.056 | 0.306 ± 0.053 | 0.625 ± 0.045 | 2.047 ± 0.045 |
| C | 0.150 ± 0.009 | 0.289 ± 0.024 | 0.734 ± 0.011 | 2.250 ± 0.066 |
| D | 0.170 ± 0.038 | 0.318 ± 0.042 | 0.843 ± 0.025 | 2.531 ± 0.075 |
| E | 0.142 ± 0.019 | 0.394 ± 0.048 | 1.074 ± 0.175 | 3.123 ± 0.436 |
| F | 0.134 ± 0.018 | 0.317 ± 0.036 | 0.844 ± 0.079 | 2.480 ± 0.157 |
| G | 0.137 ± 0.035 | 0.229 ± 0.036 | 0.525 ± 0.014 | 1.767 ± 0.077 |
| H | 0.203 ± 0.036 | 0.333 ± 0.043 | 0.869 ± 0.130 | 2.646 ± 0.223 |

### Mass extrapolation velocity RMSE (m/s)

| Model | 1 steps | 5 steps | 10 steps | 20 steps |
| --- | ---: | ---: | ---: | ---: |
| A | 0.702 ± 0.053 | 2.868 ± 0.070 | 4.162 ± 0.088 | 5.950 ± 0.117 |
| B | 0.393 ± 0.102 | 1.311 ± 0.116 | 2.307 ± 0.128 | 3.813 ± 0.178 |
| C | 0.428 ± 0.042 | 1.774 ± 0.025 | 2.654 ± 0.059 | 4.023 ± 0.090 |
| D | 0.482 ± 0.023 | 2.067 ± 0.037 | 3.024 ± 0.047 | 4.442 ± 0.120 |
| E | 0.643 ± 0.146 | 2.572 ± 0.492 | 3.761 ± 0.631 | 5.434 ± 0.762 |
| F | 0.515 ± 0.066 | 2.046 ± 0.138 | 2.981 ± 0.151 | 4.368 ± 0.136 |
| G | 0.299 ± 0.012 | 1.169 ± 0.034 | 2.025 ± 0.094 | 3.388 ± 0.178 |
| H | 0.593 ± 0.052 | 2.099 ± 0.306 | 3.123 ± 0.388 | 4.736 ± 0.394 |

### Force interpolation position RMSE (m)

| Model | 1 steps | 5 steps | 10 steps | 20 steps |
| --- | ---: | ---: | ---: | ---: |
| A | 0.178 ± 0.050 | 0.202 ± 0.040 | 0.323 ± 0.026 | 0.724 ± 0.030 |
| B | 0.139 ± 0.014 | 0.151 ± 0.022 | 0.200 ± 0.020 | 0.345 ± 0.015 |
| C | 0.128 ± 0.027 | 0.134 ± 0.015 | 0.190 ± 0.016 | 0.322 ± 0.029 |
| D | 0.156 ± 0.046 | 0.172 ± 0.066 | 0.220 ± 0.070 | 0.359 ± 0.078 |
| E | 0.136 ± 0.024 | 0.181 ± 0.028 | 0.282 ± 0.057 | 0.590 ± 0.178 |
| F | 0.124 ± 0.029 | 0.153 ± 0.030 | 0.211 ± 0.028 | 0.361 ± 0.026 |
| G | 0.121 ± 0.044 | 0.137 ± 0.036 | 0.175 ± 0.039 | 0.288 ± 0.062 |
| H | 0.176 ± 0.026 | 0.188 ± 0.031 | 0.269 ± 0.022 | 0.462 ± 0.064 |

### Force interpolation velocity RMSE (m/s)

| Model | 1 steps | 5 steps | 10 steps | 20 steps |
| --- | ---: | ---: | ---: | ---: |
| A | 0.454 ± 0.071 | 0.652 ± 0.006 | 0.800 ± 0.019 | 1.115 ± 0.024 |
| B | 0.300 ± 0.045 | 0.321 ± 0.041 | 0.321 ± 0.031 | 0.416 ± 0.040 |
| C | 0.282 ± 0.003 | 0.300 ± 0.007 | 0.319 ± 0.014 | 0.417 ± 0.069 |
| D | 0.311 ± 0.069 | 0.316 ± 0.040 | 0.316 ± 0.048 | 0.392 ± 0.057 |
| E | 0.410 ± 0.093 | 0.567 ± 0.144 | 0.668 ± 0.218 | 0.909 ± 0.347 |
| F | 0.341 ± 0.072 | 0.345 ± 0.041 | 0.329 ± 0.015 | 0.386 ± 0.048 |
| G | 0.239 ± 0.031 | 0.259 ± 0.020 | 0.242 ± 0.031 | 0.293 ± 0.030 |
| H | 0.403 ± 0.098 | 0.469 ± 0.074 | 0.506 ± 0.085 | 0.601 ± 0.103 |

### Force extrapolation position RMSE (m)

| Model | 1 steps | 5 steps | 10 steps | 20 steps |
| --- | ---: | ---: | ---: | ---: |
| A | 0.190 ± 0.054 | 0.324 ± 0.059 | 0.653 ± 0.056 | 1.944 ± 0.063 |
| B | 0.148 ± 0.018 | 0.218 ± 0.031 | 0.322 ± 0.071 | 1.076 ± 0.138 |
| C | 0.140 ± 0.020 | 0.204 ± 0.050 | 0.286 ± 0.039 | 1.076 ± 0.156 |
| D | 0.162 ± 0.041 | 0.219 ± 0.066 | 0.296 ± 0.093 | 1.171 ± 0.119 |
| E | 0.151 ± 0.022 | 0.276 ± 0.056 | 0.535 ± 0.183 | 1.738 ± 0.319 |
| F | 0.130 ± 0.024 | 0.185 ± 0.035 | 0.298 ± 0.041 | 1.059 ± 0.174 |
| G | 0.127 ± 0.039 | 0.153 ± 0.037 | 0.215 ± 0.045 | 0.881 ± 0.048 |
| H | 0.194 ± 0.019 | 0.262 ± 0.021 | 0.401 ± 0.059 | 1.401 ± 0.163 |

### Force extrapolation velocity RMSE (m/s)

| Model | 1 steps | 5 steps | 10 steps | 20 steps |
| --- | ---: | ---: | ---: | ---: |
| A | 0.564 ± 0.090 | 1.465 ± 0.103 | 2.128 ± 0.081 | 3.216 ± 0.165 |
| B | 0.353 ± 0.076 | 0.465 ± 0.093 | 0.663 ± 0.204 | 1.613 ± 0.286 |
| C | 0.322 ± 0.017 | 0.441 ± 0.026 | 0.652 ± 0.102 | 1.557 ± 0.162 |
| D | 0.345 ± 0.107 | 0.401 ± 0.114 | 0.660 ± 0.113 | 1.634 ± 0.179 |
| E | 0.504 ± 0.145 | 1.179 ± 0.537 | 1.653 ± 0.735 | 2.680 ± 0.693 |
| F | 0.384 ± 0.077 | 0.504 ± 0.057 | 0.643 ± 0.159 | 1.454 ± 0.103 |
| G | 0.259 ± 0.033 | 0.342 ± 0.063 | 0.500 ± 0.026 | 1.308 ± 0.038 |
| H | 0.474 ± 0.149 | 0.721 ± 0.176 | 1.025 ± 0.271 | 2.126 ± 0.331 |

### Long-horizon velocity with 95% intervals

| Model | In-distribution | Friction interpolation | Friction extrapolation |
|---|---:|---:|---:|
| A | 1.586 ± 0.051 [1.460, 1.712] | 1.415 ± 0.026 [1.351, 1.480] | 1.748 ± 0.217 [1.209, 2.288] |
| B | 0.547 ± 0.075 [0.360, 0.735] | 0.461 ± 0.046 [0.348, 0.574] | 0.477 ± 0.194 [0.000, 0.959] |
| C | 0.537 ± 0.024 [0.476, 0.597] | 0.446 ± 0.060 [0.296, 0.596] | 0.459 ± 0.042 [0.356, 0.563] |
| D | 0.502 ± 0.067 [0.335, 0.669] | 0.411 ± 0.085 [0.201, 0.621] | 0.707 ± 0.189 [0.237, 1.177] |
| E | 1.258 ± 0.516 [0.000, 2.540] | 1.101 ± 0.515 [0.000, 2.380] | 1.556 ± 0.486 [0.349, 2.764] |
| F | 0.488 ± 0.037 [0.396, 0.580] | 0.444 ± 0.059 [0.297, 0.591] | 0.796 ± 0.229 [0.228, 1.364] |
| G | 0.363 ± 0.043 [0.255, 0.472] | 0.317 ± 0.036 [0.227, 0.406] | 0.366 ± 0.091 [0.140, 0.591] |
| H | 0.795 ± 0.106 [0.531, 1.058] | 0.667 ± 0.101 [0.415, 0.918] | 0.865 ± 0.199 [0.371, 1.359] |

## Sample efficiency

Cells are 20-step in-distribution velocity RMSE in m/s.

| Model | 1% | 5% | 10% | 25% | 50% | 100% |
|---|---:|---:|---:|---:|---:|---:|
| A | 1.889 ± 0.084 | 1.594 ± 0.029 | 1.587 ± 0.064 | 1.628 ± 0.077 | 1.650 ± 0.059 | 1.586 ± 0.051 |
| B | 1.106 ± 0.047 | 0.512 ± 0.052 | 0.454 ± 0.015 | 0.462 ± 0.017 | 0.480 ± 0.031 | 0.547 ± 0.075 |
| C | 1.130 ± 0.124 | 0.572 ± 0.060 | 0.530 ± 0.020 | 0.527 ± 0.036 | 0.453 ± 0.047 | 0.537 ± 0.024 |
| D | 1.131 ± 0.139 | 0.534 ± 0.016 | 0.498 ± 0.006 | 0.513 ± 0.057 | 0.468 ± 0.071 | 0.502 ± 0.067 |
| E | 1.390 ± 0.332 | 0.716 ± 0.258 | 0.789 ± 0.013 | 1.575 ± 0.037 | 1.518 ± 0.178 | 1.258 ± 0.516 |
| F | 1.186 ± 0.126 | 0.577 ± 0.069 | 0.859 ± 0.688 | 0.894 ± 0.615 | 0.550 ± 0.059 | 0.488 ± 0.037 |
| G | 1.147 ± 0.146 | 0.533 ± 0.074 | 0.357 ± 0.059 | 0.328 ± 0.029 | 0.370 ± 0.043 | 0.363 ± 0.043 |
| H | 1.209 ± 0.160 | 0.630 ± 0.033 | 0.917 ± 0.547 | 0.887 ± 0.391 | 0.978 ± 0.303 | 0.795 ± 0.106 |

## Counterfactual consistency

The target is the difference between two outcomes in the same family. Correct-direction rates ignore velocity deltas with magnitude at or below 0.05 m/s.

| Model | ID velocity change RMSE (m/s) | ID direction accuracy | Friction extrapolation velocity change RMSE (m/s) |
|---|---:|---:|---:|
| A | 1.590 ± 0.000 | 0.0% | 0.585 ± 0.000 |
| B | 0.464 ± 0.036 | 93.4% | 0.310 ± 0.050 |
| C | 0.479 ± 0.032 | 92.1% | 0.328 ± 0.027 |
| D | 0.513 ± 0.075 | 91.4% | 0.429 ± 0.105 |
| E | 1.293 ± 0.514 | 62.3% | 0.538 ± 0.082 |
| F | 0.426 ± 0.059 | 93.3% | 0.428 ± 0.153 |
| G | 0.301 ± 0.005 | 95.3% | 0.287 ± 0.069 |
| H | 0.793 ± 0.141 | 83.8% | 0.385 ± 0.061 |

## Structural transfer

Training used individual interactions and selected combinations of dry friction, linear drag, a spring to the origin, a constant force and an incline. Friction + spring, drag + spring and friction + drag + spring were held out in full. The direction intervention switches the direction of a constant external force in the graph while preserving its magnitude and all other numerical properties. Numerical baselines receive the equivalent signed force and interaction-presence indicators. This tests combinations of known interactions.

| Model | Composition velocity RMSE (m/s), 95% interval | Direction-edit velocity delta RMSE (m/s) |
|---|---:|---:|
| A | 1.563 ± 0.258 [0.923, 2.203] | 2.605 ± 0.000 |
| B | 0.707 ± 0.077 [0.516, 0.899] | 0.386 ± 0.104 |
| C | 0.692 ± 0.041 [0.590, 0.795] | 0.707 ± 0.102 |
| D | 0.663 ± 0.088 [0.445, 0.881] | 0.775 ± 0.226 |
| E | 1.243 ± 0.244 [0.638, 1.848] | 1.573 ± 0.894 |
| F | 0.893 ± 0.103 [0.637, 1.149] | 0.668 ± 0.160 |
| G | 0.477 ± 0.029 [0.404, 0.550] | 0.263 ± 0.069 |
| H | 0.966 ± 0.083 [0.761, 1.171] | 1.019 ± 0.146 |

### Individual held-out combinations

| Model | drag + spring | friction + spring | friction + drag + spring |
| --- | ---: | ---: | ---: |
| A | 1.203 ± 0.201 | 1.661 ± 0.220 | 1.785 ± 0.345 |
| B | 0.629 ± 0.213 | 0.630 ± 0.121 | 0.817 ± 0.102 |
| C | 0.676 ± 0.061 | 0.631 ± 0.063 | 0.757 ± 0.026 |
| D | 0.623 ± 0.064 | 0.615 ± 0.048 | 0.737 ± 0.155 |
| E | 1.004 ± 0.230 | 1.258 ± 0.266 | 1.432 ± 0.285 |
| F | 0.917 ± 0.088 | 0.912 ± 0.201 | 0.845 ± 0.034 |
| G | 0.405 ± 0.101 | 0.521 ± 0.076 | 0.490 ± 0.080 |
| H | 0.858 ± 0.059 | 0.837 ± 0.073 | 1.148 ± 0.232 |

## Graph interventions and linear probes

These are frozen-checkpoint interventions. Removing the interface bypasses it, while masking the program still exercises the interface with empty input. Removing property nodes removes both their continuous values and incident edges. The linear readouts fit on validation families and score coefficients on independent ID test families. Attention maps describe weights and accompany the causal interventions.

| Intervention | Friction F velocity change from clean (m/s) | Composition F velocity change from clean (m/s) |
|---|---:|---:|
| missing | 1.698 ± 0.177 | 1.779 ± 0.303 |
| shuffle | 1.901 ± 0.064 | 2.239 ± 0.225 |
| no properties | 2.706 ± 0.196 | 1.734 ± 0.427 |
| no edges | 0.669 ± 0.027 | 1.143 ± 0.599 |
| no direction edges | 0.184 ± 0.123 | 0.451 ± 0.467 |
| interface | 2.123 ± 0.162 | 1.853 ± 0.277 |
| permuted | 0.000 ± 0.000 | 0.000 ± 0.000 |
| irrelevant property | 0.693 ± 0.162 | 0.473 ± 0.266 |

| Model | Friction readout RMSE before attention | Friction readout RMSE after attention |
|---|---:|---:|
| E | 0.111 ± 0.000 | 0.058 ± 0.048 |
| F | 0.111 ± 0.000 | 0.008 ± 0.003 |
