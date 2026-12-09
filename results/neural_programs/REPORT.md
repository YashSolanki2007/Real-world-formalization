# V16 · Formal programs that configure learned physical dynamics

## Findings

**Explicit interaction modules substantially improved transfer to larger visual scenes and unseen wiring. The same computation worked through the numerical routing interface.** The most convincing result belongs to the organization of learned computation. The experiment found no inherent prediction advantage for DSL syntax over an equivalent numerical graph.

V16 ran 262 training fits on H200s, including the V15 reruns, and retained 355 checkpoints. The full comparisons used three training seeds. Prediction used four past images, future actions, and the assigned knowledge inputs. The simulator provided trajectory labels and diagnostic reference values. The models used a learned latent update and recomputed each active interaction on every future tick.

| Model | Unseen single-block combinations | Three-object rewiring | Eight-object chain |
|---|---:|---:|---:|
| B · Numerical conditioning | 0.410 | 0.930 | 1.004 |
| D · Graph encoder and concatenation | 0.560 | 0.974 | 1.073 |
| F · Typed modules with additive aggregation | 0.414 | 0.250 | 0.260 |
| G · Typed modules with learned aggregation | **0.375** | **0.204** | **0.202** |
| H · Typed modules with relational message passing | 0.379 | 0.236 | 0.254 |
| I · Equivalent numerical edge inputs and a shared message network | 0.565 | 0.442 | 0.408 |
| J · Numerical routing through H's architecture | 0.379 | 0.253 | 0.263 |
| K · Shared learned primitives | 0.414 | 0.263 | 0.289 |

Each number is mean one-second velocity RMSE in m/s over three seeds. The first column comes from separate single-block training. The other two come from models trained on one to three objects. The results archive includes every horizon, position errors, individual combinations, per-object errors, standard deviations and paired 95% intervals. [Complete numerical results](RESULTS.md)

## 1. What longer training revealed about V15

At 600 updates, two attention seeds had almost zero velocity response to program edits. At 2,000, those seeds produced about **1.41–1.45 m/s** RMS response on validation families. Their formal-encoder gradient norms increased from approximately **0.0001 and 0.0048** to **0.043 and 0.008**. The attention output already had substantial norm before the response appeared. Longer training rescued communication in these runs. The measurements do not isolate residual bypass or representation collapse as its cause.

At 5,000 updates, numerical conditioning with counterfactual loss achieved **0.131 m/s** in-distribution and **0.126 m/s** on friction extrapolation. Graph concatenation with counterfactual loss achieved **0.126 m/s** in-distribution and **0.898 m/s** extrapolating. At 10,000 updates the latter reached **0.095 m/s** in-distribution and **0.975 m/s** on extrapolation. Flat formal tokens with counterfactual loss reached **0.171 m/s** on friction extrapolation at 5,000. Adding optimization steps addressed early program neglect. How physical values were represented still mattered beyond the training range.

The previously missing graph-concatenation counterfactual control improved results. At 5,000 updates, adding the loss reduced velocity-change RMSE from **0.160 to 0.118 m/s** on friction and reduced held-out combination error from **0.364 to 0.262 m/s** on the composition suite. The extended V15 numerical model with the same loss achieved **0.314 m/s** on that suite. The numerical reruns reproduced the archived 600-step means to displayed precision. Fresh graph fits showed early optimization variation. Each budget uses the best validation checkpoint available by that cutoff. Some curves were still improving at the last cutoff, so the study does not establish convergence. [Optimization curves](v15_extended_optimization.png)

## 2. Which kinds of structure transferred

**Single-object composition.** Learned aggregation achieved **0.375 m/s** on three held-out combinations versus **0.410 m/s** for the V16 numerical baseline. The extended V15 graph-concatenation control obtained **0.262 m/s** on the same suite using a longer budget and different predictor. On the four-interaction suite, the V16 numeric baseline achieved **0.559 m/s** and the best modular model achieved **0.622 m/s**. On a separate threshold test, two drives each stayed below static friction when applied alone, but together caused breakaway. The physical nonadditive velocity component was **1.377 m/s RMS**. G's error on that component was **1.284 m/s**, showing a clear limitation on this unfamiliar interaction. [Combination results by condition](compositional_generalization.png)

**Larger systems and new topologies.** G used **458,116 parameters** at every object count and achieved **0.195 m/s** on the in-distribution mixture and **0.202 m/s** on eight-object chains. It reached **0.205 m/s** on three-object rings completely excluded from training and **0.196 m/s** on six-object rings. The larger chains add nodes and edges together. The familiar-size ring and disconnected tests isolate topology changes at a known object count. The scene data use oracle object correspondence, independent appearance variation, recurrent interaction updates and 1D physics without collisions. [Object-count scaling](object_count_scaling.png)

**Relational counterfactuals.** Rewiring pairs share observations, initial states, actions, masses and spring strengths. They only change which bodies a spring connects. G predicted the one-second velocity change with **0.123 m/s** RMSE, H with **0.184 m/s**, and the equivalent numerical interaction graph I with **0.279 m/s**. H predicted the direction correctly for **96.6%** of eligible per-object velocity changes. Redirected external force and redirected friction were separate tests. [Matched intervention results](relational_counterfactuals.png)

**Equivalent numerical routing.** H and J instantiate the same network and receive the same canonical tensors. The compiler checks this equality for every generated scene. The independent fixed-weight CPU check produced bitwise-equal predictions. Independently trained GPU runs had modest optimizer variation. H versus I compares typed reusable networks with a shared numerical message network. An advantage on that comparison is evidence about the architecture. Model B pools numerical incident features and loses some peer assignment detail, which is why I and J are the stronger structural controls.

## 3. How the modules affect predictions

Removing friction from the program yielded **0.132 m/s** velocity-change RMSE for G, against a true **0.768 m/s RMS** change. Zeroing the corresponding latent message gave **0.138 m/s** error. The resulting trajectories differed by **0.052 m/s** because G can transform a present zero message differently from an absent edge. For H the two interventions agreed to displayed precision. In the friction-to-drag substitution, shared-primitives K had **0.198 m/s** velocity-change error while H had **0.316 m/s**. The diagnostic force, mass, coefficient and whole-object velocity probes use analytical labels only for scoring. Decodability is distinct from the causal intervention evidence. [FLOP counts and held-family latent probes](operator_cost_and_latent_probes.json)

Permuting compiled edges changed one-second velocity predictions by less than **0.001 m/s**. Consistent renaming, exact duplicate declarations and irrelevant metadata passed the compiler's equality checks. The compiler excludes unused metadata before neural inference. H's explicit counterfactual loss improved rewiring delta RMSE from **0.217 to 0.184 m/s**. Adding the permutation-equivalence loss gave **0.204 m/s**. Its input equivalence was largely guaranteed by the compiler and permutation-invariant aggregation already.

## 4. Sample efficiency, capacity and computational cost

The main comparisons use 1,400 optimizer updates, fixed shared train and validation families, train-only normalization and the same visual encoder design. G has about **437,348** active parameters per training scene out of **458,116**. Numerical graph I has **434,276** total. For an eight-object chain, G's batched H200 latency was **0.185 ms per trajectory** for 20 steps. Counted convolution and matrix operations grew from about **25 million** per three-object trajectory to **48 million** per eight-object trajectory. A rough training estimate is three times those counts. The operator profile excludes uncounted elementwise and scatter operations, and timing depends on batching and hardware scheduling. Exposure counts show how often each directed interaction was active. They do not quantify each module's effective learning rate or establish that rare types were the cause of any error.

On scalar friction the architectural efficiency advantage was inconsistent. At fixed 1,400 steps and 5% of families, H reached **0.411 m/s** ID velocity error while B reached **0.426 m/s**. At full data, B led **0.262 to 0.295 m/s**. Under eight data passes and 10% of families, B reached **0.741** and H reached **0.863 m/s**. With approximately 41–43 seconds of H200 training, B reached **0.199 m/s** ID error and H reached **0.295 m/s**. At 5,000 steps, their friction extrapolation was similar (**0.181 and 0.174 m/s**), with H taking more than twice the measured time. At roughly 250K parameters, B reached **0.346 m/s** and H reached **0.364 m/s** on the scalar composition suite. The capacity sweep spans about 120K to 2.5M parameters and gives no monotonic gain with width at this optimization budget. [Sample efficiency](sample_efficiency.png) · [Training and validation](training_validation.png)

Evidence for the architectural advantage is strongest on multi-object relationships and scale. Performance remains poor under some physical shifts. G reached **1.158 m/s** on multi-object parameter extrapolation. K shares learned property, state, comparison, interaction and modification operations, but the benchmarks use combinations of registered interactions. They do not establish transfer to entirely new phenomena, program operation sequences, learned object correspondence or contact-rich robotics.

## 5. Frozen LLM interface

A frozen Qwen2.5-3B-Instruct model generated DSL or structured numerical JSON for 32 matched three-body scenes per wording condition. Both output formats fed identical H checkpoints. Literal prompts produced **87.5% exact circuits** from DSL and **71.9%** from JSON, with **90.6%** and **100%** executable respectively. Adding irrelevant prose changed exact recovery to **21.9%** and **87.5%**. Paraphrasing and changing clause order produced **59.4%** and **12.5%**. On the 29 literal cases that both formats translated into executable circuits, oracle, DSL and numerical inputs gave **0.230**, **0.245** and **0.267 m/s**, respectively. Only three cases were executable in all six conditions. The results report within-wording paired subsets and retain syntax failures separately. These are small, prompt-specific results from a single frozen translator. [Pinned Qwen model](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1) · [Raw translations and metrics](translation/artifacts/translation_metrics.json)

The evidence supports continuing with an interface that gives the smaller network explicit control over its computation. The DSL is one way to specify that computation and validate it. The experiments leave the general-purpose language advantage open, particularly when the same reasoning model can generate either interface.

## Reproduction and artifacts

- [Grammar, compiler contract and commands](../../v16/README.md)
- [All results, paired confidence intervals, iteration budgets and per-object metrics](RESULTS.md)
- [Physics, compiler and exact routing checks](../../v16/validate.py)
- [Translation replays on the same scenes and checkpoints](translation/paired_wording_replay.json)

The per-profile folders contain task manifests, Slurm accounting, raw metrics, learning curves and saved checkpoints.
