# V17 · Can a distilled language blueprint teach a visual world model physics?

## Finding

**A compact student learned to change its physical forecast when a familiar natural-language blueprint changed. The controlled experiments did not establish a benefit from Qwen distillation or demonstrate transfer of a physical law absent from sensory training.**

The primary student reads four grayscale frames, a future action sequence and raw text. Its weights stay frozen during every evaluation edit. It learns the rollout from examples. The simulator generates supervision and evaluation references, including an executable physical reference for the novel laws. The student uses no physical equations, natural-language-to-parameter parser, ground-truth state input or Qwen at inference. Model K is the separately designated external-Qwen adapter.

| Model | Familiar friction | Friction extrapolation | New combinations of familiar interactions | Quadratic drag |
|---|---:|---:|---:|---:|
| A · Images and actions only | 1.609 | 2.094 | 1.346 | 1.164 |
| B · Numeric input | **0.264** | **0.258** | 0.440 | 1.249 |
| C · V16 typed modules, trained on the same dataset | **0.245** | 0.355 | **0.277** | — |
| D · Scratch text, concatenation | 0.296 | 1.904 | 0.706 | 1.200 |
| E · Scratch text, cross-attention | **0.285** | 2.033 | 0.713 | 1.212 |
| F · Qwen distillation, cross-attention | 0.370 | 1.928 | 0.801 | 1.290 |
| G · Trajectory alignment, cross-attention | 0.320 | 2.000 | 0.841 | 1.064 |
| H · Distillation + alignment, cross-attention | 0.317 | 1.948 | 0.775 | 1.036 |
| I · Scratch unified multimodal Transformer | 0.344 | 1.948 | 0.698 | 1.182 |
| J · Distillation + alignment, unified Transformer | 0.356 | 1.912 | 0.763 | 1.115 |
| K · Frozen Qwen + adapter | 0.707 | 2.291 | 1.095 | 2.429 |
| L · Untrained teacher control | 0.361 | 1.921 | 0.719 | 1.300 |
| M · Feature modulation | 0.306 | 2.048 | 0.661 | 1.054 |

One-second velocity RMSE in m/s, lower is better. The table reports means over seeds 17, 29 and 43. C has modules for the registered V16 interactions and no runtime for quadratic drag. The executable simulator is the reference by construction. [All horizons, position errors, standard deviations and paired intervals](RESULTS.md)

## 1. Conditioning worked on familiar language

E used **651,852 student parameters**, including its text vocabulary and all visual and dynamics weights. Under matched images and actions, changing only the blueprint yielded **0.249 m/s** counterfactual velocity-change RMSE and **96.5%** correct direction on familiar friction. The images-and-actions baseline had **1.633 m/s** counterfactual error regardless of wording. On a separate fixed-coefficient test, E responded in the right direction on every eligible leftward-to-rightward force edit across three seeds. The direction of force was in the text; eligible cases had at least 0.05 m/s true velocity change. Its mean magnitude error was still **0.863 m/s**.

E reached **0.291 m/s** when familiar clauses were reordered and **0.303 m/s** with the alternate training template. Error rose to **0.483 m/s** with an irrelevant camera sentence, **1.535 m/s** with spelled-out numbers and **1.759 m/s** with the held-out clause structure that expressed friction as a percentage of contact force. The held wording changes both lexical structure and units, so its effect cannot be assigned to either separately. Removing, shuffling, masking, and changing the conditioning path altered the predictions. Full path removal is an out-of-distribution ablation and its magnitude is not evidence that the original prediction was physically correct. [Counterfactual and wording plots](counterfactual_interventions.png)

Cross-attention and concatenation were close on familiar inputs. The unified Transformer did not consistently improve prediction relative to the corresponding cross-attention model despite its greater capacity. Feature modulation had the lowest mean error among text models on the held-out single-block interaction combinations, **0.661 m/s**, while the typed model achieved **0.277 m/s**. One-seed injection and pooling tests are exploratory. An offset-aligned Qwen token-matching pilot obtained 0.289 m/s on familiar friction and 2.020 m/s on friction extrapolation.

## 2. What the teacher contributed

The main teacher was frozen Qwen2.5-3B-Instruct, pinned to revision aa8e72537993ba99e69dfaafa59ed015b17504d1. Final and intermediate hidden states were mean-pooled and projected to 128 dimensions for caching. The full cache covered 6,832 descriptions, with 3,369 unique training descriptions available as distillation targets. Test embeddings were available only to the external adapter and offline diagnostics. The cache's measured Qwen forward pass was **7.60 seconds** plus **0.29 seconds** for the reasoning choice pass, excluding model loading and preparation. The random-teacher cache used the same Qwen configuration with freshly initialized weights.

Independent answer keys accepted **48 of 96** known-physics Qwen choices and **18 of 96** quadratic-drag choices. The student used accepted answers and verified fact statements. The verified-physics control used the answer keys without hidden-state matching. These are small, templated auxiliary banks. The results do not measure broad teacher reasoning quality. [Teacher metadata and validation records](data-full/teacher/teacher.json) · [Frozen Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1)

F was **0.085 m/s worse** than E on familiar forecasts, with a paired 95% interval of **[0.049, 0.122] m/s** for F minus E. Its result was close to the randomly initialized teacher run. With no auxiliary facts, the hidden-only variant reached **0.323 m/s**, still above E's **0.285 m/s**. The teacher-free masked-language-pretrained variant reached **0.311 m/s**. Pretraining followed by grounding was more useful when the text encoder could adapt, with **0.344 m/s** versus **0.727 m/s** when frozen. At 5,000 updates, E and F reached **0.203 and 0.213 m/s** respectively, while the numeric baseline reached **0.151 m/s**. F took about **81 seconds** versus **48 seconds** for E. Longer training narrowed the familiar-task gap. Neither text model approached numeric extrapolation of **0.179 m/s** at that budget.

There was evidence that the student inherited some teacher geometry without consistently gaining physical skill. In one staged run, the correlation with Qwen's pairwise cosine similarities rose from **0.493 to 0.688** after text pretraining, then fell to **0.346** after physical training. A held-family friction readout on those representations improved from **0.064 to 0.059 to 0.013**. Geometry preservation and useful physical factors did not move together. In one final H gradient snapshot, the unweighted alignment gradient on the text encoder had norm **0.377**, the prediction gradient **0.114**, and the distillation gradient **0.024**. The distillation and prediction gradients were nearly orthogonal at that snapshot. These measurements do not isolate a global gradient conflict. [Representation probes](representation_geometry.json) · [PCA views](latent_geometry.png)

## 3. Alignment and zero-shot laws

Alignment used four future rendered frames and the actions associated with them. Equivalent environments were multi-positive matches. Same-family trajectories with measurable physical differences served as hard negatives. No future frames entered inference. H improved global text-to-trajectory top-1 retrieval from **14.3% to 18.9%** relative to G, and matched-family informative retrieval moved from **33.8% to 34.3%**. H and G remained close on physical forecasting. The multi-experience pilots pooled up to two, four or eight distinct same-environment experiences when available. These runs show learnable alignment, with modest hard-negative discrimination and no established downstream advantage. [Retrieval plot](cross_modal_retrieval.png)

**Quadratic drag was in the revealed linguistic bank and absent from sensory training.** Spatial friction and speed-threshold drag were absent from both student training streams. The teacher's own pretraining exposure is unknown. Exact novel test descriptions were never targets of the distilled student's training. To isolate the physical edit, the frozen replay retained the four trajectories with the same mass per family and changed only the law's strength.

| Fixed-mass quadratic-drag condition | Velocity-change RMSE |
|---|---:|
| Images and actions only, invariant prediction | 0.911 m/s |
| Scratch cross-attention | 0.957 m/s |
| Qwen-distilled cross-attention, revealed language | 0.923 m/s |
| Same architecture, quadratic language withheld | 0.908 m/s |
| Same architecture, unrelated teacher language | 0.896 m/s |
| Verified reasoning, no hidden-state matching | 0.921 m/s |

The revealed F student gave only **56.5%** correct direction on eligible quadratic edits. A physically sensitive prediction did not improve the average magnitude error beyond the invariant forecast. For the strict spatial-friction test, revealed F had **2.008 m/s** velocity-change error versus **2.073 m/s** for the invariant baseline. On strict speed-threshold resistance it had **0.576 m/s** versus the invariant baseline's **0.329 m/s**. The aligned H student scored 0.926 m/s on fixed-mass quadratic edits with language exposure and 1.021 m/s without it. Its revealed result was still slightly worse than the 0.911 m/s invariant reference and does not establish law transfer. These results do not support learning a new law from the linguistic bank or applying a law first described at inference.

The V16 static-breakaway challenge tells a similar story. Giving a description of the coupled scenario did not make the language student reproduce the interaction. For the nonadditive velocity component, E's error was **1.758 m/s**, F's **1.790 m/s**, and the numerical baseline's **0.782 m/s**. Adding an explicit sentence about the combined forces and static threshold changed E and F to 1.639 and 1.736 m/s. This wording helped slightly and left most of the error. The scalar benchmark does not establish a robust general solver for contact thresholds. [Isolated novel-law replays](novel_fixed_mass_replay.json)

## 4. Uncertainty and information

Gaussian-head models were evaluated on marginal physical-unit NLL and interval coverage. On familiar friction, E reduced the velocity NLL to **−0.050** from **1.266** without the blueprint. Nominal 90% coverage was **94.2%** for E there and **74.4%** on quadratic drag. The numeric model achieved **−0.214** on familiar velocity NLL and only **52.1%** nominal-90% coverage on quadratic drag. These are proper predictive scores at observed targets, not estimates of conditional mutual information.

The redundant-information comparison gave model N both the numeric fields and their deterministic text descriptions. Its familiar velocity NLL was **−0.205**, close to **−0.214** for B with the same underlying object properties. This compares two predictor/conditioning designs under equal available physical information. It does not establish a computational benefit from redundant text. Contradictory prompts have no uniquely correct physical trajectory. The records report changes to prediction and uncertainty under those edits, without assigning accuracy credit for resolving the contradiction. No rejection mechanism was trained. [Calibration plot](probabilistic_calibration.png)

## 5. Multi-object extension

The V16 simulator, train families, test families and oracle object correspondence were reused. The natural-language extension conditions per-object visual tokens and uses generic object attention during the learned rollout. A transfer run initialized its text encoder from the scalar distilled checkpoint, and a matched run started with random language weights.

The transfer run had **1.020 m/s** familiar velocity RMSE and **1.256 m/s** on eight-object chains, versus **1.040 and 1.289 m/s** for scratch text. Both had **0.587 m/s** rewiring delta error, the same as the image-only multi-object control to displayed precision. The archived V16 typed model reached **0.195 and 0.202 m/s** on the first two comparisons and **0.123 m/s** on rewiring. The V16 reference uses an interaction-specific inductive bias and a longer 1,400-update budget, while the V17 pilot used 1,100 updates. These results show a large gap on the observed benchmark. A one-seed text probe recovered the rewired spring endpoint with about 65–67% balanced accuracy after training, while an untrained lexical representation reached 78%. The probe shows some recoverable assignment information without evidence of its causal use. These measurements do not isolate a single cause of the rollout failure. [Held-family object probes](object_participant_probes.json)

## 6. Sensory and parameter efficiency

The full fits used **3,200 unique sensory families** or **16,000 trajectories**. Under 1,800 optimizer updates and 10% of families, E and F both reached **0.479 m/s** familiar error. At 25%, E reached **0.356 m/s** and F **0.379 m/s**. Holding the dataset to five passes gave **0.802 and 0.968 m/s** at 25%. These trials provide no consistent sensory-sample advantage for the teacher. Distilled fits also consumed a separate language bank, so even an isolated sensory-data saving would not establish lower total cost.

At about **194K deployed parameters**, E and F both had about **0.36 m/s** familiar error. At about **315K**, E reached **0.330 m/s** and F **0.352 m/s**. The larger **1.10M**-parameter text students did not consistently improve over **652K** at the matched optimizer budget. The study did not expand to 2M or 5M because the tested capacities did not show a stable teacher advantage. At approximately matched training time, 1,800 scratch updates took **19.7 seconds** for **0.285 m/s**, and 1,400 distilled updates took **20.8 seconds** for **0.381 m/s**. [Family efficiency](sample_efficiency.png) · [Parameter sweep](parameter_efficiency.png)

On the same 640 familiar trajectories, semantically equivalent Qwen-generated paraphrases raised E's mean velocity error from **0.285 to 0.804 m/s** and F's from **0.370 to 0.645 m/s**. The twenty generated rewrites were checked for equivalent mass and friction values with a bounded clause validator. A separate one-seed fit added those verified rewrites to sensory training. Relative to its matched scratch seed, its held-wording error improved from 1.845 to 1.666 m/s and its familiar literal error rose from 0.289 to 0.361 m/s. This wording test is distinct from transfer of a physical law. [Verified wording and coupled-law replays](explicit_and_generated_wording.json)

### Scope of the evidence

V17 supports inference-time conditioning on familiar language and measurable alignment between descriptions and physical behavior. It does not establish robust linguistic or numerical extrapolation, a Qwen distillation advantage, transfer of a new physical mechanism, or an efficiency advantage over the matched typed or numerical controls. The archived V16 architecture remains much stronger when the task requires precise new relationships among objects.

## Reproducibility

- [Code, architectures, provenance and commands](../../v17/README.md)
- [All numerical comparisons](RESULTS.md)
- [Training and validation](training_validation.png)
- [Distillation ablations](distillation_ablation.png)
- [Raw coefficient and direction edits](latent_and_force_edits.json)

The study completed 191 H200 training fits and saved their checkpoints. V15 and V16 artifacts remain in their original directories. Every V17 job has a separate manifest and Slurm record. The frozen evaluation entry point uses only the student checkpoint and its observations, actions and program strings, except for the designated K adapter.
