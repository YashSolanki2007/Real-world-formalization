# Can a small visual world model use a formal physics program?

## Findings

The experiment supports the core hypothesis in this simulator. A **606,804-parameter model** learned to use a formal program to change its predictions from identical images and actions. At a one-second horizon, the graph model with cross-attention and counterfactual loss reduced in-distribution velocity RMSE from **1.586 to 0.488 m/s** compared with the image-and-action model. When only the formal program changed within a family, it predicted the direction of the velocity change correctly in **93.3%** of comparisons where the true change exceeded 0.05 m/s. The model predicted states using a learned recurrence. The equations ran in the simulator to generate examples and evaluate predictions.

The stronger hypothesis is unsupported by these comparisons. The **524,580-parameter numeric model with the same counterfactual loss** had lower mean errors on the key transfer tests. With 10% of the training families, it had **0.357 m/s** in-distribution velocity RMSE. The best formal model at 10% had **0.498 m/s**, and the graph-attention model with the counterfactual loss had **0.859 m/s** with high seed variability.

| Model | In-distribution | Friction interpolation | Friction extrapolation | Held-out interaction combinations |
|---|---:|---:|---:|---:|
| Images and actions | 1.586 | 1.415 | 1.748 | 1.563 |
| Numeric parameters | 0.547 | 0.461 | 0.477 | 0.707 |
| Flat formal tokens | 0.537 | 0.446 | 0.459 | 0.692 |
| Graph with concatenation | 0.502 | 0.411 | 0.707 | 0.663 |
| Graph with cross-attention | 1.258 | 1.101 | 1.556 | 1.243 |
| Graph with cross-attention and counterfactual loss | 0.488 | 0.444 | 0.796 | 0.893 |
| Numeric parameters and counterfactual loss | 0.363 | 0.317 | 0.366 | 0.477 |
| Flat formal tokens with cross-attention | 0.795 | 0.667 | 0.865 | 0.966 |

Mean velocity RMSE in m/s at 20 steps over three training seeds. The first three columns come from the friction-training phase. The last uses separate models trained on multiple interactions. The [full results](RESULTS.md) include standard deviations, 95% intervals for the key metrics, position errors, and the 1-, 5-, and 10-step horizons as well.

## Why the attention run struggled

Graph concatenation beat graph cross-attention when both used prediction and visual losses. Without the explicit counterfactual loss, two of the three friction cross-attention models produced almost identical forecasts across program changes. Their RMS velocity difference was at most **0.005 m/s** for a true RMS difference of **1.590 m/s**. Adding the counterfactual loss raised the predicted RMS difference to **1.403–1.487 m/s** across all three seeds and reduced the average velocity-change RMSE from **1.293 to 0.426 m/s**. The numeric model gained from the same loss and reached **0.301 m/s** velocity-change RMSE. This is consistent with an optimization failure to use the program in the run without the counterfactual loss. The experiment did not isolate which component of the attention path caused it.

A linear probe on model F recovered the friction coefficient with **0.111 RMSE** from the original visual representation and **0.008 RMSE** from the representation after cross-attention. Shuffling programs changed the one-second predictions by **1.901 m/s RMS**. Removing only the mass node raised the actual prediction error from **0.488 to 2.376 m/s**. Removing only the friction coefficient node raised it to **0.845 m/s**. On the composition suite, removing the mass node raised error from **1.010 to 1.923 m/s**, while removing the friction node raised it to **1.031 m/s** across the full in-distribution mix, which includes many families without friction.

Reordering graph nodes and remapping their edges changed velocity predictions by less than **0.0001 m/s** across the friction model F checkpoints. Adding an irrelevant appearance property changed the same forecasts by **0.693 m/s RMS**. This exposes a sensitivity to harmless extra information. Removal and shuffle results reflect behavior under those interventions, which can give the model graphs outside its training distribution.

## What transferred

In the structural phase, three combinations of known interactions were excluded from training entirely. The graph-concatenation model had the lowest mean velocity RMSE of the formal models on that suite, at **0.663 m/s**. The numeric model with counterfactual loss reached **0.477 m/s** with equivalent physical parameters and presence indicators. In a separate matched test, flipping the direction of a constant force while preserving all numerical values produced a velocity-change error of **0.668 m/s** for the graph model with counterfactual loss. The unconditioned error was **2.605 m/s**. The numeric model, given the equivalent signed force, reached **0.263 m/s**. This establishes that formal relationships can affect predictions in a trained model. The benchmark uses known interactions and does not test entirely unseen interaction types.

Extrapolation to low masses and the larger accelerations they allow was especially difficult. Even the strongest numeric model had **3.388 m/s** velocity RMSE at the 20-step mass extrapolation horizon, compared with **0.333 m/s** for mass interpolation. The one-dimensional scene, simulator-provided properties, fixed vocabulary, 600-step optimizer budget and three seeds limit the conclusions. Sample efficiency here measures labeled-family efficiency at a fixed update count. Smaller subsets therefore repeat their families more often.

The initial experiment deliberately used simulator-generated programs. Translating natural language into this interface and grounding knowledge in recordings with real sensor uncertainty remain outside this experiment.

## Artifacts

- [All numerical results and methodology](RESULTS.md)
- [Training and validation curves](training_validation.png)
- [Interpolation and extrapolation](parameter_transfer.png)
- [Sample efficiency](sample_efficiency.png)
- [Counterfactual changes and interventions](counterfactual_interventions.png)
- [Attention inspection](attention_example.png)
- [Single-node interventions for friction](friction/individual_node_ablations.json) and [composition](composition/individual_node_ablations.json)
- [Reproduction and grammar](../../v15/README.md)

The H200 runs produced 176 checkpoint files across the pilot, the six-size friction grid and the composition phase. The raw metrics, Slurm accounting and checkpoints are under the corresponding phase folders.
