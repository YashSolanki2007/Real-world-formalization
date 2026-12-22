# Real-world formalization

Source code, research reports, and selected artifacts from the formal strategy-conditioned world-model experiments.

| Version | Experiment | Entry point |
| --- | --- | --- |
| V1 | Formal strategy-conditioned world models and follow-up | [Report](results/main/REPORT.md) · [Follow-up report](results/neural_symbolic_ablation/REPORT.md) · [Reproduction](docs/v1-reproduction.md) |
| V2 | Neural-symbolic world models under environmental uncertainty | [Report](results/uncertain_dynamics_v2/REPORT.md) |
| V3 | Executable formal program conditioning | [Report](results/formal_conditioning_v3/REPORT.md) |
| V4 | Formal program-conditioned neural locomotion | [Report](results/formal_locomotion_v4/REPORT.md) |
| V5 | Semantically pretrained neural execution | [Report](results/semantic_blueprint_v5/REPORT.md) |
| V5.1 | Compositional formal language semantics | [Report](results/semantic_learning_v5_1/REPORT.md) |
| V5.2 | Multi-object manipulation simulator and formal programs | [Source](v52/) |
| V5.2-PoC | Dynamic blueprint execution inside neural forward passes | [Report](results/active_blueprint_execution_v5_2_poc/REPORT.md) |
| V6 | Active formal blueprints for tabletop manipulation | [Report](results/active_blueprint_manipulation_v6/REPORT.md) |
| V6.1 | Targeted neural capacity scaling | [Report](results/active_blueprint_manipulation_v6_1_scaling/REPORT.md) |
| V7 | Environmental and procedural formalization | [Report](results/active_blueprint_manipulation_v7/REPORT.md) |
| V8 | Executable procedural blueprints with Qwen generation | [Report](results/executable_procedural_blueprints_v8/REPORT.md) · [Source](v8/) |
| V9 | Geometric execution and contact recovery | [Report](results/geometric_blueprint_recovery_v9/REPORT.md) · [Source](v9/) |
| V10 | Object-motion planning, contact prediction, and push ranking | [Report](results/object_motion_planning_v10/REPORT.md) · [Source](v10/) · [Push ranking](results/blueprint_push_ranking/full/REPORT.md) |
| V11 | Panda arm blueprint transfer | [Report](results/panda_arm_blueprint_transfer/full/REPORT.md) · [Source](v11/) |
| V12 | Panda model scaling and table friction | [Report](results/panda_model_scaling/local_full/REPORT.md) · [Source](v12/) |
| V13 | Sliding-block friction blueprints and Qwen probes | [Report](results/sliding_block_friction/REPORT.md) · [Source](v13/) |
| V14 | Cross-attention for physics blueprints | [Report](results/sliding_block_cross_attention/REPORT.md) · [Source](v14/) |
| V15 | Formal knowledge transfer in visual world models | [Report](results/formal_world_transfer/REPORT.md) · [Source](v15/) · [Results](results/formal_world_transfer/RESULTS.md) |
| V16 | Compositional neural dynamics with compiled programs | [Report](results/neural_programs/REPORT.md) · [Source](v16/) · [Results](results/neural_programs/RESULTS.md) |
| V17 | Blueprint distillation in multimodal world models | [Report](results/blueprint_distillation/REPORT.md) · [Source](v17/) · [Results](results/blueprint_distillation/RESULTS.md) |
| V18 | Frozen Qwen guidance for a sliding-block controller | [Pilot](results/qwen_blueprint_handoff_final/REPORT.md) · [Constrained output](results/qwen_output_constraint/REPORT.md) · [Source](v18/) |
| V21 | Executable blueprints and frozen physical policies for mobile manipulation | [Report](results/v21_h200/REPORT.md) · [Reproduction](v21/README.md) · [Live edit](results/v21_h200/videos/live-edit.gif) |
| V24 | Executable task blueprints for Unitree Go1 control | [Report](results/v24_h200/REPORT.md) · [Reproduction](v24/README.md) · [Replay](results/v24_h200/go1-20-skill-replay.mp4) |
| V25 | Editable executable physics and learned corrections for Go1 | [Report](results/v25_h200/REPORT.md) · [Reproduction](v25/README.md) · [Replay](results/v25_h200/rough-terrain-matched.mp4) |
| V27 | Physics-grounded command selection for frozen language models | [Report](results/v27_h200/REPORT.md) · [Reproduction](v27/README.md) · [Comparison plot](results/v27_h200/plots/command-interfaces.png) |
| V28 | Executable physics corrections for frozen motors | [Report](results/v28_h200/REPORT.md) · [Reproduction](v28/README.md) · [Results chart](results/v28_h200/plots/systems-and-scale.png) |
| V29 | Continual acquisition and reuse of physical laws | [Report](results/v29_h200/REPORT.md) · [Reproduction](v29/README.md) · [Results chart](results/v29_h200/transfer.png) |
| V30 | Inference-time blueprint updates and calibration | [Report](results/v30_h200/REPORT.md) · [Reproduction](v30/README.md) · [Results chart](results/v30_h200/adaptation.png) |
| V31 | Unlabeled dynamics, persistent memory and local feedback | [Report](results/v31_h200/REPORT.md) · [Reproduction](v31/README.md) · [Results chart](results/v31_h200/v31.png) |
| V32 | Predictive control, delayed feedback and transfer of learned equations | [Report](results/v32/REPORT.md) · [Reproduction](v32/README.md) · [Results chart](results/v32/v32.png) |
| V33 | Panda manipulation, failure recovery and slip feedback | [Report](results/v33/REPORT.md) · [Simulation replays](results/v33/visuals/README.md) · [Reproduction](v33/README.md) · [Results chart](results/v33/results.png) |
| V34 | Frozen policy calibration and blind rule selection | [Report](results/v34/REPORT.md) · [Reproduction](v34/README.md) · [Replay](results/v34/replay.gif) |
| V35 | Persistent actuator calibration and mathematical rule discovery | [Report](results/v35/REPORT.md) · [Reproduction](v35/README.md) · [Results chart](results/v35/outcomes.png) |

This history was assembled from the available Hyak and desktop snapshots. Report files retain their original artifact references.
Large datasets, neural checkpoints, training-rollout collections, and W&B archives remain in the original experiment locations.
The committed manifests identify the corresponding artifacts and checksums where available.
