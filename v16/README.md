# V16 compositional neural dynamics

V16 preserves V15 artifacts. The single-object benchmarks read the original V15 data. V16 generates the multi-object data.

## Compiler and interfaces

A program is a sequence of named statements. Numeric properties are finite decimals. The compiler resolves names through the supplied binding from body names to visual slots.

| Statement | Meaning |
|---|---|
| ENTITY(name, type) | Declares a visible block or a passive entity such as a plane, world or anchor |
| PROPERTY(owner, name, value) | Supplies mass, coefficient, stiffness, strength, anchor position or symbolic metadata |
| INTERACTION(id, kind, primary, other) | Declares an interaction and its participants |
| AFFECTS(id, body.motion) | Selects the receiver. Without it a two-body spring or drag emits one message to each body |
| RELATION(id, direction, negative_x) | Represents signed direction for constant force or incline |
| COMPOSE(first, second) | Adds bidirectional links between the named interactions' directed effects |
| CONDITION(id, requires, other) | Checks whether another interaction is declared. The complement is unless |
| CONSTRAINT(id, participants, distinct) | Requires different participants. A target/grounded constraint requires a bound visual slot |

The V15 shorthand INTERACTION(kind, primary, other) is supported. Reordering, renaming with a consistent visual binding and duplicate identical statements preserve the circuit. Extra metadata is kept out of model inputs. Distinct IDs allow repeated physical effects. Conflicting declarations and invalid required properties or participants fail validation.

The DSL and direct numerical route produce the same typed directed edges, endpoints, properties and optional links. Data generation checks this equivalence for each example. The same parameters can predict from either route. H and J also get separate fits to measure optimizer variation.

The model hardcodes routing, property channels, sharing, a reciprocal message convention for undirected interactions, and aggregation. Interaction outputs, recurrent updates and readouts are learned. The interaction modules are evaluated on the latest latent state for every future tick.

## Local reproduction

Python needs NumPy and PyTorch. Reporting needs Matplotlib. The frozen translator also needs Transformers and the pinned Qwen revision in translate.py.

```bash
python -m v16.validate
python -m v16.scenes --phase multi --pilot --out /tmp/v16-multi-data
python -m v16.train --phase multi --model H --seed 17 --steps 220 \
  --data /tmp/v16-multi-data --out /tmp/v16-results --device cpu --diagnostics
python -m v16.evaluate --phase multi --split rewire chain8 \
  --checkpoint /tmp/v16-results/weights/H-100-17-w128-m16-s220.pt \
  --data /tmp/v16-multi-data --out /tmp/v16-replay
```

Generate scalar data using the friction or composition phase and a V15 data directory supplied with the --base flag. Composition also generates the four-interaction and nonlinear breakaway tests.

## H200 reproduction

```bash
bash v16/diagnose_job.sh submit
bash v16/diagnose_job.sh submit results/neural_programs/phase0-composition composition
python -m v16.grid pilot-friction > /tmp/v16-pilot-friction.tsv
bash v16/hyak.sh submit pilot-friction friction /tmp/v16-pilot-friction.tsv
python -m v16.grid friction > /tmp/v16-friction.tsv
bash v16/hyak.sh submit friction friction /tmp/v16-friction.tsv
python -m v16.grid composition > /tmp/v16-composition.tsv
bash v16/hyak.sh submit composition composition /tmp/v16-composition.tsv
python -m v16.grid pilot-multi > /tmp/v16-pilot-multi.tsv
bash v16/hyak.sh submit pilot-multi multi /tmp/v16-pilot-multi.tsv
python -m v16.grid multi > /tmp/v16-multi.tsv
bash v16/hyak.sh submit multi multi /tmp/v16-multi.tsv
```

Use the status, collect and weights commands with the corresponding job script. For sample, passes, convergence and compute, submit with phase friction and append friction as the fifth argument to reuse its data. Use composition as both phase and reuse target for capacity. Manifests record the seed, fraction, steps or passes, width and loss switches.

For the translator, download the pinned Qwen revision into the runtime path indicated in translation_job.sh. Its Slurm job depends on successful completion of the multi-object fits. Both translation formats use the same three frozen H checkpoints.

```bash
bash v16/translation_job.sh submit
bash v16/translation_job.sh collect
python -m v16.translation_replay results/neural_programs
python -m v16.analyze results/neural_programs
python -m v16.report results/neural_programs
```
