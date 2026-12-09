# Visual world model with formal physical knowledge

This experiment learns action-conditioned 1D position and velocity prediction from four images and optional formal knowledge. The learned predictor receives no measured or simulated ground-truth state input.

## Formal programs

A program is a nonempty whitespace-separated sequence of statements. A statement has one of the following forms.

```text
ENTITY(identifier, type_symbol)
PROPERTY(declared_name, property_symbol, symbol_or_finite_number)
INTERACTION(identifier, declared_entity, declared_entity)
AFFECTS(declared_interaction, variable_symbol)
RELATION(declared_name, relation_symbol, target_symbol)
CONDITION(variable comparison variable_or_number)
COMPOSE(declared_interaction, declared_interaction)
CONSTRAINT(variable_symbol, constraint_symbol)
GOAL(goal_symbol, declared_name)
```

Identifiers begin with an ASCII letter or underscore and can contain letters, digits, underscores or dots. Finite numbers support signs, decimals and scientific notation. Conditions support `<=`, `>=`, `==`, `!=`, `<` and `>`. The parser validates references, declaration types, arity, and repeated declarations and properties. Statement order and the order of the two sides of `COMPOSE` are canonicalized.

The graph representation preserves node types, symbols, continuous numeric property values and typed directed edges. The model encoder adds distinct reverse edge types for message passing. Programs stay variable-sized until batching and the padded nodes are masked. The benchmark uses a fixed symbol vocabulary. New domain vocabulary can be added to the graph and encoder without changing the grammar. Condition, constraint and goal syntax is available for extensions. The training programs use properties, interactions, relations and composition.

## Reproduce locally

Python needs NumPy and PyTorch. Plotting needs Matplotlib.

```bash
python -m v15.validate
python -m v15.data --phase friction --profile pilot --out /tmp/sliding-data
python -m v15.train --phase friction --data /tmp/sliding-data --out /tmp/sliding-result \
  --device cpu --models A B F --seeds 17 --steps 230 --validate-every 50 --diagnostics
python -m v15.evaluate --phase friction --data /tmp/sliding-data \
  --checkpoint /tmp/sliding-result/weights/F-100-17.pt
```

The `full` data profile generates 4,000 training families for friction and 2,400 for composition, with five trajectories per family. Model checkpoints include their selected validation step and training-only normalization statistics. Saved data files contain separate family IDs for each split.

## Reproduce on Hyak

Run the profiles in order. `submit` stages immutable copies of the training sources on the cluster. The friction profile runs all six data fractions, the composition profile runs all eight models at the full composition data size, and each uses seeds 17, 29 and 43.

```bash
bash v15/hyak.sh submit pilot
bash v15/hyak.sh status pilot
bash v15/hyak.sh collect pilot
bash v15/hyak.sh submit friction
bash v15/hyak.sh submit composition
bash v15/hyak.sh status friction
bash v15/hyak.sh status composition
bash v15/hyak.sh collect friction
bash v15/hyak.sh collect composition
bash v15/hyak.sh weights friction
bash v15/hyak.sh weights composition
python -m v15.report results/formal_world_transfer
```
