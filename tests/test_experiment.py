import unittest

import numpy as np
import torch

from formal_world_model.data import EDIT_PAIRS, encode, evaluation_splits, scenario, train_data
from formal_world_model.environment import Action, COLLISION, EMPTY, Layout, State, CONTAINER, counts, layout_from_seed, transition, transition_many
from formal_world_model.formal import Interpreter, expert
from formal_world_model.model import aggregate, kl
from formal_world_model.strategy import COLORS, HOLDOUT, TASKS, TRAIN, ordered, parse, task

R, G, B = COLORS


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        terrain = [EMPTY] * 64
        terrain[3] = CONTAINER
        self.layout = Layout(8, tuple(terrain), (0, 2, 0, 1), State(0, (1, 2, 9, 10)), 3)

    def test_physical_transition(self):
        state = self.layout.init
        self.assertEqual(transition(self.layout, state, Action.LEFT).flags, COLLISION)
        for action in (Action.RIGHT, Action.PICK, Action.RIGHT, Action.RIGHT, Action.DROP):
            state = transition(self.layout, state, action)
        self.assertEqual(counts(self.layout, state), (1, 0, 0))
        self.assertEqual(state.carrying, -1)

    def test_vectorized_transition_matches_scalar(self):
        layouts = [layout_from_seed(i, size=8 + 2 * (i % 2)) for i in range(18)]
        states = [layout.init for layout in layouts]
        rng = np.random.default_rng(68)
        states[0] = State(layouts[0].init.items[0], layouts[0].init.items)
        for turn in range(55):
            actions = rng.integers(0, len(Action), len(layouts)).tolist()
            if turn == 0:
                actions[0] = Action.PICK
            if turn == 1:
                actions[0] = Action.DROP
            expected = [transition(layout, state, action) for layout, state, action in zip(layouts, states, actions)]
            states = transition_many(layouts, states, actions)
            self.assertEqual(states, expected)

    def test_dsl_round_trip_and_invalid_syntax(self):
        for strategy in TASKS.values():
            self.assertEqual(parse(strategy.dsl()), strategy)
            reordered = " ; ".join(reversed(strategy.dsl().split(" ; ")))
            self.assertEqual(parse(reordered), strategy)
            for variant in ("A", "B", "C", "D", "E"):
                self.assertTrue((encode(strategy, variant) != 1).all())
        bad = task(R).dsl().replace("QUANTITY RED ALL", "QUANTITY BLUE ALL")
        with self.assertRaises(ValueError):
            parse(bad)

    def test_hard_constraint_and_order(self):
        c = Interpreter(self.layout, ordered(R, B))
        state = self.layout.init
        for action in (Action.RIGHT, Action.RIGHT, Action.PICK):
            state = c.step(state, action)
        self.assertFalse(c.result(state)[1])
        path = expert(c, np.random.default_rng(17))
        self.assertTrue(c.result(path[0][-1])[2])
        c2 = Interpreter(self.layout, task(R, 1, avoid=B))
        self.assertFalse(c2.result(c2.step(State(2, self.layout.init.items), Action.PICK))[1])

    def test_reference_normalized_and_diverse(self):
        c = Interpreter(self.layout, task(R, 1))
        q0, groups, invalid, _ = c.reference(self.layout.init)
        second = c.step(self.layout.init, Action.RIGHT)
        q1, _, _, _ = c.reference(second)
        self.assertAlmostEqual(float(q0.sum()), 1.0, places=6)
        self.assertTrue((q0 > 0).all())
        self.assertGreater(sum(q0 > 0.07), 1)
        self.assertTrue(invalid[Action.LEFT])
        self.assertGreater(q0[Action.RIGHT], q0[Action.LEFT])
        self.assertFalse(np.allclose(q0, q1))
        self.assertGreater(q1[Action.PICK], q1[Action.STAY])
        self.assertLessEqual(len(set(groups)), len(Action))

    def test_kl_and_abstract_mass(self):
        p = torch.tensor([[0.2, 0.1, 0.7]])
        q = torch.tensor([[0.1, 0.2, 0.7]])
        groups = torch.tensor([[0, 0, 1]])
        expected = 0.1 * np.log(2)
        self.assertAlmostEqual(float(kl(p, q)), expected, places=6)
        self.assertTrue(torch.allclose(aggregate(p, groups), torch.tensor([[0.3, 0.7, 0.0]])))
        self.assertAlmostEqual(float(kl(aggregate(p, groups), aggregate(q, groups))), 0.0, places=6)

    def test_disjoint_splits_and_edit(self):
        from formal_world_model.environment import fingerprint
        self.assertFalse(set(TRAIN) & set(HOLDOUT))
        self.assertFalse({s.dsl() for s in TRAIN.values()} & {s.dsl() for s in HOLDOUT.values()})
        _, seen = train_data(24, 11)
        splits, pairs = evaluation_splits(5, 2, seen=seen)
        partitions = [seen] + [[fingerprint(e.layout) for e in group] for group in splits.values()]
        partitions += [[fingerprint(p.original.layout) for p in group] for group in pairs.values()]
        all_layouts = [fp for part in partitions for fp in part]
        self.assertEqual(len(set(all_layouts)), len(all_layouts))
        self.assertTrue(set(e.key for e in splits["composition"]) <= set(HOLDOUT))
        for label, (original, edited) in EDIT_PAIRS.items():
            pair = pairs[label][0]
            self.assertIs(pair.original.layout, pair.edited.layout)
            self.assertTrue(Interpreter(pair.original.layout, TASKS[original]).result(pair.original.states[-1])[2])
            self.assertTrue(Interpreter(pair.edited.layout, TASKS[edited]).result(pair.edited.states[-1])[2])
        first, second = TASKS["R_avoid_B"], TASKS["G_avoid_R"]
        self.assertFalse(np.array_equal(encode(first, "C"), encode(second, "C")))
        self.assertFalse(np.allclose(Interpreter(self.layout, first).reference(self.layout.init)[0],
                                     Interpreter(self.layout, second).reference(self.layout.init)[0]))
