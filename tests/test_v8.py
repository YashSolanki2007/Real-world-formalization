import unittest

import numpy as np

from v6.cases import generate, source
from v8.interpreter import DX, DY, OBJECT, OP, OP_ID, Machine
from v8.language import DEFAULT, compile_program


class ProcedureTests(unittest.TestCase):
    def setUp(self):
        self.fixture = generate("engineering", "place_a", 1)
        self.program = compile_program(source("place_a"))

    def test_branch_local_binding_is_unavailable_after_join(self):
        body = "\n".join(("LET corrections = LOCAL_CORRECTIONS()", "IF ACTIVE",
                           "LET selected = SELECT(corrections)", "END",
                           "APPROACH(selected, DIRECTION) TIMEOUT 12", "STOP"))
        with self.assertRaisesRegex(ValueError, "declared movable object"):
            compile_program(source("place_a"), body)

    def test_wait_resumes_when_numeric_target_changes(self):
        c = self.fixture
        state = c.state.copy()
        state[:, 1, :2] = c.regions[:, 0, :2]
        machine = Machine(self.program, 1)
        first, _ = machine.step(state, c.geometry, c.regions, 0)
        self.assertEqual(first[0, OP], OP_ID["WAIT"])
        moved = c.regions.copy()
        moved[:, 0, 0] += .24
        second, _ = machine.step(state, c.geometry, moved, 1)
        self.assertIn(second[0, OP], [OP_ID[op] for op in ("APPROACH", "CONTACT", "PUSH")])
        self.assertEqual(second[0, OBJECT], 1)
        np.testing.assert_allclose(second[0, DX:DY+1], [1, 0], atol=1e-6)

    def test_edited_phase_rebinds_object(self):
        c = self.fixture
        old = Machine(compile_program(source("place_a"), DEFAULT), 1)
        new = Machine(compile_program(source("place_b"), DEFAULT), 1)
        a, _ = old.step(c.state, c.geometry, c.regions, 51)
        b, _ = new.step(c.state, c.geometry, c.regions, 52)
        self.assertEqual(a[0, OBJECT], 1)
        self.assertEqual(b[0, OBJECT], 2)


if __name__ == "__main__": unittest.main()
