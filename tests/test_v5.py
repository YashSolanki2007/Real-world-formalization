"""Test the typed interpreter, the simulated dynamics and the neural boundary."""
import unittest
from dataclasses import replace

import numpy as np
import torch

from v5.dsl import numeric_channels,parse,tokens
from v5.evaluate import run
from v5.models import FormalPolicy,NumericPolicy
from v5.physics import MAX_FORCE,arrays,bank,compile_tokens,dynamics,generate
from v5.semantics import generate as semantic_data
from v5.train import frozen_hash

class TypedLanguage(unittest.TestCase):
    def test_renaming_and_composition(self):
        src="DEFINE z(q): q*2+1\nDEFINE g(q): z(q)+q\nQUERY g(3)"
        a=parse(src)
        b=parse(src.replace("z(","length(").replace("g(","speed(").replace("q","value"))
        np.testing.assert_array_equal(tokens(a),tokens(b))
        self.assertEqual(a.values("QUERY",{})[0][1][0],10)
        self.assertEqual(b.values("QUERY",{})[0][1][0],10)
        c=parse("LET v = 2\nDEFINE f(v): v*3\nQUERY f(5)\nQUERY_EDIT f(v)")
        self.assertEqual(c.values("QUERY",{})[0][1][0],15)
        self.assertEqual(c.values("QUERY_EDIT",{})[0][1][0],6)

    def test_variables_types_and_bounded_evaluation(self):
        for invalid in ("QUERY unknown", "DEFINE f(t): f(t)", "QUERY min(1)",
             "QUERY 2/0", "QUERY abs(vec(1,2))", "QUERY 1e9",
             "OBSERVE velocity\nFIX force.x = 1\nFIX force.x = 2\nPREDICT force.y",
             "OBSERVE velocity\nFIX force.x = force.y\nPREDICT force.y"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse(invalid)
        with self.assertRaises(ValueError):
            parse("QUERY sqrt(-1)").values("QUERY",{})
        p=parse("OBSERVE velocity, time\nDEFINE affine(v: vector,t: scalar): t * v + vec(1,1)\nQUERY affine(velocity,time)")
        obs={"velocity":np.array([[1.,2.],[2.,3.]]),"time":np.array([2.,3.])}
        np.testing.assert_array_equal(p.values("QUERY",obs)[0][1][0],[[3,5],[7,10]])

    def test_numeric_channels_preserve_scale(self):
        x=numeric_channels(np.array([1.,2.,2.1,3.]))
        np.testing.assert_allclose(x[:,0],[1,2,2.1,3])
        self.assertGreater(len({tuple(v) for v in x}),3)
        a,_=semantic_data(65,1)
        b,_=semantic_data(65,17,heldout=True)
        self.assertGreater(b[0].shape[1],a[0].shape[1])

class PhysicalExecution(unittest.TestCase):
    def test_common_initial_states_and_paired_labels(self):
        train,_=bank("train",30)
        val,_=bank("validation",12)
        tests,_=bank("test",15)
        self.assertFalse({r.eid for r in train}&{r.eid for r in val+tests})
        self.assertEqual(train[0].initial,train[1].initial)
        self.assertNotEqual(train[0].goal,train[1].goal)
        self.assertNotEqual(train[0].physical,train[2].physical)
        self.assertEqual(train[0].source,train[2].source)
        r1,a,y,_=generate(train,40)
        r2,_,_,_=generate(train,40)
        np.testing.assert_array_equal(r1,r2)
        self.assertFalse(np.array_equal(y[0],y[1]))
        self.assertLessEqual(abs(a).max(),MAX_FORCE)
        self.assertEqual(compile_tokens(tests)[1].shape[0],len(tests))

    def test_expert_and_fixed_isolated_from_neural_inference(self):
        torch.set_num_threads(1)
        c,_=bank("test",6,("T5",))
        truth,_,_=run(c,"expert")
        self.assertEqual(min(row["satisfaction"] for row in truth),1.)
        head=NumericPolicy("B",1600).eval()
        for value in head.parameters():
            value.data.zero_()
        before=frozen_hash(head)
        raw,_,actions=run(c,"B",head,steps=24)
        enforced,_,again=run(c,"B",head,steps=24,enforce=True)
        self.assertEqual(before,frozen_hash(head))
        np.testing.assert_array_equal(actions,0.)
        np.testing.assert_array_equal(again,0.)
        self.assertLess(np.mean([r["fixed_fraction"] for r in raw]),.5)
        self.assertEqual(min(r["fixed_fraction"] for r in enforced),1.)

    def test_hidden_physics_does_not_enter_neural_features(self):
        c,_=bank("test",3,("T8",))
        c=[r for r in c if r.variant=="hidden"]
        copy=[replace(t,physical=(5.,3.,0.,0.,0.,0.,0.,0.)) for t in c]
        head=FormalPolicy(32,1).eval()
        _,_,a=run(c,"C",head,steps=4)
        _,_,b=run(copy,"C",head,steps=4)
        np.testing.assert_allclose(a[:,0],b[:,0])
        self.assertFalse(np.allclose(a[:,1:],b[:,1:]))

if __name__=="__main__":
    unittest.main()
