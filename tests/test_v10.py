import unittest

import numpy as np
import torch

from v52.physics import Simulator
from v6.cases import ACTION,OBS
from v6.rollout import play
from v8.language import compile_program
from v9.control import PROCEDURE
from v10.fixtures import scenes
from v10.language import equivalent
from v10.planner import Planner,impossible_terminal_regions
from v10.response import FEATURES,features


class V10Tests(unittest.TestCase):
    def test_bounded_planner_retains_axis_constraints(self):
        from v6.cases import generate
        c=generate("engineering","feasible",3,"axis_swap")
        p=Planner(2)
        rows,_,_=play(Simulator(),c,"axis",p)
        self.assertTrue(all(r["enforced_fixed_error"]==0 for r in rows))
        self.assertTrue(all(r["planned_steps"]==0 for r in rows))

    def test_recursive_search_prediction_budget_and_fresh_binding_after_edit(self):
        c=scenes("development","anchor_b",3,edit=True)
        p=Planner(2)
        play(Simulator(),c,"test",p)
        self.assertEqual(len(p.transitions),2)
        self.assertTrue(all(e["tick"]<52 for e in p.transitions[0].events))
        self.assertTrue(all(e["tick"]>=52 for e in p.transitions[1].events))
        events=[e for machine in p.transitions for e in machine.events]
        self.assertTrue(events)
        self.assertTrue(all(e["candidate_predictions"]<=32 for e in events))

    def test_disjoint_region_certificate_and_reedit(self):
        source="\n".join((OBS,"REQUIRE INSIDE(object_A,region_1)","REQUIRE INSIDE(object_A,region_2)",ACTION))
        p=compile_program(source,PROCEDURE)
        regions=np.array([[[0,0,.10],[.25,0,.10],[0,0,.09]]],np.float32)
        self.assertTrue(impossible_terminal_regions(p,regions)[0])
        regions[0,1,0]=.12
        self.assertFalse(impossible_terminal_regions(p,regions)[0])

    def test_language_distinguishes_terminal_and_always(self):
        base="REQUIRE INSIDE(object_A, region_1)\n"
        self.assertFalse(equivalent(base+"ALWAYS REQUIRE NOT CONTACT(pusher, obstacle_1)",
                                    base+"REQUIRE NOT CONTACT(pusher, obstacle_1)"))
        self.assertTrue(equivalent(base+"REQUIRE INSIDE(object_B, region_2)",
                                   "REQUIRE INSIDE(object_B, region_2)\n"+base))

    def test_current_only_control_discards_history_and_commands(self):
        x=np.zeros((1,4,5,6),np.float32);y=x.copy();y[0,0,2,0]=.2
        a=np.zeros((1,4,2),np.float32);g=np.zeros((1,5,2),np.float32)
        body=np.array([1]);delta=np.array([[.04,0]],np.float32)
        p=features(x,a,g,body,delta,False)
        self.assertEqual(p.shape,(1,FEATURES))
        np.testing.assert_array_equal(p,features(y,a+1,g,body,delta,False))
        self.assertFalse(np.array_equal(features(y,a,g,body,delta,True),features(x,a,g,body,delta,True)))


if __name__=="__main__": unittest.main()
