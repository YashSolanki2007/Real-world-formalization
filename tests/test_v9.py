import unittest

import numpy as np

from v6.cases import evaluation,source
from v6.interface import Temporal,execute
from v8.interpreter import OBJECT,OP,OP_ID,Machine
from v8.language import compile_program
from v9.control import Controller,PROCEDURE,safety_filter
from v9.tasks import Constraints,compile_task


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.scene=evaluation("engineering",2)[0]

    def test_push_cannot_start_outside_contact(self):
        c=self.scene
        program=compile_program(source("place_a"),"PUSH(A, DISPLACEMENT) TIMEOUT 12\nSTOP")
        strict=Machine(program,2,strict_contact=True)
        legacy=Machine(program,2)
        old,_=legacy.step(c.state,c.geometry,c.regions,0)
        new,_=strict.step(c.state,c.geometry,c.regions,0)
        self.assertTrue((old[:,OP]==OP_ID["PUSH"]).all())
        self.assertTrue((new[:,OP]==OP_ID["STOP"]).all())
        self.assertTrue((strict.unproductive[:,OP_ID["PUSH"]]==1).all())

    def test_timeout_branches_to_reposition(self):
        c=self.scene
        procedure=PROCEDURE.replace("APPROACH(target, DIRECTION) TIMEOUT 24","APPROACH(target, DIRECTION) TIMEOUT 1")
        machine=Machine(compile_program(source("place_a"),procedure),2,strict_contact=True)
        initial,_=machine.step(c.state,c.geometry,c.regions,0)
        timed,_=machine.step(c.state,c.geometry,c.regions,1)
        self.assertTrue((initial[:,OP]==OP_ID["APPROACH"]).all())
        self.assertTrue((timed[:,OP]==OP_ID["REPOSITION"]).all())
        self.assertFalse(machine.started[:,OP_ID["CONTACT"]].any())

    def test_edit_invalidates_stale_binding(self):
        c=self.scene
        ctrl=Controller()
        history=np.repeat(c.state[:,None],4,axis=1)
        previous=np.zeros((2,4,2),np.float32)
        ctrl(history,previous,c.geometry,c.regions,source("place_a"),0,Temporal.empty(2),None,"normal")
        ctrl.start_phase(52)
        ctrl(history,previous,c.geometry,c.regions,source("place_b"),52,Temporal.empty(2),None,"normal")
        self.assertTrue((ctrl.trace[-1][:,OBJECT]==2).all())
        self.assertIsNot(ctrl.transitions[0],ctrl.transitions[1])

    def test_task_form_cannot_override_mandatory_constraints(self):
        trusted=Constraints(obstacle_avoidance=True,fixed_axis="y")
        raw={"kind":"placement","object":"A","region":"1"}
        with self.assertRaises(ValueError): compile_task({**raw,"obstacle_avoidance":False},trusted)
        program=compile_task(raw,trusted)
        c=self.scene
        state=c.state.copy()
        state[:,4,:2]=state[:,0,:2]+[.13,0]
        meaning=execute(program.goal,state,c.geometry,c.regions)
        guarded=safety_filter(np.ones((2,2),np.float32)*.5,state,c.geometry,meaning,True)
        np.testing.assert_array_equal(guarded,np.zeros((2,2)))
        self.assertEqual(program.goal.program.fixed,(None,0.))


if __name__=="__main__": unittest.main()
