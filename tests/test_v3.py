"""Integrity assertions for V3 compilation, supervision and direct neural execution."""
from dataclasses import replace
import os
from pathlib import Path
from unittest import TestCase, mock

import numpy as np
import torch

from formal_world_model.v2_protocol import simulation_scope
from formal_world_model.v3.data import (ARG, HOLD, PROGRAMS, TRAIN, chunk, scenarios)
from formal_world_model.v3.language import (Machine, Visible, compile_program, source_for)
from formal_world_model.v3.model import Executor, select
from formal_world_model.v3.world import World, actual_metrics


class V3Integrity(TestCase):
    def setUp(self):
        self.program=compile_program(source_for((("RED","BIN_A",2,"FIRST"),),("NO_COLLISION","NO_RESTRICTED")))
        terrain=(0,)*64
        self.initial=Visible(terrain,terrain,terrain,((1,10,0,False),(2,22,0,False)),
                             0,0,(1,63),(0,0,0,0,0,0),0)

    def test_typed_parser(self):
        self.assertEqual(len(self.program.tasks),2)
        self.assertEqual(compile_program(self.program.source.replace(" x"," y")).tasks,self.program.tasks)
        invalid=(
            self.program.source.replace("(APPROACH x)","(APPROACH y)"),
            self.program.source.replace("(TRANSPORT x BIN_A)","(TRANSPORT x RED)"),
            self.program.source.replace("NO_COLLISION","NO_RED"),
            self.program.source.replace("REPEAT 2","REPEAT 30"),
            self.program.source.replace("(RELEASE x BIN_A)","(RELEASE x BIN_B)"))
        for source in invalid:
            with self.subTest(source=source), self.assertRaises(ValueError):
                compile_program(source)

    def test_persistent_bindings_and_retry(self):
        machine=Machine(self.program)
        a=machine.condition(self.initial)
        self.assertEqual((a.op,a.identity,a.target),(1,1,10))
        approach=replace(self.initial,agent=10)
        pickup=machine.condition(approach)
        self.assertEqual(pickup.op,2)
        self.assertEqual(machine.condition(approach).pc,pickup.pc)
        slipped=machine.condition(replace(approach,agent=18))
        self.assertEqual((slipped.op,slipped.pc,slipped.identity),(1,pickup.pc,1))
        held=replace(approach,held=1,items=((1,-1,0,False),self.initial.items[1]))
        transport=machine.condition(held)
        self.assertEqual((transport.op,transport.destination),(3,1))
        out=machine.condition(replace(held,agent=1))
        self.assertEqual(out.op,4)
        deposit=replace(held,agent=1,held=0,items=((1,-2,0,False),self.initial.items[1]),
                        counts=(1,0,0,0,0,0))
        again=machine.condition(deposit)
        self.assertEqual((again.op,again.identity,again.remaining),(1,2,1))
        done=replace(deposit,counts=(2,0,0,0,0,0),items=((1,-2,0,False),(2,-2,0,False)))
        fresh=Machine(compile_program(source_for((("RED","BIN_A",1,"FIRST"),),())))
        single=replace(deposit,items=((1,-2,0,False),(2,-2,0,False)))
        self.assertTrue(actual_metrics(done,self.program)[0])
        self.assertTrue(actual_metrics(single,fresh.program)[0])

    def test_branch_paths_under_observed_carrying(self):
        p=compile_program(source_for((("RED","BIN_B",1,"FIRST"),),(),"branch"))
        m=Machine(p)
        near=replace(self.initial,agent=10)
        first=m.condition(near)
        self.assertEqual(first.op,2)
        held=replace(near,held=1,items=((1,-1,0,False),self.initial.items[1]))
        self.assertEqual(m.condition(held).op,3)
        m=Machine(p)
        m.pc=1
        m.bindings["x"]=1
        other=m.condition(held)
        self.assertEqual(other.op,3)
        self.assertNotEqual(m.pc,first.pc)

    def test_guard_and_direct_distribution(self):
        with simulation_scope("test"):
            world=World(55021,.1,self.program)
        with mock.patch.object(Machine,"_get",side_effect=lambda _:world.step(0,.9)):
            with self.assertRaisesRegex(RuntimeError,"Unauthorized privileged"):
                Machine(self.program).condition(world.observe())
        logits=torch.tensor([[1.0,0.,-1.,2.2,.6,0.,-.2],[0.,1.,0.,0.,0.,0.,0.]])
        action,distribution=select(logits)
        supplied=logits.softmax(-1)
        self.assertTrue(torch.equal(distribution,supplied))
        self.assertTrue(torch.equal(action,logits.argmax(-1)))
        samples,_=select(logits,torch.tensor([.3,.9]))
        self.assertTrue(torch.equal(samples,(torch.tensor([.3,.9])[:,None]>supplied.cumsum(-1)).sum(-1)))

    def test_data_and_edit_separation(self):
        self.assertFalse(set(TRAIN)&(set(HOLD)|set(ARG)))
        train_schedules={PROGRAMS[k].tasks for k in TRAIN}
        self.assertTrue(all(PROGRAMS[k].tasks not in train_schedules for k in HOLD if k!="unseen_invariants"))
        x,_,examples=chunk((0,4,72820,False))
        self.assertTrue(len(x["expert"])==len(x["next_state"])>0)
        self.assertTrue(np.all((x["condition"][:,0]>=1)&(x["condition"][:,0]<=4)))
        self.assertTrue(np.all(x["grid"].shape[1:]==(5,64)))
        self.assertTrue(examples[0]["source"].startswith("(PROGRAM"))
        a,b=("RED_BIN_A_1_FIRST_0","RED_BIN_B_1_FIRST_0")
        case=scenarios(1,5821,[a],paired=[b])[0]
        with simulation_scope("test"):
            w=World(case["seed"],.3,PROGRAMS[a],observation=PROGRAMS[b])
        obs=w.observe()
        before,after=(Machine(PROGRAMS[key]).condition(obs) for key in (a,b))
        self.assertEqual(before.identity,after.identity)
        self.assertNotEqual(PROGRAMS[a].goals,PROGRAMS[b].goals)

    def test_checkpoint(self):
        file=os.environ.get("V3_TEST_CHECKPOINT")
        if not file: self.skipTest("Set V3_TEST_CHECKPOINT to test a stored policy")
        x=torch.load(Path(file),map_location="cpu",weights_only=True)
        c=x["config"]
        m=Executor(c["model"],c["size"],c["method"])
        m.load_state_dict(x["state"],strict=True)
        m.eval().requires_grad_(False)
        self.assertFalse(any(p.requires_grad for p in m.parameters()))
