"""V2 interface, stochastic simulator, and frozen checkpoint integrity."""
import os
from pathlib import Path
import unittest

import numpy as np
import torch

from formal_world_model.environment import Action, CONTAINER, Layout, State
from formal_world_model.strategy import COLORS, TRAIN, ordered, task
from formal_world_model.v2_data import TRAIN_NAMES, episodes
from formal_world_model.v2_environment import PhysicalState, UncertainWorld
from formal_world_model.v2_model import PhysicsModel, Policy, abstract_kl, expected, reverse_kl
from formal_world_model.v2_protocol import (DELIVER, DELTA_ID, OUTCOMES, PICK, Phase, Program,
     formal_tables, parse_program, phase, simulation_scope, verification)
from formal_world_model.v2_rollout import numeric_rule


class V2Integrity(unittest.TestCase):
    def setUp(self):
        self.red,self.green,self.blue=COLORS
        terrain=[0]*64
        terrain[0]=CONTAINER
        self.layout=Layout(8,tuple(terrain),(0,1,2),State(27,(11,25,45)),0)
        self.program=Program(task(self.red,1))

    def test_stochastic_distribution_including_hidden_parameters(self):
        rng=np.random.default_rng(798)
        with simulation_scope("test"):
            world=UncertainWorld(self.layout,411,.3)
            alternate=UncertainWorld(self.layout,411,.3,held_out=True)
            self.assertEqual(world.observable(),alternate.observable())
            self.assertFalse(np.allclose(world.movement_distribution(),alternate.movement_distribution()))
            weights=world.movement_distribution()
            self.assertAlmostEqual(float(weights.sum()),1)
            self.assertAlmostEqual(float(weights[0]),.7)
            initial=world.state
            expected_frequency=np.zeros(OUTCOMES)
            for mode,p in enumerate(weights):
                pos,flag=world.movement(initial,int(Action.LEFT),mode)
                delta=(pos//8-initial.agent//8,pos%8-initial.agent%8)
                expected_frequency[4*DELTA_ID[delta]+flag]+=p
            frequencies=np.zeros(OUTCOMES)
            for z in rng.random(1200):
                world.state=initial
                _,outcome=world.step(int(Action.LEFT),self.program,uniform=z)
                frequencies[outcome]+=1/1200
        self.assertTrue(np.allclose(frequencies,expected_frequency,atol=.038))

    def test_reproducibility_and_guard(self):
        with simulation_scope("test"):
            a=UncertainWorld(self.layout,621,.4)
            b=UncertainWorld(self.layout,621,.4)
            for direction in (0,1,2,3,0,4,5,6,0):
                self.assertEqual(a.step(direction,self.program),b.step(direction,self.program))
        with self.assertRaisesRegex(RuntimeError,"Unauthorized privileged"):
            a.movement_distribution()
        class Trigger:
            initial_count=(1,1,1)
            @property
            def deposited(self):
                return a.step(0,Program(task(COLORS[0],1)))
        with self.assertRaisesRegex(RuntimeError,"Unauthorized privileged"):
            formal_tables(Trigger(),self.program)

    def test_program_parsing_phase_and_order(self):
        special=Program(ordered(self.red,self.blue),avoid_fragile=True)
        self.assertEqual(parse_program(special.emit()),special)
        with self.assertRaises(ValueError):
            parse_program(special.emit()+" ; INVARIANT NOT DAMAGE")
        with simulation_scope("test"):
            world=UncertainWorld(self.layout,817,0)
            self.assertEqual(phase(world.observable(),self.program),Phase.APPROACH)
            world.state=PhysicalState(11,world.state.positions)
            self.assertEqual(phase(world.observable(),self.program),Phase.ACQUIRE)
            result,action=world.step(int(Action.PICK),self.program)
            self.assertEqual(phase(result,self.program),Phase.DELIVER)
            world.state=PhysicalState(0,world.state.positions,world.state.carrying,world.state.flags)
            result,event=world.step(int(Action.DROP),self.program)
            self.assertEqual(phase(result,self.program),Phase.COMPLETE)
            self.assertEqual(event,DELIVER)
            self.assertTrue(verification(result,self.program)[0])
            tables,_,bad=formal_tables(UncertainWorld(self.layout,817,0).observable(),special)
            self.assertTrue(bad[PICK+2])
            self.assertLess(float(tables[3,PICK+2]),0)

    def test_structured_formal_and_kl(self):
        with simulation_scope("test"):
            obs=UncertainWorld(self.layout,881,.4).observable()
        table,groups,invalid=formal_tables(obs,self.program)
        self.assertTrue(np.allclose(table[3],numeric_rule(obs,self.program,table)))
        predictions=torch.randn((3,7,OUTCOMES),requires_grad=True)
        q=expected(predictions,torch.as_tensor(np.stack([table[3]]*3))).softmax(-1)
        self.assertTrue(torch.allclose(q.sum(-1),torch.ones(3)))
        policy_logits=q.detach().log().requires_grad_()
        groups=torch.as_tensor(np.stack([groups]*3))
        action=reverse_kl(policy_logits,q)
        abstract=abstract_kl(policy_logits,predictions,q,groups)
        self.assertAlmostEqual(float(action),0,places=6)
        self.assertAlmostEqual(float(abstract),0,places=6)
        (action+abstract).backward()
        self.assertIsNone(predictions.grad)

    def test_split_integrity_and_observable_edit_pair(self):
        train=episodes(10,2201,TRAIN_NAMES,.2)
        train_sigs={case["signature"] for case in train}
        test=episodes(10,2301,("three_R",),.4,True,train_sigs)
        self.assertFalse(train_sigs & {case["signature"] for case in test})
        with simulation_scope("test"):
            world=UncertainWorld(self.layout,421,.2)
            before=world.observable()
            a=formal_tables(before,Program(task(self.red,1)))[0]
            b=formal_tables(before,Program(task(self.blue,1)))[0]
        self.assertFalse(np.array_equal(a,b))
        self.assertEqual(before,world.observable())

    def test_trained_checkpoint_and_frozen_heads(self):
        checkpoint=os.environ.get("FWM_V2_CHECKPOINT")
        if checkpoint is None:
            self.skipTest("Set FWM_V2_CHECKPOINT to verify a retained primary checkpoint")
        saved=torch.load(Path(checkpoint),map_location="cpu",weights_only=True)
        arch=saved["configuration"]["architecture"]
        model=PhysicsModel(**arch)
        model.load_state_dict(saved["core"],strict=True)
        model.eval().requires_grad_(False)
        self.assertFalse(any(x.requires_grad for x in model.parameters()))
        for state in saved["heads"].values():
            policy=Policy(arch["width"])
            policy.load_state_dict(state,strict=True)
            policy.eval().requires_grad_(False)
            self.assertFalse(any(x.requires_grad for x in policy.parameters()))


if __name__=="__main__":
    unittest.main()
