"""V4 behavioral tests against the actual Gymnasium MuJoCo environment."""
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from formal_world_model.v4.data import (
    HORIZON, PROGRESS_SEEDS, TEST_SEEDS, _working, cases, fixtures, randomized,
)
from formal_world_model.v4.gait import Interpreter, parse, scalar
from formal_world_model.v4.media import gif, schedule
from formal_world_model.v4.model import Frozen, Policy, actual_action, format_input
from formal_world_model.v4.rollout import Numeric, Zoo, episode
from formal_world_model.v4.sim import Simulation, UNFAMILIAR
from formal_world_model.v4.teacher import read_programs
from formal_world_model.v4.train import load_checkpoint, save_checkpoint

OUT = Path(os.environ["V4_OUTPUT"])


class Locomotion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = Simulation()
        cls.progs = read_programs(OUT, cls.sim)
        cls.p = cls.progs[1][0]

    @classmethod
    def tearDownClass(cls):
        cls.sim.close()

    def test_parse_and_arithmetic(self):
        source = self.p.document()
        source["parameters"] = {"rate": 2, "divisor": "1 + rate"}
        source["frequency"] = "(rate + 1) / divisor"
        self.assertEqual(parse(json.dumps(source), self.sim.limits).frequency, 1)
        self.assertAlmostEqual(scalar("-PI + 2.0 * (3 - 1)", {"PI":np.pi}), 4-np.pi)
        for expression in ("2/0", "sqrt(1)", "missing + 1", "1e500", True):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                scalar(expression,{})
        for key,value in (("repeat",0),("frequency",9),("joint_reference",{"wrong":{}}),
                          ("mode",{"then":"UNKNOWN"})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                parse({**source,key:value},self.sim.limits)
        source["joint_reference"]["bthigh"]["amplitude"]=1.8
        with self.assertRaisesRegex(ValueError,"analytic bounds"):
            parse(source,self.sim.limits)

    def test_observable_phase_derivative_bounds_and_modes(self):
        o=self.sim.reset(19)
        stable=replace(o,z=0,pitch=0)
        p=self.p
        ia,ib=Interpreter(.05,6.23),Numeric(.05,6.23)
        for i in range(100):
            a,phase,rec=ia.condition(p,stable)
            b,_,_=ib.condition(p,stable)
            np.testing.assert_allclose(a,b,atol=1e-6)
            self.assertFalse(rec)
            self.assertAlmostEqual(phase,(6.23+2*np.pi*p.frequency*.05*i)%(2*np.pi),places=11)
            self.assertTrue(np.all(a[5:11]>=self.sim.limits[:,0]-1e-7))
            self.assertTrue(np.all(a[5:11]<=self.sim.limits[:,1]+1e-7))
            w=float(2*np.pi*p.frequency)
            delta=np.asarray(p.offset)+phase
            h=1e-6
            derivative=np.asarray(p.amplitude)*(np.sin(delta+w*h)-np.sin(delta-w*h))/(2*h)
            np.testing.assert_allclose(a[11:17],derivative,atol=3e-6)
        self.assertTrue(ia.condition(p,replace(stable,pitch=2))[2])
        self.assertFalse(ia.condition(p,stable)[2])
        with self.assertRaises(TypeError):
            ia.condition(p,self.sim)
        with self.assertRaises(RuntimeError):
            ia.condition(replace(p,limit=3),stable)

    def test_deterministic_states_and_gait_separation(self):
        def trace(seed,physics):
            obs=self.sim.reset(seed,physics)
            return np.stack([obs.vector()]+[self.sim.step(np.full(6,.15))[0].vector() for _ in range(12)])
        np.testing.assert_array_equal(trace(2141,UNFAMILIAR),trace(2141,UNFAMILIAR))
        self.assertFalse(np.allclose(trace(2141,UNFAMILIAR),trace(2141,(1.,)*4)))
        self.assertEqual(randomized(np.random.default_rng(279)),randomized(np.random.default_rng(279)))
        self.assertFalse(set(PROGRESS_SEEDS)&set(TEST_SEEDS))
        for name,(p,_) in fixtures(self.progs).items():
            self.assertEqual(parse(p.document(),self.sim.limits),p)
            if name in ("novel","timing","stride"):
                self.assertNotIn(p,[x[0] for x in self.progs])

    def test_teacher_dataset_labels(self):
        docs=[(p.document(),g) for p,g in self.progs]
        (x,p,c,teacher,nominal,_,nxt,_,_,_,seed,idx,phase,actual),example=_working((1,1,99,docs))
        np.testing.assert_allclose(x[1:,50:69],nxt[:-1],rtol=1e-5,atol=1e-6)
        np.testing.assert_allclose(x[1:,69:75],actual[:-1],atol=1e-6)
        np.testing.assert_allclose(c[:,1],np.sin(phase),atol=3e-6)
        self.assertEqual(len(teacher),HORIZON)
        self.assertLessEqual(float(np.abs(actual).max()),1.)
        self.assertLessEqual(float(np.abs(teacher).max()),1.)
        self.assertGreater(float(np.abs(teacher-nominal).max()),.01)
        self.assertEqual(len(set(seed)),1)
        self.assertTrue(np.all(idx==1))
        self.assertEqual(len(example[0]["resulting_observation"]),19)

    def test_checkpoint_frozen_edits_and_real_render(self):
        cfg={"regime":"unit","arch":"C","width":16,"mechanism":"concat",
             "transitions":10,"seed":91}
        m=Policy("C",16)
        progress=cases("progress",1,self.progs)
        nominal,unfamiliar,edited=progress
        with tempfile.TemporaryDirectory(dir=OUT/".runtime") as root:
            root=Path(root)
            ckpt=save_checkpoint(root,m,cfg,0,"unit")
            actor=Frozen(load_checkpoint(root,ckpt))
            before={name:w.tobytes() for name,w in actor.x.items()}
            rng=torch.random.get_rng_state().clone()
            renderer=Simulation(render=True)
            try:
                result,frames,steps=episode(renderer,edited,actor,"C",render=True,retain=True)
                same,_,rep=episode(self.sim,edited,actor,"C",retain=True)
            finally:
                renderer.close()
            self.assertEqual(len(frames),100)
            self.assertEqual(result["steps"],200)
            self.assertEqual(same["velocity"],result["velocity"])
            self.assertEqual(steps,rep)
            self.assertNotEqual(steps[0]["target"],steps[85]["target"])
            self.assertEqual(before,{name:w.tobytes() for name,w in actor.x.items()})
            self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
            self.assertTrue(all(np.max(np.abs(s["action"]))<=1 for s in steps))
            for step in steps:
                np.testing.assert_array_equal(step["action"],np.clip(step["raw_neural_output"],-1,1))
                self.assertIsNone(step["nominal_pd"])
            rgba,meta=frames[-1]
            self.assertGreater(int(rgba.max())-int(rgba.min()),20)
            path=root/"actual.gif"
            gif(path,frames,{"arch":"C","epoch":0,"parameters":actor.parameters,
                             "condition":"edited","loss":.2})
            with Image.open(path) as media:
                self.assertEqual(media.n_frames,100)
                self.assertEqual(media.info["duration"],100)
            with self.assertRaises(FileExistsError):
                gif(path,frames,{"arch":"C"})
        raw=np.array([-3,-.2,0,.1,1,3.])
        nominal=np.full(6,.5)
        np.testing.assert_array_equal(actual_action("C",raw,nominal),np.clip(raw,-1,1))
        np.testing.assert_array_equal(actual_action("D",raw,nominal),np.clip(raw+nominal,-1,1))
        self.assertTrue(all(schedule(i,17,5) for i in (0,1,5,10,15,17)))
        self.assertIsNone(schedule(6,17,5))
        self.assertIsNotNone(schedule(6,17,5,True))
        self.assertIsNotNone(schedule(8,17,4))

    def test_rl_reference(self):
        actor=Zoo(OUT/"rl-zoo-sac-original.zip")
        case=cases("progress",1,self.progs)[0]
        result,_,_=episode(self.sim,case,actor,"G")
        self.assertGreater(result["velocity"],1.)
        self.assertEqual(result["steps"],200)


if __name__=="__main__":
    unittest.main()
