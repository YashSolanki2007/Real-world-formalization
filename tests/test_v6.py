import unittest
from unittest.mock import patch

import numpy as np
import torch

from v6.cases import source
from v6.interface import compile,execute,enforce,Temporal
from v6.model import Batch
from v6.refine import Refiner,LearnedMPC


class Manipulation(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.state=np.zeros((2,5,6),np.float32)
        self.state[:,1,:2]=[.20,.4]
        self.state[:,2,:2]=[.60,.8]
        self.geometry=np.full((2,5,2),.04,np.float32)
        self.regions=np.zeros((2,3,3),np.float32)
        self.regions[:,0]=[.7,.6,.045]
        self.regions[:,1]=[.2,.6,.045]

    def test_midpoint_derivative_and_scope(self):
        a=execute(compile(source("midpoint")),self.state,self.geometry,self.regions)
        np.testing.assert_allclose(a.records[:,0,0],.3,atol=1e-7)
        np.testing.assert_allclose(a.jacobians[:,0,1:3,0],-.5,atol=1e-6)
        k=compile("UNKNOWN mass\nREQUIRE mass+POSITION(object_A).x < 1\nDELEGATE action")
        b=execute(k,self.state,self.geometry,self.regions)
        self.assertFalse(b.records[:,0,5].any())
        self.assertFalse(b.success.any())

    def test_until_persists_failure_and_guard_event(self):
        k=compile(source("ordered"))
        self.state[:,2,:2]=self.regions[:,1,:2]
        m=execute(k,self.state,self.geometry,self.regions)
        self.assertTrue(m.safety.all())
        self.state[:,1,:2]=self.regions[:,0,:2]
        after=execute(k,self.state,self.geometry,self.regions,last=m.temporal)
        self.assertTrue(after.safety.all())
        permitted=execute(k,self.state,self.geometry,self.regions)
        self.assertTrue(permitted.success.all())

    def test_assign_keeps_known_axis_with_disk_bound(self):
        actions=enforce(np.asarray([[2.,2.]],np.float32),np.asarray([.6,0],np.float32),np.asarray([True,False]))
        np.testing.assert_allclose(actions,[[.6,.8]],atol=1e-7)

    def test_learned_candidate_models_do_not_call_true_physics(self):
        f=Refiner(32,32).eval()
        h=np.repeat(self.state[:,None],4,axis=1)
        a=np.zeros((2,4,2),np.float32)
        with patch("v52.physics.Simulator.__call__",side_effect=AssertionError("privileged simulator entry")):
            obs=Batch(h,a,self.geometry,self.regions,source("midpoint"),0,Temporal.empty(2),None)
            with torch.inference_mode():
                first=f(obs)[0]
                second,_=LearnedMPC(f)(h,a,self.geometry,self.regions,source("midpoint"),0,Temporal.empty(2),None,"normal")
        self.assertTrue(torch.isfinite(first).all())
        self.assertTrue(np.isfinite(second).all())

if __name__=="__main__":unittest.main()
