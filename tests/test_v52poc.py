import unittest

import numpy as np
import torch

from v52poc.graph import ProgramBank,compile_graph
from v52poc.model import ActivePolicy,Observation,intervention_values
from v52poc.runtime import Execution,force_assign


class ActiveBlueprint(unittest.TestCase):
    def setUp(self):
        self.source=("OBSERVE velocity_x, velocity_y\nDEFINE v: velocity_x + .5 * velocity_y\n"
                     "REQUIRE TRACK(v, 3, .13)\nFIX force_x = .5\nDELEGATE force_y")
        self.other=self.source.replace("force_x =","force_z =").replace("force_y","force_x").replace("force_z","force_y")
        self.bank=ProgramBank([self.source,self.other])
        self.program=self.bank.batch(np.arange(2))
        self.state=np.asarray([[0.,0.,1.2,2.],[0.,0.,.2,0.]],np.float32)
        self.clock=np.zeros(2,np.float32)

    def test_dynamic_arithmetic_and_separate_axis_roles(self):
        code,literal,fixed,rules=self.program
        result=Execution()(code,literal,self.state,self.clock)
        output=result[np.arange(2),rules[:,0]]
        np.testing.assert_allclose(output[:,0],[2.2,.2])
        np.testing.assert_allclose(output[:,4:6],[[1,.5],[1,.5]])
        np.testing.assert_allclose(output[:,9],[.8,2.8])
        self.assertNotEqual(compile_graph(self.source).signature,compile_graph(self.other).signature)
        np.testing.assert_allclose(force_assign(np.zeros((2,2)),result,fixed),[[.5,0],[0,.5]])

    def test_unknown_parameter_has_no_accidental_observation(self):
        source="OBSERVE velocity\nUNKNOWN resistance\nREQUIRE TRACK(velocity.x * resistance,1)\nPREDICT force.x, force.y"
        p=ProgramBank([source]).batch(np.zeros(2,np.int64))
        result=Execution()(*p[:2],self.state,self.clock)
        self.assertFalse(np.any(result[np.arange(2),p[3][:,0],13]))

    def test_executed_graph_is_frozen_and_corruption_is_local(self):
        torch.set_num_threads(2)
        model=ActivePolicy("D",32).eval()
        obs=Observation(np.zeros((2,48),np.float32),self.state,self.clock,self.program)
        with torch.inference_mode():
            y,truth=model(obs,collect=True)
            edited=intervention_values(truth,self.program[0],"incorrect")
            changed,again=model(obs,"incorrect",collect=True)
        self.assertFalse(np.array_equal(truth,edited))
        np.testing.assert_array_equal(truth,again)
        self.assertFalse(torch.equal(y,changed))
        self.assertEqual(len(list(model.executor.parameters())),0)


if __name__=="__main__": unittest.main()
