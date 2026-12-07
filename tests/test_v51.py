"""Behavioral and information-access checks for the V5.1 semantic pipeline."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from v5.dsl import VOCAB
from v51.data import SPLITS,generate,edit_examples,signature_comparison
from v51.language import compile_program,sample_record,trace,signed_tokens,syntax_signature
from v51.models import build,count,loss,schedule
from v51.train import BatchSource,model_inputs

class Language(unittest.TestCase):
    def test_trace_agrees_with_existing_interpreter_and_scope(self):
        doc="LET x = -2\nDEFINE f(x): 2*x+1\nDEFINE g(u): f(u)+x\nQUERY g(3)"
        p,g,lex,result,ranks,_,order=sample_record(doc)
        self.assertEqual(p.values("QUERY",{})[0][1][0],5)
        self.assertEqual(float(result[g.roots[0]]),5.)
        self.assertEqual([g.nodes[i].op for i in order if g.nodes[i].op in ["MUL","ADD"]],["MUL","ADD","ADD"])
        self.assertEqual([float(result[i]) for i in order if g.nodes[i].op=="BIND"],[3.,3.])
        self.assertIn(-2.,lex[lex[:,0]==VOCAB["NUMBER"],1])
        _,equiv=compile_program(doc.replace("f(","rho(").replace("g(","eta("))
        self.assertEqual(syntax_signature(g),syntax_signature(equiv))

    def test_condition_trace_uses_only_the_active_branch(self):
        _,g,_,result,ranks,b,order=sample_record("LET x = -1\nQUERY 3 if x > 0 else 6")
        self.assertEqual(float(result[g.roots[0]]),6.)
        node=next(i for i,j in enumerate(g.nodes) if j.op=="IF")
        inactive=g.nodes[node].args[1]
        self.assertEqual(ranks[inactive],-1)
        self.assertEqual(b[node],0)
        self.assertLess(ranks[g.nodes[node].args[2]],ranks[node])

    def test_typed_bindings_and_frozen_counterfactuals(self):
        for source in ("QUERY missing", "DEFINE f(x): f(x)\nQUERY f(2)", "QUERY 1 / 0",
                       "OBSERVE velocity\nFIX force.x = 1\nFIX force.x = 2\nPREDICT force.y"):
            with self.assertRaises(ValueError): compile_program(source)
        a,b,_,_,themes=edit_examples(36)
        for i,k in enumerate(themes):
            if k=="equivalence":
                np.testing.assert_allclose(a["answers"][i],b["answers"][i],atol=1e-6)
            elif k=="locality":
                self.assertNotAlmostEqual(float(a["answers"][i,0]),float(b["answers"][i,0]))
                self.assertAlmostEqual(float(a["answers"][i,1]),float(b["answers"][i,1]))
            elif k=="delegation":
                self.assertFalse(np.array_equal(a["structure"][i,:4],b["structure"][i,:4]))

    def test_split_separation_and_exact_source_alignment(self):
        train,_,_=generate(520,1023)
        suites={k:generate(39,120917+i*56,k,retain=True)[0] for i,k in enumerate(SPLITS)}
        stats=signature_comparison(train,suites)
        self.assertTrue(all(x["exact_overlap"]==0 for x in stats.values()))
        self.assertGreater(stats["depth"]["novel_ast_tokens"],10)

class Neural(unittest.TestCase):
    def test_no_exact_oracle_or_label_dependency_at_inference(self):
        torch.set_num_threads(2)
        d,_,_=generate(26,93758)
        pool=BatchSource(d,"cpu")
        for arch in ("flat","ast","routed","recursive"):
            m=build(arch,32,1)
            with patch("v51.language.trace",side_effect=AssertionError("Runtime oracle access")):
                b=pool.sample(np.arange(26),arch)
                fields=model_inputs(b)
                self.assertTrue(set(("values","rank","answers","branch","structure")).isdisjoint(fields))
                out=m(fields)
                poisoned=dict(b,values=torch.rand_like(b["values"]),rank=b["rank"]*0,answers=torch.rand_like(b["answers"]))
                again=m(poisoned)
                torch.testing.assert_close(out["answer_num"],again["answer_num"])
                l=loss(arch,out,b,True,True)[0]
                l.backward()
            self.assertTrue(any(q.grad is not None and q.grad.abs().max()>0 for q in m.parameters()))

if __name__=="__main__": unittest.main()
