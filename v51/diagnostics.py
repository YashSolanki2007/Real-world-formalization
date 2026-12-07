"""Frozen algebraic rewrites and teacher-forced one-operation diagnostics."""
import argparse
import ast
import json
from pathlib import Path
import time

import numpy as np
import torch

from .data import pack_rows
from .language import CODE,OPS,sample_record
from .models import SCALE,build
from .report import avg,gather,write_csv
from .train import BatchSource,digest,evaluate,model_inputs

STEPS={CODE[x] for x in OPS if x not in
       {"PAD","NUMBER","TRUE","FALSE","LET","REF","BIND","CALL","RETURN","ANSWER","FIX"}}

def equivalent(count=72):
    rng=np.random.default_rng(861079)
    rows=[]
    rewrites=[]
    labels=[]
    for i in range(count):
        x=float(rng.uniform(-3,3))
        y=float(rng.uniform(-3,3))
        body=f"LET alpha = {x:.5f}\nLET beta = {y:.5f}\nDEFINE omega(t): 2*t+t\nQUERY omega(alpha)+beta"
        kind=["renaming","independent_reorder","algebraic_rewrite","extra_definition"][i%4]
        rhs={
            "renaming":body.replace("alpha","rome").replace("beta","kappa").replace("omega","dalet"),
            "independent_reorder":"\n".join([body.splitlines()[1],body.splitlines()[0],*body.splitlines()[2:]]),
            "algebraic_rewrite":body.replace("2*t+t","3*t"),
            "extra_definition":body.replace("QUERY omega(alpha)+beta","DEFINE lambda2(z): omega(z)\nQUERY lambda2(alpha)+beta")
        }[kind]
        rows.append((*sample_record(body),11))
        rewrites.append((*sample_record(rhs),11))
        labels.append(kind)
    return pack_rows(rows),pack_rows(rewrites),rows,rewrites,labels

def freeze_delegation(count=48):
    rng=np.random.default_rng(402250)
    original=[]
    edited=[]
    for i in range(count):
        known,delegated=("x","y") if i%2 else ("y","x")
        a,b,c=rng.uniform(-3,3,3)
        definition=f"OBSERVE velocity\nFIX force.{known} = ({a:.5f})"
        before=f"{definition}\nPREDICT force.{delegated}\nQUERY force.{known}+({c:.5f})"
        after=f"{definition}\nFIX force.{delegated} = ({b:.5f})\nQUERY force.{known}+({c:.5f})\nEXPECT force.{delegated}"
        original.append((*sample_record(before),9))
        edited.append((*sample_record(after),9))
    return pack_rows(original),pack_rows(edited),original,edited

def grammar_annotations(item):
    p,g,lex,values,rank,branch,order=sample_record(item)
    defs={}
    for type_,name,args,expression in g.decl:
        parsed=ast.parse(expression,mode="eval")
        calls={q.func.id for q in ast.walk(parsed) if isinstance(q,ast.Call) and isinstance(q.func,ast.Name)}
        nodes={q.id for q in ast.walk(parsed) if isinstance(q,ast.Name)}
        defs[name]={"bound":list(args),"free":sorted(nodes-set(args)-calls),"calls":sorted(calls),
                    "syntax":ast.dump(parsed,include_attributes=False)}
    return {"program":item,"definitions":defs,"queries_dependency_labels":g.dependency,
            "fixes":[s.name for s in p.statements if s.kind=="FIX"],
            "delegates":[a for s in p.statements if s.kind=="PREDICT" for a in s.args],
            "mandatory":[s.name for s in p.statements if s.kind=="REQUIRE"],
            "preferences":[s.name for s in p.statements if s.kind=="PREFER"],
            "trace":[dict(operation=g.nodes[j].op,name=g.nodes[j].name,scope=g.nodes[j].scope,
                         source_indices=list(g.nodes[j].args),rank=int(rank[j]),value=float(values[j]),
                         branch=int(branch[j])) for j in order]}

@torch.inference_mode()
def local_ops(model,pool,source,r):
    output=[]
    for st in range(0,len(pool),64):
        ix=np.arange(st,min(len(pool),st+64))
        b=pool.sample(ix,"routed")
        actual=model(model_inputs(b)); coached=model(b,teacher_forced=True)
        ops=b["ops"].numpy()
        rank=b["rank"].numpy()
        target=b["values"].numpy()
        kind=b["kind"].numpy().astype(bool)
        for tag,guess in (("autonomous",actual),("teacher-forced local operands",coached)):
            floatvalue=guess["number"].cpu().numpy()*SCALE
            boolean=guess["binary"].cpu().numpy()>0
            values=np.where(kind,boolean,floatvalue)
            for op in STEPS:
                where=(ops==op)&(rank>=0)
                if not where.any(): continue
                err=np.abs(values[where]-target[where])
                output.append({"id":r["config"]["id"],"model":r["config"]["model"],
                    "size":r["config"]["size"],"seed":r["config"]["seed"],
                    "split":source,"evaluation":tag,"operation":OPS[op],
                    "count":len(err),"accuracy":float(np.mean(err<=.1)),"mae":float(err.mean())})
    return output

def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    a=p.parse_args()
    torch.set_num_threads(3)
    models=gather(a.out)
    a1,a2,src1,src2,kinds=equivalent()
    u,v=BatchSource(a1,"cpu"),BatchSource(a2,"cpu")
    delegate1,delegate2,ds1,ds2=freeze_delegation()
    with np.load(a.out/"datasets/train-full.npz") as src:
        known=set(src["hash"])
    if any(h in known for pool in (a1,a2,delegate1,delegate2) for h in pool["hash"]):
        raise ValueError("A supplemental frozen program overlapped the training pool")
    d1,d2=BatchSource(delegate1,"cpu"),BatchSource(delegate2,"cpu")
    list1=[]
    diagnostics=[]
    delegation=[]
    for run in models:
        c=run["config"]
        arch=c["architecture"]
        model=build(arch,c["width"],c["layers"],c["numerics"])
        item=torch.load(a.out/run["checkpoint"]["file"],map_location="cpu",weights_only=True)
        model.load_state_dict(item["state"],strict=True)
        if digest(model)!=run["weights_hash"]: raise ValueError("Frozen integrity mismatch")
        _,p1,_,s=evaluate(model,u,arch,with_rows=True)
        _,p2,_,t=evaluate(model,v,arch,with_rows=True)
        for i,k in enumerate(kinds):
            list1.append({"model":c["model"],"size":c["size"],"numerics":c["numerics"],"seed":c["seed"],"variant":k,
                        "truth":float(a1["answers"][i,0]),"original":float(p1[i,0]),"rewrite":float(p2[i,0]),
                        "both_correct":s[i]["correct"]*t[i]["correct"],"discrepancy":float(abs(p1[i,0]-p2[i,0])),
                        "consistent":int(abs(p1[i,0]-p2[i,0])<=.10)})
        _,_,s1,t1=evaluate(model,d1,arch,with_rows=True)
        _,_,s2,t2=evaluate(model,d2,arch,with_rows=True)
        for i,(x,y) in enumerate(zip(t1,t2)):
            delegation.append({"id":c["id"],"model":c["model"],"size":c["size"],"numerics":c["numerics"],
                "seed":c["seed"],"pair":i,"both_correct":x["correct"]*y["correct"],
                "known_unknown_correct":int(np.array_equal(s1[i,:4],delegate1["structure"][i,:4]) and
                                             np.array_equal(s2[i,:4],delegate2["structure"][i,:4])),
                "before_expected":x["answer"],"after_expected":y["answer"],
                "before_prediction":x["prediction"],"after_prediction":y["prediction"]})
        if arch=="routed" and c["model"] in ("R","U","W") and c["numerics"]=="hybrid" and c["size"]=="small":
            for split in ("iid","composition","depth"):
                with np.load(a.out/"datasets"/f"{split}.npz") as arr:
                    pool=BatchSource({k:arr[k][:130] for k in arr}, "cpu")
                diagnostics.extend(local_ops(model,pool,split,run))
        if digest(model)!=run["weights_hash"]: raise ValueError("Diagnostic modified weights")
    write_csv(a.out/"equivalence_rewrite_breakdown.csv",list1)
    write_csv(a.out/"teacher_forced_diagnostic.csv",diagnostics)
    write_csv(a.out/"one_way_delegation_edits.csv",delegation)
    edit_sources=json.loads((a.out/"datasets"/"edit_sources.json").read_text())
    aliases=[]
    graph_fields=("ops","child","literal","depth","scope","roots","task")
    flat_fields=("ids","numbers","task")
    with np.load(a.out/"datasets"/"edits_before.npz") as old, np.load(a.out/"datasets"/"edits_after.npz") as new:
        left={k:old[k] for k in (*graph_fields,*flat_fields,"structure")}
        right={k:new[k] for k in (*graph_fields,*flat_fields,"structure")}
        def unpadded(pool,key,index):
            row=pool[key][index]
            if key in ("ids","numbers"):
                return row[:np.count_nonzero(pool["ids"][index])]
            if key in ("ops","child","literal","depth","scope"):
                return row[:1+np.count_nonzero(pool["ops"][index])]
            return row
        for i,kind in enumerate(edit_sources["type"]):
            if kind!="delegation": continue
            def same(keys):
                return all(np.array_equal(unpadded(left,k,i),unpadded(right,k,i)) for k in keys)
            aliases.append({"edit":i,"graph_input_identical":int(same(graph_fields)),
                            "flat_input_identical":int(same(flat_fields)),
                            "target_state_changed":int(not np.array_equal(left["structure"][i,:4],right["structure"][i,:4]))})
    write_csv(a.out/"delegation_input_aliases.csv",aliases)
    path=a.out/"trace_examples"
    path.mkdir(exist_ok=True)
    data=json.loads((a.out/"datasets"/"heldout_sources.json").read_text())
    specs={k:[grammar_annotations(text) for text in v[:13]] for k,v in data.items()}
    specs["equivalence"]=[{"variant":k,"before":grammar_annotations(a[1].source),
                           "after":grammar_annotations(b[1].source),"expression_effect":[0.]}
                           for k,a,b in zip(kinds[:4],src1,src2)]
    specs["one_way_delegation"]=[{"before":grammar_annotations(a[1].source),"after":grammar_annotations(b[1].source)}
                                 for a,b in zip(ds1[:4],ds2[:4])]
    (path/"oracle_structural_annotations.json").write_text(json.dumps(specs,indent=2)+"\n")
    print(f"Frozen semantic diagnostics for {len(models)} models.",flush=True)

if __name__=="__main__": main()
