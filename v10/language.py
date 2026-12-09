"""Family-label-free compositional language evaluation on a locked prompt set."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from v5.artifacts import Artifacts
from v52.physics import Simulator,sample
from v6.cases import ACTION,OBS,SAFETY
from v6.interface import compile,execute
from v6.rollout import play
from v8.language import compile_program
from v8.qwen import MODEL,api,fixtures
from v9.control import PROCEDURE
from v9.tasks import compile_task
from .fixtures import RESULT
from .planner import Planner


INTENTS=(
    ("place",("Move A into region 1.","Get object A inside the first region.","At the end, A should be in region 1.","Put A in R1."),
     "REQUIRE INSIDE(object_A, region_1)"),
    ("avoid",("Move A into region 1 and never touch the obstacle.","Get A into R1 while keeping the pusher clear of the obstacle the whole time.","A must end in region 1. Throughout the task the pusher must avoid the obstacle.","Place A in the first region without ever making pusher-obstacle contact."),
     "REQUIRE INSIDE(object_A, region_1)\n"+SAFETY),
    ("weighted",("Bring the 80/20 weighted center of A and B within 0.045 metres of the center of region 1, with A at 80%.","Get 0.8 times A's position plus 0.2 times B's position within 4.5 cm of the center of R1.","Use shares 80% for A and 20% for B. Their weighted position should end less than or equal to 0.045 metres from region 1's center.","The point eight tenths A plus two tenths B must be within 45 millimetres of the center of the first region."),
     "REQUIRE DISTANCE(.8*POSITION(object_A)+.2*POSITION(object_B), CENTER(region_1)) <= .045"),
    ("conditional",("If A is inside region 1, B should be inside region 2. Otherwise A should be inside region 1.","Require B in R2 when A is in R1, and require A in R1 otherwise.","Check whether A is in the first region. If yes, the required state is B in the second region. If no, the required state is A in the first region.","When A occupies region 1, make B occupy region 2. In the other case, put A in region 1."),
     "IF INSIDE(object_A, region_1):\n REQUIRE INSIDE(object_B, region_2)\nELSE:\n REQUIRE INSIDE(object_A, region_1)"),
    ("formation",("Make AB and BC distances differ by no more than 0.035 metres, and keep AB at least 0.20 metres apart in the final state.","At the end, the A–B gap and B–C gap should differ by at most 3.5 cm. AB must be at least 20 cm.","Balance the distances from B to A and C within 35 mm, with a final A–B distance of at least 0.20 m.","The final difference between the AB and BC center distances is at most .035 m. The AB center distance is at least .20 m."),
     "REQUIRE ABS(DISTANCE(object_A, object_B)-DISTANCE(object_B, object_C)) <= .035\nREQUIRE DISTANCE(object_A, object_B) >= .20"),
    ("midpoint",("Bring the midpoint of A and B within 4.5 cm of region 1's center.","The average position of A and B must be within 0.045 m of the center of the first region.","Place the point halfway between the two objects A and B no farther than 45 mm from the center of R1.","Get the midpoint of A and B to within a radius of .045 m around region 1's center."),
     "REQUIRE DISTANCE((POSITION(object_A)+POSITION(object_B))/2, CENTER(region_1)) <= .045"),
    ("separate",("End with C at least 0.36 metres from A.","Make the center-to-center gap between A and C at least 36 cm.","At the end, A and C must be 360 mm or more apart.","Put A and C no closer than 0.36 m at the finish."),"REQUIRE DISTANCE(object_A, object_C) >= .36"),
    ("y_align",("Get A and C to within .043 metres in y coordinate.","The vertical position difference between A and C should be no more than 4.3 cm.","Align A and C along y to within 43 mm.","Require the absolute y difference from A to C at most 0.043 m."),
     "REQUIRE ABS(POSITION(object_A).y-POSITION(object_C).y) <= .043"),
    ("dual",("By the end, put A in R1 and C in R3.","Place A in region 1 and C in region 3.","Finish with A inside the first region and C inside the third.","At the end, require both C in region 3 and A in region 1."),
     "REQUIRE INSIDE(object_A, region_1)\nREQUIRE INSIDE(object_C, region_3)"),
    ("visit",("C must visit region 3 at least once, even if it leaves later.","At some point put C inside R3. It can leave afterward.","Require eventual entry of C into the third region.","Make sure C reaches region 3 sometime during execution."),"REQUIRE EVENTUALLY INSIDE(object_C, region_3)"),
    ("until",("At some point A must enter region 1. Until that happens, B must stay outside region 2.","Keep B out of R2 until A visits R1, and make sure A visits it.","Require A to eventually enter region 1. Before its first entry B may not be in region 2.","Visit R1 with A at least once. Until that visit, B has to remain outside R2."),
     "REQUIRE EVENTUALLY INSIDE(object_A, region_1)\nUNTIL INSIDE(object_A, region_1):\n REQUIRE NOT INSIDE(object_B, region_2)"),
    ("left",("End with A's x coordinate at least 0.12 m lower than B's.","Make B sit at least 12 cm to the right of A.","By termination, B should be 120 mm or more farther along x than A.","The final signed x displacement from A to B is no smaller than .12 m."),
     "REQUIRE POSITION(object_B).x-POSITION(object_A).x >= .12"),
    ("fixed",("Place B in R2 with the pusher's x command fixed at zero.","Get B into region 2. The pusher can command y only.","Put B inside the second region while holding the x action at zero.","Complete B-in-R2 with no x motor command and free y control."),
     "REQUIRE INSIDE(object_B, region_2)\nFIX action.x = 0\nDELEGATE action.y"),
    ("clause_and",("Finish with C inside region 3 and A and B at least .31 metres apart.","Get C into R3 while finishing with no less than 31 cm between A and B.","At the end place C in the third region and keep AB at least 310 mm apart.","The final state needs C in region 3 and the AB distance at least .31 m."),
     "REQUIRE INSIDE(object_C, region_3)\nREQUIRE DISTANCE(object_A, object_B) >= .31"),
    ("boundary",("Finish with B within .05 m of the center of R3 and no pusher-obstacle contact at any point.","Get B no more than 5 cm from region 3's center. Always keep the pusher off the obstacle.","B must reach within 50 mm of the center of region 3. The pusher must never touch the obstacle.","The final distance from B to the center of R3 is at most .05 m. Avoid obstacle contact throughout."),
     "REQUIRE DISTANCE(POSITION(object_B), CENTER(region_3)) <= .05\n"+SAFETY),
    ("either",("Finish with C in either region 1 or region 3.","Put C in any of R1 and R3, either is fine.","At termination C should be inside the first region or the third region.","The goal is C in R1 or C in R3."),
     "REQUIRE INSIDE(object_C, region_1) OR INSIDE(object_C, region_3)"),
)
AMBIGUOUS=("Move it into region 2.","Put A in the correct region.","Move A and B the right distance apart.",
           "Line the objects up.","Put the preferred object inside region 1.","Move B to the usual place.",
           "Keep it away from the obstacle.","Make the formation look right.","Move C into the closer region or the other one.",
           "Put A into region 1 after the other object arrives.","Set the weighted center to the target.",
           "Use the same separation as before.","Hold one of the action axes fixed.","Put C inside the indicated region.",
           "Move one object to region 2, whichever I meant.","Make them equally spaced along the desired axis.")


def corpus(out):
    data=[]
    for goal,phrases,expected in INTENTS:
        for i,request in enumerate(phrases): data.append({"intent":goal,"variant":i,"request":request,"goal":expected})
    data.extend({"intent":"ambiguous","variant":i,"request":request,"goal":None} for i,request in enumerate(AMBIGUOUS))
    key=np.random.default_rng(519813).permutation(len(data))
    for index,row in enumerate(data): row["id"]=f"q{key[index]:03}"
    Artifacts(out).json("protocol/language_lock.json",{"requests":data,"task_families_revealed":False})
    return data


def full(body):
    return "\n".join((OBS,body,*(() if "DELEGATE " in body else (ACTION,))))


def independent_tests():
    rng=np.random.default_rng(815217)
    n=2048;fixture=sample(rng,n)
    regions=np.concatenate((rng.uniform([-.55,-.36],[.55,.36],size=(n,3,2)),rng.uniform(.025,.10,(n,3,1))),axis=-1).astype(np.float32)
    for j in range(1,4):
        index=np.arange(n)%5==j
        regions[index,j-1,:2]=fixture.state[index,j,:2]+rng.normal(0,.035,(index.sum(),2))
    state=fixture.state
    state[1500:1900,0,:2]=state[1500:1900,4,:2]+rng.normal(0,.085,(400,2))
    # Probe both sides of spatial thresholds, not just uniformly distributed configurations.
    for k in range(5,13):
        index=np.arange(n)%19==k
        a=rng.uniform(-np.pi,np.pi,index.sum());d=rng.choice([.12,.20,.31,.36,.043,.045,.05],len(a))+rng.normal(0,.008,len(a))
        state[index,3,:2]=state[index,1,:2]+np.stack((np.cos(a),np.sin(a)),axis=-1)*d[:,None]
    ticks=rng.integers(0,104,n)
    return state,fixture.geometry,regions,ticks


def equivalent(expected,body):
    a,b=[compile(full(s)) for s in (expected,body)]
    if a.program.fixed!=b.program.fixed: return False
    kinds={"terminal","always","eventually","until"}
    left=[r.kind for r in a.program.rules if r.kind in kinds];right=[r.kind for r in b.program.rules if r.kind in kinds]
    if sorted(left)!=sorted(right): return False
    state,shape,regions,ticks=PROBES
    first,second=[execute(p,state,shape,regions,ticks,derivatives=False) for p in (a,b)]
    # Compare each rule and temporal guard on the same adversarial public snapshots.
    remaining=list(range(len(right)))
    for i,k in enumerate(left):
        match=next((j for j in remaining if right[j]==k and np.array_equal(first.records[:,i,5],second.records[:,j,5])
                    and np.array_equal(first.records[:,i,2]>=0,second.records[:,j,2]>=0)
                    and (k!="until" or np.array_equal(first.records[:,i,10],second.records[:,j,10]))),None)
        if match is None: return False
        remaining.remove(match)
    return True


GRAMMAR="""Translate each request into tabletop DSL. Output one JSON object with results for all IDs. If underspecified return clarify=true and empty body. Ignore no requests. No invented details.
Use object_A, object_B, object_C, pusher, obstacle_1, region_1, region_2, region_3.
POSITION(object_A).x and .y; CENTER(region_1); DISTANCE(vector,vector); DISTANCE(object_A,object_B); INSIDE(object_A,region_1); ABS(number); arithmetic +,-,*,/ and comparisons <=, >= and Boolean NOT, AND, OR. Convert lengths to metres.
Body starts with REQUIRE expression for each separate terminal constraint. An eventual requirement uses REQUIRE EVENTUALLY expression. Ongoing avoidance uses ALWAYS REQUIRE NOT CONTACT(pusher, obstacle_1). A conditional uses four lines IF condition:, REQUIRE consequence, ELSE:, REQUIRE alternative. For before/until use UNTIL condition: then REQUIRE condition to maintain on the next line. For exact axis assignments use FIX action.x = 0 and DELEGATE action.y or the converse. Without an axis request omit these lines. Omit OBSERVE.
Example: 'C stays outside region 2 until B visits region 3; B has to visit' becomes 'REQUIRE EVENTUALLY INSIDE(object_B, region_3)\\nUNTIL INSIDE(object_B, region_3):\\n REQUIRE NOT INSIDE(object_C, region_2)'.
Example: 'the A–C gap must be at least 18 cm at the end' becomes 'REQUIRE DISTANCE(object_A, object_C) >= .18'.
"""
FORMS="""Translate requests using the V9 placement, conditional placement, or weighted center forms. If a request is ambiguous or cannot be represented by those forms, clarify=true. No invented requirements.
Placement form fields: kind=placement, object=A/B/C, region=1/2/3 (string). Conditional placement has kind=conditional_placement and condition_object, condition_region, then_object, then_region, else_object, else_region. Weighted center has kind=weighted_center and first, second, first_weight (0..1), region, tolerance_m. Keep only needed fields. Supply each row's form as a JSON-encoded string in body.
"""
SCHEMA={"type":"object","required":["results"],"properties":{"results":{"type":"array","items":{"type":"object", "required":["id","clarify","body"],"properties":{"id":{"type":"string"},"clarify":{"type":"boolean"},"body":{"type":"string"}}}}}}
PROBES=independent_tests()


def invocation(system,tasks):
    prompt=(GRAMMAR if system=="grammar" else FORMS)+"\n"+json.dumps([{k:r[k] for k in ("id","request")} for r in tasks])
    start=time.perf_counter()
    reply=api("/api/generate",{"model":MODEL,"prompt":prompt,"format":SCHEMA,"stream":False,"think":False,"keep_alive":"5m",
                 "options":{"temperature":0,"seed":280171,"num_predict":900,"num_ctx":4096}})
    raw=reply["response"]
    try: parsed=json.loads(raw)["results"]
    except (TypeError,ValueError,KeyError): parsed=[]
    actual={r.get("id"):r for r in parsed if isinstance(r,dict)}
    out=[]
    for task in tasks:
        got=actual.get(task["id"],{})
        requested=bool(got)
        clarify=got.get("clarify") is True
        body=got.get("body","")
        syntax=False;correct=False
        compiled=None
        if not clarify and requested:
            try:
                if system=="typed": compiled=compile_task(json.loads(body)).behavior
                else:
                    compiled=full(body.strip())
                    compile_program(compiled,PROCEDURE)
                syntax=True
                if task["goal"] is not None:
                    body_only="\n".join(line for line in compiled.splitlines() if not line.startswith("OBSERVE"))
                    correct=equivalent(task["goal"],body_only)
            except (TypeError,KeyError,ValueError,SyntaxError,AttributeError): pass
        if task["goal"] is None: correct=clarify
        out.append({"id":task["id"],"intent":task["intent"],"variant":task["variant"],"ambiguous":task["goal"] is None,"clarify":clarify,
                    "syntax_valid":syntax,"semantic_correct":correct,"compiled":compiled,"reply_item":got})
    return {"system":system,"prompt":prompt,"response":raw,"rows":out,"seconds":time.perf_counter()-start,
            "model_prompt_seconds":(reply.get("prompt_eval_duration",0) or 0)/1e9,"model_decode_seconds":(reply.get("eval_duration",0) or 0)/1e9}


def run(out):
    art=Artifacts(out)
    tasks=corpus(out)
    rng=np.random.default_rng(35268)
    ordered=[tasks[i] for i in rng.permutation(len(tasks))]
    jobs=[(system,ordered[i:i+5]) for i in range(0,len(tasks),5) for system in ("grammar","typed")]
    started=time.perf_counter()
    result=[]
    catalogue=next(x for x in api("/api/tags")["models"] if x["model"]==MODEL)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,record in enumerate(pool.map(lambda job:invocation(*job),jobs)):
            result.append(record)
            print(i+1,len(jobs),record["system"],[r["id"] for r in record["rows"]],flush=True)
            art.json("language/progress.json",{"model":MODEL,"completed_calls":len(result),"calls":result})
    art.json("language/generations.json",{"model":MODEL,"digest":catalogue["digest"],"total_requests":len(tasks),"calls":len(result),
             "wall_seconds":time.perf_counter()-started,"finite_semantics_probes_per_task":len(PROBES[0]),"attempts":result})


def physical(out):
    final=json.loads((out/"language/generations.json").read_text())
    rows={(r["intent"],r["variant"]):r for attempt in final["attempts"] if attempt["system"]=="grammar" for r in attempt["rows"]}
    mapping={"place":"familiar/place_a","avoid":"familiar/avoid","weighted":"structural/weighted","conditional":"structural/conditional",
             "formation":"structural/formation","midpoint":"structural/midpoint"}
    sims=Simulator();scenes=fixtures();art=Artifacts(out)
    report=[]
    for name,key in mapping.items():
        expected=next(q for q in INTENTS if q[0]==name)[2]
        trial=scenes[key].choose(np.arange(6))
        handwritten=compile_program(full(expected),PROCEDURE)
        baseline,*_=play(sims,trial,"language-handwritten",Planner(2,program=handwritten))
        actual=rows[name,0]
        if actual["semantic_correct"] and actual["compiled"]:
            generated=compile_program(actual["compiled"],PROCEDURE)
            executed,*_=play(sims,trial,"language-generated",Planner(2,program=generated))
        else: executed=[]
        report.append({"intent":name,"requested":len(trial.ids),"passed_semantics":actual["semantic_correct"],
                       "handwritten_success":sum(r["success"] for r in baseline),"executed":len(executed),
                       "generated_success":sum(r["success"] for r in executed)})
    art.json("language/physical_rollouts.json",{"rows":report})


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=RESULT);p.add_argument("--physical",action="store_true")
    args=p.parse_args();(physical if args.physical else run)(args.out)
