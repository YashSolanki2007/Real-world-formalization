"""Bounded local pretrained Qwen generation and independent program validation."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
from urllib.request import Request, urlopen

import numpy as np

from v5.artifacts import Artifacts
from v6.cases import evaluation, source
from v6.interface import execute
from .interpreter import Machine, OP, OP_ID
from .language import DEFAULT, decode
from .model import RESULT


MODEL="qwen3:8b"
OLLAMA="http://127.0.0.1:11434"
REPAIRS=2
SCENES=6
TASKS=(
    ("familiar","place_a","Move object A inside region 1."),
    ("familiar","avoid","Move object A inside region 1. The pusher must avoid contact with obstacle_1 throughout."),
    ("familiar","separate","Move objects A and B until their centers are at least 0.47 metres apart."),
    ("numerical_edit","place_a","Move object A inside region 1, including when region 1 moves at runtime. Read the region from current observations."),
    ("structural","midpoint","Bring the midpoint of the center positions of objects A and B within 0.045 metres of the center of region 1."),
    ("structural","weighted","Bring the weighted center of objects A and B within 0.045 metres of the center of region 1. A contributes 80 percent and B 20 percent."),
    ("structural","formation","Make the distance between A and B within 0.035 metres of the distance between B and C. Keep the distance between A and B at least 0.20 metres."),
    ("structural","alignment","Make the y coordinates of A and B differ by at most 0.045 metres, while keeping their centers at least 0.22 metres apart."),
    ("structural","conditional","If A is inside region 1, require B to be inside region 2. Otherwise require A to be inside region 1. Reevaluate the condition continuously."),
)
GRAMMAR="""Return one complete executable tabletop program and no prose. Output a behavior section,
a line containing PROCEDURE, then an executable procedure ending in STOP. Indentation is optional in PROCEDURE.
Public observations: positions, velocities, orientations, known body shapes, named regions, time. No hidden dynamics or future states.
Behavior section: use OBSERVE object_A, object_B, object_C, pusher, obstacle_1, time.
DEFINE name: expression (one line); REQUIRE boolean; REQUIRE EVENTUALLY boolean;
ALWAYS REQUIRE boolean; UNTIL condition: followed by REQUIRE boolean;
IF condition: followed by REQUIRE, ELSE:, REQUIRE for a conditional goal;
PREFER MINIMIZE(scalar); DELEGATE pusher_action (or FIX action.x = 0 and DELEGATE action.y when requested).
Entity IDs are object_A, object_B, object_C, pusher and obstacle_1. Regions are region_1, region_2, region_3.
POSITION(entity) is a 2-vector with .x and .y; CENTER(region) is a 2-vector. Also available: DISTANCE(vector, vector),
NORM(vector), DOT(vector, vector), INSIDE(entity, region), CONTACT(entity, entity), ABS(scalar), + - * /, <= >=, NOT AND OR.
PROCEDURE allows these exact, case-sensitive forms, each on its own line:
WHILE PREDICATE LIMIT n (1..24), body, END; IF PREDICATE, then body, optional ELSE and else body, END; SEQ, body, END.
Predicates are ACTIVE, SATISFIED, HAS_TARGET, FAILED, ALIGNED, TOUCHING, TRUE.
LET corrections = LOCAL_CORRECTIONS() computes generic bounded positional corrections from current mandatory errors and gradients.
LET target = SELECT(corrections) binds a movable body using those corrections, distance and axis geometry.
APPROACH(target, DIRECTION) TIMEOUT n; CONTACT(target, DIRECTION) TIMEOUT n;
PUSH(target, DISPLACEMENT) TIMEOUT n; REPOSITION(target, DIRECTION) TIMEOUT n; WAIT(PREDICATE) TIMEOUT n (1..40).
APPROACH seeks the back-side contact corridor, CONTACT seeks near surface alignment, PUSH seeks measured progress,
REPOSITION releases an ineffective approach, WAIT observes until its condition. Expired or failed physical operations set FAILED.
Physical instructions accept a bound object, or the literal movable object ID, and the named dynamic vector argument shown above.
STOP is terminal. You can compose and reuse the same generic bounded strategy across mathematical goals.
The procedure does not express motor commands. Always preserve each user-required goal and constraint.
"""
EXAMPLES=(("put object B inside region 2","place_b"), ("make B at least 0.18 m right of A with a y difference at most 0.12 m","relative"))


def api(endpoint,payload=None):
    data=json.dumps(payload).encode() if payload is not None else None
    request=Request(OLLAMA+endpoint,data=data,headers={"Content-Type":"application/json"})
    with urlopen(request,timeout=240) as response: return json.load(response)


def prompt(description,feedback=None):
    examples="\n\n".join(f"Training-family task: {request}\n{source(name)}\nPROCEDURE\n{DEFAULT}" for request,name in EXAMPLES)
    text=f"{GRAMMAR}\n{examples}\n\nNew task: {description}\nReturn the complete program."
    if feedback is not None:
        msg,bad=feedback
        text+=f"\nPrevious program:\n{bad}\nValidation feedback: {msg}\nRepair the program and return it in full."
    return text


def fixtures():
    available={(c.suite,c.name):c for c in evaluation("test",24) if c.physics=="familiar"}
    return {f"{suite}/{family}":available[suite,family] for suite,family,_ in TASKS}


def compare_rules(expect,actual,tag,kindset):
    indices=lambda program: [rule.kind for rule in program.goal.program.rules if rule.kind in ("terminal","always","eventually","until","prefer")]
    left,right=indices(expect),indices(actual)
    def cost(snapshot,row):
        return snapshot.records[:,row,2],snapshot.records[:,row,5],snapshot.records[:,row,10]
    a,b=tag
    unmatched=[i for i,k in enumerate(right) if k in kindset]
    for i,k in enumerate(left):
        if k not in kindset: continue
        matched=next((j for j in unmatched if right[j]==k and all(np.allclose(x,y,atol=3e-5,rtol=5e-5)
                     for x,y in zip(cost(a,i),cost(b,j)))),None)
        if matched is None: return False
        unmatched.remove(matched)
    return not unmatched


def verify(raw,c):
    record={"compiler_valid":False,"mandatory_valid":False,"objective_correct":False,
            "procedure_live":False,"executable":False}
    try: proposed=decode(raw)
    except (ValueError,SyntaxError,TypeError,KeyError,RecursionError) as error:
        return {**record,"feedback":f"Compiler rejected the program. {error}"}
    record["compiler_valid"]=True
    from .language import compile_program
    phases=[compile_program(source) for _,source in c.phases]
    audit_seed=np.random.default_rng(50323)
    live=0; legal=True; objectives=True; probes=0
    for phase,(start,_) in enumerate(c.phases):
        _,_,regions=c.phase(start)
        state=np.tile(c.state,(9,1,1))
        state[len(c.ids):,:,:2]=audit_seed.uniform([-.62,-.46],[.62,.46],state[len(c.ids):,:,:2].shape)
        regions=np.tile(regions,(9,1,1))
        geometry=np.tile(c.geometry,(9,1,1))
        # Positive and near-boundary cases prevent always-false formulations from passing.
        for i in (1,2,3): state[i*24:(i+1)*24,i,:2]=regions[i*24:(i+1)*24,i-1,:2]
        expected=phases[phase]
        a=execute(expected.goal,state,geometry,regions,start)
        b=execute(proposed.goal,state,geometry,regions,start)
        legal &= expected.goal.program.fixed==proposed.goal.program.fixed
        legal &= compare_rules(expected,proposed,(a,b),{"always","until"})
        objectives &= compare_rules(expected,proposed,(a,b),{"terminal","eventually","prefer"})
        machine=Machine(proposed,len(state))
        issued,_=machine.step(state,geometry,regions,start,meaning=b)
        live+=int(np.count_nonzero(np.isin(issued[:,OP],[OP_ID[x] for x in ("APPROACH","CONTACT","PUSH","REPOSITION")])) )
        probes+=len(state)
    record.update(mandatory_valid=bool(legal),objective_correct=bool(objectives),procedure_live=live>0,probe_states=probes,
                  initial_physical_instructions=live)
    if not legal: feedback="The program changes a required safety constraint or fixed command. Preserve the requested mandatory constraints."
    elif not objectives: feedback="The goal disagrees with the task on independent mathematical probes. Check entities, arithmetic, threshold and rule type."
    elif not live: feedback="The procedure did not issue a physical instruction on any unsatisfied probe. Include a reachable manipulation sequence."
    else: feedback="Validated"
    return {**record,"executable":feedback=="Validated","feedback":feedback}


def run(out):
    art=Artifacts(out)
    catalogue=api("/api/tags")["models"]
    selected=next(x for x in catalogue if x["name"]==MODEL)
    info=api("/api/show",{"model":MODEL})
    count=info.get("model_info",{}).get("general.parameter_count")
    bench=fixtures()
    records=[]
    for suite,family,description in TASKS:
        identifier=f"{suite}/{family}"
        history=[]
        record={"id":identifier,"suite":suite,"family":family,"description":description,"attempts":history}
        records.append(record)
        feedback=None
        for attempt in range(REPAIRS+1):
            entered=prompt(description,feedback)
            start=time.perf_counter()
            response=api("/api/generate",{"model":MODEL,"prompt":entered,"stream":False,"think":False,
                "keep_alive":"3m","options":{"temperature":0,"seed":280113,"num_predict":700,"num_ctx":4096}})
            elapsed=time.perf_counter()-start
            raw=response["response"]
            validation=verify(raw,bench[identifier])
            history.append({"attempt":attempt,"prompt":entered,"prompt_sha256":hashlib.sha256(entered.encode()).hexdigest(),
                            "raw_program":raw,"validation":validation,"wall_seconds":elapsed,
                            **{k:response.get(k) for k in ("total_duration","load_duration","prompt_eval_count",
                               "prompt_eval_duration","eval_count","eval_duration","done_reason")}})
            art.json("qwen/generation_progress.json",{"model":MODEL,"records":records})
            print(f"Qwen {identifier} attempt={attempt} {validation['feedback']} ({elapsed:.2f}s)",flush=True)
            if validation["executable"]:
                program=decode(raw)
                suffix=f"programs/qwen/{suite}-{family}.blueprint"
                art.data(suffix,(program.behavior+"\nPROCEDURE\n"+program.procedure+"\n").encode())
                record["file"]=suffix
                break
            feedback=(validation["feedback"],raw)
    calls=[row for r in records for row in r["attempts"]]
    active=next((x for x in api("/api/ps")["models"] if x["name"]==MODEL),{})
    device_line=subprocess.run(["ollama","ps"],capture_output=True,text=True,check=True).stdout
    art.json("qwen/generation_records.json",{"model":MODEL,"digest":selected["digest"],"details":selected["details"],
        "parameter_count":count,"backend":"local Ollama quantized Qwen3 causal generation",
        "runtime_device":{k:active.get(k) for k in ("size","size_vram","context_length")},"runtime_ps":device_line,
        "repair_budget_per_task":REPAIRS,"scene_count_per_description":SCENES,"descriptions":len(records),
        "language_model_calls":len(calls),"repairs":len(calls)-len(records),"max_generated_tokens_per_call":700,
        "initial_compiler_valid":sum(r["attempts"][0]["validation"]["compiler_valid"] for r in records),
        "initial_executable":sum(r["attempts"][0]["validation"]["executable"] for r in records),
        "eventual_compiler_valid":sum(any(a["validation"]["compiler_valid"] for a in r["attempts"]) for r in records),
        "eventual_executable":sum("file" in r for r in records),"generation_wall_seconds":sum(row["wall_seconds"] for row in calls),
        "model_prompt_and_decode_seconds":sum((row["prompt_eval_duration"] or 0)+(row["eval_duration"] or 0) for row in calls)/1e9,
        "records":records})


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--out",type=Path,default=RESULT)
    run(p.parse_args().out)
