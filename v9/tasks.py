"""Typed task requests, trusted safety envelope and a bounded Qwen probe."""
from dataclasses import dataclass
import json
import time

from v5.artifacts import Artifacts
from v6.cases import ACTION,OBS,SAFETY
from v8.language import compile_program
from v8.qwen import MODEL,TASKS,api,fixtures,verify
from .control import PROCEDURE,RESULT


BODIES={"A":"object_A","B":"object_B","C":"object_C"}
REGIONS={"1":"region_1","2":"region_2","3":"region_3"}
KINDS=("placement","conditional_placement","weighted_center")


@dataclass(frozen=True)
class Constraints:
    obstacle_avoidance: bool=False
    fixed_axis: str=None

    def lines(self):
        if self.fixed_axis not in (None,"x","y"): raise ValueError("Invalid fixed axis")
        action=[ACTION] if self.fixed_axis is None else [f"FIX action.{self.fixed_axis} = 0",
                f"DELEGATE action.{'y' if self.fixed_axis=='x' else 'x'}"]
        return ([SAFETY] if self.obstacle_avoidance else [])+action


OBJECT_SPEC={"type":"string","enum":["A","B","C"]}
REGION_SPEC={"type":"string","enum":["1","2","3"]}
PLACEMENT={"object":OBJECT_SPEC,"region":REGION_SPEC}
PROPERTIES={
    "placement":PLACEMENT,
    "conditional_placement":{f"{branch}_{key}":value for branch in ("condition","then","else") for key,value in PLACEMENT.items()},
    "weighted_center":{"first":OBJECT_SPEC,"second":OBJECT_SPEC,"region":REGION_SPEC,
                       "first_weight":{"type":"number","minimum":0,"maximum":1},
                       "tolerance_m":{"type":"number","minimum":.001,"maximum":.7}},
}
SCHEMA={"oneOf":[{"type":"object","additionalProperties":False,"required":["kind",*properties],
                  "properties":{"kind":{"type":"string","enum":[kind]},**properties}} for kind,properties in PROPERTIES.items()]}


def compile_task(request,constraints=Constraints()):
    if type(request) is not dict or request.get("kind") not in KINDS: raise ValueError("Unknown task kind")
    kind=request["kind"]
    fields=PROPERTIES[kind]
    if set(request)!={"kind",*fields}: raise ValueError("Task does not match the allowed fields")
    for label,rule in fields.items():
        value=request[label]
        if "enum" in rule:
            if type(value) is not str or value not in rule["enum"]: raise ValueError(f"Invalid {label}")
        elif type(value) not in (float,int) or not rule["minimum"]<=value<=rule["maximum"]:
            raise ValueError(f"Invalid {label}")
    def place(prefix=""):
        body=BODIES[request[prefix+"object"]]
        region=REGIONS[request[prefix+"region"]]
        return f"INSIDE({body}, {region})"
    if kind=="placement": goals=["REQUIRE "+place()]
    elif kind=="conditional_placement":
        goals=[f"IF {place('condition_')}:",f"    REQUIRE {place('then_')}","ELSE:",f"    REQUIRE {place('else_')}"]
    else:
        if request["first"]==request["second"]: raise ValueError("Weighted center requires distinct bodies")
        weight=request["first_weight"]
        a,b=(BODIES[request[k]] for k in ("first","second"))
        region=REGIONS[request["region"]]
        goals=[f"DEFINE weighted: {weight:.9g}*POSITION({a})+{1-weight:.9g}*POSITION({b})",
               f"REQUIRE DISTANCE(weighted, CENTER({region})) <= {request['tolerance_m']:.9g}"]
    return compile_program("\n".join((OBS,*goals,*constraints.lines())),PROCEDURE)


def language_test(out=RESULT):
    probes={"familiar/avoid":("placement",Constraints(obstacle_avoidance=True)),
            "structural/conditional":("conditional_placement",Constraints()),
            "structural/weighted":("weighted_center",Constraints())}
    oracle=fixtures()
    art=Artifacts(out)
    file=out/"language/typed_generation.json"
    records=json.loads(file.read_text())["records"] if file.is_file() else []
    for suite,family,task in TASKS:
        key=f"{suite}/{family}"
        if key not in probes: continue
        if any(r["task"]==key and (r["executable"] or "trusted_kind" in r) for r in records): continue
        kind,constraints=probes[key]
        schema=next(item for item in SCHEMA["oneOf"] if item["properties"]["kind"]["enum"]==[kind])
        # The task entry point chooses the supported task family. The LLM fills its fields.
        helpers={"placement":"Extract the object being placed and the target region.",
                 "conditional_placement":"Put the condition clause, the consequent clause, and the otherwise clause in their own fields. Extract each clause independently, even when some objects repeat.",
                 "weighted_center":"Record both objects, the first one's fractional contribution, the radius in metres, and the target region."}
        request=f"Fill the {kind} task form. {helpers[kind]} Use region IDs as strings. Safety constraints are separately supplied by the caller.\nTask: {task}"
        start=time.perf_counter()
        reply=api("/api/generate",{"model":MODEL,"prompt":request,"format":schema,"think":False,"stream":False,
                    "keep_alive":"2m","options":{"temperature":0,"seed":280113,"num_predict":280,"num_ctx":4096}})
        row={"task":key,"trusted_kind":kind,"prompt":request,"raw":reply["response"],"seconds":time.perf_counter()-start,"executable":False}
        try:
            fields=json.loads(reply["response"])
            if fields.get("kind")!=kind: raise ValueError("Model changed the requested task type")
            program=compile_task(fields,constraints)
            blueprint=program.behavior+"\nPROCEDURE\n"+program.procedure
            row.update(verify(blueprint,oracle[key]))
            if row["executable"]:
                row["file"]=f"language/{suite}-{family}.blueprint"
                art.data(row["file"],blueprint.encode())
        except (TypeError,ValueError) as e: row["feedback"]=str(e)
        records.append(row)
        art.json("language/typed_generation.json",{"model":MODEL,"calls":len(records),"schema":SCHEMA,"records":records})
        print(key,row["executable"],row["raw"],flush=True)


if __name__=="__main__": language_test()
