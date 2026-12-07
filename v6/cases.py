"""Locked, paired physical scenes for training, feasibility and evaluation."""
from dataclasses import dataclass, replace
import hashlib

import numpy as np

from v52.physics import sample
from .interface import compile

STEPS=104
SWITCH=52
FAMILIES=("place_a","place_b","place_c","dual","separate","relative","avoid","ordered")
NOVEL=("midpoint","weighted","formation","alignment","conditional")
SEEDS={"engineering":172603,"train":952003,"validation":2658003,"pilot":3890377,"test":7630773}
CORE=("familiar","strict_structural","structural_edit")
PRIMARY=("familiar","structural","numerical_edit","structural_edit","dependency_edit","axis_swap")
OBS="OBSERVE object_A, object_B, object_C, pusher, obstacle_1, time"
ACTION="DELEGATE pusher_action"
SAFETY="ALWAYS REQUIRE NOT CONTACT(pusher, obstacle_1)"
FORMS={
    "place_a":["REQUIRE INSIDE(object_A, region_1)"],
    "place_b":["REQUIRE INSIDE(object_B, region_2)"],
    "place_c":["REQUIRE INSIDE(object_C, region_3)"],
    "dual":["REQUIRE INSIDE(object_A, region_1)","REQUIRE INSIDE(object_B, region_2)"],
    "separate":["REQUIRE DISTANCE(object_A, object_B) >= .47"],
    "relative":["DEFINE d: POSITION(object_B) - POSITION(object_A)","REQUIRE d.x >= .18","REQUIRE ABS(d.y) <= .12"],
    "avoid":["REQUIRE INSIDE(object_A, region_1)",SAFETY],
    "ordered":["REQUIRE EVENTUALLY INSIDE(object_A, region_1)",
               "UNTIL INSIDE(object_A, region_1):","    REQUIRE NOT INSIDE(object_B, region_2)",
               "REQUIRE EVENTUALLY INSIDE(object_B, region_2)"],
    "midpoint":["DEFINE mid: (POSITION(object_A)+POSITION(object_B))/2",
                "REQUIRE DISTANCE(mid, CENTER(region_1)) <= .045"],
    "weighted":["DEFINE mid: .8*POSITION(object_A)+.2*POSITION(object_B)",
                "REQUIRE DISTANCE(mid, CENTER(region_1)) <= .045"],
    "formation":["DEFINE ab: DISTANCE(object_A, object_B)","DEFINE bc: DISTANCE(object_B, object_C)",
                 "REQUIRE ABS(ab-bc) <= .035","REQUIRE ab >= .20"],
    "alignment":["DEFINE error: ABS(POSITION(object_A).y-POSITION(object_B).y)",
                 "REQUIRE error <= .045","REQUIRE DISTANCE(object_A, object_B) >= .22"],
    "conditional":["IF INSIDE(object_A, region_1):","    REQUIRE INSIDE(object_B, region_2)",
                   "ELSE:","    REQUIRE INSIDE(object_A, region_1)"],
    "three_events":["REQUIRE EVENTUALLY INSIDE(object_A, region_1)",
                    "UNTIL INSIDE(object_A, region_1):","    REQUIRE NOT INSIDE(object_B, region_2)",
                    "REQUIRE EVENTUALLY INSIDE(object_B, region_2)",
                    "UNTIL INSIDE(object_B, region_2):","    REQUIRE NOT INSIDE(object_C, region_3)",
                    "REQUIRE EVENTUALLY INSIDE(object_C, region_3)"],
}


def source(name):
    return "\n".join([OBS,*FORMS[name],ACTION])


@dataclass
class Cases:
    name: str
    suite: str
    ids: np.ndarray
    state: np.ndarray
    geometry: np.ndarray
    hidden: np.ndarray
    regions: np.ndarray
    phases: tuple
    physics: str
    regions_after: object=None

    def choose(self,ix):
        return replace(self,ids=self.ids[ix],state=self.state[ix],geometry=self.geometry[ix],
                       hidden=self.hidden[ix],regions=self.regions[ix],
                       regions_after=None if self.regions_after is None else self.regions_after[ix])

    def phase(self,tick):
        cur=max(i for i,(t,_) in enumerate(self.phases) if t<=tick)
        regions=self.regions if cur==0 or self.regions_after is None else self.regions_after
        return cur,self.phases[cur][1],regions


def generate(split,family,n,suite="familiar",physics="familiar",repeat=0):
    pair_seed=SEEDS[split]+20000*repeat
    code=0 if family in FAMILIES or suite in ("equivalence","robustness") else (
        NOVEL.index(family)+11 if family in NOVEL else 31)
    rng=np.random.default_rng(pair_seed+1213*code)
    layout=np.array([[-.43,-.03],[-.23,-.18],[.03,.155],[.31,.075],[.30,-.33]],np.float32)
    layout=np.broadcast_to(layout,(n,5,2)).copy()+rng.uniform(-.031,.031,(n,5,2)).astype(np.float32)
    # Paired tasks within a cohort share physical states and every region.
    # Diverse horizontal transfer geometry is reflected/rotated, with axis
    # fixtures kept in their literal coordinate frame.
    deltas=np.array([[.21,.015],[-.115,.125],[-.17,.027]],np.float32)
    targets=layout[:,1:4]+deltas[None]+rng.uniform(-.022,.022,(n,3,2)).astype(np.float32)
    radius=np.broadcast_to([.043,.046,.046],(n,3)).copy().astype(np.float32)
    if suite=="robustness" and family=="extrapolate": targets[:,0,0]+= .13
    if family in ("midpoint","weighted"):
        coeff=.5 if family=="midpoint" else .8
        targets[:,0]=coeff*layout[:,1]+(1-coeff)*layout[:,2]+np.array([.105,-.045],np.float32)
    if family in ("formation","alignment"):
        layout[:,0]=[-.39,.035]+rng.uniform(-.023,.023,(n,2))
        if family=="alignment":
            layout[:,2]=[.13,.075]+rng.uniform(-.018,.018,(n,2))
            layout[:,3]=[.32,.285]+rng.uniform(-.02,.02,(n,2))
    if suite=="axis_swap":
        layout[:]=[[-.25,-.435],[-.25,-.225],[-.045,-.155],[.30,.21],[.36,-.33]]
        layout[:,:,0]+=rng.uniform(-.023,.023,(n,1)); layout[:,:,1]+=rng.uniform(-.019,.019,(n,1))
        targets[:,0]=layout[:,1]+[0.,.205]
        targets[:,1]=layout[:,2]+[.19,0.]
        radius[:,:2]=.053
    if suite not in ("axis_swap",) and family not in ("relative","alignment"):
        angle=rng.uniform(-1.03,1.03,n)
        flip=rng.choice([-1.,1.],n)
        c,s=np.cos(angle),np.sin(angle)
        rotation=np.stack((c,-s,s,c),-1).reshape(n,2,2)
        for x in (layout,targets):
            x[:,:,0]*=flip[:,None]
            x[:]=np.einsum("bij,bkj->bki",rotation,x)
    scene=sample(rng,n,mode=physics,layout=layout)
    if suite=="axis_swap":
        scene.geometry[:,1:3,1]=0
        scene.geometry[:,1:3,0]=.046
    reg=np.concatenate((targets,radius[:,:,None]),axis=-1)
    src=source(family if family in FORMS else "place_a")
    after=None
    shift=None
    if suite=="training_edit":
        src=source("place_a")
        after=source("place_b")
    elif suite=="numerical_edit":
        src=source("place_a")
        after=src
        shift=reg.copy()
        extend=reg[:,0,:2]-layout[:,1]
        shift[:,0,:2]+=extend*.56
    elif suite=="structural_edit":
        src=source("midpoint")
        after=source("weighted")
        # Keep the same scene and the same target when only weights change.
    elif suite=="dependency_edit":
        src=source("avoid")
        after=source("place_b")+"\n"+SAFETY
    elif suite=="axis_swap":
        src=source("place_a").replace(ACTION,"FIX action.x = 0\nDELEGATE action.y")
        if family=="feasible":
            after=source("place_b").replace(ACTION,"FIX action.y = 0\nDELEGATE action.x")
        else:
            after=source("place_b").replace(ACTION,"FIX action.x = 0\nDELEGATE action.y")
    elif suite=="preference_edit":
        src=source("place_a")+"\nPREFER MINIMIZE(NORM(VELOCITY(pusher)))"
        after=source("place_a")+"\nPREFER MINIMIZE(DISTANCE(POSITION(pusher), CENTER(region_3)))"
    if suite=="equivalence":
        src=source("midpoint")
        if family=="rewrite": src=src.replace("(POSITION(object_A)+POSITION(object_B))/2",
                                             ".5*POSITION(object_A)+.5*POSITION(object_B)")
        if family=="rename": src=src.replace("mid","geometric_meanpoint")
        if family=="unused": src=src.replace("REQUIRE","DEFINE unused: ORIENTATION(object_C)\nREQUIRE",1)
        if family=="inline": src=src.replace("DEFINE mid: (POSITION(object_A)+POSITION(object_B))/2","").replace(
            "DISTANCE(mid,","DISTANCE((POSITION(object_A)+POSITION(object_B))/2,")
        if family=="reorder":
            src=src+"\n"+SAFETY
            src=src.replace(ACTION+"\n"+SAFETY,SAFETY+"\n"+ACTION)
        src=src if SAFETY in src else src+"\n"+SAFETY
        coeff=.5
        reg[:,0,:2]=coeff*layout[:,1]+(1-coeff)*layout[:,2]+np.array([.105,-.045],np.float32)
    phases=((0,src),) if after is None else ((0,src),(SWITCH,after))
    for _,line in phases: compile(line)
    return Cases(family,suite,np.arange(n,dtype=np.int64)+pair_seed+1213*code,scene.state,scene.geometry,
                 scene.hidden,reg,phases,physics,shift)


def evaluation(split,n):
    groups=[generate(split,k,n,"familiar") for k in FAMILIES]
    groups.extend(generate(split,k,n,"structural") for k in NOVEL)
    groups.extend(generate(split,k,n,v) for k,v in (
        ("place_a","numerical_edit"),("midpoint","structural_edit"),("place_a","dependency_edit"),
        ("feasible","axis_swap"),("infeasible","axis_swap"),("place_a","preference_edit")))
    groups.extend(generate(split,"place_a",n,"robustness",physics=mode)
                  for mode in ("unfamiliar","disturbance","noise","motor_noise"))
    groups.append(generate(split,"extrapolate",n,"robustness"))
    groups.append(generate(split,"three_events",n,"novel_temporal"))
    groups.extend(generate(split,kind,n,"equivalence")
                  for kind in ("original","rewrite","rename","unused","inline","reorder"))
    return groups


def scene_hash(case,i):
    return hashlib.sha256(np.ascontiguousarray(case.state[i]).tobytes()+
                          np.ascontiguousarray(case.geometry[i]).tobytes()+
                          np.ascontiguousarray(case.hidden[i]).tobytes()).hexdigest()[:20]
