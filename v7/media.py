"""Render matched actual rollouts with the observation-derived physical annotations."""
import json
import time

import numpy as np
from PIL import Image, ImageDraw

from v52.physics import Simulator
from v6.cases import evaluation
from v6.evaluate import load as old_load
from v6.interface import compile, execute
from v6.media import BG, BLUE, BODY, FG, H, SMALL, W, frame, render
from v6.model import Frozen as OldFrozen
from v6.rollout import play
from .diagnose import CHANNEL, SCALING
from .formal import PHASES, PROC_FIELDS, compile_library, physical_inputs
from .model import Frozen, load


HEIGHT = 704
LABELS = {"scaled_D":"V6.1 compiled · 487,394", "I":"V7 environmental · 491,354",
          "J":"V7 + procedures · 491,354", "contact":"Contact-aware classical"}


def annotate(doc, controller):
    state=np.asarray(doc["states"],np.float32)
    geo=np.asarray(doc["geometry"],np.float32)
    annotations=[]
    for index,p in enumerate(doc["phases"]):
        start=p["start"]
        stop=doc["phases"][index+1]["start"] if index+1<len(doc["phases"]) else len(state)
        ticks=np.arange(start,stop)
        h=np.stack((state[np.maximum(0,ticks-1)], state[ticks]),axis=1)
        geometry=np.repeat(geo[None],len(ticks),axis=0)
        regions=np.repeat(np.asarray(p["regions"],np.float32)[None],len(ticks),axis=0)
        g=execute(compile(p["source"]),h[:,-1],geometry,regions,ticks)
        env,proc=physical_inputs(h,geometry,g.records,g.jacobians,ticks-start,controller=="J",compile_library())
        required=g.records[...,7].astype(bool) & g.mask[None]
        binding=env[...,CHANNEL["direction_valid"]][...,0].astype(bool)
        relevant=required & binding.any(-1)
        active=relevant & (g.records[...,3]>0)
        rule=np.where(active.any(1),active.argmax(1),relevant.argmax(1))
        for i,row in enumerate(rule):
            annotations.append((row,env[i,row],proc[i,row] if proc is not None else None))
    return {**doc,"physical_overlay":annotations,"controller_kind":controller}


def physical_frame(trial,tick,title):
    canvas=Image.new("RGB",(W,HEIGHT),BG)
    canvas.paste(frame(trial,tick,title),(0,0))
    d=ImageDraw.Draw(canvas)
    rule,env,proc=trial["physical_overlay"][tick]
    native=trial["contact"][min(len(trial["contact"])-1,max(0,tick-1))]
    label="offline geometry overlay" if trial["controller_kind"] in ("scaled_D","contact") else "evaluated model inputs"
    d.text((15,H-2),f"Requirement {rule+1}  ·  {label}",fill=BLUE,font=BODY)
    d.text((15,H+22),"Obj  Gap (m)  Behind  Along (m/s)   Contact estimate / native",fill=FG,font=SMALL)
    for j,symbol in enumerate("ABC"):
        def field(key): return env[j,CHANNEL[key]][0]
        validity=bool(field("direction_valid"))
        behind=f"{field('approach_alignment'):+.2f}" if validity else "  —  "
        along=f"{field('velocity_alignment'):+.2f}" if validity else "  —  "
        row=f" {symbol}   {field('surface_gap'):+.3f}    {behind}     {along}       {int(field('near_contact'))} / {native[j]}"
        d.text((15,H+44+21*j),row,fill=FG,font=SMALL)
        if proc is not None:
            phase=next((p for p in PHASES if proc[j,PROC_FIELDS.index(p)]),"—")
            d.text((431,H+44+21*j),f"{phase}  ready={int(proc[j,1])}",fill=BLUE,font=SMALL)
    d.text((15,H+124),"Native contact is shown for diagnosis. The controller reads geometry.",fill="#a8c9d9",font=SMALL)
    return canvas


def render_comparisons(out, pack):
    start=time.perf_counter()
    records={k:pack[k][0 if k=="contact" else 1741]["traces"] for k in ("scaled_D","I","J","contact")}
    # One matched weighted-position replay per model adds an approach-focused clip.
    fixture=next(c for c in evaluation("test",24) if c.suite=="structural" and c.name=="weighted").choose(np.array([0]))
    sim=Simulator()
    for key in ("scaled_D","I","J"):
        if key=="scaled_D":
            model,*_=old_load(SCALING/"checkpoints/D-s1741-w132.pt")
            policy=OldFrozen(model)
        else:
            model,*_=load(out/"checkpoints"/f"{key}-s1741-w132.pt")
            policy=Frozen(model)
        _,clips,_=play(sim,fixture,key,policy,capture=(0,))
        records[key]["weighted-diagnostic"]=clips[0]
    specifications=(
        ("v61-versus-environmental","structural/midpoint/familiar/normal",("scaled_D","I")),
        ("environmental-versus-procedural","axis_swap/feasible/familiar/normal",("I","J")),
        ("frozen-midpoint-to-weighted-edit","structural_edit/midpoint/familiar/normal",("I","J","contact")),
        ("approach-and-contact","weighted-diagnostic",("scaled_D","I","J")),
    )
    saved={}
    for name,fixture,controllers in specifications:
        examples=[(annotate(records[k][fixture],k),LABELS[k]) for k in controllers]
        ids={doc["row"]["id"] for doc,_ in examples}
        assert len(ids)==1
        path=out/"media"/name
        details=render(examples,path,painter=physical_frame,height=HEIGHT)
        saved[name]={**details,"episode_id":ids.pop(),"fixture":fixture,"controllers":controllers,
                     "mp4":f"media/{name}.mp4","gif":f"media/{name}.gif"}
    (out/"media/manifest.json").write_text(json.dumps(saved,indent=2)+"\n")
    return saved,time.perf_counter()-start
