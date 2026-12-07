"""Actual synchronized simulator recordings with the active V8 instruction."""
import json
import time

import numpy as np
from PIL import Image,ImageDraw

from v6.interface import compile,execute
from v6.media import BG,BLUE,BODY,FG,H,SMALL,W,frame,render
from .interpreter import AGE,ALIGN,DX,DY,ERROR,FAILED,GAP,OBJECT,OP,PC,TIMEOUT,TX,TY
from .language import OPERATIONS


HEIGHT=670


def annotate(document):
    z=np.asarray(document["states"],np.float32)
    g=np.array(document["geometry"],np.float32)
    objective=[]
    for index,phase in enumerate(document["phases"]):
        start=phase["start"]
        stop=document["phases"][index+1]["start"] if index+1<len(document["phases"]) else len(z)
        regions=np.asarray(phase["regions"],np.float32)
        n=stop-start
        result=execute(compile(phase["source"]),z[start:stop],np.repeat(g[None],n,axis=0),
                       np.repeat(regions[None],n,axis=0),np.arange(start,stop),derivatives=False)
        objective.extend(result.records[:,0,:3].tolist())
    return {**document,"objective":objective}


def draw(document,tick,title):
    img=Image.new("RGB",(W,HEIGHT),BG)
    img.paste(frame(document,tick,title),(0,0))
    painter=ImageDraw.Draw(img)
    instruction=document["instructions"][min(tick,len(document["instructions"])-1)]
    op=OPERATIONS[int(instruction[OP])]
    body=("—","A","B","C")[int(instruction[OBJECT])]
    value,threshold,margin=document["objective"][tick]
    painter.text((15,H-1),f"{op}   object {body}   pc {int(instruction[PC])}   elapsed {int(instruction[AGE])}/{int(instruction[TIMEOUT])}",
                 fill=BLUE,font=BODY)
    painter.text((15,H+26),f"direction ({instruction[DX]:+.2f}, {instruction[DY]:+.2f})   "
                 f"correction ({instruction[TX]:+.3f}, {instruction[TY]:+.3f}) m",fill=FG,font=SMALL)
    painter.text((15,H+48),f"objective {value:+.3f}   threshold {threshold:+.3f}   signed margin {margin:+.3f}",
                 fill=FG,font=SMALL)
    painter.text((15,H+70),f"gap {instruction[GAP]:+.3f} m   approach alignment {instruction[ALIGN]:+.2f}   "
                 f"max violation {instruction[ERROR]:.3f}   failed {int(instruction[FAILED])}",fill=FG,font=SMALL)
    return img


def videos(out,neural,classical,generated):
    start=time.perf_counter()
    familiar="familiar/place_a/familiar"
    structure="structural/midpoint/familiar"
    edit="structural_edit/midpoint/familiar"
    models=(("verified-procedure",[(neural["clips"][familiar],"V8 verified · neural motor")]),
            ("frozen-midpoint-to-weighted-edit",[(neural["clips"][edit],"V8 verified · neural motor"),
                                                (classical["clips"][edit],"V8 verified · classical motor")]),
            ("neural-versus-matched-classical",[(neural["clips"][structure],"V8 verified · neural motor"),
                                               (classical["clips"][structure],"V8 verified · classical motor")]))
    valid=generated["clips"]
    if valid:
        show=next((key for key in ("structural/weighted","structural/midpoint","familiar/place_a") if key in valid),next(iter(valid)))
        models+=(("qwen-generated-procedure",[(valid[show],"Qwen-generated · same V8 neural motor")]),)
    result={}
    for label,items in models:
        ids={trial["row"]["id"] for trial,_ in items}
        assert len(ids)==1
        path=out/"media"/label
        details=render([(annotate(d),title) for d,title in items],path,painter=draw,height=HEIGHT)
        result[label]={**details,"episode_id":ids.pop(),"mp4":f"media/{label}.mp4","gif":f"media/{label}.gif"}
    (out/"media/manifest.json").write_text(json.dumps(result,indent=2)+"\n")
    return result,time.perf_counter()-start
