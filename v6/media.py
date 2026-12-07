"""Side-by-side recordings of realized contact simulation with runtime formal overlays."""
import argparse
import json
from pathlib import Path
import subprocess
import textwrap

import imageio_ffmpeg
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from v52.physics import ARENA

from .data import RESULT

W,H=600,540
BG="#162534"; TABLE="#1b3344"; BORDER="#355567"; FG="#edf6f7"
BLUE="#7ecbf5"; COLORS=("#82c8ee","#ffc580","#9cdf9e","#dc9cec","#708c9d")
CANDIDATES=("/System/Library/Fonts/Menlo.ttc","/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
FONT=next((p for p in CANDIDATES if Path(p).is_file()),None)
F=lambda px:ImageFont.truetype(FONT,px) if FONT else ImageFont.load_default()
LARGE=F(17); SMALL=F(12); BODY=F(14)
REGION_COLORS=("#d4a272","#8dc476","#be8fd1")


def frame(doc,tick,title):
    pm=next(x for x in reversed(doc["phases"]) if x["start"]<=tick)
    state=doc["states"][tick]
    geom=doc["geometry"]
    rec=doc["records"][tick]
    act=doc["action"][min(tick,len(doc["action"])-1)]
    img=Image.new("RGB",(W,H),BG); d=ImageDraw.Draw(img)
    d.text((15,12),title,font=LARGE,fill=FG)
    d.text((15,35),f"t={doc['dt']*tick:5.2f} s   {doc['row']['suite'].replace('_',' ')}   {doc['row']['physics']}",
           font=SMALL,fill="#a8c9d9")
    x0,y0=90,60
    scale=270.
    xmin,ymin=-ARENA
    def pixel(point):
        return (x0+scale*(point[0]-xmin),y0+scale*(ARENA[1]-point[1]))
    def circle(point,r,**kwargs):
        x,y=pixel(point); rad=r*scale
        d.ellipse((x-rad,y-rad,x+rad,y+rad),**kwargs)
    x1,y1=pixel((ARENA[0],-ARENA[1]))
    d.rounded_rectangle((x0,y0,x1,y1),10,fill=TABLE,outline=BORDER,width=2)
    for i in range(1,7):
        x=x0+i*(x1-x0)/7
        d.line((x,y0+2,x,y1-2),fill="#294657",width=1)
    for i in range(1,6):
        y=y0+i*(y1-y0)/6
        d.line((x0+2,y,x1-2,y),fill="#294657",width=1)
    for i,(x,y,radius) in enumerate(pm["regions"]):
        circle((x,y),radius,outline=REGION_COLORS[i],width=2)
        dx,dy=pixel((x,y))
        d.text((dx+radius*scale+3,dy-5),str(i+1),font=SMALL,fill=REGION_COLORS[i])
    for i in range(5):
        p=np.asarray(state[i][:2]); a=state[i][4]
        radius,span=geom[i]
        direction=np.array([np.cos(a),np.sin(a)])
        if i==4: circle(p,radius,fill="#627989",outline="#adc0ca",width=2)
        else:
            past=[pixel(x[i][:2]) for x in doc["states"][max(0,tick-21):tick+1]]
            if len(past)>1: d.line(past,fill=COLORS[i],width=1)
            if span:
                d.line((pixel(p-span*direction),pixel(p+span*direction)),fill=COLORS[i],width=int(2*scale*radius))
            for c in (-1,1): circle(p+c*span*direction,radius,fill=COLORS[i])
            if i:
                d.line((pixel(p),pixel(p+.9*(radius+span)*direction)),fill="#233b4c",width=2)
        lx,ly=pixel(p)
        d.text((lx-4,ly-6),("P","A","B","C","O")[i],font=SMALL,fill="#162635")
    p=np.asarray(state[0][:2])
    d.line((pixel(p),pixel(p+.11*np.asarray(act))),fill="#f1f6f4",width=3)
    src=[s.strip() for s in pm["source"].splitlines() if not s.startswith(("OBSERVE","UNKNOWN"))]
    d.text((15,355),("EDIT ACTIVE" if pm["start"] else "ACTIVE BLUEPRINT")+"  ·  "+f"pusher {act[0]:+.2f}, {act[1]:+.2f}",
           font=BODY,fill="#f6c37c" if pm["start"] else BLUE)
    printed=[x for y in src for x in textwrap.wrap(y,width=79)]
    for i,text in enumerate(printed[:5]): d.text((15,378+i*14),text,font=SMALL,fill=FG)
    first=rec[0]
    marker="satisfied" if first[4] else "violated"
    d.text((15,460),f"requirement {first[0]:.3f} m   target {first[1]:.3f}   violation {first[3]:.3f}   {marker}",
           font=SMALL,fill="#acdfa3" if first[4] else "#ffaea4")
    if "jac" in doc and doc["jac"]:
        g=doc["jac"][tick][0]
        d.text((15,481),f"margin sensitivity   A ({g[1][0]:+.2f},{g[1][1]:+.2f})    B ({g[2][0]:+.2f},{g[2][1]:+.2f})",
               font=SMALL,fill="#bbd4e1")
    end="PASS" if doc["row"]["success"] else "FAIL"
    d.text((15,504),f"Frozen closed loop · final episode {end}",font=SMALL,
           fill="#b7eeb2" if end=="PASS" else "#ffaea4")
    return img


def render(items,base,painter=frame,height=H):
    base.parent.mkdir(exist_ok=True,parents=True)
    n=min(len(t["states"]) for t,_ in items)
    width=W*len(items)
    images=[]
    for step in range(1,n,2):
        canvas=Image.new("RGB",(width,height),BG)
        for j,(trial,title) in enumerate(items): canvas.paste(painter(trial,step,title),(j*W,0))
        images.append(canvas)
    gif=base.with_suffix(".gif"); mp4=base.with_suffix(".mp4")
    images[0].save(gif,save_all=True,append_images=images[1:],duration=160,loop=0)
    with subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),"-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
        "-s",f"{width}x{height}","-r","6.25","-i","pipe:0","-c:v","libx264","-threads","2","-pix_fmt","yuv420p",
        "-movflags","+faststart",str(mp4)],stdin=subprocess.PIPE) as p:
        for im in images:p.stdin.write(im.tobytes())
        p.stdin.close()
        if p.wait():raise RuntimeError(str(mp4))
    return {"frames":len(images),"actual_physical_simulator":True,"seconds":len(images)*.16}


def load_primary(out):
    got={}
    for p in sorted((out/"evaluation").glob("full-*.json")):
        raw=json.loads(p.read_text())
        if raw["config"]["seed"] not in (1741,0):continue
        got[raw["config"]["architecture"]]=raw
    return got

def comparisons(out):
    records=load_primary(out)
    test="structural/midpoint/familiar"
    first="familiar/place_a/familiar/normal"
    edit="structural_edit/midpoint/familiar/normal"
    prefix=test+"/normal"
    axis="axis_swap/feasible/familiar/normal"
    cases=[
        ("numerical-versus-compiled","A",prefix,"D",prefix),
        ("final-values-versus-sensitivities","C",prefix,"D",prefix),
        ("raw-graph-versus-compiled","B",prefix,"D",prefix),
        ("complete-traces-versus-compiled","E",prefix,"D",prefix),
        ("correct-versus-corrupted","D",prefix,"D",test+"/incorrect"),
        ("frozen-structural-edit","D","unmodified","D",edit),
        ("familiar-versus-unfamiliar","D",first,"D","robustness/place_a/unfamiliar/normal"),
        ("neural-versus-classical","D",prefix,"contact",prefix),
        ("initial-versus-refined","F",test+"/initial","F",prefix),
        ("fixed-versus-dynamic-delegation","D","unchanged_delegation","D",axis),
    ]
    saved={}
    for label,left,a,right,b in cases:
        if left not in records or right not in records:continue
        if a not in records[left]["traces"] or b not in records[right]["traces"]:continue
        pair=[]
        for k,j in ((left,a),(right,b)):
            trial=records[k]
            cfg=trial["config"]
            detail=f"{k} · {cfg['parameters']:,} parameters" if cfg["parameters"] else k
            detail+=f" · step {trial['step']:,}" if trial.get("step") is not None else ""
            pair.append((trial["traces"][j],detail))
        spot=out/"media"/label
        saved[label]={**render(pair,spot),"gif":str(spot.with_suffix(".gif").relative_to(out)),
                      "mp4":str(spot.with_suffix(".mp4").relative_to(out))}
    for a in ("D","F","contact","expert"):
        if a in records and "recovery_actual" in records[a]["traces"]:
            roll=records[a]["traces"]["recovery_actual"]
            spot=out/"media"/"recovery-example"
            saved["recovery-example"]={**render([(roll,f"{a} · Measured recovery")],spot),
                  "gif":str(spot.with_suffix(".gif").relative_to(out)),"mp4":str(spot.with_suffix(".mp4").relative_to(out))}
            break
    (out/"media"/"manifest.json").write_text(json.dumps(saved,indent=2)+"\n")
    print(f"Rendered {len(saved)} closed-loop synchronized comparisons.",flush=True)


def progress(out,stop=None):
    import time
    import torch
    from .cases import generate
    from .evaluate import load
    from .rollout import play
    from .model import Frozen
    from v52.physics import Simulator
    torch.set_num_threads(2)
    sim=Simulator()
    while True:
        for file in sorted((out/"training_progress").glob("*/*.pt")):
            if file.with_suffix(".mp4").exists(): continue
            model,config,step,_=load(file)
            case=generate("pilot","place_a",1)
            _,saved,_=play(sim,case,"progress",Frozen(model),capture=(0,))
            render([(saved[0],f"{config['id']} · {config['parameters']:,} parameters · step {step}")],file.with_suffix(""))
            print(f"Rendered {file.parent.name}/{file.stem}",flush=True)
        if stop is None or stop.exists():break
        time.sleep(4)


def main():
    p=argparse.ArgumentParser();p.add_argument("out",default=RESULT,type=Path,nargs="?")
    p.add_argument("--progress",action="store_true")
    p.add_argument("--until",type=Path)
    a=p.parse_args()
    if a.progress:progress(a.out,a.until)
    else:comparisons(a.out)
if __name__=="__main__":main()
