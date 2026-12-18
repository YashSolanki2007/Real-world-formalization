"""Render actual block simulation traces with physical and correction overlays."""

import argparse
from pathlib import Path

from imageio_ffmpeg import count_frames_and_secs,write_frames
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from v28.study import read

WIDTH=460
HEIGHT=380
TITLE=ImageFont.load_default(size=19)
FONT=ImageFont.load_default(size=14)
SMALL=ImageFont.load_default(size=12)
PALETTE=("#447a91","#a47351","#237d74","#7b537f")


def snapshot(row):
    physics=row.get("physics",{})
    return (row.get("grade",physics.get("grade_force",0.)),
            row.get("friction",physics.get("friction_force",0.)),
            row.get("drag",physics.get("drag_force",0.)),
            row.get("err",row.get("error",0.)))


def linewrap(text,columns=57):
    text=text or "Original motor command"
    rows=[]
    while len(text)>columns:
        split=text.rfind(" ",0,columns)
        if split<=0:
            split=columns
        rows.append(text[:split])
        text=text[split:].strip()
    return [*rows,text]


def image_panel(canvas,left,row,label,color,range_min,range_span,goal,angle,phase=""):
    draw=ImageDraw.Draw(canvas)
    top=45
    draw.rectangle((left,0,left+WIDTH-2,HEIGHT),fill="#edf3f3")
    draw.rectangle((left,0,left+WIDTH-2,44),fill=color)
    draw.text((left+12,10),label,fill="white",font=TITLE)
    width=WIDTH-38
    def pos(m):
        a=(m-range_min)/range_span
        return left+20+a*width,top+136-(a-.5)*150*np.sin(angle)
    x0,y0=pos(range_min)
    x1,y1=pos(range_min+range_span)
    draw.line((x0,y0,x1,y1),fill="#405d61",width=4)
    for point in np.linspace(range_min,range_min+range_span,9):
        x,y=pos(point)
        draw.line((x,y,x,y+9),fill="#405d61",width=2)
    x,y=pos(row["q"][0])
    box=np.array([[-22,-5],[22,-5],[22,-35],[-22,-35]],dtype=float)
    screen_angle=np.arctan2(150*np.sin(angle),width)
    rotate=np.array([[np.cos(screen_angle),-np.sin(screen_angle)],[np.sin(screen_angle),np.cos(screen_angle)]])
    display=box@rotate+np.array([x,y])
    draw.polygon([tuple(w) for w in display],fill=color,outline="#16353f",width=2)
    direction=np.sign(row["u"][0])
    far=float(np.clip(x+direction*min(85,10+4*abs(row["u"][0])),left+8,left+WIDTH-10))
    draw.line((x,y-55,far,y-55),fill="#b85b35",width=3)
    draw.polygon([(far,y-55),(far-direction*7,y-60),(far-direction*7,y-50)],fill="#b85b35")
    grade,friction,drag,error=snapshot(row)
    text=[f"t {row['t']:.2f} s   Plane {angle*180/np.pi:+.1f}°   {phase}",
          f"Target {goal:+.2f}    Actual {row['v'][0]:+.2f}    Predicted {row['predicted'][0]:+.2f} m/s",
          f"Tracking error {error:.2f} m/s",
          f"Motor {row['original'][0]:+.2f} N   Applied {row['u'][0]:+.2f} N",
          f"Modeled loads [N]  gravity {grade:+.2f}  friction {friction:+.2f}  drag {drag:+.2f}",
          f"Blueprint {row.get('modeled',row.get('status','complete'))}"]
    if row.get("waiting"):
        text[-1]+="  ·  waiting for generated program"
    for i,line in enumerate(text):
        draw.text((left+12,205+i*19),line,font=FONT,fill="#132b39")
    proposal=row.get("program")
    if proposal and not row.get("program_active",True):
        proposal="Preserved motor · Proposed "+proposal
    for i,line in enumerate(linewrap(proposal)[:3]):
        draw.text((left+12,322+i*15),line,fill="#184e5a",font=SMALL)


def video(out,title,panels,angle_fn,phases=None):
    width=WIDTH*len(panels)
    size=(width,HEIGHT+38)
    points=[r["q"][0] for _,trace in panels for r in trace if r]
    lo,hi=min(points),max(points)
    span=max(1.,hi-lo+.7)
    start=lo-.35
    writer=write_frames(str(out),size,fps=20,macro_block_size=2,ffmpeg_log_level="error")
    writer.send(None)
    length=max(len(trace) for _,trace in panels)
    try:
        for at in range(0,length,2):
            canvas=Image.new("RGB",size,"#153344")
            for i,(label,data) in enumerate(panels):
                row=data[min(at,len(data)-1)]
                phase=phases(at) if phases is not None else ""
                image_panel(canvas,i*WIDTH,row,label,PALETTE[i],start,span,row["goal"],angle_fn(i,row),phase)
            ImageDraw.Draw(canvas).text((13,HEIGHT+8),title,font=TITLE,fill="white")
            if at==min(100,length-1)//2*2:
                canvas.save(out.with_suffix(".jpg"),quality=91)
            writer.send(canvas.tobytes())
    finally:
        writer.close()
    print(out,count_frames_and_secs(str(out)),flush=True)


def live(root):
    allrows=read(root/"live-scores.json")["rows"]
    matching=[x for x in allrows if x["second"]["F"]["frames"]]
    item=max(matching,key=lambda r:r["first"]["A"]["tracking_mae"]+r["second"]["A"]["tracking_mae"]
                 -r["first"]["F"]["tracking_mae"]-r["second"]["F"]["tracking_mae"])
    panels=[]
    for m,label in (("A","Frozen motor"),("K","Stale blueprint"),("F","Updated executable blueprint")):
        seq=[*item["nominal"]["frames"],*item["first"][m]["frames"],*item["second"][m]["frames"]]
        for row in seq:
            row["goal"]=item["second"][m]["goal"][0]
        panels.append((label,seq))
    p=lambda i: "Nominal" if i<28 else "Incline transition" if i<148 else "Matched restart · Added friction, drag and mass"
    video(root/"transitions.mp4","V28 · Recorded velocities and forces through two physical changes",panels,
          lambda _,row:row["true_angle"],p)


def bad(root):
    source=read(root/"recorded-failure.json")
    traces=source["traces"]
    panels=[]
    for m,label in (("F","Complete updated physics"),("P","One effect omitted"),("J","Wrong equations")):
        run=next(r for r in traces if r["method"]==m)
        seq=run["rows"]
        for row in seq:
            row["goal"]=run["goal"][0]
        panels.append((label,seq))
    video(root/"incorrect-physics.mp4","V28 · Same initial state and plant, different executable blueprints",
          panels,lambda _,row:source["angle"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--failures",action="store_true")
    args=p.parse_args()
    (bad if args.failures else live)(args.root)
