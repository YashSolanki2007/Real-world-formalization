"""Isolate equation effects with a frozen authored program and select recorded failures."""

import argparse
from pathlib import Path

from v28.plant import Case,Motor
from v28.study import roll,roll_group,split_program,read,write


def run(root):
    motor=Motor(root/"motors.npz")
    cases={x["id"]:x for x in read(root/"core-cases.json") if x["system"]=="block"}
    data=read(root/"core-score-block.json")["rows"]
    selected={r["id"]:r for r in data if r["method"]=="F"}
    swapped=[]
    for key,row in selected.items():
        case=Case(**cases[key])
        code=row["generated_program"] if row["executed"] else None
        current=split_program(code,case,"F")
        stale=split_program(code,case,"K")
        a,_=roll(case,motor,"F",current,None,80)
        b,_=roll(case,motor,"K",stale,None,80)
        swapped.append(dict(id=key,seed=case.seed,shift=case.shift,program=code,updated=a["tracking_mae"],
                            stale=b["tracking_mae"],first_changed=abs(a["first"]["first_command"][0]-b["first"]["first_command"][0])>.05,
                            current_first=a["first"]["first_command"],stale_first=b["first"]["first_command"]))
    write(root/"same-program-physics-swap.json",dict(rows=swapped,motor_hash=motor.hash))
    controls={r["id"]:r for r in data if r["method"]=="J"}
    chosen=max(controls,key=lambda k:controls[k]["tracking_mae"]-selected[k]["tracking_mae"])
    first=read(root/"core-3B-first.json")["answers"]
    post=read(root/"core-3B-post.json")["answers"]
    reviews=read(root/"core-3B-reviews.json")
    out,traces=roll_group([cases[chosen]],motor,first,post,reviews,("F","P","J"),80,trace=True)
    write(root/"recorded-failure.json",dict(angle=cases[chosen]["physics"]["angle"],rows=out,traces=traces))
    assert Motor(root/"motors.npz").hash==motor.hash


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    run(p.parse_args().root)
