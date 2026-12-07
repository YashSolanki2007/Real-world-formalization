"""Locked V5 fixtures plus feasible, observation-defined mathematical edits."""
from dataclasses import replace

import numpy as np

from v5.physics import MAX_FORCE, bank, finite_root, num, ticket
from .graph import compile_graph

PRIMARY=("v5_topology","novel_static","novel_mid_episode")
NEW=("weighted","subtract","energy","balance","branch","dot")
FORMULAS={
    "weighted":lambda x,y:(x+.5*y,f"velocity.x + .5*velocity.y",.13),
    "subtract":lambda x,y:(.75*x-.25*y,f".75*velocity.x - .25*velocity.y",.13),
    "energy":lambda x,y:(x*x+y*y,f"velocity.x*velocity.x + velocity.y*velocity.y",.16),
    "balance":lambda x,y:(.0,f"max(0, abs(velocity.x - velocity.y)-.1)",0.),
    "branch":lambda x,y:(x+.18*y if y>=0 else x-.3*y,
                           f"(velocity.x + .18*velocity.y) if velocity.y >= 0 else (velocity.x - .3*velocity.y)",.13),
    "dot":lambda x,y:(.61*x+.29*y,f"dot(velocity, vec(.61,.29))",.13),
}


def source(expression,goal,other,tol=.13,axis=-1,force=.0,variable="objective",prefix=""):
    fields=["OBSERVE position, velocity, time"]
    if prefix: fields.extend(prefix.splitlines())
    fields.extend((f"LET {variable} = {expression}",f"REQUIRE TRACK({variable}, {num(goal)}, {num(tol)})"))
    if other is not None: fields.append(f"REQUIRE TRACK(velocity.y, {num(other)}, .13)")
    if axis<0: fields.append("PREDICT force.x, force.y")
    else:
        fields.extend((f"FIX force.{'xy'[axis]} = {num(force)}",f"PREDICT force.{'yx'[axis]}"))
    return "\n".join(fields)


def scene(index,sub,suite):
    identifier=8170000+sub*10000+index
    rng=np.random.default_rng(identifier)
    t=ticket(rng,0,"new","base",identifier)
    phys=(*t.physical[:6],0.,0.)
    t=replace(t,physical=phys,observable="hidden",suite=suite,edits=(),fixed_axis=-1,fixed=0.,
              preference=0,terms=(),objective_values=(),tol=(),goal=(0.,0.))
    return t,rng


def novel(count):
    rows=[]
    for j,name in enumerate(NEW):
        for i in range(count):
            raw,rng=scene(i,j,"novel_static")
            x,y=rng.uniform(.36,1.42),rng.uniform(-.85,.85)
            if name=="balance": x=y
            target,expr,tol=FORMULAS[name](x,y)
            rows.append(replace(raw,source=source(expr,target,y,tol),goal=(x,y),variant=name))
    return rows


def edits(count):
    output=[]
    for i in range(count):
        raw,rng=scene(i,31,"novel_mid_episode")
        y=rng.uniform(.45,1.05)
        target=rng.uniform(.8,1.35)
        original=source("velocity.x + velocity.y",target,y)
        before=replace(raw,source=original,goal=(target-y,y),variant="cross_axis_reweighting")
        after=replace(before,source=source("velocity.x - .5*velocity.y",target,y),goal=(target+.5*y,y))
        output.append(replace(before,edits=((60,after),)))
    return output


def switches(count):
    output=[]
    for i in range(count):
        raw,rng=scene(i,32,"axis_swap")
        obs=raw.physical
        value=float(rng.uniform(.25,.56))
        target=float(rng.uniform(.62,1.07))
        hold=[]
        for j in range(2):
            ref=float(finite_root(np.asarray(value+obs[4+j]),obs[1],obs[2],obs[3]))
            goal=[ref,ref]
            goal[1-j]=target-ref
            hold.append(replace(raw,source=source("velocity.x + velocity.y",target,None,axis=j,force=value),
                                variant="fix_x_to_y" if i%2==0 else "fix_y_to_x",
                                goal=tuple(goal),fixed_axis=j,fixed=value))
        before,after=hold[::1 if i%2==0 else -1]
        assert compile_graph(before.source).signature!=compile_graph(after.source).signature
        output.append(replace(before,edits=((60,after),)))
    return output


def equivalence(count):
    out=[]
    for i in range(count):
        t,rng=scene(i,33,"novel_equivalence")
        x,y=rng.uniform(-1.,1.,2)
        mean=(x+y)/2
        variants={
            "baseline":source(".5*(velocity.x+velocity.y)",mean,y),
            "rewrite":source("(velocity.x+velocity.y)/2",mean,y),
            "rename":source(".5*(velocity.x+velocity.y)",mean,y,variable="renamed_value"),
            "unused":source(".5*(velocity.x+velocity.y)",mean,y,prefix="LET unrelated = square(position.x)"),
            "inline":source("combine(velocity.x,velocity.y)",mean,y,prefix="DEFINE combine(a,b): (a+b)/2"),
            "reorder":source(".5*(velocity.x+velocity.y)",mean,y),
        }
        s=variants["reorder"].splitlines()
        s[-3],s[-2]=s[-2],s[-3]
        variants["reorder"]="\n".join(s)
        out.extend(replace(t,source=text,goal=(x,y),variant=name) for name,text in variants.items())
    return out


def suites(n):
    original,_=bank("test",n)
    groups={
        "familiar":[t for t in original if t.suite in ("T1",)],
        "v5_topology":[t for t in original if t.suite in ("T3","T4","T7")],
        "numerical":[t for t in original if t.suite in ("T2","T9")],
        "v5_fixed":[t for t in original if t.suite=="T5"],
        "v5_equivalence":[t for t in original if t.suite=="T6"],
        "robustness":[t for t in original if t.suite=="T8"],
        "resistance":[t for t in original if t.suite=="T10"],
        "novel_static":novel(n),
        "novel_mid_episode":edits(n),
        "axis_swap":switches(n),
        "novel_equivalence":equivalence(n),
    }
    return groups
