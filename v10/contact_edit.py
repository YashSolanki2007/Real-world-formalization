"""Frozen structural interruption test initialized near a valid pushing contact."""
from dataclasses import replace

import numpy as np

from v5.artifacts import Artifacts
from v52.physics import Simulator
from v6.rollout import play
from v8.interpreter import OP,OP_ID
from v9.control import Controller
from .fixtures import KINDS,RESULT,scenes
from .planner import Planner


class AtEdit:
    """Use identical V9 execution before the edit in both arms."""
    def __init__(self,after):
        self.before=Controller(teacher=True)
        self.after=after
        self.active=self.before

    def start_phase(self,tick):
        self.active=self.before if tick==0 else self.after
        self.active.start_phase(tick)

    def __call__(self,*args): return self.active(*args)


def run():
    engine=Simulator();records=[]
    for kind in KINDS[1:]:
        c=scenes("locked",kind,28,edit=True)
        initial=replace(c,phases=(c.phases[0],))
        reference=Controller(teacher=True)
        _,_,data=play(engine,initial,"warmup",reference)
        pushing=np.stack(reference.trace,axis=1)[...,OP]==OP_ID["PUSH"]
        touching=data["contact"][...,:3].any(axis=-1)
        ready=(pushing&touching)[:,7:36]
        index=np.flatnonzero(ready.any(axis=1))[:8]
        for j in index:
            tick=int(np.flatnonzero(ready[j])[0])+8
            case=replace(c.choose(np.array([j])),phases=(c.phases[0],(tick,c.phases[1][1])))
            for label,after in (("v9",Controller(teacher=True)),("two",Planner(2))):
                policy=AtEdit(after)
                (r,),_,trace=play(engine,case,label,policy)
                assert policy.before.trace[-1][0,OP]==OP_ID["PUSH"] and trace["contact"][0,tick-1,:3].any()
                records.append({"controller":label,"family":kind,"scene":r["scene"],"episode":r["id"],"edit_tick":tick,
                                "in_push_when_edited":True,"native_contact_when_edited":True,"post_edit_success":r["post_edit_success"]})
    assert len(records)==48
    Artifacts(RESULT).json("evaluation/contact_interruptions.json",{"rows":records,
        "edit_schedule":"first baseline pushing contact after 8 and before 37 ticks, identical reference warmup in both arms",
        "metric":"edited-phase success; the interrupted original motion need not finish first"})


if __name__=="__main__": run()
