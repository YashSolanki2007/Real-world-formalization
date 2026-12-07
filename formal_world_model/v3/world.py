"""V2 physics with two public bins and stable visible object markers."""
from dataclasses import replace

import numpy as np

from ..environment import Action, CONTAINER, EMPTY, Layout, layout_from_seed
from ..strategy import COLORS as BASE_COLORS, task
from ..v2_environment import UncertainWorld, guard
from ..v2_protocol import COLLIDE_FLAG, DAMAGE_FLAG, FRAGILE_FLAG, PICK, Program as V2Program, REGION_FLAG
from .language import BINS, COLORS, Visible, abstract_feasible, done

BAD_DELIVERY=64
PROHIBITED=128
PHYSICS_PROGRAM=V2Program(task(BASE_COLORS[0]),no_damage=False)


class World:
    def __init__(self, seed, noise, program, held=False, independent=False, observation=None):
        guard()
        rng=np.random.default_rng(seed)
        self.program=program
        for _ in range(80):
            layout=layout_from_seed(int(rng.integers(2**62)),size=8)
            dist=layout.distance(layout.home,True)
            required=(layout.init.agent,*layout.init.items)
            candidates=[i for i,t in enumerate(layout.terrain) if t==EMPTY and i not in required
                        and 3<=dist[i]<10000]
            if not candidates or any(dist[p]==10000 for p in required):
                continue
            home2=int(rng.choice(candidates))
            terrain=list(layout.terrain)
            terrain[home2]=CONTAINER
            layout=Layout(8,tuple(terrain),layout.colors,layout.init,layout.home)
            self.bins=(layout.home,home2)
            self.sim=UncertainWorld(layout,int(rng.integers(2**62)),noise,held_out=held,
                                    independent_movement=independent)
            self.origin=layout.init.items
            self.markers=tuple(1+i for i in range(len(self.origin)))
            self.dest={}
            self.delivered=[]
            self.fails=0
            self.violation=0
            if abstract_feasible(program,self.observe()) and (observation is None or abstract_feasible(observation,self.observe())):
                return
        raise RuntimeError("Could not construct abstract-feasible connected layout")

    def observe(self):
        public=self.sim.observable()
        state=self.sim.state
        details=tuple((ident,(-2-self.dest[i] if i in self.dest else p),self.sim._layout.colors[i],
                       self.sim._fragile[i]) for i,(ident,p) in enumerate(zip(self.markers,state.positions)))
        counts=[0]*6
        for i,bin_id in self.dest.items():
            counts[bin_id*3+self.sim._layout.colors[i]]+=1
        held=0 if state.carrying<0 else self.markers[state.carrying]
        return Visible(public.terrain,public.surface,public.objects,details,public.agent,held,self.bins,
                       tuple(counts),public.flags | self.violation,tuple(self.delivered))

    def step(self,action,u):
        guard()
        before=self.sim.state
        dest= self.bins.index(before.agent) if before.agent in self.bins else None
        layout=self.sim._layout
        if dest is not None and action==Action.DROP:
            layout.home=self.bins[dest]
        _,event=self.sim.step(action,PHYSICS_PROGRAM,uniform=u)
        layout.home=self.bins[0]
        after=self.sim.state
        if after.carrying>=0 and after.carrying!=before.carrying:
            color=layout.colors[after.carrying]
            if "NO_"+COLORS[color] in self.program.rules:
                self.violation|=PROHIBITED
        if dest is not None and action==Action.DROP and before.carrying>=0 and after.carrying<0:
            pos=after.positions[before.carrying]
            if pos==-2:
                idx=before.carrying
                self.dest[idx]=dest
                color=layout.colors[idx]
                task_id=len(self.delivered)
                self.delivered.append((color,dest))
                schedule=self.program.tasks
                if task_id>=len(schedule) or (color,dest)!=(COLORS.index(schedule[task_id][0]),BINS.index(schedule[task_id][2])):
                    self.violation|=BAD_DELIVERY
        if action==Action.PICK and before.carrying<0 and before.agent in before.positions and after.carrying<0:
            self.fails+=1
        return self.observe(),event

    def teacher(self, c, rng, oracle=False):
        guard()
        if c.op==0: return int(Action.STAY)
        state=self.sim.state
        layout=self.sim._layout
        target=c.target
        if target>=64: return int(Action.STAY)
        if state.agent==target:
            return int(Action.PICK if c.op in (1,2) else Action.DROP)
        restricted="NO_RESTRICTED" in self.program.rules
        dist=layout.distance(target,restricted)
        if dist[state.agent]>=10000:
            dist=layout.distance(target,False)
        current=dist[state.agent]
        val=[]
        for i,neighbor in enumerate(layout.neighbors[state.agent]):
            if not oracle:
                val.append(-10001 if neighbor<0 else -dist[neighbor])
            else:
                score=0
                for mode,p in enumerate(self.sim.movement_distribution()):
                    pos,flags=self.sim.movement(state,i,mode)
                    penalty=8*bool(flags&COLLIDE_FLAG)+8*bool(flags&REGION_FLAG and restricted)
                    score+=p*(np.clip(current-dist[pos],-20,20)-penalty)
                val.append(score)
        best=np.flatnonzero(np.asarray(val)==max(val))
        return int(rng.choice(best))


def violations(observation,program):
    mask=BAD_DELIVERY|PROHIBITED
    mask|=COLLIDE_FLAG if "NO_COLLISION" in program.rules else 0
    mask|=REGION_FLAG if "NO_RESTRICTED" in program.rules else 0
    mask|=DAMAGE_FLAG if "NO_DAMAGE" in program.rules else 0
    mask|=FRAGILE_FLAG if "NO_FRAGILE" in program.rules else 0
    return bool(observation.flags&mask)


def actual_metrics(observation,program):
    goal=done(observation,program)
    invalid=violations(observation,program)
    return bool(goal and not invalid),bool(goal),invalid
