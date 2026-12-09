"""Bounded object-space search above the unchanged V9 motor."""
from dataclasses import dataclass
import time

import numpy as np

from v52.physics import ARENA
from v6.interface import Temporal,execute
from v7.formal import dot,geometry_fields,length,normalize
from v8.interpreter import Machine,OP,OP_ID,local_context
from v9.control import Controller


WIDTH=4
OPTIONS=6


@dataclass
class Candidate:
    body: np.ndarray
    displacement: np.ndarray
    next_state: np.ndarray
    cost: np.ndarray
    terminal: np.ndarray
    safe: np.ndarray
    margins: np.ndarray


def predictions(spec,state,geometry,regions,ticks,meaning,history=None,response=None,guard=False):
    n=len(state)
    context=local_context(state,geometry,meaning)
    objects=np.tile(np.repeat(np.arange(3),2),(n,1))
    step=np.tile([.052,.103],3)[None,:]
    shortest=length(context.correction)*.72
    # The small option follows the V9 correction whenever it is already short.
    step=np.minimum(step,np.repeat(np.maximum(.022,shortest),2,axis=1))
    displacement=np.repeat(context.direction,2,axis=1)*step[...,None]
    body=objects.ravel(); delta=displacement.reshape(-1,2)
    flat=np.repeat(state,OPTIONS,axis=0); shape=np.repeat(geometry,OPTIONS,axis=0)
    row=np.arange(len(body)); obj=body+1
    axis=normalize(delta)[0]
    center=flat[row,obj,:2]
    initial=flat[:,0,:2]
    radius,span=shape[row,obj].T
    angles=flat[row,obj,4]
    orientation=np.stack((np.cos(angles),np.sin(angles)),axis=-1)
    support=radius+span*np.abs(dot(orientation,axis))
    pusher=shape[:,0,0]
    start=center-axis*(support+pusher+.006)[:,None]
    stop=start+delta
    world=flat.copy()
    world[:,1:4,2:]=0
    world[:,0,2:]=0
    world[row,obj,:2]+=delta
    world[:,0,:2]=stop
    proximity=length(initial-start)
    probability=np.ones(len(row),np.float32)
    uncertainty=np.zeros(len(row),np.float32)
    if response is not None:
        public,previous=(np.repeat(x,OPTIONS,axis=0) for x in history)
        effect,probability,uncertainty=response.predict(public,previous,shape,obj,delta)
        nominal_delta=world[:,1:4,:2]-flat[:,1:4,:2]
        # Start from the geometric estimate far from contact, where the skill probe has limited data.
        mix=np.clip((.30-proximity)/.25,0,1)
        world[:,1:4,:2]=flat[:,1:4,:2]+nominal_delta*(1-mix[:,None,None])+effect*mix[:,None,None]
        probability=1-(1-probability)*mix
        uncertainty*=mix
    goal=execute(spec,world,shape,np.repeat(regions,OPTIONS,axis=0),np.repeat(ticks+8,OPTIONS),
                 meaning.temporal.repeat(OPTIONS),derivatives=False)
    active=context.active[:,None]
    legal=(context.rank[:,objects[0]]>=0)&active
    extent=radius[:,None]+span[:,None]*np.abs(orientation)
    within=((np.abs(world[row,obj,:2])+extent<ARENA+.001).all(-1)&(np.abs(start)+pusher[:,None]<ARENA+.002).all(-1))
    safe=legal.ravel() & within & ~goal.safety
    if guard:
        obstacle=flat[:,4,:2]
        vector=stop-start
        t=np.clip(dot(obstacle-start,vector)/np.maximum(dot(vector,vector),1e-8),0,1)
        closest=start+t[:,None]*vector
        safe&=length(obstacle-closest)>pusher+shape[:,4,0]+.008
    terminal=goal.terminal_cost.reshape(n,OPTIONS)
    current=meaning.records[...,3]
    resulting=goal.records[...,3].reshape(n,OPTIONS,-1)
    regress=np.maximum(resulting-current[:,None,:],0).sum(-1)
    trajectory_cost=(.033*proximity+.016*length(delta)+.07*(1-probability)+.33*uncertainty).reshape(n,OPTIONS)
    score=terminal+.16*regress+trajectory_cost
    return Candidate(objects,displacement,world.reshape(n,OPTIONS,5,6),score,terminal,safe.reshape(n,OPTIONS),resulting)


def refresh(context,state,shape,direction,correction,rows,bodies):
    context.direction[rows,bodies]=direction
    context.correction[rows,bodies]=correction
    gap,normal,valid,relative,*_=geometry_fields(state[rows],shape[rows])
    i=np.arange(len(rows))
    side=normalize(relative[i,bodies])[0]
    alignment=-dot(side,direction)
    offset=relative[i,bodies]
    lateral=np.abs(offset[:,0]*direction[:,1]-offset[:,1]*direction[:,0])
    shoulder=(alignment>.91)&(lateral<.045)&(gap[i,bodies]<.095)
    context.alignment[rows,bodies]=alignment
    context.shoulder[rows,bodies]=shoulder
    context.touch[rows,bodies]=shoulder&(gap[i,bodies]<=.028)&valid[i,bodies]&(dot(normal[i,bodies],direction)>.55)


def impossible_terminal_regions(program,regions):
    """Exact certificate for simultaneous placement of one body in disjoint disks."""
    requirements={}
    nodes=program.goal.program.nodes
    for rule in program.goal.program.rules:
        root=nodes[rule.node]
        if rule.kind=="terminal" and root.op=="inside":
            target,region=(nodes[j].identity for j in root.args)
            requirements.setdefault(target,set()).add(region)
    impossible=np.zeros(len(regions),bool)
    for candidates in requirements.values():
        for a in candidates:
            for b in candidates:
                if a<b:
                    distance=length(regions[:,a,:2]-regions[:,b,:2])
                    impossible|=distance>regions[:,a,2]+regions[:,b,2]+1e-6
    return impossible


class PlanningMachine(Machine):
    def __init__(self,program,n,depth,response,immediate,clearance,ranker=None):
        super().__init__(program,n,strict_contact=True)
        self.depth=depth
        self.response=response
        self.immediate=immediate
        self.clearance=clearance
        self.ranker=ranker
        self.chosen=np.full(n,-1,np.int8)
        self.request=np.zeros((n,2),np.float32)
        self.previous_prediction=np.full(n,np.nan,np.float32)
        self.previous_error=np.full(n,np.nan,np.float32)
        self.previous_margin=np.zeros((n,8),np.float32)
        self.debt=np.zeros((n,3),np.float32)
        self.events=[]
        self.last_operation=np.zeros(n,np.int8)
        self.interruptions=np.zeros(n,np.int16)
        self.infeasible=np.zeros(n,bool)
        nodes=program.goal.program.nodes
        self.guard=any(r.kind=="always" and nodes[r.node].op=="NOT" and
                       nodes[nodes[r.node].args[0]].op=="contact" for r in program.goal.program.rules)

    def context(self,state,shape,meaning):
        current=super().context(state,shape,meaning)
        index=np.flatnonzero((self.chosen>=0)&current.active)
        if len(index):
            bodies=self.chosen[index]
            direction=normalize(self.request[index])[0]
            refresh(current,state,shape,direction,self.request[index],index,bodies)
        return current

    def step(self,state,shape,regions,tick,monitor=None,witness=None,meaning=None):
        goal=meaning if meaning is not None else execute(self.program.goal,state,shape,regions,tick,monitor,witness)
        self.infeasible=impossible_terminal_regions(self.program,regions)
        if self.infeasible.any(): self.move(np.flatnonzero(self.infeasible),len(self.program.instructions)-1)
        if self.immediate:
            previous=np.flatnonzero((self.last_operation==OP_ID["PUSH"])&(self.chosen>=0))
            if len(previous):
                body=self.chosen[previous]
                gap=geometry_fields(state[previous],shape[previous])[0][np.arange(len(body)),body]
                age=tick-self.entry[previous]
                displacement=state[previous,body+1,:2]-self.origin[previous]
                requested=normalize(self.request[previous])[0]
                advanced=dot(displacement,requested)
                slipped=previous[((gap>.039)&(age>=2))|((advanced<.009)&(age>=6))]
                if len(slipped):
                    self.interruptions[slipped]+=1
                    self.unproductive[slipped,OP_ID["PUSH"]]+=1
                    self.failure[slipped]=True
                    self.move(slipped,0)
                    self.debt[slipped,self.chosen[slipped]]+=.055
        result,snapshot=super().step(state,shape,regions,tick,monitor,witness,goal)
        self.last_operation=result[:,OP].astype(np.int8)
        return result,snapshot

    def select(self,index,current,state,shape,regions,ticks,meaning):
        if meaning.fixed_mask.any():
            return super().select(index,current,state,shape,regions,ticks,meaning)
        began=time.perf_counter_ns()
        spec=self.program.goal
        st,geo,reg,t=state[index],shape[index],regions[index],ticks[index]
        observation=(self.history[index],self.commands[index])
        goal=execute(spec,st,geo,reg,t,meaning.temporal.select(index))
        move=predictions(spec,st,geo,reg,t,goal,observation,self.response,self.guard)
        n=len(index); rows=np.arange(n)
        old=self.chosen[index]
        previous=self.previous_error[index]
        stuck=(old>=0)&(np.isfinite(previous))&(goal.terminal_cost>=previous-.004)
        self.debt[index]*=.60
        self.debt[index[stuck],old[stuck]]+=.036
        value=np.where(move.safe,move.cost+self.debt[index[:,None],move.body],np.inf)
        tried=OPTIONS
        if self.depth==2:
            shortlist=np.argsort(value,axis=1,kind="stable")[:,:WIDTH]
            next_state=move.next_state[rows[:,None],shortlist].reshape(-1,5,6)
            second_geometry=np.repeat(geo,WIDTH,axis=0)
            second_regions=np.repeat(reg,WIDTH,axis=0)
            deadline=np.repeat(t+8,WIDTH)
            second_goal=execute(spec,next_state,second_geometry,second_regions,deadline,goal.temporal.repeat(WIDTH))
            h=(np.repeat(next_state[:,None],observation[0].shape[1],axis=1),
               np.zeros((len(next_state),*observation[1].shape[1:]),np.float32)) if self.response is not None else None
            next_move=predictions(spec,next_state,second_geometry,second_regions,deadline,second_goal,h,self.response,self.guard)
            second=np.min(np.where(next_move.safe,next_move.cost,np.inf),axis=1)
            second=np.minimum(second,second_goal.terminal_cost)
            first=value[rows[:,None],shortlist]
            improvement=move.terminal[rows[:,None],shortlist]-second.reshape(n,WIDTH)
            composed=first-.78*np.maximum(improvement,0)
            value[:]=np.inf
            value[rows[:,None],shortlist]=composed
            tried+=WIDTH*OPTIONS
        if self.ranker is not None:
            correction=self.ranker(self.program, index, observation, geo, reg, t, goal, move, value)
            value=value+np.where(np.isfinite(value),correction,0)
        choice=value.argmin(-1)
        ok=np.isfinite(value[rows,choice])
        current.rank[index[~ok]]=-1
        bodies=np.where(ok,move.body[rows,choice],-1)
        intended=move.displacement[rows,choice]
        # The procedure typically stops after 72% of the issued displacement.
        requested=np.where(ok[:,None],intended/.72,0)
        select=index[ok]
        if ok.any(): refresh(current,state,shape,normalize(requested[ok])[0],requested[ok],select,bodies[ok])
        elapsed=(time.perf_counter_ns()-began)/1e6
        self.events.extend({"episode_index":int(j),"tick":int(t[k]),"body":int(bodies[k])+1,"previous_body":int(old[k])+1,
             "candidate_predictions":tried,"batch_planning_ms":elapsed,"batch_size":n,"terminal_violation":float(goal.terminal_cost[k]),
             "previous_predicted_violation":float(self.previous_prediction[j]) if np.isfinite(self.previous_prediction[j]) else None,
             "previous_requirement_margins":self.previous_margin[j].tolist() if np.isfinite(previous[k]) else None,
             "current_requirement_margins":goal.records[k,:,2].tolist(),"candidate_requirement_violations":move.margins[k,choice[k]].tolist() if ok[k] else None,
             "predicted_violation":float(move.terminal[k,choice[k]]) if ok[k] else None} for k,j in enumerate(index))
        self.chosen[index]=bodies
        self.request[index]=requested
        self.previous_prediction[index]=np.where(ok,move.terminal[rows,choice],np.nan)
        self.previous_error[index]=goal.terminal_cost
        self.previous_margin[index]=goal.records[...,2]
        return bodies


class Planner(Controller):
    def __init__(self,depth,response=None,immediate=False,clearance=True,program=None,ranker=None):
        super().__init__(teacher=True,program=program)
        self.depth=depth
        self.response=response
        self.immediate=immediate
        self.clearance=clearance
        self.ranker=ranker

    def new_machine(self,program,n):
        machine=PlanningMachine(program,n,self.depth,self.response,self.immediate,self.clearance,self.ranker)
        machine.history=self.history
        machine.commands=self.commands
        return machine

    def filter_guard(self):
        return self.guarded and self.clearance

    def __call__(self,h,a,g,r,src,tick,monitor,witness,mode):
        self.history=h
        self.commands=a
        if self.machine is not None:
            self.machine.history=h
            self.machine.commands=a
        return super().__call__(h,a,g,r,src,tick,monitor,witness,mode)
