"""Geometric, contact-aware and separately privileged rollout references."""
import numpy as np

from v52.physics import ARENA,DT
from .interface import compile,execute,enforce

EPS=1e-7

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),EPS)

def turn(x):
    return np.stack((-x[...,1],x[...,0]),axis=-1)

def rotate(x,theta):
    c,s=np.cos(theta),np.sin(theta)
    return x*c+turn(x)*s


def movement(meaning):
    # Goal-space descent proposes object displacements, not motor commands.
    a=meaning.records
    eligible=np.isin(np.round(a[:,:,8]*4).astype(int),(0,2)) & a[:,:,5].astype(bool)
    eligible&=~a[:,:,9].astype(bool)
    violation=np.where(eligible,a[:,:,3],0)
    need=np.maximum(0,violation+.004*(violation>0))
    squared=need*need
    shape=meaning.jacobians[:,:,1:4,:2]
    grad=-(shape*need[:,:,None,None]).sum(axis=1)
    strength=np.linalg.norm(grad,axis=-1)
    total=violation.max(1)
    return grad,strength,total


def contact_policy(state,geometry,meaning,choice=0,rotate_bias=0.,detail=False):
    grad,strength,total=movement(meaning)
    n=len(state)
    robot=state[:,0,:2]
    object_positions=state[:,1:4,:2]
    distance=np.linalg.norm(robot[:,None]-object_positions,axis=-1)
    # Nearness breaks symmetric obligations. The signed gradient determines the
    # physical side from which this selected object needs to be contacted.
    ranking=np.argsort(-(strength/(.23+distance)),axis=1)
    j=ranking[:,choice]
    i=np.arange(n)
    obj=object_positions[i,j]
    desired=unit(grad[i,j])
    relative=robot-obj
    side=unit(relative)
    geom=geometry[i,j+1]
    angle=state[i,j+1,4]
    body_dir=np.stack((np.cos(angle),np.sin(angle)),axis=1)
    support=geom[:,0]+geom[:,1]*np.abs(np.sum(body_dir*desired,axis=1))
    pusher=geometry[:,0,0]
    coast=geom[:,0]+geom[:,1]+pusher
    r=coast+.038
    behind=-desired
    dot=np.sum(side*behind,axis=1)
    cross=side[:,0]*behind[:,1]-side[:,1]*behind[:,0]
    sign=np.sign(cross+1e-8)
    # Find a waypoint around the object rather than trying to cross its body.
    theta=np.arctan2(cross,dot)
    tangent=rotate(side,np.clip(theta,-.58,.58)[:,None])
    circle=obj+r[:,None]*tangent
    line=obj-(support+pusher+.013)[:,None]*desired
    towards=line-robot
    lateral=np.abs(relative[:,0]*desired[:,1]-relative[:,1]*desired[:,0])
    approaching=(dot>.91)&(lateral<.045)
    far=(np.linalg.norm(relative,axis=1)>r+.075)
    towards=np.where((far & (dot>.15))[:,None],towards,np.where(approaching[:,None],towards,circle-robot))
    pushing=approaching & (np.linalg.norm(relative,axis=1)<support+pusher+.034)
    speed=(.14+np.minimum(.80,7.6*total))
    approach=np.minimum(.95,8.5*np.linalg.norm(towards,axis=1))
    u=np.where(pushing[:,None],desired*speed[:,None],unit(towards)*approach[:,None])
    if np.any(meaning.fixed_mask):
        # Axis restrictions are transparent geometric limits. Under one free
        # axis, recruit an object already aligned with the pusher's contact strip.
        free=np.flatnonzero(~meaning.fixed_mask)
        if len(free)==1:
            f=free[0]; b=1-f
            aligned=np.abs(robot[:,None,b]-object_positions[:,:,b])<(geometry[:,1:4,0]+pusher[:,None])*.8
            recruit=np.argmax(strength*aligned,axis=1)
            rows=np.arange(n)
            delta=object_positions[rows,recruit,f]-robot[:,f]
            sign_dir=np.sign(grad[rows,recruit,f])
            allowed=(sign_dir*delta>-.01)&aligned[rows,recruit]
            axial_speed=np.minimum(.51,.08+4.2*total)
            u[:,f]=np.where(allowed,sign_dir*axial_speed,0)
    no_object=(total<1e-7)|(strength[i,j]<1e-7)
    # A soft parking preference may act only after terminal work has settled.
    pref=(a_kind(meaning)==4) & meaning.records[:,:,5].astype(bool)
    parking=(meaning.jacobians[:,:,0,:2]*pref[:,:,None]).sum(1)
    park=-parking*np.minimum(.35,.35*np.linalg.norm(parking,axis=-1,keepdims=True))
    u=np.where(no_object[:,None],park,u)
    u=rotate(u,rotate_bias)
    u=enforce(u,meaning.fixed,meaning.fixed_mask)
    u=np.where((np.abs(robot)>.955*ARENA)&(robot*u>0),0,u)
    u=enforce(u,meaning.fixed,meaning.fixed_mask)
    return (u,line,total,j) if detail else u

def a_kind(m): return np.round(4*m.records[:,:,8]).astype(int)

def geometric(state,geometry,meaning):
    grad,strength,total=movement(meaning)
    i=np.arange(len(state)); j=strength.argmax(1)
    obj=state[i,j+1,:2]
    push=unit(grad[i,j])
    waypoint=obj-push*(geometry[i,j+1,0]+geometry[:,0,0]+.03)[:,None]
    front=np.sum(unit(state[:,0,:2]-obj)*push,axis=-1)<-.83
    close=np.linalg.norm(state[:,0,:2]-obj,axis=1)<geometry[i,j+1,0]+geometry[:,0,0]+.052
    action=np.where((front&close)[:,None],push*.70,unit(waypoint-state[:,0,:2])*.68)
    return enforce(np.where((total>0)[:,None],action,0),meaning.fixed,meaning.fixed_mask)

def gradient(state,meaning):
    grad,strength,total=movement(meaning)
    i=np.arange(len(state))
    return enforce(np.minimum(.8,total*8)[:,None]*unit(grad[i,strength.argmax(1)]),
                   meaning.fixed,meaning.fixed_mask)


def planner(sim,case,state,regions,spec,current,step,horizon=4,approximate=False):
    base,alignment,total,j=contact_policy(state,case.geometry,current,detail=True)
    if np.any(current.fixed_mask):
        return base,0
    alternatives=np.stack((base,base*.55,rotate(base,.47),rotate(base,-.47),
                           contact_policy(state,case.geometry,current,choice=1),np.zeros_like(base)),axis=1)
    n,k=alternatives.shape[:2]
    act=alternatives.reshape(-1,2)
    live=np.repeat(state,k,axis=0)
    geo=np.repeat(case.geometry,k,axis=0)
    hidden=np.repeat(case.hidden if not approximate else np.zeros_like(case.hidden),k,axis=0)
    rr=np.repeat(regions,k,axis=0)
    mon=current.temporal.repeat(k)
    witness=np.zeros(n*k,bool)
    for tick in range(horizon):
        live,hit=sim(live,geo,hidden,act,approximate=approximate)
        witness|=hit[:,3].astype(bool)
    result=execute(spec,live,geo,rr,step+horizon,mon,witness,derivatives=False)
    # Predictive safety sorts first, then progress and approach effort.
    towards=np.linalg.norm(live[:,0,:2]-np.repeat(alignment,k,axis=0),axis=1).reshape(n,k)
    cost=result.terminal_cost.reshape(n,k)+.14*towards*np.minimum(1,16*total[:,None])
    score=cost+.01*np.linalg.norm(alternatives,axis=-1)+2.*result.safety.reshape(n,k)
    score[:,0]-=.006
    picked=alternatives[np.arange(n),score.argmin(1)]
    chosen=np.where((total>0)[:,None],picked,base)
    return chosen.astype(np.float32),n*k*horizon
