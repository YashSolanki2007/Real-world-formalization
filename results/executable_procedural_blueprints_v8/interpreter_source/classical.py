"""Matched classical action mapping for the same issued instruction record."""
import numpy as np

from v52.physics import ARENA
from v6.expert import rotate, unit
from v7.formal import dot, length
from .interpreter import DX,DY,ERROR,OBJECT,OP,OP_ID


def motor(state,geometry,meaning,record):
    code=record[:,OP].astype(int)
    body=record[:,OBJECT].astype(int)
    i=np.arange(len(state))
    pusher=state[:,0,:2]
    center=state[i,body,:2]
    desired=record[:,DX:DY+1]
    relative=pusher-center
    side=unit(relative)
    radius,span=geometry[i,body].T
    rim=geometry[:,0,0]
    theta=state[i,body,4]
    axis=np.stack((np.cos(theta),np.sin(theta)),axis=1)
    support=radius+span*np.abs(dot(axis,desired))
    angular=np.arctan2(side[:,0]*(-desired[:,1])-side[:,1]*(-desired[:,0]),dot(side,-desired))
    coast=radius+span+rim+.038
    arc=center+coast[:,None]*rotate(side,np.clip(angular,-.58,.58)[:,None])
    line=center-(support+rim-.003)[:,None]*desired
    behind=dot(side,-desired)
    lateral=np.abs(relative[:,0]*desired[:,1]-relative[:,1]*desired[:,0])
    aligned=(behind>.91)&(lateral<.045)
    direct=aligned|((length(relative)>coast+.075)&(behind>.15))
    towards=np.where(direct[:,None],line,arc)-pusher
    reposition=code==OP_ID["REPOSITION"]
    towards=np.where(reposition[:,None],arc-pusher,towards)
    approach=unit(towards)*np.minimum(.95,8.5*length(towards))[:,None]
    pushing=desired*(.14+np.minimum(.80,7.6*record[:,ERROR]))[:,None]
    u=np.where((code==OP_ID["PUSH"])[:,None],pushing,approach)
    free=np.flatnonzero(~meaning.fixed_mask)
    if len(free)==1:
        axis=free[0]
        u[:,axis]=np.sign(desired[:,axis])*np.minimum(.51,.08+4.2*record[:,ERROR])
    u=np.where(((body>0)&(code!=OP_ID["WAIT"])&(code!=OP_ID["STOP"]))[:,None],u,0)
    u=np.where((np.abs(pusher)>.955*ARENA)&(pusher*u>0),0,u)
    return u.astype(np.float32)
