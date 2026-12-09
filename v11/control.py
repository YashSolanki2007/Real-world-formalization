"""V10 object-space candidates with a contact procedure for the Panda."""
from dataclasses import dataclass

import numpy as np

from v6.interface import compile, execute
from v10.planner import predictions

from .arm import CONTACT_HEIGHT, FLIGHT_HEIGHT, HALF, MAX_DELTA, MAX_POS, MIN_POS, TIP_RADIUS
from .tasks import GEOMETRY


@dataclass(frozen=True)
class Move:
    body: int
    delta: np.ndarray
    cost: float


class Planner:
    def __init__(self, goal, depth=2):
        self.spec = compile(goal.source())
        self.regions = goal.regions()
        self.depth = depth

    def evaluate(self, env, tick=0):
        return execute(self.spec,env.formal_state(),GEOMETRY,self.regions,tick,derivatives=False)

    def options(self, env, tick):
        state = env.formal_state()
        meaning = execute(self.spec,state,GEOMETRY,self.regions,tick)
        if meaning.success[0]:
            return []
        candidate = predictions(self.spec,state,GEOMETRY,self.regions,np.array([tick]),meaning)
        columns = []
        for column in range(4):
            body = int(candidate.body[0,column])
            delta = candidate.displacement[0,column]
            after = candidate.next_state[0,column,body+1,:2]
            if candidate.safe[0,column] and np.linalg.norm(delta)>.004 and np.all(after>MIN_POS[:2]+.026) and np.all(after<MAX_POS[:2]-.026):
                columns.append(column)
        if not columns:
            return []
        scores = candidate.cost[0,columns]
        if self.depth==2:
            size = len(columns)
            future = candidate.next_state[0,columns]
            shape = np.repeat(GEOMETRY,size,axis=0)
            regions = np.repeat(self.regions,size,axis=0)
            times = np.full(size,tick+8)
            progress = execute(self.spec,future,shape,regions,times,meaning.temporal.repeat(size))
            second = predictions(self.spec,future,shape,regions,times,progress)
            rows = np.arange(size)[:,None]
            xy = second.next_state[rows,np.arange(4)[None,:],second.body[:,:4]+1,:2]
            legal = second.safe[:,:4] & np.all((xy>MIN_POS[:2]+.026)&(xy<MAX_POS[:2]-.026),axis=-1)
            continuation = np.min(np.where(legal,second.cost[:,:4],np.inf),axis=1)
            current = candidate.terminal[0,columns]
            scores = scores-.78*np.maximum(current-continuation,0)
        options = [Move(int(candidate.body[0,index]),candidate.displacement[0,index],float(score))
                   for index,score in zip(columns,scores)]
        return sorted(options,key=lambda m:m.cost)


class Push:
    def __init__(self, env, move):
        self.move = move
        self.distance = float(np.linalg.norm(move.delta))
        self.direction = move.delta/self.distance
        self.origin = env.cubes[move.body,:2].copy()
        self.behind = self.origin-self.direction*(HALF*1.43+TIP_RADIUS+.008)
        self.stage = "clear"
        self.age = 0
        self.contact = False
        self.done = False

    def next(self, env):
        self.age += 1
        tip = env.tip
        cube = env.cubes[self.move.body,:2]
        self.contact |= env.contact()[0][self.move.body]
        travel = float(np.dot(cube-self.origin,self.direction))
        if self.age>105:
            self.done = True
        if self.stage=="clear" and tip[2]>=FLIGHT_HEIGHT-.012:
            self.stage = "above"
        if self.stage=="above" and np.linalg.norm(tip[:2]-self.behind)<.008:
            self.stage = "lower"
        if self.stage=="lower" and np.linalg.norm(tip-np.r_[self.behind,CONTACT_HEIGHT])<.009:
            self.stage = "push"
        if self.stage=="push" and travel>=self.distance*.87:
            self.stage = "retreat"
        tip_travel = np.dot(tip[:2]-self.behind,self.direction)
        if self.stage=="push" and tip_travel>self.distance+.06:
            self.stage = "retreat"
        if self.stage=="retreat" and tip[2]>=FLIGHT_HEIGHT-.02:
            self.done = True
        if self.done:
            return np.zeros(3,np.float32)
        if self.stage=="clear" or self.stage=="retreat":
            target = np.r_[tip[:2],max(FLIGHT_HEIGHT,tip[2])]
        elif self.stage=="above":
            target = np.r_[self.behind,FLIGHT_HEIGHT]
        elif self.stage=="lower":
            target = np.r_[self.behind,CONTACT_HEIGHT]
        else:
            # Keep the tool behind the observed block, correcting sideways slip.
            side = np.array([-self.direction[1],self.direction[0]])
            lateral = np.clip(np.dot(cube-tip[:2],side),-.007,.007)
            target = np.r_[tip[:2]+.010*self.direction+lateral*side,CONTACT_HEIGHT]
        raw = target-tip
        return (raw*min(1.,MAX_DELTA/max(float(np.linalg.norm(raw)),1e-9))).astype(np.float32)
