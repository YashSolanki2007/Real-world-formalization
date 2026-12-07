"""Shared program-labelled demonstrations and held-out program suites."""
import hashlib
from itertools import product
import multiprocessing as mp

import numpy as np

from ..v2_protocol import simulation_scope
from .language import (BINS,COLORS,MAX_TOKENS,Condition,Machine,compile_program,
                       goal_features,lex,source_for)
from .world import World,actual_metrics

LEVELS=(0.,.1,.2,.3,.4)
DATA_SEED=593017
VALID_SEED=284105
TEST_SEED=940518
HISTORY=12
COMMON=("NO_COLLISION","NO_DAMAGE")


def catalog():
    train={}
    for color,bin_name,count,selection,restricted in product(COLORS,BINS,(1,2),("FIRST","NEAR"),(False,True)):
        rules=COMMON+(("NO_RESTRICTED",) if restricted else ())
        key=f"{color}_{bin_name}_{count}_{selection}_{int(restricted)}"
        train[key]=source_for(((color,bin_name,count,selection),),rules)
    order_pairs=(("RED","BLUE"),("GREEN","RED"),("BLUE","GREEN"))
    for first,second in order_pairs:
        for a,b in product(BINS,repeat=2):
            train[f"{first}_{second}_{a}_{b}"]=source_for(((first,a,1,"FIRST"),(second,b,1,"NEAR")),
                                                         COMMON+("NO_RESTRICTED",))
            train[f"branch_{first}_{second}_{a}_{b}"]=source_for(((first,a,1,"FIRST"),(second,b,1,"NEAR")),
                                                                COMMON,"branch")
    # Each selector and restriction occurs during training.
    train["last_green"]=source_for((("GREEN","BIN_A",1,"LAST"),),COMMON+("NO_FRAGILE",))
    train["avoid_blue"]=source_for((("RED","BIN_A",1,"NEAR"),),COMMON+("NO_BLUE",))
    train["avoid_green"]=source_for((("BLUE","BIN_B",1,"NEAR"),),COMMON+("NO_GREEN",))
    hold={
        "unseen_count":source_for((("RED","BIN_B",3,"NEAR"),),COMMON+("NO_RESTRICTED",)),
        "unseen_order":source_for((("BLUE","BIN_B",1,"FIRST"),("RED","BIN_A",1,"NEAR")),COMMON+("NO_RESTRICTED",)),
        "unseen_nested":source_for((("GREEN","BIN_A",1,"NEAR"),("BLUE","BIN_B",2,"FIRST")),COMMON,"nested"),
        "unseen_branch":source_for((("RED","BIN_B",2,"NEAR"),("GREEN","BIN_A",1,"FIRST")),COMMON,"branch"),
        "unseen_invariants":source_for((("BLUE","BIN_A",1,"LAST"),),COMMON+("NO_RESTRICTED","NO_FRAGILE","NO_RED")),
        "unseen_long":source_for((("RED","BIN_A",1,"NEAR"),("BLUE","BIN_A",1,"FIRST"),
                                  ("GREEN","BIN_B",1,"NEAR"),("RED","BIN_B",1,"FIRST")),COMMON,"nested"),
    }
    arguments={
        "last_blue_b":source_for((("BLUE","BIN_B",2,"LAST"),),COMMON),
        "last_red_a":source_for((("RED","BIN_A",1,"LAST"),),COMMON+("NO_FRAGILE",)),
        "fragile_green_b":source_for((("GREEN","BIN_B",2,"NEAR"),),COMMON+("NO_FRAGILE",)),
    }
    edits={
        "target":("RED_BIN_A_1_FIRST_0","GREEN_BIN_A_1_FIRST_0"),
        "destination":("RED_BIN_A_1_FIRST_0","RED_BIN_B_1_FIRST_0"),
        "quantity":("RED_BIN_B_1_NEAR_1","unseen_count"),
        "order":("RED_BLUE_BIN_A_BIN_B","unseen_order"),
        "branch":("RED_BLUE_BIN_A_BIN_B","branch_RED_BLUE_BIN_A_BIN_B"),
        "constraint":("BLUE_BIN_A_1_FIRST_0","BLUE_BIN_A_1_FIRST_1"),
        "selection":("GREEN_BIN_A_1_FIRST_0","last_green"),
        "recovery":("RED_BIN_A_1_NEAR_0","single_acquisition"),
    }
    # Explicit RETRY and a plain observable-completion acquisition have equivalent retry semantics here.
    arguments["single_acquisition"]=train["RED_BIN_A_1_NEAR_0"].replace("(RETRY (ACQUIRE x) (CARRYING x))","(ACQUIRE x)")
    return train,hold,arguments,edits


TRAIN,HOLD,ARG,EDITS=catalog()
SOURCES=TRAIN|HOLD|ARG
PROGRAMS={key:compile_program(source) for key,source in SOURCES.items()}
KEYS=tuple(PROGRAMS)
IDS={k:i for i,k in enumerate(KEYS)}


def observe(o,history):
    markers=np.zeros(64,dtype=np.uint8)
    for identity,position,_,_ in o.items:
        if position>=0:
            markers[position]=identity
    grid=np.stack((o.terrain,o.surface,o.objects,
                   tuple(1 if p==o.bins[0] else 2 if p==o.bins[1] else 0 for p in range(64)),
                   markers)).astype(np.uint8)
    obs=np.asarray([o.agent,o.held,*o.counts,o.flags],np.uint8)
    h=np.zeros((HISTORY,3),np.uint8)
    if history:
        h[-min(len(history),HISTORY):]=history[-HISTORY:]
    return grid,obs,h


def encode_condition(c):
    return np.array((c.op,c.target,c.color,c.destination,c.remaining,c.identity,c.pc,c.rule_bits),np.uint8)


def pack_array(programs):
    features=[]
    words=[]
    ast=[]
    ops=["LET","APPROACH","ACQUIRE","TRANSPORT","RELEASE","WAIT","IF","JUMP"]
    for p in programs:
        rules,steps,_=goal_features(p)
        flat=rules+list(np.asarray(steps).ravel())
        features.append(flat)
        w=lex(p.source)
        words.append(w+[0]*(MAX_TOKENS-len(w)))
        node=[]
        for ins in p.code[:64]:
            name,*args=ins
            variable=1 if args and args[0]=="x" else 2 if args and args[0]=="y" else 0
            arg=1+COLORS.index(args[1]) if name=="LET" else (4+BINS.index(args[1])
                 if name in ("TRANSPORT","RELEASE") else int(args[-1])%16+6 if name in ("IF","JUMP") else 0)
            sel=("FIRST","LAST","NEAR").index(args[-1])+1 if name=="LET" else 0
            node.append((ops.index(name)+1,variable,arg,sel))
        ast.append(node+[(0,0,0,0)]*(64-len(node)))
    return {"goals":np.array(features,np.uint8),"words":np.array(words,np.uint8),"ast":np.array(ast,np.uint8)}


def update_history(h,o,a,event):
    h.append((a+1,o.surface[o.agent]+1,event+1))
    if len(h)>HISTORY: h.pop(0)


def isolated_start(world,program,rng,operation):
    """Sample a marked, feasible physical start for an isolated operation."""
    from ..v2_environment import PhysicalState
    from .language import choose
    obs=world.observe()
    color,rule,_=program.tasks[0]
    item=choose(obs,color,rule,"NO_FRAGILE" in program.rules)
    index=item[0]-1
    state=world.sim.state
    if operation==1:
        return
    if operation==2:
        world.sim.state=PhysicalState(item[1],state.positions)
    else:
        pos=state.agent if operation==3 else world.bins[BINS.index(program.tasks[0][2])]
        positions=tuple(-1 if i==index else x for i,x in enumerate(state.positions))
        world.sim.state=PhysicalState(pos,positions,index)


def signature(world,observation):
    return hashlib.blake2s(bytes((*observation.terrain,*observation.surface,*observation.objects,
                                 *observation.bins,observation.agent)),digest_size=10).hexdigest()


def chunk(spec):
    start,length,seed,primitive=spec
    rng=np.random.default_rng(np.random.SeedSequence([seed,start,1034+int(primitive)]))
    train=tuple(TRAIN)
    if primitive:
        train=tuple(k for k in train if len(PROGRAMS[k].tasks)==1)
    collected=[]
    hashes=[]
    examples=[]
    with simulation_scope("data"):
        for episode in range(start,start+length):
            key=train[int(rng.integers(len(train)))]
            noise=(0.,0.,.1,.2,.3)[int(rng.integers(5))]
            program=PROGRAMS[key]
            world_seed=int(rng.integers(2**62))
            world=World(world_seed,noise,program)
            o=world.observe()
            hashes.append(signature(world,o))
            machine=Machine(program)
            target_op=episode%4+1 if primitive else 0
            if primitive:
                isolated_start(world,program,rng,target_op)
                o=world.observe()
                if target_op>=3:
                    ident=o.held
                    machine.pc=next(i for i,step in enumerate(program.code) if step[0] in ("TRANSPORT","RELEASE"))
                    machine.bindings["x"]=ident
                    if target_op==4: machine.pc+=1
            history=[]
            c=machine.condition(o)
            for t in range(18 if primitive else 78):
                if c.op==0 or primitive and c.op!=target_op:
                    break
                g,s,h=observe(o,history)
                expert=world.teacher(c,rng)
                action=expert if rng.random()>(.03 if primitive else .075) else int(rng.integers(7))
                if c.op in (2,4) and rng.random()<.94:
                    action=expert
                following,event=world.step(action,float(rng.random()))
                nxt=machine.condition(following)
                completed=machine.completed_ops
                collected.append((g,s,h,encode_condition(c),np.uint8(IDS[key]),np.uint8(expert),np.uint8(action),
                                  np.uint8(event),np.int32(episode),np.uint8(int(round(10*noise))),
                                  np.asarray((following.agent,following.held,*following.counts,following.flags),np.uint8),
                                  np.uint8(nxt.pc!=c.pc),np.uint8(actual_metrics(following,program)[1]),
                                  np.uint64(world_seed)))
                if not examples and t>=2:
                    examples.append({"source":program.source,"program_key":key,"world_seed":world_seed,
                                     "grid_channels":g.tolist(),"scalar_observation":s.tolist(),"history":h.tolist(),
                                     "condition":encode_condition(c).tolist(),"bindings":dict(machine.bindings),
                                     "expert_action":expert,"executed_action":action,"actual_event":event,
                                     "next_observation":following.agent,"operation_completed":nxt.pc!=c.pc,
                                     "task_completed":actual_metrics(following,program)[1]})
                update_history(history,o,action,event)
                o,c=following,nxt
                if actual_metrics(o,program)[1]:
                    break
    keys=("grid","state","history","condition","program","expert","executed","event","episode","noise",
          "next_state","op_complete","done","seed")
    arrays={n:np.stack(col) for n,col in zip(keys,zip(*collected))}
    return arrays,hashes,examples


def dataset(n,seed,workers,primitive=False):
    specs=[(i,min(n-i,100),seed,primitive) for i in range(0,n,100)]
    if workers>1:
        with mp.get_context("fork").Pool(workers) as pool:
            parts=pool.map(chunk,specs)
    else:
        parts=list(map(chunk,specs))
    arrays={key:np.concatenate([r[0][key] for r in parts]) for key in parts[0][0]}
    ids=[fp for r in parts for fp in r[1]]
    if len(set(ids))!=n:
        raise ValueError("Training layouts contain duplicates")
    return arrays,set(ids),[part[2][0] for part in parts[:4] if part[2]]


def scenarios(count,seed,keys,excluded=(),paired=None):
    rng=np.random.default_rng(seed)
    observed=set(excluded)
    records=[]
    with simulation_scope("data"):
        for i in range(count):
            key=keys[i%len(keys)]
            other=paired[i%len(paired)] if paired else None
            for _ in range(100):
                ticket=int(rng.integers(2**62))
                w=World(ticket,0,PROGRAMS[key],observation=PROGRAMS[other] if other else None)
                fp=signature(w,w.observe())
                if fp not in observed:
                    records.append({"seed":ticket,"key":key,"paired":other,"hash":fp})
                    observed.add(fp)
                    break
            else:
                raise RuntimeError("Could not generate unique test layout")
    return records
