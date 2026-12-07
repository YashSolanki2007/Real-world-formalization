"""Controlled actual-execution rollouts with learned-event guidance."""
from dataclasses import dataclass, replace
import time

import numpy as np
import torch

from .environment import Action
from .v2_data import task_program
from .v2_environment import make_world
from .v2_model import OUTCOMES, instruction, observation_row, task_features
from .v2_protocol import (AVOID_FLAG, COLLIDE_FLAG, COLOR_ID, DAMAGE, DAMAGE_FLAG, DELIVER,
                          DELTAS, FRAGILE_FLAG, ORDER_FLAG, PICK, PLACE, REGION_FLAG, active_colors,
                          formal_tables, phase, requirements, simulation_scope, verification)


@dataclass(frozen=True)
class PolicyMode:
    name: str
    head: str = "C"
    guidance: str = "none"
    level: int = 3
    strength: float = 1
    risk: float = 0
    horizon: int = 1
    sample: bool = False


class Tables:
    def __init__(self, maximum=150_000):
        self.items = {}
        self.maximum = maximum

    def __call__(self, observation, program):
        key=(observation,program)
        found=self.items.get(key)
        if found is None:
            found=formal_tables(observation,program)
            if len(self.items)<self.maximum:
                self.items[key]=found
        return found


def projected(observation, event, program):
    """Decode a modal learned event in observable space. No environment transition is queried."""
    a=observation.agent
    flags=observation.flags
    carrying=observation.carrying
    deposits=list(observation.deposited)
    objects=list(observation.objects)
    if event<PICK:
        dr,dc=DELTAS[event//4]
        r,c=divmod(a,observation.size)
        rr,cc=r+dr,c+dc
        if 0<=rr<observation.size and 0<=cc<observation.size:
            a=rr*observation.size+cc
        flags |= event&3
    elif event<DELIVER:
        color=(event-PICK)%3
        carrying=color+1
        objects[a]=0
        if event>=PICK+3: flags |= FRAGILE_FLAG
        if color in {COLOR_ID[c] for c in program.base.avoid}: flags |= AVOID_FLAG
        order=tuple(COLOR_ID[c] for c in program.base.order)
        goals=requirements(observation,program)
        if color in order and any(deposits[c]<goals[c] for c in order[:order.index(color)]):
            flags |= ORDER_FLAG
    elif event<PLACE:
        deposits[event-DELIVER]+=1
        carrying=0
    elif event<DAMAGE:
        objects[a]=event-PLACE+1
        carrying=0
    else:
        flags|=DAMAGE_FLAG
    return replace(observation,agent=a,objects=tuple(objects),carrying=carrying,
                   deposited=tuple(deposits),flags=flags)


def tensors(obs, histories, programs, kind, device):
    observations=[observation_row(o,h) for o,h in zip(obs,histories)]
    data={key:torch.as_tensor(np.stack([row[key] for row in observations]),device=device)
          for key in observations[0]}
    goals=torch.as_tensor(np.asarray([task_features(o,p) for o,p in zip(obs,programs)],np.float32),device=device)
    words=torch.as_tensor(np.stack([instruction(p,kind) for p in programs]),device=device)
    return data,goals,words


def generic_reward(obs, program):
    """Immediate non-formal task reward with a weak generic collision penalty."""
    targets=requirements(obs,program)
    active={c for c,q in targets.items() if obs.deposited[c]<q}
    score=np.zeros(OUTCOMES,np.float32)
    for c in active:
        score[PICK+c]=.25
        score[PICK+3+c]=.25
        score[DELIVER+c]=2.7
    score[1:PICK:2]=-.25
    return score


def numeric_rule(obs, program, full_table):
    """Independent structured all-clauses score, using the same observable semantic fields."""
    targets=requirements(obs,program)
    active=active_colors(targets,obs.deposited,program)
    goal=np.asarray([2.7*float(DELIVER<=e<PLACE and e-DELIVER in active)
                     for e in range(OUTCOMES)],np.float32)
    # Scalar columns are computed on public facts once, then combined without textual tokens.
    return goal + (full_table[1]-full_table[0]) + (full_table[2]-full_table[0])


def policy_kind(mode):
    return mode.head if mode.head in ("A","B") else "C"


def rank_tables(observations,programs,cache,mode,device):
    public=[cache(o,p) for o,p in zip(observations,programs)]
    if mode.guidance=="generic":
        scores=[generic_reward(o,p) for o,p in zip(observations,programs)]
    elif mode.guidance=="numeric":
        scores=[numeric_rule(o,p,t[0]) for o,p,t in zip(observations,programs,public)]
    elif mode.guidance=="confidence":
        scores=[np.zeros(OUTCOMES,np.float32) for _ in observations]
    else:
        scores=[t[0][mode.level] for t in public]
    return (torch.as_tensor(np.stack(scores),device=device),
            torch.as_tensor(np.stack([t[2] for t in public]),device=device))


def future_value(core,head,obs,hist,programs,first_probs,cache,mode,device):
    """One exact step followed by two modal projections and learned, unguided continuation actions."""
    size=len(obs)
    branch_actions=np.tile(np.arange(7),size)
    indices=np.repeat(np.arange(size),7)
    o=[obs[i] for i in indices]
    h=[hist[i] for i in indices]
    p=[programs[i] for i in indices]
    events=first_probs.reshape(-1,OUTCOMES).argmax(-1).tolist()
    extra=torch.zeros((size,7),device=device)
    kind=policy_kind(mode)
    calls=0
    for step in range(1,mode.horizon):
        h=[(*last,(int(a)+1,ob.surface[ob.agent]+1,int(e)+1))[-32:]
           for last,ob,a,e in zip(h,o,branch_actions,events)]
        o=[projected(ob,int(e),program) for ob,e,program in zip(o,events,p)]
        data,goals,words=tensors(o,h,p,kind,device)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z=core.encode(data,32)
            policy=head(z,goals,words,kind).float()
            a=policy.argmax(-1)
            predictions=core.dynamics(z,a).float().softmax(-1)
        values,_=rank_tables(o,p,cache,mode,device)
        if mode.guidance=="confidence":
            values=predictions.clamp_min(1e-9).log()
        extra+=(.65**step)*(predictions*values).sum(dim=-1).reshape(size,7)
        branch_actions=a.tolist()
        events=predictions.argmax(-1).tolist()
        calls+=len(o)
    return extra,calls


@dataclass
class Trace:
    case: dict
    observations: list
    actions: list
    events: list
    entropy: list
    invalid_mass: list
    first_prediction: dict | None = None


@torch.inference_mode()
def execute(core,heads,cases,mode,cache,*,device,seed=4341,horizon=108,random_core=None,retain=False):
    begin=time.perf_counter()
    programs=[task_program(case["task"],case.get("new_rule")) for case in cases]
    with simulation_scope("execute"):
        world=[make_world(case["seed"],case["noise"],held_out=case["held"],radius=case["radius"],
                          independent_movement=case.get("independent_movement",False)) for case in cases]
        obs=[w.observable() for w in world]
    histories=[[] for _ in cases]
    original=[Trace(case,[o],[],[],[],[]) for case,o in zip(cases,obs)]
    rand=np.random.default_rng(seed).random((horizon,len(cases),2))
    live=list(range(len(cases)))
    neural_time=0.0
    scorer_time=0.0
    dyn_calls=0
    formal_calls=0
    scored=0
    kind=policy_kind(mode)
    for step in range(horizon):
        if not live:
            break
        m=len(live)
        o=[obs[i] for i in live]
        h=[histories[i] for i in live]
        p=[programs[i] for i in live]
        picked=None
        details=None
        if mode.guidance=="oracle":
            with simulation_scope("oracle"):
                actions=[world[i].teacher(programs[i],oracle=True) for i in live]
            entropy=np.zeros(m)
            invalid=[None]*m
        elif mode.guidance in ("uniform","unranked"):
            actions=np.minimum(6,(rand[step,live,1]*7).astype(int)).tolist()
            entropy=np.full(m,np.log(7))
            invalid=[None]*m
        else:
            tick=time.perf_counter()
            batch,goals,words=tensors(o,h,p,kind,device)
            prediction_mode=mode.guidance!="none" and mode.strength!=0
            with torch.autocast("cuda",dtype=torch.bfloat16):
                latent=core.encode(batch,32)
                logits=heads[mode.head](latent,goals,words,kind).float()
                if prediction_mode:
                    if mode.guidance=="random":
                        if random_core is None:
                            raise ValueError("Provide the random dynamics control")
                        physics=random_core.encode(batch,32)
                        predictive=random_core.dynamics(physics).float().softmax(-1)
                    else:
                        predictive=core.dynamics(latent).float().softmax(-1)
                    dyn_calls+=m*7
            torch.cuda.synchronize(device)
            neural_time+=time.perf_counter()-tick
            chosen_logits=logits
            invalid_tensor=None
            if prediction_mode:
                tick=time.perf_counter()
                table,hard=rank_tables(o,p,cache,mode,device)
                formal_calls+=m*OUTCOMES
                values=(predictive*table[:,None]).sum(-1)
                invalid_tensor=(predictive*hard[:,None]).sum(-1)
                if mode.guidance=="confidence":
                    values=(predictive*predictive.clamp_min(1e-9).log()).sum(dim=-1)
                if mode.risk:
                    deviation=((predictive*table[:,None].square()).sum(-1)-values.square()).clamp_min(0).sqrt()
                    values=values-mode.risk*deviation
                if mode.horizon>1:
                    additional,more=future_value(core,heads[mode.head],o,h,p,predictive,cache,mode,device)
                    values=values+additional
                    dyn_calls+=more
                    formal_calls+=more*OUTCOMES
                if mode.guidance=="prediction-only":
                    chosen_logits=mode.strength*values
                else:
                    chosen_logits=logits+mode.strength*values
                torch.cuda.synchronize(device)
                scorer_time+=time.perf_counter()-tick
            probability=chosen_logits.softmax(-1)
            if mode.sample:
                u=torch.as_tensor(rand[step,live,1],device=device,dtype=probability.dtype)
                picked=(u[:,None]>probability.cumsum(-1)).sum(-1).clamp_max(6)
            else:
                picked=chosen_logits.argmax(-1)
            entropy=(-(probability*probability.clamp_min(1e-9).log()).sum(-1)).tolist()
            actions=picked.tolist()
            invalid=((probability*invalid_tensor).sum(-1).tolist() if invalid_tensor is not None else [None]*m)
            if retain and step==0:
                raw=logits.softmax(-1).tolist()
                probs=probability.tolist()
                pred=predictive.tolist() if prediction_mode else [None]*m
                vals=values.tolist() if prediction_mode else [None]*m
                details=[{"neural_action_probabilities":r,"predicted_future_distributions":f,
                          "formal_scores":v,"final_guided_action_probabilities":q}
                         for r,f,v,q in zip(raw,pred,vals,probs)]
        next_live=[]
        for slot,(i,a) in enumerate(zip(live,actions)):
            before=obs[i]
            with simulation_scope("execute"):
                new,event=world[i].step(a,programs[i],uniform=rand[step,i,0])
            histories[i].append((a+1,before.surface[before.agent]+1,event+1))
            histories[i]=histories[i][-32:]
            obs[i]=new
            item=original[i]
            item.observations.append(new)
            item.actions.append(a)
            item.events.append(event)
            item.entropy.append(float(entropy[slot]))
            if invalid[slot] is not None:
                item.invalid_mass.append(float(invalid[slot]))
            if details:
                item.first_prediction=details[slot] | {"actual_first_transition_event":event}
            if not verification(new,programs[i])[1]:
                next_live.append(i)
        live=next_live
        scored+=m
    wall=time.perf_counter()-begin
    return original,{"wall_s":wall,"neural_s":neural_time,"guidance_s":scorer_time,
                     "action_decisions":scored,"dynamics_model_calls":dyn_calls,
                     "symbolic_event_evaluations":formal_calls,"us_per_action":1e6*wall/max(scored,1)}


def trace_stats(item):
    program=task_program(item.case["task"],item.case.get("new_rule"))
    final=item.observations[-1]
    success,goal,violation=verification(final,program)
    disturbed=[i for i,(a,event) in enumerate(zip(item.actions,item.events))
               if a<4 and event<PICK and event//4!=a+1]
    recovered=sum(any(PICK<=event<DELIVER or DELIVER<=event<PLACE for event in item.events[i+1:i+6])
                  for i in disturbed)
    return {"success":int(success),"goal":int(goal),"violations":int(violation),
            "process_complete":int(phase(final,program).value==4),"steps":len(item.actions),
            "entropy":float(np.mean(item.entropy)),
            "invalid_mass":float(np.mean(item.invalid_mass)) if item.invalid_mass else None,
            "disturbances":len(disturbed),"recovered_in_5":recovered,"distinct_cells":len({o.agent for o in item.observations}),
            "flags":final.flags}


def summarize(items, timing):
    rows=[trace_stats(x) for x in items]
    stats={}
    for key in rows[0]:
        if key!="flags":
            facts=[row[key] for row in rows if row[key] is not None]
            stats[key]=float(np.mean(facts)) if facts else None
    stats["recovery_within_5"]=sum(r["recovered_in_5"] for r in rows)/max(1,sum(r["disturbances"] for r in rows))
    stats["n"]=len(rows)
    return {"statistics":stats,"cases":[{"seed":item.case["seed"],"task":item.case["task"],**row}
                                       for item,row in zip(items,rows)],"timing":timing}


def edited_pair(original,edited,uniforms):
    before=trace_stats(original)
    after=trace_stats(edited)
    new_program=task_program(edited.case["task"],edited.case.get("new_rule"))
    old_program=task_program(original.case["task"],original.case.get("new_rule"))
    with simulation_scope("execute"):
        simulated=make_world(edited.case["seed"],edited.case["noise"],held_out=edited.case["held"],
                             radius=edited.case["radius"])
        for a,u in zip(original.actions,uniforms):
            next_obs,_=simulated.step(a,new_program,uniform=u)
    retained=(COLLIDE_FLAG if old_program.base.collision_free and new_program.base.collision_free else 0)
    retained|=REGION_FLAG if old_program.base.restricted and new_program.base.restricted else 0
    retained|=ORDER_FLAG if old_program.base.order and old_program.base.order==new_program.base.order else 0
    retained|=DAMAGE_FLAG if old_program.no_damage and new_program.no_damage else 0
    retained|=FRAGILE_FLAG if old_program.avoid_fragile and new_program.avoid_fragile else 0
    # Shared prohibited colors are independently checked even when the rest of the strategy changes.
    both={c.value for c in old_program.base.avoid}&{c.value for c in new_program.base.avoid}
    avoid={"RED":0,"GREEN":1,"BLUE":2}
    immune=not any(PICK<=e<DELIVER and (e-PICK)%3 in {avoid[c] for c in both} for e in edited.events)
    return {"original_success":before["success"],"edited_success":after["success"],
            "edited_compliance":1-after["violations"],
            "appropriate_change":int(after["success"] and not verification(next_obs,new_program)[0]
                                     and original.actions!=edited.actions),
            "behavior_changed":int(original.actions!=edited.actions),
            "unchanged_constraint_retention":int(not (edited.observations[-1].flags & retained) and immune),
            "edited_disturbances":after["disturbances"],"edited_recovered_in_5":after["recovered_in_5"]}


def representative(trace,mode,description):
    return {"case":trace.case,"mode":mode,"description":description,"size":8,
            "terrain":list(trace.observations[0].terrain),"surface":list(trace.observations[0].surface),
            "initial_action":trace.first_prediction,"chosen_actions":trace.actions,"events":trace.events,
            "actual_states":[[list(o.objects),[o.agent,o.carrying,*o.deposited]] for o in trace.observations],
            "verification":trace_stats(trace)}
