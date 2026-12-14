"""Dimension-checked physics and provenance for the decision interface."""

from functools import lru_cache

import numpy as np

from v25.physics import Program
from v27.plant import ACTION_UNIT, CAP, CONTEXT, G, GOAL_UNIT

UNITS={"mass":"kg","mass2":"kg","v":"m/s","v2":"m/s","goal":"m/s^2",
       "gravity":"m/s^2","mu":"1","drag":"kg/s","quadratic":"kg/m",
       "angle":"rad","external":"N","x":"m","k":"N/m","damping":"N*s/m","e":"1",
       "q1":"rad","q2":"rad","l1":"m","l2":"m"}
BLOCK = """EXACT applied_force[N] = action
EXACT dry_force[N] = mu * mass * gravity * select(v > v*0,1,-1)
EXACT linear_force[N] = drag * v
EXACT quadratic_force[N] = quadratic * abs(v) * v
EXACT known_resistance[N] = dry_force + linear_force + quadratic_force
EXACT required_net_force[N] = mass * goal
APPROXIMATE predicted[m/s^2] = (action - known_resistance) / mass + ?
APPROXIMATE ideal_action[N] = required_net_force + known_resistance + ?
UNKNOWN unmodeled_force[N] = ?"""
INCLINE = """EXACT gravity_along[N] = mass * gravity * sin(angle)
EXACT normal_load[N] = mass * gravity * cos(angle)
EXACT friction_along[N] = mu * normal_load * select(v > v*0,1,-1)
EXACT required_net_force[N] = mass * goal
EXACT known_resistance[N] = gravity_along + friction_along - external
APPROXIMATE predicted[m/s^2] = (action - known_resistance) / mass + ?
APPROXIMATE ideal_action[N] = required_net_force + known_resistance + ?
UNKNOWN unmodeled_force[N] = ?"""
SPRING = """EXACT spring_force[N] = k * x
EXACT damping_force[N] = damping * v
EXACT quadratic_force[N] = quadratic * abs(v) * v
EXACT known_resistance[N] = spring_force + damping_force + quadratic_force
EXACT required_net_force[N] = mass * goal
APPROXIMATE predicted[m/s^2] = (action - known_resistance) / mass + ?
APPROXIMATE ideal_action[N] = required_net_force + known_resistance + ?
UNKNOWN unmodeled_force[N] = ?"""
IMPACT = """EXACT momentum_before[N*s] = mass * v + mass2 * v2
EXACT cart_a_after_actuator[m/s] = v + action / mass
EXACT closing_speed[m/s] = max(cart_a_after_actuator - v2, v2 * 0)
EXACT contact_impulse[N*s] = mass * mass2 * (1 + e) * closing_speed / (mass + mass2)
APPROXIMATE predicted[m/s] = v2 + contact_impulse / mass2 + ?
APPROXIMATE ideal_action[N*s] = mass * (v2 - v) + (goal - v2) * (mass + mass2) / (1 + e) + ?
UNKNOWN unmodeled_contact_impulse[N*s] = ?"""
ARM = """EXACT r2[m] = l2 / 2
EXACT coupling[kg*m^2] = mass2 * l1 * r2
EXACT d[kg*m^2] = mass2 * (l2^2/12 + r2^2)
EXACT b[kg*m^2] = d + coupling * cos(q2)
EXACT a[kg*m^2] = (mass/3 + mass2)*l1^2 + d + 2*coupling*cos(q2)
EXACT coriolis_1[N*m] = -coupling*sin(q2)*(2*v*v2+v2^2)
EXACT coriolis_2[N*m] = coupling*sin(q2)*v^2
EXACT gravity_2[N*m] = mass2*r2*gravity*sin(q1+q2)
EXACT bias_1[N*m] = (mass/2+mass2)*l1*gravity*sin(q1) + gravity_2 + damping*v + coriolis_1
EXACT bias_2[N*m] = gravity_2 + damping*v2 + coriolis_2
EXACT effective_inertia[kg*m^2] = a - b*b/d
EXACT shoulder_load[N*m] = bias_1 - b*bias_2/d
APPROXIMATE predicted[rad/s^2] = (action - shoulder_load) / effective_inertia + ?
APPROXIMATE ideal_action[N*m] = effective_inertia * goal + shoulder_load + ?
UNKNOWN unmodeled_torque[N*m] = ?"""
CODE=dict(zip(("block","incline","spring","impact","arm"),(BLOCK,INCLINE,SPRING,IMPACT,ARM)))
TERMS={
    "block":("dry_force","linear_force","quadratic_force","required_net_force"),
    "incline":("gravity_along","normal_load","friction_along","required_net_force"),
    "spring":("spring_force","damping_force","quadratic_force","required_net_force"),
    "impact":("momentum_before","closing_speed","contact_impulse"),
    "arm":("effective_inertia","shoulder_load","gravity_2"),
}
ACTION_NAME={"impact":"impulse","arm":"shoulder_torque"}


def measurements(p):
    return {("quadratic" if k=="quad" else k):v for k,v in p.items()}


@lru_cache
def blueprint(system,keys,mode):
    units={k:UNITS[k] for k in keys}
    if system=="arm":
        units.update(v="rad/s",v2="rad/s",damping="N*m*s/rad")
    units["goal"]=GOAL_UNIT.get(system,"m/s^2")
    units.update(action=ACTION_UNIT.get(system,"N"),gravity="m/s^2")
    lines=CODE[system]
    mode_note="nominal calibrated coefficients"
    if mode=="missing":
        mode_note="reserved relationship removed"
        if system in ("block","spring"):
            lines=lines.replace(" + quadratic_force","").replace("quadratic * abs(v) * v","quadratic * abs(v) * v * 0")
        elif system=="incline":
            lines=lines.replace("mass * gravity * sin(angle)","mass * gravity * sin(angle) * 0")
        elif system=="impact":
            lines=lines.replace("(1 + e)","(1 + 0*e)")
        elif system=="arm":
            lines=lines.replace(" + coriolis_1","").replace(" + coriolis_2","")
    if mode=="wrong":
        mode_note="intervention"
        lines=(lines.replace("required_net_force + known_resistance","required_net_force - known_resistance")
               .replace("(action - known_resistance)","(action + known_resistance)")) if system in (
                   "block","incline","spring") else lines.replace("(1 + e)","(1 + e*0 + .92)") if system=="impact" else (
                   lines.replace("effective_inertia * goal + shoulder_load","effective_inertia * goal - shoulder_load")
                   .replace("(action - shoulder_load)","(action + shoulder_load)"))
    if mode=="numeric":
        mode_note="coefficient intervention"
        if system in ("block","incline"):
            lines=lines.replace("mu *","(mu + .15) *")
        elif system=="spring":
            lines=lines.replace("damping * v","1.55 * damping * v")
        elif system=="impact":
            lines=lines.replace("(1 + e)","(1 + .65*e)")
        elif system=="arm":
            lines=lines.replace("damping*v","1.55*damping*v")
    src="\n".join([*(f"INPUT {k}[{v}]" for k,v in units.items()),lines])
    graph=Program(src)
    output_units={line.split("[")[0].split()[-1]:line.split("[")[1].split("]")[0] for line in lines.splitlines()}
    return graph,lines.splitlines(),units,output_units,mode_note


def inputs(case,p,action):
    return dict(measurements(p),gravity=G,action=action)


def execute(case,p,action,mode="base"):
    obs=inputs(case,p,action)
    graph,_,units,outputs,_=blueprint(case.system,tuple(measurements(p)),mode)
    values=graph({k:np.asarray(obs[k],dtype=float) for k in graph.inputs})
    return {row.name:dict(status="UNKNOWN" if row.mode=="UNKNOWN" else "PHYSICALLY_ESTIMATED" if row.mode=="APPROXIMATE"
                         else "KINEMATICALLY_DERIVED" if row.name in ("closing_speed","cart_a_after_actuator")
                         else "PHYSICALLY_DERIVED",
                         calculation=row.mode,unit=outputs[row.name],
                         dependencies=graph.dependencies[row.name],
                         value=None if row.mode=="UNKNOWN" else float(values[row.name])) for row in graph.graph}


def round_values(d):
    return {k:round(v,5) if isinstance(v,(int,float)) else v for k,v in d.items()}


def queried_fields(case,p,action,representation,mode="base"):
    obs=inputs(case,p,action)
    graph,laws,units,output_units,note=blueprint(case.system,tuple(measurements(p)),mode)
    label=ACTION_NAME.get(case.system,"applied_force")
    common=dict(outcome_unit=GOAL_UNIT.get(case.system,"m/s^2"),command_name=label,
                command_limit=CAP[case.system])
    if representation!="I":
        common["environment"]=CONTEXT[case.system]
    if representation in ("A","B","C","K"):
        common.update(observations=round_values(obs),observation_units=units,
                      original_command=round(action,5))
    else:
        common.update(MEASURED={k:{"value":round(v,5),"unit":units[k]} for k,v in obs.items() if k not in ("goal","action")},
                      COMMANDED={"local_objective":{"value":round(p["goal"],5),"unit":units["goal"]},
                                 label:{"value":round(action,5),"unit":units["action"]}})
    if representation=="B":
        common["equations"]=laws
    if representation=="K":
        candidates={f"{k}*{other}":v*obs[other] for k,v in obs.items() for other in ("mass","v","gravity","goal")
                    if k!=other and k not in ("action",) and (k in ("mass","mu","v","k","drag","damping","goal","quadratic","external"))}
        common["calculator_products"]=round_values(candidates)
    if representation not in ("A","B","K"):
        evaluation=execute(case,p,action,mode)
        fields=(*TERMS[case.system],"predicted","ideal_action")
        if representation=="C":
            common["evaluated_numbers"]={k:[round(evaluation[k]["value"],5),output_units[k]] for k in fields}
        else:
            common["EVALUATED_PHYSICS"]={k:{**v,"value":None if v["value"] is None else round(v["value"],5)}
                                         for k,v in evaluation.items() if k in fields or v["status"]=="UNKNOWN"}
            common["prediction_note"]="Predicted outcome is a modeled value for the current command. It is an estimate."
    return common
