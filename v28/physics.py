"""Executable, editable environment blueprints for the independent V28 plants."""

from functools import lru_cache

import numpy as np

from v25.physics import Program
from v28.plant import DIMENSIONS, DT, NOMINAL, UNITS, requested

SHARED={"mass":"kg","mass_b":"kg","gravity":"m/s^2","time":"s","phase":"1",
        "angle":"rad","mu":"1","static_mu":"1","drag":"kg/s","quad":"kg/m",
        "spring":"N/m","damping":"kg/s","cubic":"N/m^3","drive":"N","freq":"1/s",
        "restitution":"1","other_v":"m/s","external":"N","contact":"1",
        "length":"m","length_b":"m","payload":"kg","orientation":"rad","coupling":"N/m"}
BASE=("complete","stale","omit_one","omit_many","wrong_coefficient","wrong_structure")

BLOCK="""EXACT normal_load[N] = mass * gravity * cos(angle)
EXACT grade_force[N] = mass * gravity * sin(angle)
EXACT moving_sign[1] = select(v0 > v0*0, 1, -1)
EXACT slip_friction[N] = mu * normal_load * moving_sign
EXACT parallel_force[N] = u0 - grade_force
EXACT static_limit[N] = static_mu * normal_load
EXACT friction_force[N] = select(abs(v0)>speed_floor, slip_friction, select(abs(parallel_force)<=static_limit, parallel_force, mu*normal_load*select(parallel_force>parallel_force*0,1,-1)))
EXACT drag_force[N] = drag*v0 + quad*abs(v0)*v0
EXACT nominal_resistance0[N] = nominal_mass * gravity * nominal_mu * moving_sign
EXACT modeled_load0[N] = grade_force + friction_force + drag_force
APPROXIMATE predicted0[m/s^2] = (u0 - modeled_load0)/mass + ?
UNKNOWN omitted_force0[N] = ?"""
SPRING="""EXACT spring_force[N] = spring*q0 + cubic*q0^3
EXACT damping_force[N] = damping*v0
EXACT disturbance_force[N] = drive*sin(freq*time+phase)
EXACT nominal_resistance0[N] = nominal_spring*q0 + nominal_damping*v0
EXACT modeled_load0[N] = spring_force + damping_force - disturbance_force
APPROXIMATE predicted0[m/s^2] = (u0 - modeled_load0)/mass + ?
UNKNOWN omitted_force0[N] = ?"""
IMPACT="""EXACT external_impulse[N*s] = external
EXACT before_contact[m/s] = v0+(u0+external_impulse)/mass
EXACT closing_speed[m/s] = max(before_contact-other_v,v0*0)
EXACT transfer_impulse[N*s] = contact*(1+restitution)*mass*mass_b/(mass+mass_b)*closing_speed
EXACT momentum_before[N*s] = mass*v0+mass_b*other_v
APPROXIMATE predicted0[m/s] = before_contact-transfer_impulse/mass + ?
UNKNOWN omitted_impulse0[N*s] = ?"""
ARM="""EXACT tip_com[m] = length_b * .5
EXACT mass_moment[kg*m] = mass_b*tip_com+payload*length_b
EXACT coupling_inertia[kg*m^2] = mass_moment*length
EXACT m11[kg*m^2] = mass_b*(tip_com^2+length_b^2/12)+payload*length_b^2
EXACT m01[kg*m^2] = m11 + coupling_inertia*cos(q1)
EXACT m00[kg*m^2] = (mass/3+mass_b+payload)*length^2+m11+2*coupling_inertia*cos(q1)
EXACT gravity1[N*m] = mass_moment*gravity*sin(q0+q1+orientation)
EXACT gravity0[N*m] = (mass*.5+mass_b+payload)*length*gravity*sin(q0+orientation)+gravity1
EXACT velocity_torque0[N*m] = -coupling_inertia*sin(q1)*(2*v0*v1+v1^2) + damping*v0
EXACT velocity_torque1[N*m] = coupling_inertia*sin(q1)*v0^2 + damping*v1
EXACT modeled_load0[N*m] = gravity0+velocity_torque0-external
EXACT modeled_load1[N*m] = gravity1+velocity_torque1+.35*external
EXACT determinant[kg^2*m^4] = m00*m11-m01*m01
APPROXIMATE predicted0[rad/s^2] = (m11*(u0-modeled_load0)-m01*(u1-modeled_load1))/determinant + ?
APPROXIMATE predicted1[rad/s^2] = (m00*(u1-modeled_load1)-m01*(u0-modeled_load0))/determinant + ?
UNKNOWN omitted_torque0[N*m] = ?
UNKNOWN omitted_torque1[N*m] = ?"""
COUPLED="""EXACT coupling_force[N] = coupling*(q0-q1)
EXACT support0[N] = spring*q0+damping*v0
EXACT support1[N] = spring*q1+damping*v1
EXACT drag_force0[N] = quad*abs(v0)*v0
EXACT drag_force1[N] = quad*abs(v1)*v1
EXACT drive0[N] = drive*sin(freq*time+phase)
EXACT drive1[N] = drive*cos(freq*time+phase)
EXACT modeled_load0[N] = support0+coupling_force+drag_force0-drive0
EXACT modeled_load1[N] = support1-coupling_force+drag_force1-drive1
APPROXIMATE predicted0[m/s^2] = (u0-modeled_load0)/mass + ?
APPROXIMATE predicted1[m/s^2] = (u1-modeled_load1)/mass_b + ?
UNKNOWN omitted_force0[N] = ?
UNKNOWN omitted_force1[N] = ?"""
SOURCES=dict(block=BLOCK,spring=SPRING,impact=IMPACT,arm=ARM,coupled=COUPLED)
REMOVE={"block":("drag","quad"),"spring":("cubic","drive"),"impact":("external","restitution"),
        "arm":("external","payload"),"coupled":("quad","coupling")}
MAIN={"block":"mu","spring":"damping","impact":"restitution","arm":"payload","coupled":"coupling"}


def schema(system):
    dims=DIMENSIONS[system]
    x={k:SHARED[k] for k in NOMINAL[system]}
    x.update(gravity="m/s^2",time="s",phase="1")
    if system=="block":
        x.update(nominal_mass="kg",nominal_mu="1",speed_floor="m/s")
    if system=="spring":
        x.update(nominal_spring="N/m",nominal_damping="kg/s")
    if system=="impact":
        x["external"]="N*s"
    angular=system=="arm"
    if angular:
        x.update(damping="N*m*s/rad",external="N*m")
    for i in range(dims):
        x.update({f"q{i}":"rad" if angular else "m",f"v{i}":"rad/s" if angular else "m/s",
                  f"goal{i}":"rad/s" if angular else "m/s",f"target_a{i}":"rad/s^2" if angular else "m/s^2",
                  f"u{i}":UNITS[system]})
    return x


def program_source(system,profile):
    x=SOURCES[system]
    if profile=="wrong_structure":
        shifts={
            "block":("grade_force + friction_force + drag_force","-grade_force + friction_force - drag_force"),
            "spring":("spring_force + damping_force - disturbance_force","spring_force - damping_force + disturbance_force"),
            "impact":("before_contact-transfer_impulse/mass","before_contact+transfer_impulse/mass"),
            "arm":("gravity0+velocity_torque0-external","-gravity0+velocity_torque0-external"),
            "coupled":("support0+coupling_force+drag_force0-drive0","support0-coupling_force+drag_force0-drive0"),
        }
        x=x.replace(*shifts[system])
    # Omitted equations are removed from actuator-facing quantities rather than just mislabeled.
    if profile in ("stale","omit_one","omit_many"):
        if system=="block":
            x=x.replace("drag*v0 + quad*abs(v0)*v0","v0 * 0 * drag")
            if profile!="omit_one":
                x=x.replace("grade_force + friction_force + drag_force","friction_force + drag_force")
        if system=="spring":
            x=x.replace("spring*q0 + cubic*q0^3","spring*q0")
            if profile!="omit_one":
                x=x.replace("spring_force + damping_force - disturbance_force","spring_force + damping_force")
        if system=="impact" and profile!="omit_one":
            x=x.replace("before_contact-transfer_impulse/mass","before_contact")
        if system=="arm" and profile!="omit_one":
            x=x.replace("mass_b*tip_com+payload*length_b","mass_b*tip_com").replace("+payload*length_b^2","")
        if system=="coupled":
            x=x.replace("+drag_force0","").replace("+drag_force1","")
            if profile!="omit_one":
                x=x.replace("+coupling_force","").replace("-coupling_force","")
    return "\n".join([*(f"INPUT {k}[{u}]" for k,u in schema(system).items()),x])+"\n"


@lru_cache
def graph(system,profile):
    text=program_source(system,profile)
    outputs={line.split("[")[0].split()[-1]:line.split("[",1)[1].split("]",1)[0] for line in text.splitlines()
             if not line.startswith("INPUT")}
    return Program(text),outputs


def base_inputs(case,p,q,v,t,u,profile):
    system=case.system
    env=p.copy()
    if profile=="stale":
        env=NOMINAL[system].copy()
    if profile in ("omit_one","omit_many"):
        for field in REMOVE[system][:1 if profile=="omit_one" else 2]:
            env[field]=NOMINAL[system][field]
    if profile=="wrong_coefficient":
        key=MAIN[system]
        env[key]=1.6*env[key]+(.11 if key=="restitution" else .12)
        if system=="block":
            env["static_mu"]=1.15*env["mu"]
    data=dict(env,gravity=9.81,time=t,phase=case.phase)
    if system=="block":
        data.update(nominal_mass=NOMINAL[system]["mass"],nominal_mu=NOMINAL[system]["mu"],speed_floor=.00001)
    if system=="spring":
        data.update(nominal_spring=NOMINAL[system]["spring"],nominal_damping=NOMINAL[system]["damping"])
    desired=requested(case,v)
    for i in range(DIMENSIONS[system]):
        data.update({f"q{i}":q[i],f"v{i}":v[i],f"goal{i}":case.goal[i],f"target_a{i}":desired[i],f"u{i}":u[i]})
    return data


def evaluate(case,p,q,v,t,u,profile):
    g,units=graph(case.system,profile)
    data=base_inputs(case,p,q,v,t,u,profile)
    raw=g({k:np.asarray(data[k],dtype=float) for k in g.inputs})
    out={k:float(val) for k,val in raw.items()}
    return data,out,units


@lru_cache(maxsize=2048)
def partial_graph(system,profile,names):
    full,_=graph(system,profile)
    needed=set()
    def include(name):
        if name in needed:
            return
        needed.add(name)
        for dependency in full.dependencies.get(name,()):
            include(dependency)
    for name in names:
        include(name)
    decl=[]
    for line in program_source(system,profile).splitlines():
        name=line.split("[",1)[0].split()[-1]
        if name in needed:
            decl.append(line)
    return Program("\n".join(decl))


def selected(case,p,q,v,t,u,profile,names):
    parser=partial_graph(case.system,profile,tuple(sorted(names)))
    inputs=base_inputs(case,p,q,v,t,u,profile)
    return parser({k:np.asarray(inputs[k]) for k in parser.inputs})


def prediction(case,p,q,v,t,u,profile):
    names=tuple(f"predicted{i}" for i in range(DIMENSIONS[case.system]))
    results=selected(case,p,q,v,t,u,profile,names)
    deriv=np.array([results[f"predicted{i}"] for i in range(DIMENSIONS[case.system])])
    return deriv if case.system=="impact" else np.asarray(v)+DT*deriv


def discrepancy(case,p,q,v,t,u,observed,profile):
    vals,results,_=evaluate(case,p,q,v,t,u,profile)
    delta=np.asarray(observed)-prediction(case,p,q,v,t,u,profile)
    if case.system=="impact":
        return np.asarray([vals["mass"]])*delta
    if case.system=="arm":
        jac=np.array([[results["m00"],results["m01"]],[results["m01"],results["m11"]]])
        return jac@delta/DT
    return np.array([vals["mass"],vals.get("mass_b",0.)])[:len(delta)]*delta/DT
