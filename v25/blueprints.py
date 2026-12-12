"""Editable math modules and their standardized prediction vocabulary."""

from dataclasses import dataclass, replace

import numpy as np

from v25.physics import Program

QUANTITIES=("velocity","yaw_rate","tilt","clearance","slip")
RAW=("vx","yaw","tip","gap","skid","ax","aw","atip","az","rise","rough","contacts",
     "load","demand","support_x","support_y","height","vz","tilt_drift")
SCALE=np.array([1.,1.2,.30,.10,.65],dtype=np.float32)
NOISE=np.array([.15,.25,.07,.045,.30],dtype=np.float32)/SCALE
HORIZON=.06


@dataclass(frozen=True)
class Recipe:
    terrain: bool=True
    traction: bool=True
    balance: bool=True
    mu: float=.48
    persistence: float=.72
    trend: bool=False
    uphill: bool=False
    unfamiliar: bool=False


DEFAULT=Recipe()
TRAIN={
    "base":DEFAULT, "low_mu":replace(DEFAULT,mu=.36), "high_mu":replace(DEFAULT,mu=.66),
    "slow":replace(DEFAULT,persistence=.35), "weak":replace(DEFAULT,persistence=.16),
    "no_terrain":replace(DEFAULT,terrain=False), "terrain_only":Recipe(traction=False,balance=False),
    "balance_only":Recipe(terrain=False,traction=False), "no_traction":replace(DEFAULT,traction=False),
    "bare":Recipe(terrain=False,traction=False,balance=False,persistence=0.),
}
EDITS={
    "numeric":replace(DEFAULT,mu=.55), "improved":replace(DEFAULT,trend=True,persistence=.92),
    "removed":replace(DEFAULT,traction=False), "structural":replace(DEFAULT,uphill=True),
    "new_combo":Recipe(terrain=False,traction=True,balance=False,mu=.48),
    "unfamiliar":replace(DEFAULT,unfamiliar=True), "wrong":replace(DEFAULT,mu=1.55,persistence=-1.3),
}
RECIPES={**TRAIN,**EDITS}
SOURCES={
    "vx":"m/s","yaw":"1/s","tip":"1","gap":"m","skid":"m/s",
    "ax":"m/s^2","aw":"1/s^2","atip":"1/s","az":"m/s",
    "rise":"m","rough":"m","contacts":"1","load":"N","demand":"N",
    "support_x":"m","support_y":"m","height":"m","vz":"m/s","tilt_drift":"1",
    "dt":"s","probe":"m","speed_scale":"m/s","angular_scale":"1/s","offset":"m",
    "push":"1","flex":"1","veer":"1","gravity":"m/s^2",
}
EXACTS=("terrain_angle","support_margin")


def source(recipe):
    notes=[f"INPUT {name}[{measure}]" for name,measure in SOURCES.items()]
    notes+=["def positive(x) = max(x, x * 0)",
            "EXACT terrain_angle[1] = atan2(rise, probe)",
            "EXACT current_clearance[m] = gap",
            "EXACT support_margin[m] = min(support_x, support_y)",
            f"APPROXIMATE traction_margin[N] = {recipe.mu:.6f} * load - demand + ?"]
    # The residual targets downstream measured traction effects. The traction
    # margin is used as a deterministic prior here to avoid redundant residuals.
    terrain=" - .80 * gravity * dt * sin(terrain_angle)" if recipe.uphill else ""
    damping=" - .10 * dt * ax * contacts" if recipe.trend else ""
    notes += [f"APPROXIMATE velocity[m/s] = vx + {recipe.persistence:.6f} * ax * dt + .40 * speed_scale * push{terrain}{damping} + ?",
              f"APPROXIMATE yaw_rate[1/s] = yaw + {recipe.persistence:.6f} * aw * dt + .28 * angular_scale * veer + ?",
              "APPROXIMATE tilt[1] = positive(tip + dt * atip + .28 * tilt_drift - .22 * support_margin / probe + .02 * abs(veer)) + ?"
              if recipe.balance else "UNKNOWN tilt[1] = ?",
              "APPROXIMATE clearance[m] = gap + .48 * az * dt - .24 * rough - .16 * rise + .14 * offset * flex + ?"
              if recipe.terrain else "UNKNOWN clearance[m] = ?",
              "APPROXIMATE slip[m/s] = .60 * skid + .48 * speed_scale * positive(-traction_margin) / max(load, .15 * demand + .01 * load) + ?"
              if recipe.traction else "UNKNOWN slip[m/s] = ?"]
    if recipe.unfamiliar:
        notes += ["EXACT specific_kinetic_energy[m^2/s^2] = .5 * vx^2"]
    return "\n".join(notes)+"\n"


def build():
    return {key:Program(source(recipe)) for key,recipe in RECIPES.items()}


def evaluate(program,raw,actions,lib=np):
    # raw has (..., features), actions (..., candidates, 12).
    shape=actions.shape[:-1]
    expand=lambda value:lib.broadcast_to(value[...,None],shape)
    inputs={name:expand(raw[...,i]) for i,name in enumerate(RAW)}
    constant=lambda n:lib.full(shape,n,dtype=lib.float32)
    bias=actions-actions[...,:1,:]
    inputs.update(dt=constant(HORIZON),probe=constant(.34),speed_scale=constant(1.),
                  angular_scale=constant(1.),offset=constant(.12),gravity=constant(9.81),
                  push=lib.mean(bias[...,1::3],axis=-1),
                  flex=-lib.mean(bias[...,2::3],axis=-1),
                  veer=lib.mean(bias[...,::3],axis=-1))
    base=program(inputs,lib=lib)
    mode={row.name:row.mode for row in program.graph}
    valid=lib.stack([lib.ones(shape,dtype=lib.float32)*float(mode[name]!="UNKNOWN") for name in QUANTITIES],axis=-1)
    output=lib.stack([base[name] for name in QUANTITIES],axis=-1)/lib.asarray(SCALE)
    noise=lib.asarray(NOISE)[None]*lib.where(valid>0,1.,2.5)
    flag=lib.broadcast_to(lib.asarray([float(mode[name]!="EXACT") for name in QUANTITIES]),output.shape)
    values=lib.stack((output,valid,noise,flag),axis=-1)
    extra_names=EXACTS
    geometry=lib.stack([base[name] for name in extra_names],axis=-1)
    marker=lib.broadcast_to(lib.asarray([float(mode["clearance"]!="UNKNOWN"),float(mode["tilt"]!="UNKNOWN")]),geometry.shape)
    exact=lib.stack((geometry*marker, marker, lib.full_like(geometry,.02),lib.zeros_like(geometry)),axis=-1)
    return lib.concatenate((values,exact),axis=-2)
