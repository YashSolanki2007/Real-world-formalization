"""Shared prediction encoder and residual, pure dynamics and proposal controls."""

import jax
import jax.numpy as jnp
from flax import linen as nn


PREDICTIONS=5
TOKENS=7
WIDTH=36
TEACHER_TEMP=.045


def scoring(y,desired,actions,lib=jnp):
    vx,yaw,tilt,gap,slip=(y[...,i] for i in range(PREDICTIONS))
    return (1.10*(vx-desired[...,None,0])**2 + .60*(yaw-desired[...,None,2]/1.2)**2
            + .68*tilt**2+.23*slip**2+.20*lib.maximum(0.,.28-gap)**2
            + 2.4*((actions-actions[...,:1,:])**2).mean(axis=-1))


class Encoder(nn.Module):
    width: int=12

    @nn.compact
    def __call__(self,records):
        key=jnp.broadcast_to(jnp.eye(TOKENS),(*records.shape[:-2],TOKENS,TOKENS))
        typed=jnp.concatenate((records,key),axis=-1)
        embedded=nn.silu(nn.Dense(self.width)(typed))
        embedded=nn.silu(nn.Dense(self.width)(embedded))
        # Missing exact quantities have no effect; UNKNOWN prediction slots remain queryable.
        active=jnp.maximum(records[...,1],records[...,3])[...,None]
        pooled=jnp.sum(embedded*active,axis=-2)/jnp.maximum(1.,jnp.sum(active,axis=-2))
        return embedded,pooled


def shared(proprio,raw,actions,goal):
    values=jnp.concatenate((jnp.clip(proprio,-12.,12.)*.45,
                            jnp.clip(raw/jnp.array([1.,2.,.4,.08,.8,5.,8.,3.,1.,.13,.06,1.,80.,65.,
                                                    .15,.15,.35,.8,.1]),-5.,5.),
                            goal),axis=-1)
    tiled=jnp.broadcast_to(values[...,None,:],(*actions.shape[:-1],values.shape[-1]))
    return jnp.concatenate((tiled,actions),axis=-1)


class Dynamics(nn.Module):
    width: int=WIDTH

    @nn.compact
    def __call__(self,proprio,raw,actions,goal,records):
        encoded,set_pool=Encoder()(records)
        context=nn.silu(nn.Dense(self.width)(jnp.concatenate((shared(proprio,raw,actions,goal),set_pool),axis=-1)))
        context=nn.silu(nn.Dense(self.width)(context))
        token=encoded[...,:PREDICTIONS,:]
        broadcast=jnp.broadcast_to(context[...,None,:],(*token.shape[:-1],self.width))
        combined=nn.silu(nn.Dense(22)(jnp.concatenate((broadcast,token),axis=-1)))
        out=nn.Dense(4)(combined)
        base=records[...,:PREDICTIONS,0]
        residual=out[...,:2]*records[...,:PREDICTIONS,3,None]
        mean=base[...,None]+residual
        sigma=jnp.where(records[...,:PREDICTIONS,3,None]>0,.065+nn.softplus(out[...,2:]),
                        records[...,:PREDICTIONS,2,None])
        return mean,sigma,residual


class Proposal(nn.Module):
    width: int=WIDTH

    @nn.compact
    def __call__(self,proprio,raw,actions,goal,records):
        _,set_pool=Encoder()(records)
        body=nn.silu(nn.Dense(self.width)(jnp.concatenate((shared(proprio,raw,actions,goal),set_pool),axis=-1)))
        body=nn.silu(nn.Dense(self.width)(body))
        return nn.Dense(1)(body).squeeze(-1)


def absent(records):
    empty=jnp.zeros_like(records)
    return empty.at[...,:PREDICTIONS,3].set(1.)


def context_tuple(data):
    return tuple(data[k] for k in ("proprio","raw","actions","goal"))


def parameters(tree):
    return sum(leaf.size for leaf in jax.tree.leaves(tree))
