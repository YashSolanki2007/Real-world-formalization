"""Verify batched Go1 transitions on the pinned CUDA MJX-Warp backend."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp

from v24.train import environment


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if jax.default_backend()!="gpu":
        raise RuntimeError(f"Expected CUDA for the batched simulation check: {jax.devices()}")
    env=environment("warp")
    n=128
    initial=jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(17),n))
    advance=jax.jit(jax.vmap(env.step))
    u=jnp.zeros((n,12)).at[:,1::3].set(jnp.linspace(-.2,.2,n)[:,None])
    state=advance(initial,u)
    jax.block_until_ready(state.data.qpos)
    begin=perf_counter()
    for _ in range(50):
        state=advance(state,u)
    result=jax.block_until_ready(state.data.qpos)
    if not bool(jnp.isfinite(result).all()):
        raise RuntimeError("Non-finite transition in MJX-Warp.")
    args.out.write_text(json.dumps({"device":str(jax.devices()[0]),"engine":"MJX-Warp","lanes":n,
        "control_ticks":50,"interactions":n*50,"seconds":perf_counter()-begin,
        "mean_absolute_state_change":float(jnp.mean(jnp.abs(result-initial.data.qpos)))},indent=2)+"\n")


if __name__=="__main__":
    main()
