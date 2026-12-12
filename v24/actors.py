"""Load the deterministic mean action from a frozen Brax actor."""

import base64
import json
from pathlib import Path
import pickle

import jax.numpy as jp
import numpy as np
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks
import jax


def network(width, observation, action):
    return networks.make_ppo_networks({"state": observation}, action,
                                       preprocess_observations_fn=running_statistics.normalize,
                                       policy_hidden_layer_sizes=(width, width, width),
                                       policy_obs_key="state", value_obs_key="state")


def actor(path, width, observation, action):
    if Path(path).suffix == ".json":
        return public_actor(path)
    with Path(path).open("rb") as stream:
        params = pickle.load(stream)
    infer = networks.make_inference_fn(network(width, observation, action))(params, deterministic=True)
    rng = jax.random.PRNGKey(0)

    def apply(obs):
        return infer({"state": obs}, rng)[0]
    return apply


def public_actor(path):
    spec = json.loads(Path(path).read_text())
    if spec["env_name"] != "Go1JoystickFlatTerrain" or spec["observation_size"]["state"] != 48:
        raise ValueError("Expected a 48-input Go1 joystick export.")
    weights = []
    for layer in spec["policy"]["layers"]:
        if layer["encoding"] != "base64-f32-le":
            raise ValueError("Unsupported public export encoding.")
        arrays = [jp.asarray(np.frombuffer(base64.b64decode(layer[k], validate=True), "<f4").reshape(layer[k+"_shape"]))
                  for k in ("kernel", "bias")]
        weights.append(arrays)
    mean, scale = (jp.asarray(spec["normalizer"][key]["state"]) for key in ("mean", "std"))

    def apply(obs):
        hidden = (obs-mean)/scale
        for w, b in weights[:-1]:
            hidden = jax.nn.silu(hidden@w+b)
        return jp.tanh((hidden@weights[-1][0]+weights[-1][1])[..., :12])
    return apply


def counts(path):
    if path is None:
        return {"actor": 0, "deterministic": 0}
    path = Path(path)
    if path.suffix == ".json":
        spec = json.loads(path.read_text())
        dims = [l["kernel_shape"] for l in spec["policy"]["layers"]]
    else:
        with path.open("rb") as stream:
            _, policy = pickle.load(stream)
        layers = policy["params"]
        dims = [layers[name]["kernel"].shape for name in sorted(layers)]
    saved = sum((a+1)*b for a,b in dims)
    a,b = dims[-1]
    return {"actor": saved, "deterministic": saved-(a+1)*(b//2)}
