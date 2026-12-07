"""Use the V6 frozen rollout and scorer with the V7 policy adapter."""
import time

import numpy as np
import torch

from v6.evaluate import main
from v6.interface import Temporal, compile, enforce
from v6.rollout import observation_history
from .model import Frozen, load


@torch.inference_mode()
def timing(model, fixture):
    trial = fixture.choose(np.array([0]))
    _, source, regions = trial.phase(0)
    spec = compile(source)
    states = np.repeat(trial.state[:,None], 8, axis=1)
    history = np.zeros((1,8,2), np.float32)
    ensemble = Frozen(model)
    temporal = Temporal.empty(1)
    timings = []
    for i in range(100):
        mark = time.perf_counter_ns()
        h,a = observation_history(states,history,4)
        u,_ = ensemble(h,a,trial.geometry,regions,spec,4,temporal,None,"normal")
        fixed = np.array([0 if x is None else x for x in spec.program.fixed], np.float32)
        mask = np.array([x is not None for x in spec.program.fixed],bool)
        enforce(u,fixed,mask)
        if i>=10: timings.append((time.perf_counter_ns()-mark)*1e-6)
    return {"observation_to_command_ms": float(np.median(timings)), "p95_ms": float(np.percentile(timings,95)),
            "batch": 1, "device": "CPU", "warmup": 10}


if __name__ == "__main__":
    main(load,Frozen,timing)
