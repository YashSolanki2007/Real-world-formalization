"""Supervised comparison of counterfactual pushes from matched simulator states."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import re
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from v5.artifacts import Artifacts
from v5.train import frozen_hash
from v6.interface import RULES, execute
from v6.rollout import play
from v7.formal import dot, normalize
from v8.interpreter import OP, OP_ID
from v9.control import geometry, safety_filter

from .planner import OPTIONS, Planner, PlanningMachine, refresh
from .response import FEATURES, features


CONDITION = RULES * 4
INPUTS = FEATURES + CONDITION
HORIZON = 38
SOURCES = ("compiled", "source")
SCALE = .10
MAX_CORRECTION = .16


@lru_cache(maxsize=512)
def source_features(source):
    """A fixed-width lexical encoding with explicit numeric literals."""
    out = np.zeros(CONDITION, np.float32)
    tokens = re.findall(r"[A-Za-z_][A-Za-z_0-9]*|\d*\.\d+|\d+|<=|>=|\S", source)
    literals = [float(token) for token in tokens if token[0].isdigit() or token.startswith(".") and len(token)>1]
    for i, token in enumerate(tokens):
        key = hashlib.blake2s(f"{i % 8}:{token}".encode(), digest_size=2).digest()
        out[key[0] % (CONDITION - 8)] += .25 if key[1] & 1 else -.25
    out[CONDITION-8:CONDITION-8+min(8,len(literals))] = literals[:8]
    return out


def inputs(program, observation, shape, goal, move):
    n = len(shape)
    history, commands = (np.repeat(x, OPTIONS, axis=0) for x in observation)
    physical = features(history, commands, np.repeat(shape, OPTIONS, axis=0),
                        move.body.ravel()+1, move.displacement.reshape(-1, 2)).reshape(n, OPTIONS, FEATURES)
    # Each condition has the same width, and the learned model shares weights across candidates.
    records = np.repeat(goal.records[:, None], OPTIONS, axis=1)
    semantic = np.concatenate((records[..., 2] * 5, records[..., 8], records[..., 9], move.margins * 5), axis=-1)
    lexical = np.broadcast_to(source_features(program.goal.program.source), semantic.shape)
    return {"compiled": np.concatenate((physical, semantic), axis=-1).astype(np.float32),
            "source": np.concatenate((physical, lexical), axis=-1).astype(np.float32)}


class ForcedPush(PlanningMachine):
    """Run one forced candidate through V10's interpreter and the V9 motor."""
    def __init__(self, program, bodies, directions):
        super().__init__(program, len(bodies), 1, None, False, True)
        self.bodies = bodies
        self.directions = directions
        self.called = np.zeros(len(bodies), bool)

    def select(self, index, current, state, shape, regions, ticks, meaning):
        fresh = ~self.called[index]
        selected = index[fresh]
        body = self.bodies[selected]
        requested = self.directions[selected] / .72
        refresh(current, state, shape, normalize(requested)[0], requested, selected, body)
        self.chosen[selected] = body
        self.request[selected] = requested
        self.called[selected] = True
        current.rank[index[~fresh]] = -1
        return np.where(fresh, self.bodies[index], -1)


def branch(sim, program, state, shape, hidden, regions, tick, temporal, bodies, delta, impulses):
    initial = state
    machine = ForcedPush(program, bodies, delta)
    contacts = np.zeros(len(state), bool)
    push_started = np.zeros(len(state), bool)
    stopped = np.zeros(len(state), bool)
    for offset in range(HORIZON):
        record, before = machine.step(state, shape, regions, tick+offset, temporal)
        pushing = record[:, OP] == OP_ID["PUSH"]
        stopped |= push_started & ~pushing
        push_started |= pushing
        action = geometry(state, shape, record, before.fixed_mask).teacher
        action = safety_filter(action, state, shape, before, machine.guard)
        state, hit = sim(state, shape, hidden, np.where(stopped[:, None], 0., action), impulses[offset])
        contacts |= pushing & hit[np.arange(len(state)), bodies].astype(bool)
        after = execute(program.goal, state, shape, regions, tick+offset+1, before.temporal,
                        hit[:, 3].astype(bool), derivatives=False)
        temporal = after.temporal
    row = np.arange(len(state))
    projection = dot(state[row, bodies+1, :2]-initial[row, bodies+1, :2], normalize(delta)[0])
    productive = contacts & (projection >= .32*np.linalg.norm(delta, axis=1))
    return after.terminal_cost, after.safety, productive


class Recorder:
    def __init__(self, sim, case):
        self.sim = sim
        self.case = case
        self.records = []
        self.visits = np.zeros(len(case.ids), np.int8)
        self.random = np.random.default_rng(int(case.ids[0]) ^ 718203)

    def __call__(self, program, index, observation, shape, regions, tick, goal, move, value):
        # Use all retained alternatives, with equal disturbance draws for siblings.
        valid = np.isfinite(value)
        retained = np.flatnonzero((valid.sum(1) > 1) & (self.visits[index] < 4))
        if not len(retained):
            return np.zeros_like(value)
        self.visits[index[retained]] += 1
        candidates = valid[retained]
        groups, slots = np.where(candidates)
        decision = retained[groups]
        impulse = np.zeros((HORIZON, len(retained), 5, 2), np.float32)
        if self.case.physics == "disturbance":
            impulse[12:16, :, 1:4] = self.random.normal(0, 2.1, (4, len(retained), 3, 2))
        realized, unsafe, contact = branch(
            self.sim, program, observation[0][decision, -1], shape[decision], self.case.hidden[index[decision]],
            regions[decision], int(tick[0]), goal.temporal.select(decision), move.body[decision, slots],
            move.displacement[decision, slots], impulse[:, groups],
        )
        # Target the discrepancy in objective cost, with explicit penalties for
        # violating a guard and spending a candidate without productive contact.
        actual = np.zeros_like(value[retained], dtype=np.float32)
        actual[groups, slots] = realized + .30*unsafe + .025*(~contact)
        safety = np.zeros_like(candidates)
        safety[groups, slots] = unsafe
        productive = np.zeros_like(candidates)
        productive[groups, slots] = contact
        features_by_source = {name: matrix[retained] for name, matrix in inputs(program, observation, shape, goal, move).items()}
        self.records.append(dict(**features_by_source, valid=candidates, actual=actual, safety=safety, productive=productive,
                                 nominal=move.terminal[retained], scene=self.case.ids[index[retained]]))
        return np.zeros_like(value)


def collect(sim, cases):
    batches = []
    for case in cases:
        recorder = Recorder(sim, case)
        play(sim, case, "record", Planner(2, ranker=recorder))
        batches.extend(recorder.records)
    if not batches:
        raise ValueError("No shared-state groups with multiple admissible candidates were collected")
    return {key: np.concatenate([batch[key] for batch in batches]) for key in batches[0]}


class RankNet(nn.Sequential):
    def __init__(self, width):
        super().__init__(nn.Linear(INPUTS, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))


@dataclass
class Ranker:
    net: RankNet
    conditioning: str
    weight: float = 1.

    @torch.inference_mode()
    def __call__(self, program, index, observation, shape, regions, tick, goal, move, value):
        matrix = inputs(program, observation, shape, goal, move)[self.conditioning]
        return self.weight*np.clip(self.net(torch.from_numpy(matrix)).squeeze(-1).numpy()*SCALE,
                                   -MAX_CORRECTION, MAX_CORRECTION)


def fit(dataset, validation, mode, width, count, seed, updates, device, root, label):
    start = time.perf_counter()
    rng = np.random.default_rng(93)
    subset = rng.permutation(len(dataset["valid"]))[:count]
    torch.manual_seed(seed)
    net = RankNet(width).to(device)
    x, valid, target, nominal = (torch.as_tensor(dataset[key][subset], device=device) for key in (mode, "valid", "actual", "nominal"))
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    for _ in range(updates):
        batch = torch.randint(len(x), (128,), device=device)
        predicted = net(x[batch]).squeeze(-1)
        present = valid[batch]
        truth = target[batch] / SCALE
        reference = nominal[batch] / SCALE
        residual = (truth-reference).clamp(-4, 4)
        prediction_gap = (predicted+reference).unsqueeze(2)-(predicted+reference).unsqueeze(1)
        target_gap = truth.unsqueeze(2)-truth.unsqueeze(1)
        compare = present.unsqueeze(2) & present.unsqueeze(1) & (target_gap.abs()>.025)
        regression = (F.smooth_l1_loss(predicted, residual, reduction="none")*present).sum()/present.sum()
        ranking = (F.softplus(-torch.sign(target_gap)*prediction_gap)*compare).sum()/compare.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        (regression + .25*ranking).backward()
        opt.step()
    model = net.cpu().eval().requires_grad_(False)
    artifact = Artifacts(root).tensor(f"checkpoints/{label}.pt", {"model": model.state_dict(), "conditioning": mode,
                                                                  "width": width, "seed": seed})
    with torch.inference_mode():
        corrections = np.clip(model(torch.from_numpy(validation[mode])).squeeze(-1).numpy()*SCALE,
                              -MAX_CORRECTION, MAX_CORRECTION)
    row = np.arange(len(corrections))
    actual = validation["actual"]
    nominal_scores = np.where(validation["valid"], validation["nominal"], np.inf)
    predicted_scores = nominal_scores+corrections
    best = np.where(validation["valid"], actual, np.inf).min(axis=1)
    details = {"seed": seed, "parameters": sum(p.numel() for p in model.parameters()), "groups": len(subset),
               "updates": updates, "seconds": time.perf_counter()-start, "checkpoint": artifact,
               "weights_hash": frozen_hash(model), "validation_groups": len(row),
               "nominal_regret": float((actual[row, nominal_scores.argmin(axis=1)]-best).mean()),
               "ranked_regret": float((actual[row, predicted_scores.argmin(axis=1)]-best).mean())}
    return Ranker(model, mode), details
