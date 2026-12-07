"""Reconstructed training and evaluation streams for uncertain gridworld."""
import hashlib
from itertools import chain
import multiprocessing as mp

import numpy as np

from .strategy import HOLDOUT, TRAIN
from .v2_environment import make_world
from .v2_model import instruction, observation_row, task_features
from .v2_protocol import Program, formal_tables, parse_program, simulation_scope, verification

TRAIN_NAMES = tuple(k for k in TRAIN if not k.startswith("near_"))
HOLD_NAMES = tuple(HOLDOUT)
STRATEGIES = {k: parse_program(Program((TRAIN | HOLDOUT)[k]).emit()) for k in (*TRAIN_NAMES, *HOLD_NAMES)}
NAMES = tuple(STRATEGIES)
EDIT_PAIRS = (("target","one_RED","one_GREEN"),("quantity","one_RED","three_R"),
              ("order","R_before_B","B_before_R"),("restriction","all_GREEN","G_restricted"),
              ("avoidance","all_RED","R_avoid_G"))


def stable_layout(obs):
    data = np.asarray((obs.terrain,obs.surface,obs.objects),dtype=np.int8).tobytes()+bytes((obs.agent,))
    return hashlib.blake2s(data,digest_size=10).hexdigest()


def task_program(name, new_rule=None):
    candidate = STRATEGIES[name]
    if new_rule == "fragile":
        return parse_program(candidate.emit()+" ; INVARIANT NOT ACQUIRE FRAGILE")
    return candidate


def _chunk(spec):
    dataset_seed,start,count = spec
    output, guide, fingerprint = [],[],[]
    rng = np.random.default_rng(np.random.SeedSequence((dataset_seed, 410, start)))
    with simulation_scope("data"):
        for i in range(start,start+count):
            program_id = i%len(TRAIN_NAMES)
            name = TRAIN_NAMES[program_id]
            program = STRATEGIES[name]
            level = (i//len(TRAIN_NAMES))%4*.10
            seed = int(rng.integers(2**61))
            world = make_world(seed,level)
            obs = world.observable()
            fingerprint.append(stable_layout(obs))
            history = []
            keep_guide = (i//(len(TRAIN_NAMES)*4))%8==0
            mode = int(rng.choice(4,p=(.52,.24,.16,.08)))
            for _ in range(64):
                row = observation_row(obs,history)
                expert = world.teacher(program)
                probability = (.04,.22,.56,1.0)[mode]
                if rng.random() < probability:
                    action = int(rng.choice(7,p=(.175,.175,.175,.175,.17,.10,.03)))
                else:
                    action = expert
                new,event = world.step(action,program,uniform=rng.random())
                row.update(expert=np.uint8(expert),action=np.uint8(action),event=np.uint8(event),
                           task_id=np.uint8(program_id),goals=np.asarray(task_features(obs,program),np.float16))
                if keep_guide:
                    table,groups,_ = formal_tables(obs,program)
                    guide.append((len(output),table[3].astype(np.float16),groups.astype(np.uint8)))
                output.append(row)
                history.append((action+1,obs.surface[obs.agent]+1,event+1))
                obs = new
                if verification(obs,program)[1]:
                    break
    if guide:
        index,scores,groups = map(np.stack,zip(*guide))
    else:
        index,scores,groups = np.empty(0,np.int64),np.empty((0,51),np.float16),np.empty((0,51),np.uint8)
    arrays = {key:np.stack([row[key] for row in output]) for key in output[0]}
    return arrays,index,scores,groups,fingerprint


def training_stream(trajectories, dataset_seed, workers):
    chunks = [(dataset_seed, i, min(144,trajectories-i)) for i in range(0,trajectories,144)]
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            rows = pool.map(_chunk,chunks)
    else:
        rows = list(map(_chunk,chunks))
    offsets = np.cumsum([0,*(len(r[0]["action"]) for r in rows[:-1])])
    examples = {key:np.concatenate([r[0][key] for r in rows]) for key in rows[0][0]}
    guide = {"index":np.concatenate([offset+r[1] for offset,r in zip(offsets,rows)]),
             "scores":np.concatenate([r[2] for r in rows]), "groups":np.concatenate([r[3] for r in rows])}
    fingerprint = list(chain.from_iterable(r[4] for r in rows))
    if len(set(fingerprint)) != trajectories:
        raise RuntimeError("Duplicate training initial state")
    return examples,guide,set(fingerprint)


def episodes(count, seed, names, noise, held=False, excluded=(), radius=None):
    rng = np.random.default_rng(seed)
    seen = set(excluded)
    rows = []
    with simulation_scope("data"):
        for i in range(count):
            name = names[i%len(names)]
            for _ in range(80):
                ident = int(rng.integers(2**61))
                world = make_world(ident,noise,held_out=held,radius=radius)
                signature = stable_layout(world.observable())
                if signature not in seen:
                    seen.add(signature)
                    rows.append(dict(seed=ident,noise=noise,held=held,task=name,
                                     signature=signature,radius=radius))
                    break
            else:
                raise RuntimeError("Could not separate evaluation layouts")
    return rows


def edits(number_per_type, seed, noise, held, excluded=()):
    names = [orig for _,orig,_ in EDIT_PAIRS for _ in range(number_per_type)]
    # Layouts are paired before applying the additional fragility restriction.
    names.extend(["one_BLUE"]*number_per_type)
    rows = episodes(len(names),seed,names,noise,held,excluded)
    pairs = []
    for i,r in enumerate(rows):
        idx = i//number_per_type
        if idx<len(EDIT_PAIRS):
            label, original, other = EDIT_PAIRS[idx]
            if r["task"] != original:
                raise RuntimeError("Unexpected edit pairing")
            edit = {**r,"task":other}
        else:
            label = "fragility_invariant"
            edit = {**r,"new_rule":"fragile"}
        pairs.append({"label":label,"original":r,"edited":edit})
    return pairs


def language_tensors(kind, device):
    import torch
    return torch.as_tensor(np.stack([instruction(STRATEGIES[k],kind) for k in NAMES]),device=device)
