"""Inference-only ablations for the original gridworld study."""
from dataclasses import dataclass
import time

import numpy as np
import torch

from .data import START, STRATEGY_SEMANTICS, encode
from .environment import (Action, COLLISION, ENTERED, ORDER, RESTRICTED, WRONG_PICK,
                          WRONG_SELECTION, counts, dynamic_observation, transition, transition_many)
from .evaluate import Outcome, audit, batch_inputs, cast, details, means
from .formal import COLOR_ID, Interpreter
from .model import entropy


LAMBDAS = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0)
GROUP = "neural-symbolic-contribution-ablation"
PROJECT = "formal-strategy-world-models"
MAX_CACHE = 300_000


@dataclass(frozen=True)
class Setting:
    model: str
    seed: int | None
    level: int
    strength: float
    selection: str = "greedy"

    @property
    def key(self):
        return f"{self.model}/{self.seed}/{self.level}/{self.strength:g}/{self.selection}"


def weak_score(layout, strategy, targets, order, avoid, state, level):
    """Immediate rule events and optionally immediate goal progress, without a distance oracle."""
    before = counts(layout, state)
    active = [c for c, goal in targets.items() if before[c] < goal]
    if order:
        active = [c for c in order if c in active][:1]
    scores = np.zeros(len(Action), dtype=np.float32)
    for a in Action:
        following = transition(layout, state, a)
        pickup = following.carrying >= 0 and following.carrying != state.carrying
        color = layout.colors[following.carrying] if pickup else None
        new_counts = counts(layout, following) if a == Action.DROP else before
        collision = a < Action.PICK and layout.neighbors[state.agent][a] < 0
        restricted = (a < Action.PICK and not collision and
                      layout.terrain[following.agent] == RESTRICTED)
        overshoot = any(new_counts[c] > goal and new_counts[c] > before[c] for c, goal in targets.items())
        violate = ((strategy.collision_free and collision) or (strategy.restricted and restricted)
                   or color in avoid or overshoot)
        out_of_order = color in order and any(before[c] < targets[c] for c in order[:order.index(color)])
        scores[a] = -5 * violate - 5 * out_of_order
        if level == 2:
            scores[a] += 2.4 * sum(new_counts[c] > before[c] for c in active)
            if pickup:
                scores[a] += 1.5 if color in active else -1.6
    return scores


class ScoreBank:
    def __init__(self):
        self.contexts = {}
        self.weak_fields = {}
        self.scores = {}

    def context(self, episode):
        label = (id(episode.layout), episode.key)
        ctx = self.contexts.get(label)
        if ctx is None:
            ctx = Interpreter(episode.layout, STRATEGY_SEMANTICS[episode.key])
            self.contexts[label] = ctx
        return ctx

    def score(self, episode, state, level):
        key = (id(episode.layout), episode.key, state, level)
        cached = self.scores.get(key)
        if cached is not None:
            return cached, True
        if level == 3:
            result = self.context(episode).reference(state, temperature=1.0)[3]
        else:
            label = key[:2]
            fields = self.weak_fields.get(label)
            if fields is None:
                strategy = STRATEGY_SEMANTICS[episode.key]
                targets = {COLOR_ID[q.color]: q.count if q.count is not None else
                           episode.layout.colors.count(COLOR_ID[q.color]) for q in strategy.goals}
                fields = (strategy, targets, tuple(COLOR_ID[c] for c in strategy.order),
                          frozenset(COLOR_ID[c] for c in strategy.avoid))
                self.weak_fields[label] = fields
            result = weak_score(episode.layout, *fields, state, level)
        if len(self.scores) < MAX_CACHE:
            self.scores[key] = result
        return result, False


def numpy_probs(logits):
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def scale(values):
    centered = values - values.mean(axis=1, keepdims=True)
    return np.sqrt(np.square(centered).mean(axis=1))


def install_history(episodes, states, previous, old_actions, indices, static, device):
    batch = {}
    for name, seq in (("", states), ("prev_", previous)):
        grids, scalars = zip(*(dynamic_observation(ep.layout, s) for ep, s in zip(episodes, seq)))
        batch[name + "grid"] = torch.as_tensor(np.stack(grids), device=device)
        batch[name + "scalar"] = torch.as_tensor(np.stack(scalars), device=device)
    batch.update(terrain=static["terrain"][indices], initial=static["initial"][indices],
                 previous=torch.as_tensor(old_actions, device=device))
    return batch


@torch.inference_mode()
def rollout(episodes, setting, model, bank, *, sample=False, seed=144, edit_group_size=None, horizon=None,
            record_initial=False):
    start = time.perf_counter()
    horizon = horizon or (156 if episodes[0].layout.size > 8 else 112)
    ctx = [bank.context(e) for e in episodes]
    outputs = [Outcome(e, [e.layout.init], [], [], []) for e in episodes]
    active = list(range(len(episodes)))
    use_model = model is not None
    use_scores = setting.strength > 0 and setting.level > 0
    sample = sample or setting.selection == "random"
    uniforms = None
    if sample:
        block = edit_group_size or len(episodes)
        if len(episodes) % block != 0:
            raise ValueError("Each edit group must have the same number of paired episodes")
        uniforms = np.tile(np.random.default_rng(seed).random((horizon, block)), (1, len(episodes)//block))
    if use_model:
        device = next(model.parameters()).device
        kind = setting.model if setting.model in "ABCDE" else "D"
        instruction = torch.as_tensor(np.stack([encode(c.strategy, kind) for c in ctx]), device=device)
        initial = [e.layout.init for e in episodes]
        static = batch_inputs(episodes, initial, initial, [START] * len(episodes), device)
    total = {"neural_s": 0.0, "symbolic_s": 0.0, "decision_s": 0.0, "env_s": 0.0,
             "actions": 0, "symbolic_calls": 0, "cache_hits": 0, "neural_rms_sum": 0.0,
             "symbolic_rms_sum": 0.0}
    initial_records = []
    for step in range(horizon):
        if not active:
            break
        cases = [episodes[i] for i in active]
        current = [outputs[i].states[-1] for i in active]
        n = len(active)
        scores = None
        if use_scores:
            t = time.perf_counter()
            looked_up = [bank.score(e, s, setting.level) for e, s in zip(cases, current)]
            scores, hits = zip(*looked_up)
            scores = np.stack(scores)
            total["symbolic_s"] += time.perf_counter() - t
            total["symbolic_calls"] += n
            total["cache_hits"] += sum(hits)
            total["symbolic_rms_sum"] += float(scale(scores).sum())
        raw = None
        if use_model:
            t = time.perf_counter()
            prev = [outputs[i].states[max(0, len(outputs[i].states)-2)] for i in active]
            old = [outputs[i].actions[-1] if outputs[i].actions else START for i in active]
            indices = torch.as_tensor(active, device=device)
            batch = install_history(cases, current, prev, old, indices, static, device)
            with cast(device):
                encoded, _ = model.encode(batch, instruction[indices])
            raw = encoded.float()
            torch.cuda.synchronize(device)
            total["neural_s"] += time.perf_counter() - t
        t = time.perf_counter()
        if use_model:
            logits = raw
            if use_scores:
                logits = logits + setting.strength * torch.as_tensor(scores, device=device)
            probs = logits.softmax(-1)
            if sample:
                u = torch.as_tensor(uniforms[step, active], device=device, dtype=probs.dtype)
                action = (u[:, None] > probs.cumsum(-1)).sum(-1).clamp_max(len(Action)-1)
            else:
                action = logits.argmax(-1)
            centered = raw - raw.mean(dim=1, keepdim=True)
            rms = centered.square().mean(dim=1).sqrt()
            actions = action.cpu().tolist()
            ent = entropy(probs).cpu().tolist()
            total["neural_rms_sum"] += float(rms.sum())
            if record_initial and step == 0:
                raw_array, p_array = raw.cpu().numpy(), probs.cpu().numpy()
        else:
            logits = setting.strength * scores if scores is not None else np.zeros((n, len(Action)), np.float32)
            probs = numpy_probs(logits)
            if sample:
                u = uniforms[step, active].astype(np.float32)
                action = (u[:, None] > probs.cumsum(axis=1)).sum(axis=1).clip(0, len(Action)-1)
            else:
                action = logits.argmax(axis=1)
            actions = action.tolist()
            ent = (-(probs * np.log(np.maximum(probs, 1.0e-12))).sum(axis=1)).tolist()
            if record_initial and step == 0:
                raw_array, p_array = np.zeros_like(probs), probs
        if record_initial and step == 0:
            for i in range(n):
                initial_records.append({"raw_neural_logits": raw_array[i].tolist(),
                                        "symbolic_scores": scores[i].tolist() if scores is not None else None,
                                        "final_action_probabilities": p_array[i].tolist()})
        total["decision_s"] += time.perf_counter() - t
        t = time.perf_counter()
        following = transition_many([e.layout for e in cases], current, actions)
        alive = []
        for index, state, action, h, physical in zip(active, current, actions, ent, following):
            next_state = ctx[index].verify_transition(state, physical, action)
            outputs[index].states.append(next_state)
            outputs[index].actions.append(action)
            outputs[index].entropy.append(h)
            if not ctx[index].result(next_state)[0]:
                alive.append(index)
        active = alive
        total["env_s"] += time.perf_counter() - t
        total["actions"] += n
    total["wall_s"] = time.perf_counter() - start
    return outputs, total, initial_records


def combine_timing(*inputs):
    return {key: sum(x[key] for x in inputs) for key in inputs[0]}


def timing_fields(total):
    n = max(1, total["actions"])
    return {"steps_per_second": n / total["wall_s"], "inference_us_per_action": 1e6 * total["wall_s"] / n,
            "neural_us_per_action": 1e6 * total["neural_s"] / n,
            "symbolic_us_per_action": 1e6 * total["symbolic_s"] / n,
            "decision_us_per_action": 1e6 * total["decision_s"] / n,
            "environment_us_per_action": 1e6 * total["env_s"] / n,
            "cache_hit_rate": total["cache_hits"] / total["symbolic_calls"] if total["symbolic_calls"] else None,
            "neural_centered_rms": total["neural_rms_sum"] / n,
            "symbolic_centered_rms": total["symbolic_rms_sum"] / n,
            "wall_seconds": total["wall_s"]}


def edit_result(before, after):
    s0, s1 = (STRATEGY_SEMANTICS[e.key] for e in (before.episode, after.episode))
    layout = before.episode.layout
    original_stats, edited_stats = details(before), details(after)
    (_, _, old_success), _ = audit(layout, before.actions, s1)
    _, new_under_old = audit(layout, after.actions, s0)
    mask = (COLLISION if s0.collision_free and s1.collision_free else 0)
    mask |= ENTERED if s0.restricted and s1.restricted else 0
    mask |= ORDER if s0.order and s0.order == s1.order else 0
    mask |= WRONG_SELECTION if s0.nearest and s1.nearest and s0.goals == s1.goals else 0
    unchanged_avoid = frozenset(COLOR_ID[c] for c in set(s0.avoid) & set(s1.avoid))
    avoid_ok = all(layout.colors[s.carrying] not in unchanged_avoid for s in after.states if s.carrying >= 0)
    unchanged_goals = [q for q in s0.goals if q in s1.goals]
    deposited = counts(layout, after.states[-1])
    goals_ok = all(deposited[COLOR_ID[q.color]] == (q.count or layout.colors.count(COLOR_ID[q.color]))
                   for q in unchanged_goals)
    changed = before.actions != after.actions
    return {**edited_stats, "original_success": original_stats["success"], "old_under_edit_success": old_success,
            "unchanged_invariant_retention": not bool(new_under_old.flags & mask) and avoid_ok,
            "unchanged_goal_retention": goals_ok if unchanged_goals else None,
            "appropriate_change": edited_stats["success"] and not old_success and changed,
            "behavior_changed": changed}


@torch.inference_mode()
def expert_scale(model, kind, episodes, bank):
    states, previous, old, copies, scores = [], [], [], [], []
    start = time.perf_counter()
    for ep in episodes:
        for t in sorted({0, len(ep.actions)//3, (2*len(ep.actions))//3}):
            copies.append(ep)
            states.append(ep.states[t])
            previous.append(ep.states[max(0, t-1)])
            old.append(ep.actions[t-1] if t else START)
            scores.append(bank.context(ep).reference(ep.states[t], temperature=1.0)[3])
    symbol_s = time.perf_counter()-start
    if model is None:
        neural = 0.0
    else:
        device = next(model.parameters()).device
        with cast(device):
            batch = batch_inputs(copies, states, previous, old, device)
            instructions = torch.as_tensor(np.stack([encode(STRATEGY_SEMANTICS[ep.key], kind) for ep in copies]),
                                           device=device)
            logits, _ = model.encode(batch, instructions)
        neural = float(scale(logits.float().cpu().numpy()).mean())
    symbolic = float(scale(np.stack(scores)).mean())
    return {"states": len(states), "neural_centered_rms": neural, "symbolic_centered_rms": symbolic,
            "symbolic_to_neural_rms": symbolic/neural if neural else None,
            "reference_us_per_state": 1e6*symbol_s/len(states)}


def bootstrap(values, *, blocks=None, draws=5000):
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(7241)
    if blocks is None:
        blocks = [np.arange(len(x))]
    rows = [idx[rng.integers(0, len(idx), size=(draws, len(idx)))] for idx in blocks]
    sampling = x[np.concatenate(rows, axis=1)].mean(axis=1)
    return [float(x.mean()), *np.quantile(sampling, (.025, .975)).tolist()]


def diverse(outcomes, repeats):
    records = []
    for offset in range(0, len(outcomes), repeats):
        group = outcomes[offset:offset+repeats]
        successes = [tuple(o.actions) for o in group if details(o)["success"]]
        records.append({"sample_success": len(successes)/repeats, "distinct_successful_paths": len(set(successes)),
                        "unique_fraction_among_successes": len(set(successes))/len(successes) if successes else None})
    return means(records)


def summarize(rows, total, blocks=None):
    return {"n": len(rows), **means(rows), **timing_fields(total),
            "success_ci": bootstrap([r["success"] for r in rows], blocks=blocks)}
