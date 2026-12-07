"""Frozen neural rollouts, paired edits, and causal prompt interventions."""
from dataclasses import dataclass, replace

import numpy as np
import torch

from .data import CONTEXT, START, STRATEGY_SEMANTICS, encode
from .environment import (Action, COLLISION, ENTERED, MAX_GRID, ORDER, WRONG_PICK,
                          WRONG_SELECTION, counts, dynamic_observation, static_observation, transition_many)
from .formal import Interpreter, expert
from .model import decode, entropy, losses
from .strategy import COLORS, task


@dataclass
class Outcome:
    episode: object
    states: list
    actions: list
    entropy: list
    predicted: list


def batch_inputs(episodes, states, previous, prev_actions, device):
    entries = [dynamic_observation(ep.layout, state) for ep, state in zip(episodes, states)]
    last = [dynamic_observation(ep.layout, state) for ep, state in zip(episodes, previous)]
    fields = {"grid": [v[0] for v in entries], "scalar": [v[1] for v in entries],
              "prev_grid": [v[0] for v in last], "prev_scalar": [v[1] for v in last],
              "initial": [dynamic_observation(ep.layout, ep.layout.init)[1][0] for ep in episodes],
              "terrain": [static_observation(ep.layout) for ep in episodes], "previous": prev_actions}
    return {key: torch.as_tensor(np.asarray(value), device=device) for key, value in fields.items()}


def cast(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


@torch.inference_mode()
def rollout(model, episodes, kind, *, guidance=False, sample=False, seed=144, alternate=False,
            prompts=None, trace=False, horizon=None):
    """Batch the policy across live episodes; apply the true environment to every action."""
    device = next(model.parameters()).device
    truth = [STRATEGY_SEMANTICS[episode.key] for episode in episodes]
    contexts = [Interpreter(episode.layout, strategy) for episode, strategy in zip(episodes, truth)]
    if prompts is None:
        prompts = truth
    enc = [np.zeros(CONTEXT, np.uint8) if p is None else encode(p, kind, alternate) for p in prompts]
    condition = torch.as_tensor(np.asarray(enc), device=device)
    rng = np.random.default_rng(seed)
    horizon = horizon or (156 if episodes[0].layout.size > 8 else 112)
    uniforms = rng.random((horizon, len(episodes))) if sample else None
    output = [Outcome(episode, [episode.layout.init], [], [], []) for episode in episodes]
    active = list(range(len(episodes)))
    # Slate and initial position remain fixed during a rollout.
    static = batch_inputs(episodes, [e.layout.init for e in episodes], [e.layout.init for e in episodes],
                          [START] * len(episodes), device)
    for step in range(horizon):
        if not active:
            break
        current = [output[i].states[-1] for i in active]
        previous = [output[i].states[max(0, len(output[i].states)-2)] for i in active]
        old_action = [output[i].actions[-1] if output[i].actions else START for i in active]
        current_fields = [dynamic_observation(episodes[i].layout, s) for i, s in zip(active, current)]
        previous_fields = [dynamic_observation(episodes[i].layout, s) for i, s in zip(active, previous)]
        batch = {}
        for prefix, fields in (("", current_fields), ("prev_", previous_fields)):
            grids, scalars = zip(*fields)
            batch[prefix + "grid"] = torch.as_tensor(np.stack(grids), device=device)
            batch[prefix + "scalar"] = torch.as_tensor(np.stack(scalars), device=device)
        indices = torch.as_tensor(active, device=device)
        batch.update(terrain=static["terrain"][indices], initial=static["initial"][indices],
                     previous=torch.as_tensor(old_action, device=device))
        with cast(device):
            logits, features = model.encode(batch, condition[indices])
        logits = logits.float()
        raw_p = logits.softmax(-1)
        if guidance:
            scores = np.stack([contexts[i].reference(s)[3] for i, s in zip(active, current)])
            logits = logits + torch.as_tensor(scores, device=device)
        if sample:
            cumulative = logits.softmax(-1).cumsum(-1)
            u = torch.as_tensor(uniforms[step, active], device=device, dtype=cumulative.dtype)
            action = (u[:, None] > cumulative).sum(-1).clamp_max(len(Action)-1)
        else:
            action = logits.argmax(-1)
        actions, h = action.cpu().tolist(), entropy(raw_p).cpu().tolist()
        predictions = None
        if trace:
            with cast(device):
                predicted_grid, predicted_scalar = decode(model.future(features, action))
            predictions = list(zip(predicted_grid.cpu().tolist(), predicted_scalar.cpu().tolist()))
        physical = transition_many([episodes[i].layout for i in active], current, actions)
        next_active = []
        for slot, (index, s, a, h0, successor) in enumerate(zip(active, current, actions, h, physical)):
            outcome = output[index]
            future = contexts[index].verify_transition(s, successor, a)
            outcome.states.append(future)
            outcome.actions.append(a)
            outcome.entropy.append(h0)
            if predictions is not None:
                outcome.predicted.append(predictions[slot])
            if not contexts[index].result(future)[0]:
                next_active.append(index)
        active = next_active
    return output


def details(outcome, strategy=None):
    episode, state = outcome.episode, outcome.states[-1]
    ctx = Interpreter(episode.layout, strategy or STRATEGY_SEMANTICS[episode.key])
    goal, compliance, success = ctx.result(state)
    expert_length = len(episode.actions)
    collected = counts(episode.layout, state)
    moves = [future.agent for future in outcome.states]
    return {
        "success": success, "goal": goal, "compliance": compliance, "hard_violation": not compliance,
        "collision": bool(state.flags & COLLISION), "restricted_entered": bool(state.flags & ENTERED),
        "order_ok": not bool(state.flags & ORDER) if ctx.order else None,
        "avoid_ok": not bool(state.flags & WRONG_PICK), "nearest_ok": not bool(state.flags & WRONG_SELECTION),
        "target_completion": sum(min(collected[c], target) for c, target in ctx.targets) /
                             max(1, sum(target for _, target in ctx.targets)),
        "steps": len(outcome.actions), "excess_steps": len(outcome.actions) - expert_length if success else None,
        "path_efficiency": expert_length / max(1, len(outcome.actions)) if success else None,
        "unique_cells": len(set(moves)), "action_entropy": float(np.mean(outcome.entropy)) if outcome.entropy else None,
        **{f"collected_{c.value.lower()}": n for c, n in zip(COLORS, collected)},
    }


def means(records):
    keys = records[0].keys()
    return {key: float(np.mean(values)) if (values := [row[key] for row in records if row[key] is not None]) else None
            for key in keys}


def audit(layout, actions, strategy):
    ctx = Interpreter(layout, strategy)
    state = layout.init
    for action in actions:
        state = ctx.step(state, action)
    return ctx.result(state), state


@torch.inference_mode()
def edits(model, pairs, kind, seed=354):
    pairs = list(pairs)
    original = rollout(model, [pair.original for pair in pairs], kind, sample=True, seed=seed)
    edited = rollout(model, [pair.edited for pair in pairs], kind, sample=True, seed=seed)
    original_summary, edited_summary, paired = [], [], []
    for before, after in zip(original, edited):
        s0, s1 = (STRATEGY_SEMANTICS[ep.key] for ep in (before.episode, after.episode))
        o, e = details(before), details(after)
        (old_goal_on_new, old_comp_on_new, old_suc_on_new), old_state_new = audit(
            before.episode.layout, before.actions, s1)
        _, new_state_old = audit(before.episode.layout, after.actions, s0)
        same_mask = (COLLISION if s0.collision_free and s1.collision_free else 0)
        same_mask |= ENTERED if s0.restricted and s1.restricted else 0
        same_mask |= ORDER if s0.order and s0.order == s1.order else 0
        same_mask |= WRONG_SELECTION if s0.nearest and s1.nearest and s0.goals == s1.goals else 0
        unchanged_avoid = set(s0.avoid) & set(s1.avoid)
        unchanged_avoid_ok = all(
            before.episode.layout.colors[state.carrying] != COLORS.index(color)
            for color in unchanged_avoid for state in after.states if state.carrying >= 0)
        unchanged_goals = {goal for goal in s0.goals if goal in s1.goals}
        final_counts = counts(after.episode.layout, after.states[-1])
        goal_retention = all(final_counts[COLORS.index(goal.color)] ==
                             (goal.count or after.episode.layout.colors.count(COLORS.index(goal.color)))
                             for goal in unchanged_goals)
        original_summary.append(o)
        edited_summary.append(e)
        paired.append({"original_success": o["success"], "edited_success": e["success"],
                       "original_execution_under_edit": old_suc_on_new, "counterfactual_compliance": e["compliance"],
                       "unchanged_invariant_retention": not bool(new_state_old.flags & same_mask) and unchanged_avoid_ok,
                       "unchanged_goal_retention": goal_retention if unchanged_goals else None,
                       "appropriate_change": e["success"] and not old_suc_on_new and before.actions != after.actions,
                       "both_successful": o["success"] and e["success"],
                       "behavior_changed": before.actions != after.actions})
    b, a = means(original_summary), means(edited_summary)
    return {"n": len(pairs), "paired": means(paired), "original": b, "edited": a,
            "delta": {key: a[key] - b[key] if a[key] is not None and b[key] is not None else None for key in b}}


def causal(model, episodes, kind, baseline):
    original = [STRATEGY_SEMANTICS[ep.key] for ep in episodes]
    shift = 1
    shuffled = original[shift:] + original[:shift]
    contradictory = [task(next(c for c in COLORS if c not in {q.color for q in s.goals}), 1) for s in original]
    removed = [replace(s, restricted=False) if s.restricted else replace(s, avoid=s.avoid[1:])
               if s.avoid else replace(s, collision_free=False) for s in original]
    single = []
    for strategy in original:
        if len(strategy.goals) == 1 and not strategy.nearest:
            goal = strategy.goals[0]
            replacement = replace(goal, count=1 if goal.count != 1 else 2)
            single.append(replace(strategy, goals=(replacement,)))
        else:
            single.append(replace(strategy, minimize=not strategy.minimize))
    output = {"original": baseline}
    for label, p, alternate in (("blank", [None]*len(original), False), ("shuffle", shuffled, False),
                                ("contradict", contradictory, False), ("one_parameter", single, False),
                                ("remove_invariant", removed, False), ("equivalent", original, True)):
        rows = rollout(model, episodes, kind, prompts=p, alternate=alternate)
        result = means([details(row) for row in rows])
        if all(p):
            result["success_under_supplied_prompt"] = float(np.mean([
                audit(row.episode.layout, row.actions, strategy)[0][2] for row, strategy in zip(rows, p)]))
        result["delta_success"] = result["success"] - baseline["success"]
        output[label] = result
    return output


def diversity(model, episodes, kind, repeats=8):
    copies = [episode for episode in episodes for _ in range(repeats)]
    outcomes = rollout(model, copies, kind, sample=True)
    values = []
    for i in range(len(episodes)):
        subset = outcomes[i*repeats:(i+1)*repeats]
        successes = [tuple(x.actions) for x in subset if details(x)["success"]]
        values.append({"sample_success": len(successes)/repeats, "distinct_successes": len(set(successes)),
                       "unique_given_success": len(set(successes))/len(successes) if successes else None,
                       "more_than_one_successful_path": len(set(successes)) > 1})
    return {"same_layouts": len(episodes), "repeats": repeats, **means(values)}


def checked_exact(grid, scalar, expected):
    g, s = expected
    return np.array_equal(grid, g) and np.array_equal(scalar, s)


@torch.inference_mode()
def dynamics(model, episodes, kind):
    """Evaluate teacher-state prediction and recursive latent-free decoded rollouts."""
    device = next(model.parameters()).device
    enc = torch.as_tensor(np.stack([encode(STRATEGY_SEMANTICS[ep.key], kind) for ep in episodes]), device=device)
    contexts = [Interpreter(e.layout, STRATEGY_SEMANTICS[e.key]) for e in episodes]
    rows = []
    for step in sorted({0, 1, 4, 7, 11, 19, 25, 32, 44, 56}):
        subset = [(i, e) for i, e in enumerate(episodes) if len(e.actions) > step]
        if not subset:
            continue
        ids, live = zip(*subset)
        now = [e.states[step] for e in live]
        prev = [e.states[max(0, step-1)] for e in live]
        old_action = [e.actions[step-1] if step else START for e in live]
        batch = batch_inputs(live, now, prev, old_action, device)
        target = [dynamic_observation(e.layout, e.states[step+1]) for e in live]
        batch["next_grid"] = torch.as_tensor(np.stack([g for g, _ in target]), device=device)
        batch["next_scalar"] = torch.as_tensor(np.stack([s for _, s in target]), device=device)
        batch["action"] = torch.as_tensor([e.actions[step] for e in live], device=device)
        ref = [contexts[i].reference(s) for i, s in zip(ids, now)]
        for name, j in (("reference", 0), ("groups", 1), ("invalid", 2)):
            batch[name] = torch.as_tensor(np.stack([x[j] for x in ref]), device=device)
        with cast(device):
            policy, latent = model.encode(batch, enc[list(ids)])
            teacher = model.future(latent, batch["action"])
            chosen = policy.argmax(-1)
            free = model.future(latent, chosen)
        _, meters = losses(policy, teacher, batch)
        g, s = (x.cpu().numpy() for x in decode(teacher))
        gf, sf = (x.cpu().numpy() for x in decode(free))
        chosen = chosen.cpu().tolist()
        for j, (i, e) in enumerate(subset):
            legal = [dynamic_observation(e.layout, contexts[i].step(now[j], a)) for a in Action]
            valid = any(checked_exact(gf[j], sf[j], state) for state in legal)
            exact = checked_exact(g[j], s[j], target[j])
            grid_acc = float((g[j].reshape(MAX_GRID, MAX_GRID)[:e.layout.size, :e.layout.size] ==
                              target[j][0].reshape(MAX_GRID, MAX_GRID)[:e.layout.size, :e.layout.size]).mean())
            rows.append({"state_accuracy_exact": exact, "state_accuracy_grid": grid_acc,
                         "agent_accuracy": s[j, 0] == target[j][1][0], "physically_impossible": not valid,
                         "action_state_consistency": checked_exact(gf[j], sf[j], legal[chosen[j]]),
                         **{key: float(value) for key, value in meters.items()}})
    recursion = {h: [] for h in (1, 5, 10, 20)}
    # Keep presentation of long-horizon results honest by only scoring episodes reaching each horizon.
    batch = batch_inputs(episodes, [e.states[0] for e in episodes], [e.states[0] for e in episodes],
                         [START]*len(episodes), device)
    for t in range(20):
        batch["action"] = torch.as_tensor([e.actions[t] if len(e.actions) > t else Action.STAY for e in episodes],
                                          device=device)
        with cast(device):
            _, forecast = model(batch, enc, batch["action"])
        next_grid, next_scalar = decode(forecast)
        batch["prev_grid"], batch["prev_scalar"], batch["previous"] = batch["grid"], batch["scalar"], batch["action"]
        batch["grid"], batch["scalar"] = next_grid, next_scalar
        if t+1 in recursion:
            g, s = next_grid.cpu().numpy(), next_scalar.cpu().numpy()
            for i, episode in enumerate(episodes):
                if len(episode.actions) > t:
                    target = dynamic_observation(episode.layout, episode.states[t+1])
                    recursion[t+1].append({"exact": checked_exact(g[i], s[i], target),
                                           "agent": s[i, 0] == target[1][0],
                                           "grid": float((g[i] == target[0]).mean())})
    return {"observations": len(rows), **means(rows),
            "multistep": {str(h): {"n": len(x), **means(x)} if x else {"n": 0} for h, x in recursion.items()}}


def planner_reference(episodes):
    values = []
    for episode in episodes:
        plan = expert(Interpreter(episode.layout, STRATEGY_SEMANTICS[episode.key]),
                      np.random.default_rng(0), deterministic=True)
        if plan:
            states, actions = plan
            values.append(details(Outcome(episode, states, actions, [], [])))
    return {"n": len(episodes), "solved": len(values), **means(values)}


def trace_record(outcome, kind):
    episode = outcome.episode
    strategy = STRATEGY_SEMANTICS[episode.key]
    context = Interpreter(episode.layout, strategy)
    stats = details(outcome)
    result = [name for name, flag in stats.items() if flag and name in ("collision", "restricted_entered")]
    if not stats["goal"]:
        result.append("incomplete goal")
    if not stats["compliance"]:
        result.append("strategy violation")
    return {"strategy": strategy.dsl(), "natural": strategy.natural(), "task": episode.key, "seed": episode.seed,
            "size": episode.layout.size, "terrain": static_observation(episode.layout).tolist(),
            "expert_actions": [int(a) for a in episode.actions], "chosen_actions": outcome.actions,
            "actual_states": [tuple(x.tolist() for x in dynamic_observation(episode.layout, s)) for s in outcome.states],
            "predicted_states": outcome.predicted, "verification": stats,
            "result": "success" if stats["success"] else ", ".join(result),
            "reference_initial": context.reference(episode.states[0])[0].tolist(), "variant": kind}
