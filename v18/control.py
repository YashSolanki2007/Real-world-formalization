"""Evaluate a common learned feedback policy with alternative coach handoffs."""

import argparse
from pathlib import Path
from statistics import mean
from time import monotonic
import json

import numpy as np
import torch
from torch import nn

from v5.artifacts import Artifacts
from v13.block import GRAVITY, MASS, REFERENCE_MU, STEP, advance, observation, training_data

SEEDS = (17, 29, 43)
FEATURES = ("before", "computed", "computed_numbers_masked", "neutral")
CONTEXT_WIDTH = 8


class Feedback(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(5, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, inputs):
        at_goal = inputs.clone()
        at_goal[..., 0] = 0
        return (self.net(inputs) - self.net(at_goal)).squeeze(-1)


def feedback(seed):
    torch.manual_seed(seed)
    inputs = torch.from_numpy(training_data("varied", seed, 16384)[0])
    target = 12 * inputs[:, 0]
    model = Feedback()
    adam = torch.optim.AdamW(model.parameters(), lr=.002)
    for step in range(900):
        rows = torch.randint(len(inputs), (128,))
        loss = nn.functional.mse_loss(model(inputs[rows]), target[rows])
        adam.zero_grad(set_to_none=True)
        loss.backward()
        adam.step()
    residual_rmse = float(nn.functional.mse_loss(model(inputs), target).detach().sqrt())
    return model.eval(), residual_rmse


def fit_affine(x, y, ridge):
    center = x.mean(0)
    d = x - center
    scale = np.sqrt(np.mean(np.sum(d**2, axis=-1))).clip(.0001)
    normalized = d / scale
    kernel = normalized @ normalized.T
    alpha = np.linalg.solve(kernel + ridge * np.eye(len(x)), y - y.mean())
    w = np.einsum("ij,i->j", normalized, alpha) / scale
    return w, y.mean() - np.dot(center, w)


def fit_latent(x, q, train):
    scores = []
    known = np.unique(q[train])
    for ridge in (.0001, .001, .01, .1, 1.):
        errors = []
        for held in known:
            keep = train & (q != held)
            val = train & (q == held)
            w, b = fit_affine(x[keep], q[keep] * GRAVITY, ridge)
            errors.extend((x[val] @ w + b - q[val] * GRAVITY).tolist())
        scores.append((float(np.mean(np.square(errors))), ridge))
    score, ridge = min(scores)
    w, b = fit_affine(x[train], q[train] * GRAVITY, ridge)
    predicted = np.einsum("ij,j->i", x, w) + b
    return predicted, w, b, {"ridge": ridge, "training_group_cv_rmse_mps2": score**.5}


def project_latent(values, train):
    center = values[train].mean(0)
    _, _, directions = np.linalg.svd(values[train] - center, full_matrices=False)
    basis = directions[:CONTEXT_WIDTH].T
    projection = np.einsum("ij,jk->ik", values - center, basis)
    scale = projection[train].std(0).clip(.0001)
    return (projection / scale).astype(np.float32), center, basis / scale


def scalar_context(values):
    context = np.zeros((len(values), CONTEXT_WIDTH), dtype=np.float32)
    context[:, 0] = values
    return context


def make_direct_policy():
    return nn.Sequential(nn.Linear(5 + CONTEXT_WIDTH, 32), nn.SiLU(),
                         nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))


def direct_policy(inputs, contexts, labels, steps):
    model = make_direct_policy()
    adam = torch.optim.AdamW(model.parameters(), lr=.002)
    inputs = torch.cat((inputs, contexts), dim=1)
    for rows in steps:
        loss = nn.functional.mse_loss(model(inputs[rows]).squeeze(-1), labels[rows])
        adam.zero_grad(set_to_none=True)
        loss.backward()
        adam.step()
    return model.eval()


@torch.inference_mode()
def simulate(command, rows, *, dynamics=None, prior_motor=None):
    mu = np.array([c["mu"] for c in rows])
    goals = np.array([c["target"] for c in rows])
    if dynamics is None:
        def dynamics(velocity, motor):
            return advance(velocity, motor * MASS, mu)
    if prior_motor is None:
        prior_motor = np.full_like(goals, REFERENCE_MU * GRAVITY)
    cohorts = {}
    for offset in (0., -.8, .8):
        v = goals + offset
        previous = prior_motor.copy()
        last_net = np.zeros_like(goals)
        errors = []
        commands = []
        for _ in range(20):
            obs = observation(v, goals, previous * MASS, last_net, np.ones_like(v))
            u = np.clip(command(torch.from_numpy(obs)).numpy(), -25, 25)
            new_v = dynamics(v, u)
            last_net = (new_v - v) / STEP
            previous, v = u, new_v
            commands.append(u.tolist())
            errors.append((v - goals).tolist())
        cohorts[str(offset)] = {"commands_mps2": commands, "speed_error_mps": errors}
    return cohorts


def metric(outcome, expected, mask):
    first = np.asarray(outcome["0.0"]["commands_mps2"])
    errors = np.asarray(outcome["0.0"]["speed_error_mps"])
    return {
        "first_action_mae_mps2": float(np.abs(first[0, mask] - expected[mask]).mean()),
        "first_half_second_speed_mae_mps": float(np.abs(errors[:10, mask]).mean()),
        "speed_error_at_1s_mps": float(np.abs(errors[-1, mask]).mean()),
        "recovery_from_offset_at_1s_mps": mean(
            float(np.abs(np.asarray(outcome[key]["speed_error_mps"])[-1, mask]).mean())
            for key in ("-0.8", "0.8")
        ),
    }


def split_metrics(outcome, expected, split):
    metrics = {name: metric(outcome, expected, split == name) for name in sorted(set(split))}
    held = np.isin(split, ["interpolation", "extrapolation"])
    return metrics | {"held_coefficient": metric(outcome, expected, held)}


def compare_direct_policies(store, rows, split, train, true_hold, context_by_method):
    results = {key: [] for key in context_by_method}
    for seed in SEEDS:
        inputs = torch.from_numpy(training_data("varied", seed, 16384)[0])
        torch.manual_seed(seed)
        training_cases = torch.from_numpy(np.flatnonzero(train))
        # Select the present friction independently of the measured previous transition.
        selected = training_cases[torch.randint(len(training_cases), (len(inputs),))]
        targets = torch.tensor([c["target"] for c in rows], dtype=torch.float32)
        inputs[:, 1] = targets[selected] / 10
        hold = torch.from_numpy(true_hold).float()
        labels = (hold[selected] + 12 * inputs[:, 0]).clamp(-25, 25) / 25
        steps = torch.randint(len(inputs), (1500, 128))
        for name, array in context_by_method.items():
            context = torch.from_numpy(array)
            torch.manual_seed(seed)
            model = direct_policy(inputs, context[selected], labels, steps)
            store.tensor(f"direct-{name}-{seed}.pt", model.state_dict())
            outcome = simulate(lambda obs: 25 * model(torch.cat((obs, context), dim=1)).squeeze(-1), rows)
            results[name].append({"seed": seed, "metrics": split_metrics(outcome, true_hold, split)})
    return results, sum(p.numel() for p in model.parameters())


def run(args):
    started = monotonic()
    store = Artifacts(args.out)
    coach = json.loads((args.out / "coach.json").read_text())
    rows = coach["cases"]
    split = np.array([c["split"] for c in rows])
    mu = np.array([c["mu"] for c in rows])
    true_hold = mu * GRAVITY
    train = split == "train"
    trained_bias = float(true_hold[train].mean())
    numeric = np.column_stack((mu[train], np.ones(train.sum())))
    w, b = np.linalg.lstsq(numeric, true_hold[train], rcond=None)[0]
    direct = np.array([c["actuator_acceleration_mps2"] if c["actuator_acceleration_mps2"] is not None
                       else trained_bias for c in rows])
    hints = {"observations": np.full(len(rows), trained_bias),
             "numeric_coefficient": w*mu + b, "coach_answer": direct, "oracle": true_hold}
    adapters, readout_weights = {}, {}
    contexts = {"observations": scalar_context(np.zeros_like(mu)),
                "numeric_coefficient": scalar_context(mu),
                "coach_answer": scalar_context(direct / GRAVITY)}
    with np.load(args.out / "features.npz") as features:
        for name in FEATURES:
            values = features[name].astype(float)
            hints[name], w, b, adapters[name] = fit_latent(values, mu, train)
            readout_weights[name+"_weights"] = w
            readout_weights[name+"_intercept"] = np.array(b)
            if name in ("before", "computed"):
                contexts[name], center, projection = project_latent(values, train)
                readout_weights[name+"_projection_center"] = center
                readout_weights[name+"_projection"] = projection
    # Simulate a cache that was never invalidated when the coefficient changed from 0.30.
    cache = {(c["mass"], c["target"]): index for index, c in enumerate(rows) if c["mu"] == REFERENCE_MU}
    stale = [(cache.get((c["mass"], c["target"]))) for c in rows]
    hints["computed_stale"] = np.array([hints["computed"][i] if i is not None else trained_bias for i in stale])
    results = {key: [] for key in hints}
    for seed in SEEDS:
        model, error = feedback(seed)
        store.tensor(f"feedback-{seed}.pt", model.state_dict())
        for key, suggestion in hints.items():
            hint = torch.from_numpy(suggestion)
            out = simulate(lambda obs: hint + model(obs), rows)
            results[key].append({
                "seed": seed, "shared_feedback_training_rmse_mps2": error,
                "metrics": split_metrics(out, true_hold, split),
                "rollouts": out,
            })
    store.arrays("readout_weights.npz", **readout_weights)
    direct_results, direct_parameters = compare_direct_policies(store, rows, split, train, true_hold, contexts)
    score = {}
    for name in ("train", "interpolation", "extrapolation", "new_mass"):
        subset = [i for i, s in enumerate(split) if s == name]
        ok = [i for i in subset if rows[i]["actuator_acceleration_mps2"] is not None]
        score[name] = {
            "parsed": len(ok), "total": len(subset),
            "force_mae_n_given_parsed": mean(abs(rows[i]["force_n"] - rows[i]["mass"]*true_hold[i])
                                             for i in ok) if ok else None,
            "acceleration_mae_mps2_given_parsed": mean(abs(direct[i] - true_hold[i])
                                                      for i in ok) if ok else None,
        }
    store.json("controller.json", {
        "feedback_parameters": sum(p.numel() for p in model.parameters()),
        "coach_readout_parameters_per_feature_variant": len(readout_weights["before_weights"]) + 1,
        "direct_policy_parameters": direct_parameters,
        "numeric_slope_and_intercept": np.linalg.lstsq(numeric, true_hold[train], rcond=None)[0].tolist(),
        "shared_control_seconds": monotonic() - started, "teacher_readout": score,
        "adapter_selection": adapters, "guidance_by_case": {k: v.tolist() for k, v in hints.items()},
        "results": results, "direct_policy_results": direct_results,
    })
    for method, runs in results.items():
        print(method, {split: round(mean(r["metrics"][split]["first_action_mae_mps2"] for r in runs), 4)
                       for split in ("interpolation","extrapolation","new_mass")}, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())


if __name__ == "__main__":
    main()
