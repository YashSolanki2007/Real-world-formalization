"""Paired sliding-block tasks with textual Coulomb friction and linear drag laws."""

import numpy as np

from v13.block import FORCE_LIMIT, GRAVITY, MASS, REFERENCE_MU, STEP, advance, observation

LAWS = ("coulomb", "linear")
REFERENCE_SPEED = 5.0
TRAIN_MU = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70)
TRAIN_SPEED = (3.0, 5.0, 7.0, 9.0)
WITHHELD_PAIRS = tuple(zip((0.20, 0.40, 0.60, 0.70), TRAIN_SPEED))
SPLITS = {
    "held_combinations": WITHHELD_PAIRS,
    "new_values": tuple((mu, speed) for mu in (0.15, 0.35, 0.55, 0.65) for speed in (4.0, 6.0, 8.0)),
    "extrapolation": tuple((mu, speed) for mu in (0.05, 0.82, 0.90) for speed in (4.0, 8.0, 10.0)),
}
EQUATIONS = {
    "coulomb": "-mu * m * g * sign(v)",
    "linear": "-mu * m * g * (v / 5)",
    "mixed": "-mu * m * g * (0.5 * sign(v) + 0.5 * v / 5)",
}
REWRITTEN = {
    "coulomb": "-m * g * sign(v) * mu",
    "linear": "-v * mu * g * m / 5",
}


def blueprint(mu, law, rewritten=False):
    equation = (REWRITTEN if rewritten else EQUATIONS)[law]
    return (
        f"Block blueprint. mu = {mu:.2f}. m = 1 kg. g = 9.81 m/s^2. "
        f"Resistive force F = {equation}. v is signed speed in m/s."
    )


def resistance(velocity, mu, law):
    if law == "coulomb":
        factor = np.sign(velocity)
    elif law == "linear":
        factor = velocity / REFERENCE_SPEED
    else:
        factor = (np.sign(velocity) + velocity / REFERENCE_SPEED) * 0.5
    return mu * MASS * GRAVITY * factor


def teacher_force(velocity, target, mu, law):
    return np.clip(
        resistance(velocity, mu, law) + 3.0 * MASS * (target - velocity),
        -FORCE_LIMIT, FORCE_LIMIT,
    )


def training_data(seed, count):
    """Every observation is repeated with both laws and the same coefficient."""
    rng = np.random.default_rng(seed)
    speed_choice = rng.random(count)
    target_offset = rng.uniform(-2.0, 2.0, count)
    on_target = rng.random(count) < 0.25
    last_force = rng.uniform(-10, 20, count)
    last_force = np.where(on_target, REFERENCE_MU * MASS * GRAVITY, last_force)
    last_acceleration = (last_force - REFERENCE_MU * MASS * GRAVITY) / MASS
    valid = (rng.random(count) >= 0.10) | on_target

    inputs, labels = [], []
    for mu in TRAIN_MU:
        available = np.array([speed for speed in TRAIN_SPEED if (mu, speed) not in WITHHELD_PAIRS])
        target = available[(speed_choice * len(available)).astype(int)]
        velocity = target + np.where(on_target, 0.0, target_offset)
        inputs.append(observation(velocity, target, last_force * valid, last_acceleration * valid, valid))
        labels.append(np.stack([teacher_force(velocity, target, mu, law) for law in LAWS], axis=-1))
    return np.stack(inputs), np.stack(labels).astype(np.float32)


def evaluate(predict):
    """Run identical starting states and observation histories under both laws."""
    reports = {}
    for split, pairs in SPLITS.items():
        rows = [(mu, target, offset) for mu, target in pairs for offset in (0.0, -0.75, 0.75)]
        mu, target, offset = np.asarray(rows).T
        initial = target + offset
        last_force = np.full_like(initial, REFERENCE_MU * MASS * GRAVITY)
        last_accel = np.zeros_like(initial)
        valid = np.ones_like(initial)
        common_input = observation(initial, target, last_force, last_accel, valid)
        outputs = {}
        for law in (*LAWS, "mixed"):
            velocity = initial.copy()
            force, acceleration = last_force, last_accel
            commands, errors = [], []
            for _ in range(20 if law in LAWS else 1):
                obs = observation(velocity, target, force, acceleration, valid)
                force = np.asarray(predict(obs, mu, law, False))
                force = np.clip(force, -FORCE_LIMIT, FORCE_LIMIT)
                if law == "coulomb":
                    next_velocity = advance(velocity, force, mu)
                else:
                    next_velocity = velocity + STEP * (force - resistance(velocity, mu, law)) / MASS
                acceleration = (next_velocity - velocity) / STEP
                velocity = next_velocity
                commands.append(force.tolist())
                errors.append((velocity - target).tolist())
            outputs[law] = {
                "first_force_n": commands[0],
                "ideal_first_force_n": teacher_force(initial, target, mu, law).tolist(),
                "speed_errors_mps": errors,
            }
            if law in LAWS:
                outputs[law]["rewritten_first_force_n"] = predict(common_input, mu, law, True).tolist()

        coefficient_edit = {}
        low = np.full_like(mu, 0.15)
        high = np.full_like(mu, 0.82)
        for law in LAWS:
            coefficient_edit[law] = {
                "predicted_delta_n": (predict(common_input, high, law, False) -
                                      predict(common_input, low, law, False)).tolist(),
                "ideal_delta_n": (teacher_force(initial, target, high, law) -
                                  teacher_force(initial, target, low, law)).tolist(),
            }
        reports[split] = {"cases": rows, "laws": outputs, "coefficient_edit": coefficient_edit}
    return reports
