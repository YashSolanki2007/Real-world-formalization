"""One-dimensional Coulomb friction with a force-controlled block."""

import numpy as np

MASS = 1.0
GRAVITY = 9.81
STEP = 0.05
FORCE_LIMIT = 25.0
REFERENCE_MU = 0.30
TARGETS = (5.0, 10.0)
TRAIN_MU = {
    "single": (REFERENCE_MU,),
    "varied": (0.12, 0.22, REFERENCE_MU, 0.40, 0.52, 0.62),
}
TEST_MU = (0.07, 0.17, REFERENCE_MU, 0.35, 0.56, 0.72, 0.86)


def advance(velocity, force, coefficient):
    """Integrate one constant-force step, including stopping or reversing."""
    force = np.clip(force, -FORCE_LIMIT, FORCE_LIMIT)
    friction = coefficient * MASS * GRAVITY
    acceleration = (force - friction * np.sign(velocity)) / MASS
    trial_velocity = velocity + STEP * acceleration
    stops = (velocity != 0) & (velocity * trial_velocity <= 0)
    stop_time = np.divide(
        -velocity, acceleration, out=np.zeros_like(trial_velocity), where=stops
    )
    remaining = np.where(velocity == 0, STEP, STEP - stop_time)
    # At rest the same coefficient sets the threshold for breakaway.
    from_rest = np.sign(force) * np.maximum(np.abs(force) - friction, 0) / MASS
    return np.where(stops | (velocity == 0), remaining * from_rest, trial_velocity)


def teacher_force(velocity, target, coefficient):
    compensation = coefficient * MASS * GRAVITY * np.sign(velocity)
    feedback = 3.0 * MASS * (target - velocity)
    return np.clip(feedback + compensation, -FORCE_LIMIT, FORCE_LIMIT)


def observation(velocity, target, last_force, last_acceleration, valid):
    return np.stack(
        ((target - velocity) / 4, target / 10, last_force / FORCE_LIMIT,
         last_acceleration / FORCE_LIMIT, valid),
        axis=-1,
    ).astype(np.float32)


def training_data(regime, seed, count):
    rng = np.random.default_rng(seed)
    coefficients = np.asarray(TRAIN_MU[regime])
    index = rng.integers(len(coefficients), size=count)
    coefficient = coefficients[index]
    previous_coefficient = np.where(
        rng.random(count) < 0.25, rng.choice(coefficients, count), coefficient
    )
    target = rng.choice(TARGETS, count)
    velocity = target + rng.uniform(-2.5, 2.5, count)
    last_force = rng.uniform(-14, 20, count)
    steady = rng.random(count) < 0.25
    last_force = np.where(steady, previous_coefficient * MASS * GRAVITY, last_force)
    velocity = np.where(steady, target, velocity)
    last_acceleration = (last_force - previous_coefficient * MASS * GRAVITY) / MASS
    valid = rng.random(count) >= 0.10
    inputs = observation(velocity, target, last_force * valid, last_acceleration * valid, valid)
    context_index = np.where(rng.random(count) < 0.10, len(coefficients), index)
    force = teacher_force(velocity, target, coefficient).astype(np.float32)
    return inputs, context_index, force


def evaluate(predict, context_modes):
    """Match prior observations and initial states across all friction switches."""
    reports = {}
    for mode in context_modes:
        rows = []
        for coefficient in TEST_MU:
            perceived = {"current": coefficient, "stale": REFERENCE_MU, "missing": None}[mode]
            target = np.asarray(TARGETS)
            velocity = target.copy()
            last_force = np.full_like(target, REFERENCE_MU * MASS * GRAVITY)
            last_acceleration = np.zeros_like(target)
            valid = np.ones_like(target)
            steps = []
            for _ in range(40):
                inputs = observation(velocity, target, last_force, last_acceleration, valid)
                force = np.asarray(predict(inputs, perceived), dtype=np.float64)
                force = np.clip(force, -FORCE_LIMIT, FORCE_LIMIT)
                next_velocity = advance(velocity, force, coefficient)
                last_acceleration = (next_velocity - velocity) / STEP
                steps.append({
                    "force_n": force.tolist(),
                    "speed_mps": next_velocity.tolist(),
                    "error_mps": (next_velocity - target).tolist(),
                })
                velocity, last_force = next_velocity, force
            rows.append({"mu": coefficient, "steps": steps})
        reports[mode] = rows
    return reports
