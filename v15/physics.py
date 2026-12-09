"""NumPy ground truth for the sliding block. The learned policy never calls this module."""

import numpy as np

DT = 0.05
HORIZONS = (1, 5, 10, 20)
G = 9.81
STATIC_RATIO = 1.15
INTERACTIONS = ("friction", "drag", "spring", "external", "incline")


def constant_step(x, v, drive, mass, friction, dt=DT):
    """Exact constant-drive, dry-friction solution, including rest and reversals."""
    limit = friction * mass * G
    accel = (drive - np.sign(v) * limit) / mass
    end = v + dt * accel
    stopped = (v != 0) & (end * v <= 0)
    stop_time = np.divide(-v, accel, out=np.zeros_like(end), where=stopped)
    starts_from_rest = (v == 0) | stopped
    sliding_time = np.where(stopped, stop_time, np.where(v == 0, 0.0, dt))
    rest_time = dt - sliding_time
    after_rest = np.where(abs(drive) > STATIC_RATIO * limit,
                          (drive - np.sign(drive) * limit) / mass, 0.0)
    displacement = v * sliding_time + 0.5 * accel * sliding_time**2
    displacement += 0.5 * after_rest * rest_time**2
    return x + displacement, np.where(starts_from_rest, after_rest * rest_time, end)


def rollout(position, velocity, actions, mass, strengths):
    """Return states for every action. Additional forces use eight substeps per tick."""
    coefficients = dict(zip(INTERACTIONS, np.moveaxis(strengths, -1, 0)))
    other = any(np.any(coefficients[name]) for name in INTERACTIONS[1:])
    substeps = 8 if other else 1
    x, v = np.broadcast_arrays(position, velocity, mass)[:2]
    states = []
    for action in np.moveaxis(actions, -1, 0):
        for _ in range(substeps):
            drive = action + coefficients["external"] + mass * G * coefficients["incline"]
            drive = drive - coefficients["spring"] * x - coefficients["drag"] * v
            x, v = constant_step(x, v, drive, mass, coefficients["friction"], DT / substeps)
        states.append(np.stack((x, v), axis=-1))
    return np.stack(states, axis=-2)


def render(history, rng):
    """Antialiased grayscale block with independent appearance and static backgrounds."""
    count = history.shape[0]
    grid = np.arange(64, dtype=np.float32)
    # Monotone bounded camera mapping keeps any finite simulated position in view.
    pixel = 31.5 + 29 * np.tanh(history / 5)
    center_y = rng.uniform(26, 35, (count, 1, 1, 1))
    width = rng.uniform(2.0, 3.8, (count, 1, 1, 1))
    height = rng.uniform(2.3, 4.5, (count, 1, 1, 1))
    x = np.clip(width + 0.5 - abs(grid[None, None, None, :] - pixel[:, :, None, None]), 0, 1)
    y = np.clip(height + 0.5 - abs(grid[None, None, :, None] - center_y), 0, 1)
    coarse = rng.uniform(0, 0.12, (count, 1, 8, 8)).astype(np.float32)
    coarse = np.repeat(np.repeat(coarse, 8, axis=-1), 8, axis=-2)
    base = rng.uniform(0.08, 0.3, (count, 1, 1, 1)).astype(np.float32) + coarse
    base[:, :, 42:44, :] += 0.15
    color = rng.uniform(0.63, 0.97, (count, 1, 1, 1))
    return np.round((base + (color - base) * x * y) * 255).astype(np.uint8)
