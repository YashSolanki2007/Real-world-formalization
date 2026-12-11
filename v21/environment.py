"""Vectorized continuous mobile manipulation with a rotary/prismatic arm."""

from dataclasses import dataclass
import math

import numpy as np
import torch

DT = .06
BOUND = 3.4
OBJECTS = 8
SKILLS = ("Navigate", "Reach", "Grasp", "Carry", "Release")
COLORS = ("Red", "Blue", "Green", "Purple", "Yellow", "Orange")
ZONES = {"ZoneA": (-2.55, 2.40), "ZoneB": (2.55, 2.40), "Temp": (0., 2.48)}
ZONE_RADIUS = .43
V_MAX = 1.35
W_MAX = 3.6
ARM_MIN = .24
ARM_MAX = 1.04
ARM_ANGLE = 1.06


def wrap(angle):
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def wrap_scalar(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


@dataclass(frozen=True)
class Object:
    id: int
    color: str
    shape: str
    position: tuple
    orientation: float
    size: float


@dataclass(frozen=True)
class Scene:
    state: tuple
    objects: tuple
    held: int
    obstacles: tuple = ()
    version: int = 0
    visible: tuple | None = None

    @property
    def tip(self):
        x, y, theta, _, _, shoulder, length, *_ = self.state
        return x + length * math.cos(theta + shoulder), y + length * math.sin(theta + shoulder)


def fixture(seed, *, test_position=False, obstacle=False, disturbance=0., colors=None, positions=None):
    rng = np.random.default_rng(seed)
    colors = tuple(colors or ("Red", "Blue", "Green", "Yellow"))
    if not 2 <= len(colors) <= OBJECTS:
        raise ValueError("Two to eight objects are required.")
    grid = np.array([[-2.4, -1.35], [-.85, -.85], [.65, -1.27], [2.2, -1.1],
                     [-1.72, .65], [-.55, .8], [.65, .46], [1.85, .7]])
    if test_position:
        grid += np.array([.06, -.28])
    if positions is None:
        positions = grid[rng.permutation(len(grid))[:len(colors)]] + rng.uniform(-.17, .17, (len(colors), 2))
    sizes = rng.permutation(np.linspace(.16, .31, len(colors)))
    objects = [Object(i, color, "Square" if i % 2 == 0 else "Round", tuple(location),
                      float(rng.uniform(-math.pi, math.pi)), float(size))
               for i, (color, location, size) in enumerate(zip(colors, positions, sizes))]
    state = (0., -2.54, float(rng.uniform(.9, 2.1)), 0., 0., 0., .66, 0., 0., 0.)
    return Scene(state, tuple(objects), -1, ((.05, .85, .40),) if obstacle else ()), disturbance


class Arena:
    """The simulator alone mutates physical state through bounded motor commands."""
    def __init__(self, fixtures, *, device="cpu", seed=0):
        self.device = torch.device(device)
        self.templates = tuple(scene for scene, _ in fixtures)
        self.n = len(self.templates)
        self.ticks = 0
        self.rng = torch.Generator(device=self.device if self.device.type == "cuda" else "cpu").manual_seed(seed)
        self.state = torch.tensor([scene.state for scene in self.templates], device=self.device, dtype=torch.float32)
        self.positions = torch.zeros((self.n, OBJECTS, 2), device=self.device)
        self.active = torch.zeros((self.n, OBJECTS), device=self.device, dtype=torch.bool)
        self.sizes = torch.zeros_like(self.active, dtype=torch.float32)
        self.held = torch.full((self.n,), -1, device=self.device, dtype=torch.long)
        self.offset = torch.zeros((self.n, 2), device=self.device)
        self.collision_count = torch.zeros((self.n,), device=self.device, dtype=torch.long)
        self.terrain = torch.tensor([value for _, value in fixtures], device=self.device, dtype=torch.float32)
        self.disturbed = any(value != 0 for _, value in fixtures)
        self.obstacle = torch.tensor([scene.obstacles[0] if scene.obstacles else (0., 0., -10.)
                                      for scene in self.templates], device=self.device, dtype=torch.float32)
        for k, scene in enumerate(self.templates):
            for obj in scene.objects:
                self.positions[k, obj.id] = torch.tensor(obj.position, device=self.device)
                self.active[k, obj.id] = True
                self.sizes[k, obj.id] = obj.size
        self.row = torch.arange(self.n, device=self.device)

    def robot_features(self):
        # Actuator state and a physical holding bit. The policies receive no semantic fields.
        return torch.cat((self.state[:, 3:], (self.held >= 0).float()[:, None]), dim=1)

    def step(self, action, enabled=None):
        if action.shape != (self.n, 5) or not torch.isfinite(action).all():
            raise ValueError("Expected five finite motor commands per environment.")
        if enabled is None:
            enabled = torch.ones(self.n, dtype=torch.bool, device=self.device)
        u = action.clamp(-1., 1.)
        x, y, heading, speed, omega, angle, length, angle_speed, length_speed, closure = self.state.unbind(1)
        grip = (closure + 3.4 * DT * u[:, 4]).clamp(0., 1.)
        next_speed = ((1 - .22 * DT) * speed + DT * 4.5 * u[:, 0]).clamp(-.55, V_MAX)
        next_omega = ((1 - .34 * DT) * omega + DT * 11. * u[:, 1]).clamp(-W_MAX, W_MAX)
        next_heading = wrap(heading + DT * next_omega)
        direction = torch.stack((torch.cos(next_heading), torch.sin(next_heading)), dim=1)
        xy = torch.stack((x, y), dim=1)
        displacement = DT * next_speed[:, None] * direction
        if self.disturbed:
            noise = torch.randn(displacement.shape, generator=self.rng, device=self.rng.device).to(self.device)
            displacement = displacement + self.terrain[:, None] * DT * noise
        proposed = xy + displacement
        obstacle_distance = (proposed - self.obstacle[:, :2]).norm(dim=1)
        hits = (obstacle_distance < self.obstacle[:, 2] + .22) | (proposed.abs().amax(1) >= BOUND)
        next_xy = torch.where(hits[:, None], xy, proposed)
        next_speed = torch.where(hits, torch.zeros_like(next_speed), next_speed)
        next_angle_speed = ((1 - .6 * DT) * angle_speed + DT * 14. * u[:, 2]).clamp(-3.2, 3.2)
        next_length_speed = ((1 - .6 * DT) * length_speed + DT * 7. * u[:, 3]).clamp(-1.25, 1.25)
        next_angle = (angle + DT * next_angle_speed).clamp(-ARM_ANGLE, ARM_ANGLE)
        next_length = (length + DT * next_length_speed).clamp(ARM_MIN, ARM_MAX)
        next_angle_speed = torch.where(next_angle.abs() == ARM_ANGLE, 0., next_angle_speed)
        next_length_speed = torch.where((next_length == ARM_MIN) | (next_length == ARM_MAX), 0., next_length_speed)
        wrist_angle = next_heading + next_angle
        wrist = torch.stack((torch.cos(wrist_angle), torch.sin(wrist_angle)), dim=1)
        tip = next_xy + next_length[:, None] * wrist
        still_held = (self.held >= 0) & enabled
        self.positions[self.row[still_held], self.held[still_held]] = (tip + self.offset)[still_held]
        hold_after_release = torch.where((grip < .24) & enabled, -1, self.held)
        target = self.positions - next_xy[:, None]
        angles = wrap(torch.atan2(target[:, :, 1], target[:, :, 0]) - wrist_angle[:, None])
        distance = (self.positions - tip[:, None]).norm(dim=2)
        eligible = ((distance < .075 + .08 * self.sizes) & (angles.abs() < .19) & self.active
                    & (next_speed.abs() < .23)[:, None] & (next_angle_speed.abs() < .8)[:, None]
                    & (next_length_speed.abs() < .5)[:, None])
        closest = distance.masked_fill(~eligible, float("inf")).argmin(dim=1)
        grasp = ((hold_after_release < 0) & (grip > .76) & (u[:, 4] > .12)
                 & eligible[self.row, closest] & enabled)
        self.offset = torch.where(grasp[:, None], self.positions[self.row, closest] - tip, self.offset)
        self.held = torch.where(grasp, closest, hold_after_release)
        rest = torch.stack((next_heading, next_speed, next_omega, next_angle, next_length,
                            next_angle_speed, next_length_speed, grip), dim=1)
        self.state = torch.where(enabled[:, None], torch.cat((next_xy, rest), dim=1), self.state)
        self.collision_count += (enabled & hits).long()
        self.ticks += 1

    def scenes(self):
        state, positions, held = self.state.cpu().tolist(), self.positions.cpu().tolist(), self.held.cpu().tolist()
        return [Scene(tuple(body), tuple(Object(o.id, o.color, o.shape, tuple(position[o.id]), o.orientation, o.size)
                                        for o in shell.objects), handle, shell.obstacles, self.ticks, shell.visible)
                for body, position, handle, shell in zip(state, positions, held, self.templates)]
