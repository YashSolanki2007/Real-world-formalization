"""Physical-only instructor and executor with transparent imitation teachers."""

import math

import torch
from torch import nn

from v21.environment import ARM_ANGLE, ARM_MAX, ARM_MIN, SKILLS

SKILL_IDS = {skill: i for i, skill in enumerate(SKILLS)}
ROBOT_DIM = 8
COMMAND_DIM = 5
GOAL_DIM = 7


def goals(scene_rows, instructions, device):
    data = []
    for scene, instruction in zip(scene_rows, instructions):
        if instruction is None:
            data.append([0.] * GOAL_DIM)
            continue
        px, py, theta, *_ = scene.state
        dx, dy = instruction.goal.x - px, instruction.goal.y - py
        c, s = math.cos(theta), math.sin(theta)
        x, y = c * dx + s * dy, -s * dx + c * dy
        bearing = math.atan2(y, x)
        heading = (instruction.goal.heading - theta + math.pi) % (2 * math.pi) - math.pi
        data.append([x, y, math.hypot(x, y), bearing, heading, math.cos(bearing), math.sin(bearing)])
    return torch.tensor(data, dtype=torch.float32, device=device)


def instructor_teacher(robot, goals, skill):
    _, _, dist, bearing, heading, direction, _ = goals.unbind(-1)
    navigate = (skill == SKILL_IDS["Navigate"]) | (skill == SKILL_IDS["Carry"])
    reach = (skill == SKILL_IDS["Reach"]) | (skill == SKILL_IDS["Grasp"])
    hold = (skill == SKILL_IDS["Carry"]) | (skill == SKILL_IDS["Grasp"])
    # Desired physical speeds; near the goal, align with the requested tool heading.
    drive = torch.minimum(1.04 + torch.zeros_like(dist), 2.4 * dist) * direction.clamp(0., 1.)
    drive = torch.where(dist < .075, 0., drive)
    path_weight = ((dist - .095) / .18).clamp(0., 1.)
    steer = (3.0 * (path_weight * bearing + (1. - path_weight) * heading)).clamp(-3.1, 3.1)
    shoulder = torch.where(reach, bearing.clamp(-ARM_ANGLE, ARM_ANGLE), 0.)
    extension = torch.where(reach, dist.clamp(ARM_MIN, ARM_MAX), .67)
    extension = torch.where(skill == SKILL_IDS["Release"], robot[:, 3], extension)
    shoulder = torch.where(skill == SKILL_IDS["Release"], robot[:, 2], shoulder)
    return torch.stack((torch.where(navigate, drive, 0.) / 1.35, torch.where(navigate, steer, 0.) / 3.6,
                        shoulder / ARM_ANGLE, (extension - .64) / .40, hold.float() * 2 - 1), dim=1)


def executor_teacher(robot, command, skill):
    speed, omega, angle, length, angle_speed, length_speed, closure, _ = robot.unbind(-1)
    desired_v, desired_w, desired_angle, desired_length, grip = command.unbind(-1)
    return torch.stack(((desired_v * 1.35 - speed) * 2.1,
                        (desired_w * 3.6 - omega) * 1.05,
                        5.4 * (desired_angle * ARM_ANGLE - angle) - 1.05 * angle_speed,
                        10.5 * (desired_length * .40 + .64 - length) - 1.9 * length_speed,
                        3.0 * ((grip + 1.) * .5 - closure)), dim=1).clamp(-1., 1.)


class SkillNetwork(nn.Module):
    def __init__(self, condition, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(ROBOT_DIM + condition + len(SKILLS), width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, COMMAND_DIM), nn.Tanh())

    def forward(self, physical, parameters, skill):
        onehot = nn.functional.one_hot(skill, len(SKILLS)).to(physical.dtype)
        return self.net(torch.cat((physical, parameters, onehot), dim=1))


def expert_samples(n, generator, device):
    def random(*shape):
        return torch.rand(shape, generator=generator, device=generator.device).to(device)

    u = random(n, 8)
    robot = u.clone()
    robot[:, 0] = u[:, 0] * 1.88 - .54
    robot[:, 1] = u[:, 1] * 6.8 - 3.4
    robot[:, 2] = u[:, 2] * 2 * ARM_ANGLE - ARM_ANGLE
    robot[:, 3] = ARM_MIN + u[:, 3] * (ARM_MAX - ARM_MIN)
    robot[:, 4] = (u[:, 4] - .5) * 5.8
    robot[:, 5] = (u[:, 5] - .5) * 2.4
    robot[:, 7] = (u[:, 7] > .5).float()
    # Include the almost steady states which decide grasp and placement success.
    near = random(n) < .58
    robot[near, :3] *= .35
    robot[near, 4:6] *= .30
    skill = (random(n) * len(SKILLS)).long().clamp_max(len(SKILLS) - 1)
    bearing = (random(n) - .5) * (2 * math.pi)
    distance = torch.where(random(n) < .42, random(n) * .22, random(n).square() * 6.5)
    tool = ~((skill == SKILL_IDS["Navigate"]) | (skill == SKILL_IDS["Carry"]))
    bearing = torch.where(tool, bearing * .38, bearing)
    distance = torch.where(tool, .25 + random(n) * .84, distance)
    heading = (random(n) - .5) * (2 * math.pi)
    geom = torch.stack((distance * torch.cos(bearing), distance * torch.sin(bearing), distance,
                        bearing, heading, torch.cos(bearing), torch.sin(bearing)), dim=1)
    structured = instructor_teacher(robot, geom, skill)
    command = torch.where((random(n, 1) < .62), structured, random(n, COMMAND_DIM) * 2 - 1)
    return robot, geom, skill, command, structured
