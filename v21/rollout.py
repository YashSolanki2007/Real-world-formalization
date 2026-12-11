"""Batch physical actions across independent live DSL interpreters."""

from time import perf_counter

import torch

from v21.environment import Arena
from v21.models import SKILL_IDS, executor_teacher, goals, instructor_teacher


@torch.inference_mode()
def roll(machines, fixtures, *, instructor=None, executor=None, direct=None, device="cpu", outer_period=2,
         budget=1100, capture=(), collector=None, replacements=None):
    world = Arena(fixtures, device=device)
    n = world.n
    start = perf_counter()
    timing = {"runtime_seconds": 0., "perception_seconds": 0., "instructor_seconds": 0.,
              "executor_seconds": 0., "simulation_seconds": 0., "predictions": 0, "control_ticks": 0}
    movies = {i: [] for i in capture}
    commands = torch.zeros((n, 5), device=device)
    previous = [-1] * n
    last_target = [None] * n
    initial = world.scenes()
    replaced = set()
    for step in range(budget + 1):
        tick = perf_counter()
        scene_rows = world.scenes()
        timing["perception_seconds"] += perf_counter() - tick
        tick = perf_counter()
        for index, factory in (replacements or {}).items():
            # At a navigation-to-reaching boundary, no grasp state has yet changed.
            machine = machines[index]
            if (index not in replaced and machine.active is not None and machine.active.phase == "Reach"
                    and scene_rows[index].held < 0):
                machines[index] = factory()
                replaced.add(index)
        operations = [machine.tick(scene) for machine, scene in zip(machines, scene_rows)]
        timing["runtime_seconds"] += perf_counter() - tick
        if all(op is None for op in operations):
            break
        mask = torch.tensor([op is not None for op in operations], device=device)
        ids = [SKILL_IDS[op.skill] if op else 0 for op in operations]
        target = [op.target if op else None for op in operations]
        skills = torch.tensor(ids, device=device)
        robot = world.robot_features()
        physical = goals(scene_rows, operations, device)
        refresh = [i for i, op in enumerate(operations) if op and (step % outer_period == 0
                   or ids[i] != previous[i] or target[i] != last_target[i])]
        if refresh:
            idx = torch.tensor(refresh, device=device)
            stamp = perf_counter()
            teacher = instructor_teacher if instructor is None else instructor
            commands[idx] = teacher(robot[idx], physical[idx], skills[idx])
            timing["instructor_seconds"] += perf_counter() - stamp
            timing["predictions"] += len(refresh)
        stamp = perf_counter()
        motor = executor_teacher if executor is None else executor
        action = (direct(scene_rows, operations, robot, physical, skills, commands) if direct else
                  motor(robot, commands, skills))
        timing["executor_seconds"] += perf_counter() - stamp
        timing["control_ticks"] += sum(op is not None for op in operations)
        if collector is not None:
            collector(scene_rows, operations, robot, physical, skills, commands, action, mask)
        if movies:
            motor_rows, predicted = action.cpu().tolist(), commands.cpu().tolist()
            for i, frames in movies.items():
                op = operations[i]
                frames.append((scene_rows[i], op, predicted[i], motor_rows[i], machines[i].status,
                               machines[i].events[-1] if machines[i].events else None))
        stamp = perf_counter()
        world.step(action, mask)
        timing["simulation_seconds"] += perf_counter() - stamp
        previous, last_target = ids, target
    final = world.scenes()
    for i, frames in movies.items():
        frames.append((final[i], None, [0.] * 5, [0.] * 5, machines[i].status,
                       machines[i].events[-1] if machines[i].events else None))
    timing["elapsed_seconds"] = perf_counter() - start
    return initial, final, world.collision_count.cpu().tolist(), timing, movies, replaced
