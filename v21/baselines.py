"""Neural semantic baselines trained on simple, separate demonstration programs."""

import argparse
from pathlib import Path
from time import perf_counter
import zlib

import numpy as np
import torch
from torch import nn

from v5.artifacts import Artifacts
from v21.dsl import compile_program, lex
from v21.environment import Arena, COLORS, OBJECTS, SKILLS
from v21.models import executor_teacher
from v21.rollout import roll
from v21.runtime import Machine
from v21.tasks import SEEDS, scene_for

VOCAB = 257
LENGTH = 72
OBJECT_DIM = 13
STOP = len(SKILLS)


def tokens(source):
    ids = [1 + zlib.crc32(word.encode()) % (VOCAB - 1) for word in lex(source)][:LENGTH]
    return ids + [0] * (LENGTH - len(ids))


def describe(node):
    if node.op in ("literal", "load"):
        return str(node.value)
    return f"{node.op}(" + ",".join(describe(item) for item in node.args) + ")"


def observations(scenes):
    count = len(scenes)
    robot = np.zeros((count, 12), dtype=np.float32)
    objects = np.zeros((count, OBJECTS, OBJECT_DIM), dtype=np.float32)
    mask = np.zeros((count, OBJECTS), dtype=bool)
    for index, scene in enumerate(scenes):
        x, y, theta, *body = scene.state
        robot[index] = [x, y, np.cos(theta), np.sin(theta), *body, float(scene.held >= 0)]
        for obj in scene.objects:
            if scene.visible is not None and obj.id not in scene.visible:
                continue
            mask[index, obj.id] = True
            dx, dy = obj.position[0] - x, obj.position[1] - y
            objects[index, obj.id, :7] = (dx, dy, np.hypot(dx, dy), obj.size, float(obj.shape == "Square"),
                                        float(scene.held == obj.id), obj.orientation)
            objects[index, obj.id, 7 + COLORS.index(obj.color)] = 1.
    return robot, objects, mask


class TaskPolicy(nn.Module):
    """A sequence encoder and shared object encoder with explicit object attention."""
    def __init__(self, mode, width=64):
        super().__init__()
        self.mode = mode
        self.words = nn.Embedding(VOCAB, 20, padding_idx=0)
        self.syntax = nn.GRU(20, 32, batch_first=True)
        self.object = nn.Sequential(nn.Linear(OBJECT_DIM, 28), nn.SiLU(), nn.Linear(28, 24), nn.SiLU())
        self.robot = nn.Sequential(nn.Linear(12, 24), nn.SiLU())
        self.rank = nn.Sequential(nn.Linear(24+24+32, width), nn.SiLU(), nn.Linear(width, 1))
        if mode != "F":
            self.body = nn.Sequential(nn.Linear(24+24+32, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
            self.skill = nn.Linear(width, STOP + 1)
            self.control = nn.Linear(width, 5)

    def forward(self, syntax, robot, objects, valid, teacher=None):
        sequence, _ = self.syntax(self.words(syntax))
        index = syntax.ne(0).long().sum(1).clamp_min(1) - 1
        text = sequence[torch.arange(len(sequence), device=sequence.device), index]
        physical = self.robot(robot)
        geom = self.object(objects)
        scene_context = torch.cat((physical, text), dim=-1)
        tiled = scene_context[:, None].expand(-1, OBJECTS, -1)
        ranks = self.rank(torch.cat((geom, tiled), dim=-1)).squeeze(-1).masked_fill(~valid, -1e4)
        if self.mode == "F":
            return ranks
        if self.mode == "B":
            chosen = ranks.argmax(-1) if teacher is None else teacher.clamp_min(0)
            pooled = geom[torch.arange(len(geom), device=geom.device), chosen]
        else:
            pooled = torch.sum(ranks.softmax(dim=1)[..., None] * geom, dim=1)
        latent = self.body(torch.cat((pooled, scene_context), dim=-1))
        return ranks, self.skill(latent), self.control(latent).tanh()


def demonstrations(seed, count):
    recipes = (("PickUp(Select(Red))", "Select(Red)"), ("PickUp(Select(Blue))", "Select(Blue)"),
               ("PickUp(Select(Green))", "Select(Green)"), ("PickUp(Select(Yellow))", "Select(Yellow)"),
               ("Place(Select(Red),ZoneA)", "Select(Red)"), ("Place(Select(Blue),ZoneB)", "Select(Blue)"),
               ("Place(Select(Green),Temp)", "Select(Green)"), ("Place(Select(Yellow),ZoneA)", "Select(Yellow)"),
               ("let chosen = Nearest(Objects()); PickUp(chosen)", "Nearest(Objects())"),
               ("let chosen = Largest(Objects()); PickUp(chosen)", "Largest(Objects())"))
    fixtures = [scene_for(31000 + seed * 100 + i) for i in range(count)]
    tasks = [recipes[i % len(recipes)] for i in range(count)]
    machines = [Machine(compile_program(source), budget=240) for source, _ in tasks]
    task_ids = np.asarray([tokens(source) for source, _ in tasks])
    selectors = np.asarray([tokens(selector) for _, selector in tasks])
    saved = []

    def collect(scenes, ops, robot, geo, skill, cmds, motor, active):
        active = active.cpu().numpy()
        if active.any():
            state, physical, valid = observations(scenes)
            targets = np.asarray([op.target if op is not None else -1 for op in ops])
            saved.append(tuple(x[active] for x in (task_ids, selectors, state, physical, valid, targets,
                                                  skill.cpu().numpy(), cmds.cpu().numpy(), motor.cpu().numpy())))

    _, final, _, timing, _, _ = roll(machines, fixtures, budget=240, collector=collect)
    good = np.asarray([m.status == "complete" for m in machines])
    if good.any():
        state, physical, valid = observations(final)
        terminal = (task_ids, selectors, state, physical, valid, np.full(count, -1), np.full(count, STOP),
                    np.zeros((count, 5), dtype=np.float32), np.zeros((count, 5), dtype=np.float32))
        saved.append(tuple(np.repeat(x[good], 6, axis=0) for x in terminal))
    data = tuple(np.concatenate(items) for items in zip(*saved))
    return data, {"programs": sorted(set(source for source, _ in tasks)), "episodes": count,
                  "expert_episodes_completed": int(good.sum()), "environment_interactions": timing["control_ticks"],
                  "demonstration_states": len(data[0])}


def fit(root, *, steps=1800, count=80, device="cpu", tracker=None, resume=False):
    torch.set_num_threads(2)
    store = Artifacts(root)
    for seed in SEEDS:
        data, stats = demonstrations(seed, count)
        task, selector, robot, objects, mask, target, skill, cmds, motor = [torch.as_tensor(x, device=device) for x in data]
        for method in ("A", "B", "F"):
            start = perf_counter()
            torch.manual_seed(seed)
            model = TaskPolicy(method).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=.0015)
            active_rows = torch.arange(len(task), device=device) if method != "F" else (target >= 0).nonzero().flatten()
            generator = torch.Generator(device=device).manual_seed(seed + 2600)
            tag = f"baseline-{method}-{seed}"
            checkpoint = root / f"resume/{tag}.pt"
            start_step, curve = 0, []
            if resume and checkpoint.exists():
                saved = torch.load(checkpoint, weights_only=True, map_location=device)
                model.load_state_dict(saved["model"])
                opt.load_state_dict(saved["optimizer"])
                generator.set_state(saved["random"].cpu())
                start_step, curve = saved["step"], saved["curve"]
            for step in range(start_step, steps):
                batch = active_rows[torch.randint(len(active_rows), (192,), device=device, generator=generator)]
                x = selector if method == "F" else task
                y = target[batch]
                output = model(x[batch], robot[batch], objects[batch], mask[batch], y if method == "B" else None)
                if method == "F":
                    loss = nn.functional.cross_entropy(output, y)
                else:
                    rank, phase, control = output
                    live = skill[batch] != STOP
                    loss = nn.functional.cross_entropy(phase, skill[batch]) * .25
                    loss += nn.functional.mse_loss(control[live], (motor if method == "A" else cmds)[batch][live])
                    if method == "B":
                        loss += .30 * nn.functional.cross_entropy(rank[live], y[live])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.)
                opt.step()
                if (step+1) % max(1, steps // 10) == 0 or step+1 == steps:
                    item = {"step": step+1, "loss": float(loss.detach().cpu())}
                    curve.append(item)
                    store.tensor(f"resume/{tag}.pt", {"model": model.state_dict(), "optimizer": opt.state_dict(),
                                 "step": step+1, "curve": curve, "random": generator.get_state()})
                    if tracker:
                        tracker.log({f"{tag}/loss": item["loss"], f"{tag}/step": item["step"]})
            store.tensor(f"checkpoints/{tag}.pt", model.state_dict())
            store.json(f"training/{tag}.json", {**stats, "method": method, "seed": seed,
                       "updates": steps, "curve": curve, "wall_seconds": perf_counter()-start,
                       "parameters": sum(p.numel() for p in model.parameters()), "device": str(device)})
            print("baseline", method, seed, "loss", curve[-1]["loss"], flush=True)


@torch.inference_mode()
def neural_roll(cases, model, method, executor, budget=1100):
    world = Arena([c.fixture for c in cases])
    initial = world.scenes()
    syntax = torch.tensor([tokens(c.program) for c in cases])
    enabled = torch.ones(len(cases), dtype=torch.bool)
    transitions = 0
    counts = torch.zeros(len(cases), dtype=torch.long)
    timing = {"runtime_seconds": 0., "perception_seconds": 0., "instructor_seconds": 0.,
              "executor_seconds": 0., "simulation_seconds": 0., "predictions": 0, "control_ticks": 0}
    start = perf_counter()
    last = [-1] * len(cases)
    targets = [[] for _ in cases]
    for tick in range(budget):
        stamp = perf_counter()
        features = [torch.as_tensor(x) for x in observations(world.scenes())]
        timing["perception_seconds"] += perf_counter()-stamp
        stamp = perf_counter()
        rank, phases, control = model(syntax, *features)
        skills = phases.argmax(-1)
        targets_now = rank.argmax(-1).tolist()
        if tick > 10:
            enabled &= skills != STOP
        if not enabled.any():
            break
        for i, (active, target) in enumerate(zip(enabled.tolist(), targets_now)):
            if active and target != last[i]:
                targets[i].append(target)
                last[i] = target
        timing["instructor_seconds"] += perf_counter()-stamp
        stamp = perf_counter()
        action = control if method == "A" else executor(world.robot_features(), control, skills.clamp_max(STOP-1))
        timing["executor_seconds"] += perf_counter()-stamp
        stamp = perf_counter()
        world.step(action, enabled)
        timing["simulation_seconds"] += perf_counter()-stamp
        transitions += int(enabled.sum())
        counts += enabled.long()
    timing.update(control_ticks=transitions, predictions=transitions, elapsed_seconds=perf_counter()-start)
    statuses = ["timeout" if on else "stopped" for on in enabled.tolist()]
    return initial, world.scenes(), world.collision_count.tolist(), timing, statuses, counts.tolist(), targets


class LearnedSelector:
    def __init__(self, model):
        self.model = model

    @torch.inference_mode()
    def __call__(self, node, perception, machine):
        if node.op == "literal" and node.type == "Object":
            return perception.object(node.value).id
        features = [torch.as_tensor(x) for x in observations([perception.scene])]
        ranking = self.model(torch.tensor([tokens(describe(node))]), *features)
        return perception.object(int(ranking.argmax())).id


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--steps", type=int, default=1800)
    cli.add_argument("--count", type=int, default=80)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--wandb", choices=("offline", "online"))
    args = cli.parse_args()
    tracker = None
    if args.wandb:
        import wandb
        args.out.mkdir(parents=True, exist_ok=True)
        tracker = wandb.init(project="formal-blueprint-mobile", dir=str(args.out), mode=args.wandb,
                             config={"stage": "semantic_baselines", "updates": args.steps, "demonstrations": args.count})
    try:
        fit(args.out, steps=args.steps, count=args.count, device=args.device, tracker=tracker, resume=args.resume)
    finally:
        if tracker is not None:
            tracker.finish()


if __name__ == "__main__":
    main()
