"""Live typed IR evaluation and bounded physical skill scheduling."""

from collections import deque
from dataclasses import dataclass
import math

from v21.dsl import IR
from v21.environment import ZONES, ZONE_RADIUS, wrap_scalar
from v21.perception import Perception, PerceptionError


class GroundingError(ValueError):
    pass


@dataclass(frozen=True)
class Goal:
    x: float
    y: float
    heading: float = 0.


@dataclass(frozen=True)
class Instruction:
    skill: str
    goal: Goal
    target: int | None = None


@dataclass
class Manipulation:
    target: int
    destination: tuple | None
    phase: str = "Navigate"
    phase_steps: int = 0
    carry_pose: Goal | None = None


def distance(a, b):
    return math.dist(a[:2], b[:2])


def bearing(start, end):
    return math.atan2(end[1] - start[1], end[0] - start[0])


def approach(scene, point, offset=.71):
    heading = bearing(scene.state, point)
    return Goal(point[0] - offset * math.cos(heading), point[1] - offset * math.sin(heading), heading)


def reach_ready(scene, point):
    return (.47 < distance(scene.state, point) < .94
            and abs(wrap_scalar(bearing(scene.state, point) - scene.state[2])) < .67
            and abs(scene.state[3]) < .21 and abs(scene.state[4]) < .85)


def grasp_ready(scene, point):
    return distance(scene.tip, point) < .059 and abs(scene.state[7]) < .68 and abs(scene.state[8]) < .43


def inside(point, zone):
    return distance(point, ZONES[zone]) <= ZONE_RADIUS


def slot(scene, zone):
    x, y = ZONES[zone]
    candidates = ((x, y), (x - .23, y), (x + .23, y), (x, y - .23), (x, y + .23))
    occupied = [o.position for o in scene.objects if inside(o.position, zone) and o.id != scene.held]
    return max(candidates, key=lambda spot: min((distance(spot, point) for point in occupied), default=1.))


class Machine:
    def __init__(self, program, *, budget=1100, selector=None):
        self.pending = deque(program)
        self.variables = {}
        self.active = None
        self.completed_targets = []
        self.events = []
        self.status = "running"
        self.error = None
        self.steps = 0
        self.budget = budget
        self.selector = selector
        self.last_version = -1

    def call(self, node, p):
        op = node.op
        if op == "literal":
            return node.value
        if op == "load":
            return self.variables[node.value]
        if op == "And":
            return self.call(node.args[0], p) and self.call(node.args[1], p)
        if op == "Or":
            return self.call(node.args[0], p) or self.call(node.args[1], p)
        values = tuple(self.call(arg, p) for arg in node.args)
        if op in ("Objects", "VisibleObjects"):
            return tuple(o.id for o in p.objects())
        if op == "Filter":
            attribute = "color" if node.args[1].type == "Color" else "shape"
            return tuple(i for i in values[0] if getattr(p.object(i), attribute) == values[1])
        if op == "Remaining":
            return tuple(i for i in values[0] if i not in self.completed_targets and i != p.held_object())
        if op == "Select":
            return self.resolve(values[0], p)
        if op in ("Nearest", "Farthest", "Largest", "Smallest"):
            candidates = values[0]
            if not candidates:
                raise GroundingError(f"{op} received an empty set.")
            if op in ("Nearest", "Farthest"):
                scalar = {i: distance(p.object(i).position, p.robot_state()) for i in candidates}
            else:
                scalar = {i: p.object_size(i) for i in candidates}
            sign = -1 if op in ("Farthest", "Largest") else 1
            return min(candidates, key=lambda identifier: (sign * scalar[identifier], identifier))
        if op in ("BlocksLeftOf", "BlocksRightOf"):
            anchor = p.object(values[0])
            sign = 1 if op == "BlocksLeftOf" else -1
            return tuple(o.id for o in p.objects() if sign * (anchor.position[0] - o.position[0]) > 0.)
        if op in ("InZone", "Outside"):
            return tuple(i for i in values[0] if inside(p.object(i).position, values[1]) == (op == "InZone"))
        if op == "PositionOf":
            return p.object(values[0]).position
        if op == "Center":
            return ZONES[values[0]]
        if op == "Between":
            return tuple((a + b) / 2. for a, b in zip(*values))
        if op == "Distance":
            return distance(*values)
        if op in ("ApproachPose", "GraspPose"):
            point = p.object(values[0]).position
            return approach(p.scene, point) if op == "ApproachPose" else Goal(*point, p.scene.state[2])
        if op == "Exists":
            return bool(values[0])
        if op == "Empty":
            return not values[0]
        if op == "Not":
            return not values[0]
        if op in ("LeftOf", "RightOf"):
            a, b = (p.object(i).position[0] for i in values)
            return a < b if op == "LeftOf" else a > b
        if op in ("WithinReach", "GraspReady"):
            predicate = reach_ready if op == "WithinReach" else grasp_ready
            return predicate(p.scene, p.object(values[0]).position)
        if op == "Holding":
            return p.held_object() == values[0]
        if op == "InsideZone":
            return inside(p.object(values[0]).position, values[1])
        if op == "GripperEmpty":
            return p.held_object() < 0
        if op == "PREDICT":
            return Instruction(*values)
        raise GroundingError(f"Cannot evaluate {op} as a value.")

    def resolve(self, value, perception):
        if isinstance(value, int):
            return perception.object(value).id
        matches = tuple(obj.id for obj in perception.objects() if obj.color == value) if isinstance(value, str) else value
        if len(matches) != 1:
            raise GroundingError(f"Singular reference has {len(matches)} matches.")
        return matches[0]

    def ground(self, node, perception):
        if self.selector is not None:
            return self.selector(node, perception, self)
        return self.resolve(self.call(node, perception), perception)

    def start(self, node, p):
        op = node.op
        if op == "bind":
            self.variables[node.value] = self.call(node.args[0], p)
        elif op == "Sequence":
            self.pending.extendleft(reversed(node.args))
        elif op == "If":
            branch = self.call(node.args[0], p)
            self.events.append((p.scene.version, "If", bool(branch)))
            self.pending.appendleft(node.args[1 if branch else 2])
        elif op == "RepeatUntil":
            stop, body = node.args[:2]
            if not self.call(stop, p):
                remaining = node.value if node.value is not None else (int(node.args[2].value) if len(node.args) == 3 else 12)
                if remaining <= 0:
                    raise TimeoutError("RepeatUntil exhausted its iteration budget.")
                self.pending.appendleft(IR(op, "Task", node.args, remaining - 1))
                self.pending.appendleft(body)
        elif op == "Return":
            if not self.call(node.args[0], p):
                raise GroundingError("Return predicate is false.")
            self.pending.clear()
        elif op == "EXECUTE":
            return self.call(node.args[0], p)
        elif op == "SwapPositions":
            a, b = (self.ground(arg, p) for arg in node.args)
            if a == b:
                raise GroundingError("Swap reached the same object twice.")
            a_start, b_start = p.object(a).position, p.object(b).position
            tasks = tuple(IR("PlaceAt", "Task", (IR("literal", "Object", value=i), IR("literal", "Position", value=point)))
                          for i, point in ((a, ZONES["Temp"]), (b, a_start), (a, b_start)))
            self.pending.extendleft(reversed(tasks))
        elif op in ("PickUp", "Place", "PlaceAt"):
            target = self.ground(node.args[0], p)
            if p.held_object() not in (-1, target):
                raise GroundingError("The gripper already holds another object.")
            destination = None
            if op == "Place":
                destination = slot(p.scene, self.call(node.args[1], p))
            if op == "PlaceAt":
                destination = self.call(node.args[1], p)
            self.active = Manipulation(target, destination, "Carry" if p.held_object() == target else "Navigate")
            self.events.append((p.scene.version, "ground", target))
        else:
            raise GroundingError(f"Unsupported instruction {op}.")
        return None

    def progress(self, p):
        task = self.active
        scene = p.scene
        point = p.object(task.target).position
        for _ in range(7):
            phase = task.phase
            if phase == "Navigate" and reach_ready(scene, point):
                task.phase = "Reach"
            elif phase == "Reach" and grasp_ready(scene, point):
                task.phase = "Grasp"
            elif phase == "Grasp" and scene.held == task.target:
                if task.destination is None:
                    self.events.append((scene.version, "transition:Grasp", "Done"))
                    self.completed_targets.append(task.target)
                    self.active = None
                    return None
                task.phase = "Carry"
            elif phase == "Carry" and distance(point, task.destination) < .165 and abs(scene.state[3]) < .20:
                task.phase = "Release"
            elif phase == "Release" and scene.held < 0 and scene.state[-1] < .09:
                if distance(point, task.destination) > .30:
                    raise GroundingError("Released object outside its placement tolerance.")
                self.events.append((scene.version, "transition:Release", "Done"))
                self.completed_targets.append(task.target)
                self.active = None
                return None
            else:
                break
            self.events.append((scene.version, f"transition:{phase}", task.phase))
            task.phase_steps = 0
        if scene.held >= 0 and scene.held != task.target:
            raise GroundingError("Wrong object grasped.")
        if task.phase in ("Carry", "Release") and scene.held < 0 and task.phase == "Carry":
            raise GroundingError("Object lost before release.")
        task.phase_steps += 1
        if task.phase_steps > 215:
            raise TimeoutError(f"{task.phase} failed to finish.")
        if task.phase == "Navigate":
            goal = approach(scene, point)
        elif task.phase == "Carry":
            if task.carry_pose is None:
                task.carry_pose = approach(scene, task.destination, .67)
            goal = task.carry_pose
        else:
            goal = Goal(*point, scene.state[2])
        return Instruction(task.phase, goal, task.target)

    def tick(self, scene):
        if self.status != "running":
            return None
        try:
            if scene.version <= self.last_version:
                raise PerceptionError("Runtime requires fresh perceptions at each physical tick.")
            self.last_version = scene.version
            p = Perception(scene)
            self.steps += 1
            if self.steps > self.budget:
                raise TimeoutError("Program exceeded its physical step budget.")
            for _ in range(128):
                if self.active is not None:
                    command = self.progress(p)
                elif self.pending:
                    command = self.start(self.pending.popleft(), p)
                else:
                    self.status = "complete"
                    return None
                if command is not None:
                    return command
            raise TimeoutError("Program exceeded its internal operation budget.")
        except (GroundingError, PerceptionError, TimeoutError) as error:
            self.status = type(error).__name__
            self.error = str(error)
            return None
