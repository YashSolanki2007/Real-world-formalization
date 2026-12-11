"""Authored programs and independent final-state expectations."""

from dataclasses import dataclass, replace
import math

import numpy as np

from v21.environment import ZONES, ZONE_RADIUS, fixture

SEEDS = (17, 29, 43)


@dataclass(frozen=True)
class TaskCase:
    name: str
    split: str
    program: str
    scene: object
    disturbance: float
    held: int
    placements: tuple
    targets: tuple

    @property
    def fixture(self):
        return self.scene, self.disturbance


def scene_for(seed, **kwargs):
    scene, disturbance = fixture(seed, **kwargs)
    ids = np.random.default_rng(seed + 991).permutation(len(scene.objects))
    return replace(scene, objects=tuple(replace(obj, id=int(i)) for obj, i in zip(scene.objects, ids))), disturbance


def objects(scene, color):
    return [obj for obj in scene.objects if obj.color == color]


def distances(scene, objects, reverse=False):
    sign = -1 if reverse else 1
    return min(objects, key=lambda obj: (sign * math.dist(obj.position, scene.state[:2]), obj.id))


def sizes(objects, reverse=False):
    return min(objects, key=lambda obj: ((-1 if reverse else 1) * obj.size, obj.id))


def evaluate(case, final):
    positions = {obj.id: obj.position for obj in final.objects}
    hit = final.held == case.held
    errors = []
    for identifier, center in case.placements:
        error = math.dist(positions[identifier], center) if identifier in positions else 1e3
        errors.append(error)
        hit = hit and error <= ZONE_RADIUS
    return {"success": bool(hit), "correct_object_held": final.held == case.held if case.held >= 0 else None,
            "placement_error": sum(errors) / len(errors) if errors else None}


def pick(name, split, source, fixture_pair, item):
    return TaskCase(name, split, source, *fixture_pair, item.id, (), (item.id,))


def place(name, split, source, fixture_pair, placements, targets=None):
    encoded = tuple((obj.id, ZONES[zone] if isinstance(zone, str) else zone) for obj, zone in placements)
    return TaskCase(name, split, source, *fixture_pair, -1, encoded,
                    tuple(obj.id for obj, _ in placements) if targets is None else targets)


def suite(seed):
    ordinary = scene_for(11000 + seed)
    shifted = scene_for(12000 + seed, test_position=True)
    r, b, g, y = ordinary[0].objects
    rows = [pick("red", "familiar", "PickUp(Red)", ordinary, r),
            pick("blue", "familiar", "PickUp(Blue)", ordinary, b),
            pick("shifted_red", "unseen_positions", "PickUp(Red)", shifted, objects(shifted[0], "Red")[0]),
            pick("shifted_green", "unseen_positions", "PickUp(Green)", shifted, objects(shifted[0], "Green")[0])]
    purple = scene_for(13000 + seed, colors=("Red", "Blue", "Green", "Purple", "Orange"))
    rows.append(pick("purple", "unseen_colors", "PickUp(Purple)", purple, objects(purple[0], "Purple")[0]))
    for name, source, selected in (
        ("nearest", "Nearest(Objects())", distances(ordinary[0], ordinary[0].objects)),
        ("farthest", "Farthest(Objects())", distances(ordinary[0], ordinary[0].objects, True)),
        ("largest", "Largest(Objects())", sizes(ordinary[0].objects, True)),
        ("smallest", "Smallest(Objects())", sizes(ordinary[0].objects)),
    ):
        rows.append(pick(name, "relational", f"PickUp({source})", ordinary, selected))
    relation = scene_for(14000 + seed, positions=[(-2., -1.), (1.8, -.6), (-.1, .6), (.9, -1.4)])
    rr, bb, gg, yy = relation[0].objects
    rows.extend([
        pick("left_of_blue", "relational", "PickUp(Nearest(BlocksLeftOf(Select(Blue))))", relation,
             distances(relation[0], (rr, gg, yy))),
        pick("right_of_red", "relational", "PickUp(Farthest(BlocksRightOf(Select(Red))))", relation,
             distances(relation[0], (bb, gg, yy), True)),
    ])
    nested = scene_for(15000 + seed, colors=("Red", "Red", "Blue", "Blue", "Green", "Yellow"),
                       positions=[(-1.8, -.8), (-.7, .55), (.5, -1.2), (1.66, -.7), (2.2, .5), (-2.3, .3)])
    nr, nr2, nb, nb2, ng, ny = nested[0].objects
    for name, source, selected in (
        ("nearest_red", "Nearest(Filter(Objects(),Red))", distances(nested[0], (nr, nr2))),
        ("largest_blue", "Largest(Filter(Objects(),Blue))", sizes((nb, nb2), True)),
        ("nearest_left_green", "Nearest(BlocksLeftOf(Select(Green)))", distances(nested[0], (nr, nr2, nb, nb2, ny))),
        ("deep_nested", "Smallest(Filter(Outside(BlocksLeftOf(Select(Green)),ZoneA),Blue))", sizes((nb, nb2))),
    ):
        rows.append(pick(name, "unseen_nested", f"PickUp({source})", nested, selected))
    zone = scene_for(16000 + seed, positions=[(-2.56, 2.39), (-2.31, 2.41), (1.3, -.5), (-.2, -.4)])
    rows.append(pick("smallest_in_zone", "unseen_nested", "PickUp(Smallest(InZone(Objects(),ZoneA)))", zone,
                     sizes(zone[0].objects[:2])))
    rows.extend([
        place("red_a", "familiar", "Place(Red,ZoneA)", ordinary, ((r, "ZoneA"),)),
        place("red_b", "familiar", "Place(Red,ZoneB)", ordinary, ((r, "ZoneB"),)),
        place("blue_b", "familiar", "Place(Blue,ZoneB)", ordinary, ((b, "ZoneB"),)),
        place("two_place", "unseen_composition", "Sequence(Place(Red,ZoneA),Place(Blue,ZoneB))", ordinary,
              ((r, "ZoneA"), (b, "ZoneB"))),
        place("three_place", "longer_sequence", "Sequence(Place(Red,ZoneA),Place(Blue,ZoneB),Place(Green,Temp))",
              ordinary, ((r, "ZoneA"), (b, "ZoneB"), (g, "Temp"))),
        place("repeat_reds", "structural", "RepeatUntil(Empty(Outside(Filter(Objects(),Red),ZoneA)),Place(Nearest(Outside(Filter(Objects(),Red),ZoneA)),ZoneA),4)",
              nested, ((nr, "ZoneA"), (nr2, "ZoneA"))),
        place("fixed_nested_two", "structural",
              "Sequence(Place(Nearest(Filter(Objects(),Red)),ZoneA),Place(Largest(Filter(Objects(),Blue)),ZoneB))",
              nested, ((distances(nested[0], (nr, nr2)), "ZoneA"), (sizes((nb, nb2), True), "ZoneB"))),
        pick("if_red", "structural", "If(Exists(Filter(Objects(),Red)),PickUp(Red),PickUp(Blue))", ordinary, r),
        place("swap", "structural", "SwapPositions(Red,Blue)", ordinary,
              ((r, b.position), (b, r.position)), (r.id, b.id, r.id)),
    ])
    no_red = scene_for(17000 + seed, colors=("Blue", "Green", "Yellow", "Purple"))
    rows.append(pick("if_blue", "structural", "If(Exists(Filter(Objects(),Red)),PickUp(Red),PickUp(Blue))", no_red,
                     objects(no_red[0], "Blue")[0]))
    remaining = scene_for(18000 + seed, positions=[(-2.4, 1.4), (2.1, -1.3), (1.9, -.85), (2.45, .3)])
    largest = sizes(remaining[0].objects, True)
    second = min((o for o in remaining[0].objects if o.id != largest.id), key=lambda o: (math.dist(o.position, ZONES["ZoneA"]), o.id))
    rows.append(place("largest_then_remaining", "unseen_composition",
                      "Sequence(Place(Largest(Objects()),ZoneA),Place(Nearest(Remaining(Objects())),ZoneB))",
                      remaining, ((largest, "ZoneA"), (second, "ZoneB"))))
    obstacle = scene_for(19000 + seed, obstacle=True)
    windy = scene_for(20000 + seed, disturbance=.49, test_position=True)
    rows.append(place("obstacle", "physical_obstacle", "Place(Red,ZoneA)", obstacle,
                      ((objects(obstacle[0], "Red")[0], "ZoneA"),)))
    rows.append(place("wind", "physical_disturbance", "Place(Blue,ZoneB)", windy,
                      ((objects(windy[0], "Blue")[0], "ZoneB"),)))
    return rows


EDITS = (("red", "blue"), ("nearest", "farthest"), ("largest", "smallest"), ("red_a", "red_b"),
         ("red_a", "two_place"), ("fixed_nested_two", "repeat_reds"), ("red", "if_red"))
