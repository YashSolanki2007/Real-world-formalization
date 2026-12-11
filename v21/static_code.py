"""Hand-authored Python task recipes, with live scene queries and classical control."""

from v21.dsl import IR
from v21.runtime import GroundingError, Machine
from v21.tasks import distances, objects, sizes


def literal(value, kind):
    return IR("literal", kind, value=value)


def pickup(item):
    return IR("PickUp", "Task", (literal(item.id, "Object"),))


def place(item, zone):
    return IR("Place", "Task", (literal(item.id, "Object"), literal(zone, "Zone")))


def point(item, location):
    return IR("PlaceAt", "Task", (literal(item.id, "Object"), literal(location, "Position")))


def deferred(callback):
    return IR("python", "Task", value=callback)


def recipe(name, scene):
    def color(name):
        candidates = objects(scene, name)
        if len(candidates) != 1:
            raise GroundingError(f"Python reference requires a single {name} object.")
        return candidates[0]

    if name in ("red", "shifted_red", "blue", "shifted_green", "purple"):
        return [pickup(color(name.replace("shifted_", "").capitalize()))]
    if name in ("nearest", "farthest", "largest", "smallest"):
        choice = (distances(scene, scene.objects, name == "farthest") if name in ("nearest", "farthest")
                  else sizes(scene.objects, name == "largest"))
        return [pickup(choice)]
    if name in ("left_of_blue", "right_of_red", "nearest_left_green", "deep_nested"):
        right = name == "right_of_red"
        anchor = color("Red" if right else "Blue" if name == "left_of_blue" else "Green")
        candidates = [o for o in scene.objects if (o.position[0] > anchor.position[0] if right
                                                  else o.position[0] < anchor.position[0])]
        if name == "deep_nested":
            return [pickup(sizes([o for o in candidates if o.color == "Blue"]))]
        return [pickup(distances(scene, candidates, right))]
    if name in ("nearest_red", "largest_blue"):
        options = objects(scene, "Red" if name == "nearest_red" else "Blue")
        return [pickup(distances(scene, options) if name == "nearest_red" else sizes(options, True))]
    if name == "smallest_in_zone":
        from v21.runtime import inside
        return [pickup(sizes([o for o in scene.objects if inside(o.position, "ZoneA")]))]
    if name in ("red_a", "red_b", "blue_b", "obstacle", "wind"):
        return [place(color("Blue" if name in ("blue_b", "wind") else "Red"),
                      "ZoneA" if name in ("red_a", "obstacle") else "ZoneB")]
    if name in ("if_red", "if_blue"):
        return [pickup(color("Red" if objects(scene, "Red") else "Blue"))]
    if name in ("two_place", "three_place"):
        result = [place(color("Red"), "ZoneA"), place(color("Blue"), "ZoneB")]
        return result + [place(color("Green"), "Temp")] if name == "three_place" else result
    if name == "fixed_nested_two":
        return [place(distances(scene, objects(scene, "Red")), "ZoneA"),
                place(sizes(objects(scene, "Blue"), True), "ZoneB")]
    if name == "repeat_reds":
        from v21.runtime import inside
        def repeat(current):
            pending = [o for o in objects(current, "Red") if not inside(o.position, "ZoneA")]
            return [place(distances(current, pending), "ZoneA"), deferred(repeat)] if pending else []
        return repeat(scene)
    if name == "swap":
        from v21.environment import ZONES
        a, b = color("Red"), color("Blue")
        return [point(a, ZONES["Temp"]), point(b, a.position), point(a, b.position)]
    if name == "largest_then_remaining":
        first = sizes(scene.objects, True)
        return [place(first, "ZoneA"), deferred(lambda current: [place(distances(current, [o for o in current.objects
                                                                                          if o.id != first.id]), "ZoneB")])]
    raise GroundingError(f"No Python implementation for {name}.")


class PythonMachine(Machine):
    def __init__(self, name):
        super().__init__((deferred(lambda scene: recipe(name, scene)),))

    def start(self, node, perception):
        if node.op == "python":
            self.pending.extendleft(reversed(node.value(perception.scene)))
            return None
        return super().start(node, perception)
