"""Versioned structured perception. It exposes no transition parameters."""

from v21.environment import ZONES


class PerceptionError(ValueError):
    pass


class Perception:
    def __init__(self, scene, *, current_version=None, max_age=0):
        if current_version is not None and current_version - scene.version > max_age:
            raise PerceptionError("Stale perception snapshot.")
        self.scene = scene
        self._objects = {o.id: o for o in scene.objects if scene.visible is None or o.id in scene.visible}

    def objects(self):
        return tuple(self._objects.values())

    def visible_objects(self):
        return self.objects()

    def object(self, identifier):
        try:
            return self._objects[identifier]
        except KeyError as error:
            raise PerceptionError(f"Object {identifier} is missing from perception.") from error

    def robot_state(self):
        return self.scene.state

    def object_pose(self, identifier):
        item = self.object(identifier)
        return (*item.position, item.orientation)

    def object_size(self, identifier):
        return self.object(identifier).size

    def object_color(self, identifier):
        return self.object(identifier).color

    def gripper_state(self):
        return self.scene.state[-1]

    def held_object(self):
        return self.scene.held

    def obstacles(self):
        return self.scene.obstacles

    def zones(self):
        return ZONES.copy()
