# Blueprint language reference

The language consists of optional typed value bindings followed by one task. Calls are positional, case-sensitive, and nestable. Lines starting with `#` are comments. Identifiers beginning with a lowercase letter can be bound once with `let`. A binding evaluates when the runtime reaches it. A bound object retains its ID while a subsequent `PositionOf` reads that object's current position.

```text
let target = Largest(Filter(Objects(),Red));
Sequence(Place(target,ZoneB),Return(InsideZone(target,ZoneB)))
```

```ebnf
program = { "let" identifier "=" expression ";" }, expression, [ ";" ] ;
expression = name | number | name "(" [ expression { "," expression } ] ")" ;
```

The final expression must have type `Task`. `let` accepts value expressions. `Task` and `Command` are effects and cannot be bound in `let`. The compiler rejects unknown names, signature mismatches and excessive nesting.

## Values and expressions

| Operations | Input and output |
|---|---|
| `Objects()`, `VisibleObjects()` | Perceived objects → `ObjectSet`. Both use current visibility. |
| `Filter(set, attribute)` | `ObjectSet` and `Color` or `Shape` → `ObjectSet` |
| `Remaining(set)` | `ObjectSet` → members neither completed by this program nor currently held |
| `Select(set)`, `Select(color)` | A singleton `ObjectSet` or unique perceived `Color` → `Object` |
| `Nearest(set)`, `Farthest(set)` | `ObjectSet` → `Object` by distance to the base |
| `Largest(set)`, `Smallest(set)` | `ObjectSet` → `Object` by perceived size |
| `BlocksLeftOf(object)`, `BlocksRightOf(object)` | `Object` → `ObjectSet`, comparing world x coordinates |
| `InZone(set, zone)`, `Outside(set, zone)` | `ObjectSet` and `Zone` → `ObjectSet` |
| `PositionOf(object)`, `Center(zone)` | `Object` or `Zone`, respectively → `Position` |
| `Between(a, b)`, `Distance(a, b)` | Two positions → midpoint `Position` or Euclidean `Distance`, respectively |
| `ApproachPose(object)`, `GraspPose(object)` | `Object` → `Goal` containing position and heading |
| `Exists(set)`, `Empty(set)` | `ObjectSet` → `Boolean` |
| `Not(a)`, `And(a, b)`, `Or(a, b)` | Boolean logic. `And` and `Or` short-circuit. |
| `LeftOf(a, b)`, `RightOf(a, b)` | Two objects → `Boolean` |
| `WithinReach(object)`, `GraspReady(object)`, `Holding(object)` | `Object` → `Boolean` |
| `InsideZone(object, zone)`, `GripperEmpty()` | Test location or gripper contents → `Boolean` |

Available colors are `Red`, `Blue`, `Green`, `Purple`, `Yellow`, and `Orange`. Shapes are `Square` and `Round`. Zones are `ZoneA`, `ZoneB`, and `Temp`. Numeric literals have type `Number`. The Boolean literals are `True` and `False`. Distance and size selectors break ties by stable object ID and fail on empty sets. A singular color reference fails when there are zero or multiple visible matches.

## Tasks and neural calls

| Task | Runtime behavior |
|---|---|
| `PickUp(object_or_color)` | Navigate, reach, and grasp until the specified object is physically held. |
| `Place(object_or_color, zone)` | Acquire the object if needed, carry it to a placement slot, and release. |
| `PlaceAt(object, position)` | Acquire, carry, and release at the requested point. |
| `SwapPositions(a, b)` | Resolve two distinct objects and exchange their starting locations via `Temp`. Arguments must both be objects or both colors. |
| `Sequence(task, ...)` | Run one or more tasks in order. |
| `If(predicate, then_task, else_task)` | Evaluate the Boolean condition against the current snapshot and run one branch. |
| `RepeatUntil(predicate, task [, limit])` | Recheck the condition between iterations. The default bound is 12, and a supplied limit must be an integer literal from 1 to 64. |
| `Return(predicate)` | End the current program if the Boolean condition is true. A false condition records failure. |
| `EXECUTE(PREDICT(skill, goal))` | Create a typed skill request from a `Skill` and `Goal`, run the instructor and executor, and apply one bounded control tick. |

The explicit example below exposes the two physical operations for one tick. The manipulation tasks use the same dispatch repeatedly as their physical predicates change.

```text
EXECUTE(PREDICT(Navigate,ApproachPose(Select(Red))))
```

The runtime advances from fresh snapshots. A missing object, stale scene, bad grasp, or out-of-tolerance release produces a recorded failure. The default limit is 1,100 physical ticks, with 215 ticks per manipulation phase and 128 internal interpreter operations per tick. Only the simulator integrates actions and changes block positions. One live-edit case replaces the pending program at a reach boundary with an empty gripper.
