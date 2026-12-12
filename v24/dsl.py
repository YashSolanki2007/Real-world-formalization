"""Typed, bounded task language for Go1 geometry and local skills."""

import ast
from dataclasses import dataclass
import math
import re


class ProgramError(ValueError):
    """The source is malformed or contains an unsupported operation."""


@dataclass(frozen=True)
class Skill:
    name: str
    value: object
    speed: float = 0.


@dataclass(frozen=True)
class Conditional:
    predicate: str
    yes: tuple
    no: tuple


MAX_SKILLS = 64


def compile_program(source, waypoint_names):
    if len(source) > 12_000:
        raise ProgramError("Program source is too large.")
    bindings = {}
    lines = [part.strip() for part in source.split(";") if part.strip()]
    if not lines:
        raise ProgramError("Expected a task.")

    def parse(text):
        try:
            return ast.parse(text, mode="eval").body
        except (SyntaxError, RecursionError) as error:
            raise ProgramError(str(error)) from error

    def value(node):
        if isinstance(node, ast.Name):
            if node.id in bindings:
                return bindings[node.id]
            if node.id in waypoint_names:
                return node.id
            if node.id == "PREDICT":
                return 0.
        if isinstance(node, ast.Constant) and type(node.value) in (int, float) and math.isfinite(node.value):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            number = value(node.operand)
            if type(number) is float:
                return -number
        raise ProgramError("Expected a defined waypoint, a finite number, or PREDICT.")

    def number(node, lo, hi):
        item = value(node)
        if type(item) is not float or not lo <= item <= hi:
            raise ProgramError(f"Expected a number in [{lo}, {hi}].")
        return item

    def target(node):
        item = value(node)
        if not isinstance(item, str):
            raise ProgramError("Expected a named waypoint.")
        return item

    def lower(node, depth=0):
        if depth > 20 or not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.keywords:
            raise ProgramError("Expected a positional task call within the nesting limit.")
        name, args = node.func.id, node.args
        if name == "Sequence" and args:
            result = []
            for item in args:
                result.extend(lower(item, depth+1))
                if weight(result) > MAX_SKILLS:
                    raise ProgramError("The expanded program exceeds 64 skills.")
            return tuple(result)
        if name == "Repeat" and len(args) == 2:
            cycles = number(args[0], 1, 12)
            if cycles != int(cycles):
                raise ProgramError("Repeat count must be an integer.")
            body = lower(args[1], depth+1)
            if weight(body)*cycles > MAX_SKILLS:
                raise ProgramError("The expanded program exceeds 64 skills.")
            return body*int(cycles)
        if name == "If" and len(args) == 3:
            pred = args[0]
            if not (isinstance(pred, ast.Call) and isinstance(pred.func, ast.Name)
                    and pred.func.id == "IsStanding" and not pred.args and not pred.keywords):
                raise ProgramError("The condition must be IsStanding().")
            return (Conditional(pred.func.id, lower(args[1], depth+1), lower(args[2], depth+1)),)
        if name == "Move" and len(args) in (1, 2):
            return (Skill(name, target(args[0]), number(args[1], -.55, 1.2) if len(args) == 2 else 0.),)
        if name == "Face" and len(args) == 1:
            return (Skill(name, target(args[0])),)
        if name == "Turn" and len(args) == 1:
            return (Skill(name, math.radians(number(args[0], -180., 180.))),)
        if name == "Stand" and len(args) == 1:
            return (Skill(name, number(args[0], .25, 5.)),)
        raise ProgramError(f"Invalid signature for {name}.")

    def weight(items):
        return sum(max(weight(x.yes), weight(x.no)) if isinstance(x, Conditional) else 1 for x in items)

    for line in lines[:-1]:
        match = re.fullmatch(r"let ([a-z][a-z0-9_]*) = (.+)", line)
        if not match or match[1] in bindings or match[1] in waypoint_names:
            raise ProgramError("Expected a unique binding of the form 'let name = value'.")
        bindings[match[1]] = value(parse(match[2]))
    return lower(parse(lines[-1]))
