"""Lex, parse, type-check and lower authored task expressions to typed IR."""

import re
from dataclasses import dataclass

from v21.environment import COLORS, SKILLS, ZONES


class ProgramError(ValueError):
    pass


@dataclass(frozen=True)
class Expr:
    name: str
    args: tuple | None = None


@dataclass(frozen=True)
class IR:
    op: str
    type: str
    args: tuple = ()
    value: object = None


TOKEN = re.compile(r"\s+|#[^\n]*|[A-Za-z_][A-Za-z_0-9]*|-?\d+(?:\.\d+)?|[(),;=]")


def lex(text):
    tokens = []
    pos = 0
    while pos < len(text):
        match = TOKEN.match(text, pos)
        if match is None:
            raise ProgramError(f"Unrecognized token at character {pos}.")
        token = match[0]
        if not token.isspace() and not token.startswith("#"):
            tokens.append(token)
        pos = match.end()
    if len(tokens) > 4096:
        raise ProgramError("Program exceeds the token budget.")
    return tokens


class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.index = 0

    def peek(self):
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def take(self, expected=None):
        token = self.peek()
        if token is None or (expected is not None and token != expected):
            raise ProgramError(f"Expected {expected or 'expression'}, got {token}.")
        self.index += 1
        return token

    def expression(self, depth=0):
        if depth > 48:
            raise ProgramError("Program nesting exceeds the budget.")
        name = self.take()
        if not re.fullmatch(r"[A-Za-z_]\w*|-?\d+(?:\.\d+)?", name):
            raise ProgramError(f"Expected a name or number, got {name}.")
        if self.peek() != "(":
            return Expr(name)
        self.take("(")
        args = []
        if self.peek() != ")":
            args.append(self.expression(depth + 1))
            while self.peek() == ",":
                self.take(",")
                args.append(self.expression(depth + 1))
        self.take(")")
        return Expr(name, tuple(args))

    def program(self):
        bindings = []
        while self.peek() == "let":
            self.take("let")
            name = self.take()
            if not re.fullmatch(r"[a-z][a-z_0-9]*", name):
                raise ProgramError("Variable names must start with a lowercase letter.")
            self.take("=")
            bindings.append((name, self.expression()))
            self.take(";")
        task = self.expression()
        if self.peek() == ";":
            self.take(";")
        if self.peek() is not None:
            raise ProgramError(f"Unexpected trailing token {self.peek()}.")
        return tuple(bindings), task


# Return type followed by permitted argument type signatures.
RULES = {
    "Objects": ("ObjectSet", ((),)), "VisibleObjects": ("ObjectSet", ((),)),
    "Filter": ("ObjectSet", (("ObjectSet", "Color"), ("ObjectSet", "Shape"))),
    "Remaining": ("ObjectSet", (("ObjectSet",),)),
    "Select": ("Object", (("ObjectSet",), ("Color",))),
    "Nearest": ("Object", (("ObjectSet",),)), "Farthest": ("Object", (("ObjectSet",),)),
    "Largest": ("Object", (("ObjectSet",),)), "Smallest": ("Object", (("ObjectSet",),)),
    "BlocksLeftOf": ("ObjectSet", (("Object",),)), "BlocksRightOf": ("ObjectSet", (("Object",),)),
    "InZone": ("ObjectSet", (("ObjectSet", "Zone"),)), "Outside": ("ObjectSet", (("ObjectSet", "Zone"),)),
    "PositionOf": ("Position", (("Object",),)), "Center": ("Position", (("Zone",),)),
    "Between": ("Position", (("Position", "Position"),)),
    "Distance": ("Distance", (("Position", "Position"),)),
    "ApproachPose": ("Goal", (("Object",),)), "GraspPose": ("Goal", (("Object",),)),
    "Exists": ("Boolean", (("ObjectSet",),)), "Empty": ("Boolean", (("ObjectSet",),)),
    "Not": ("Boolean", (("Boolean",),)), "And": ("Boolean", (("Boolean", "Boolean"),)),
    "Or": ("Boolean", (("Boolean", "Boolean"),)),
    "LeftOf": ("Boolean", (("Object", "Object"),)), "RightOf": ("Boolean", (("Object", "Object"),)),
    "WithinReach": ("Boolean", (("Object",),)), "GraspReady": ("Boolean", (("Object",),)),
    "Holding": ("Boolean", (("Object",),)), "InsideZone": ("Boolean", (("Object", "Zone"),)),
    "GripperEmpty": ("Boolean", ((),)),
    "PickUp": ("Task", (("Object",), ("Color",))),
    "Place": ("Task", (("Object", "Zone"), ("Color", "Zone"))),
    "PlaceAt": ("Task", (("Object", "Position"),)),
    "If": ("Task", (("Boolean", "Task", "Task"),)),
    "RepeatUntil": ("Task", (("Boolean", "Task"), ("Boolean", "Task", "Number"))),
    "SwapPositions": ("Task", (("Object", "Object"), ("Color", "Color"))),
    "PREDICT": ("Command", (("Skill", "Goal"),)),
    "EXECUTE": ("Task", (("Command",),)), "Return": ("Task", (("Boolean",),)),
}

CONSTANTS = {**dict.fromkeys(COLORS, "Color"), **dict.fromkeys(SKILLS, "Skill"), **dict.fromkeys(ZONES, "Zone"),
             "Square": "Shape", "Round": "Shape", "True": "Boolean", "False": "Boolean"}


def lower(expr, symbols):
    if expr.args is None:
        name = expr.name
        if name in symbols:
            return IR("load", symbols[name], value=name)
        if name in CONSTANTS:
            literal = name == "True" if name in ("True", "False") else name
            return IR("literal", CONSTANTS[name], value=literal)
        if re.fullmatch(r"-?\d+(?:\.\d+)?", name):
            return IR("literal", "Number", value=float(name))
        raise ProgramError(f"Unknown name {name}.")
    args = tuple(lower(arg, symbols) for arg in expr.args)
    types = tuple(arg.type for arg in args)
    if expr.name == "Sequence" and args and all(kind == "Task" for kind in types):
        return IR("Sequence", "Task", args)
    if expr.name not in RULES:
        raise ProgramError(f"Unknown operation {expr.name}.")
    result, signatures = RULES[expr.name]
    if types not in signatures:
        raise ProgramError(f"{expr.name} received {types}; expected {signatures}.")
    if expr.name == "RepeatUntil" and len(args) == 3:
        budget = args[2].value
        if args[2].op != "literal" or not 1 <= budget <= 64 or int(budget) != budget:
            raise ProgramError("RepeatUntil requires a literal integer limit in [1, 64].")
    return IR(expr.name, result, args)


def compile_program(text):
    bindings, task = Parser(lex(text)).program()
    symbols, declarations = {}, []
    for name, expr in bindings:
        if name in symbols:
            raise ProgramError(f"Variable {name} is already declared.")
        item = lower(expr, symbols)
        if item.type in ("Task", "Command"):
            raise ProgramError("let binds values and rejects effects.")
        symbols[name] = item.type
        declarations.append(IR("bind", item.type, (item,), name))
    body = lower(task, symbols)
    if body.type != "Task":
        raise ProgramError("A program must end in a task.")
    return (*declarations, body)
