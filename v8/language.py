"""Typed finite bytecode for manipulation, following the V6 behavior section."""
from dataclasses import dataclass
from functools import lru_cache
import re

import numpy as np

from v6.interface import RULES, compile as goals


OPERATIONS=("STOP","APPROACH","CONTACT","PUSH","REPOSITION","WAIT")
PREDICATES=("ACTIVE","SATISFIED","HAS_TARGET","FAILED","ALIGNED","TOUCHING","TRUE")
DEFAULT="""WHILE TRUE LIMIT 24
IF ACTIVE
LET corrections = LOCAL_CORRECTIONS()
LET target = SELECT(corrections)
IF HAS_TARGET
SEQ
APPROACH(target, DIRECTION) TIMEOUT 24
CONTACT(target, DIRECTION) TIMEOUT 14
PUSH(target, DISPLACEMENT) TIMEOUT 22
END
IF FAILED
REPOSITION(target, DIRECTION) TIMEOUT 9
END
ELSE
WAIT(HAS_TARGET) TIMEOUT 5
END
ELSE
WAIT(ACTIVE) TIMEOUT 32
END
END
STOP"""


@dataclass(frozen=True)
class Program:
    goal: object
    behavior: str
    procedure: str
    instructions: tuple
    loops: int
    bindings: int


class Compiler:
    def __init__(self,source):
        self.lines=[line.split("#",1)[0].strip() for line in source.splitlines()]
        self.lines=[line for line in self.lines if line]
        self.code=[]
        self.position=0
        self.loops=0
        self.bindings={}

    def add(self,*word):
        index=len(self.code)
        self.code.append(word)
        return index

    def block(self,scope,depth=0):
        if depth>6: raise ValueError("Maximum procedure nesting is six")
        while self.position<len(self.lines):
            line=self.lines[self.position]
            if line in ("ELSE","END"): return line
            self.position+=1
            if line=="SEQ":
                self.block(scope,depth+1)
                self.consume("END")
                continue
            match=re.fullmatch(r"(IF|WHILE) (\w+)(?: LIMIT (\d+))?",line)
            if match:
                kind,predicate,limit=match.groups()
                if predicate not in PREDICATES or (kind=="WHILE")!=(limit is not None):
                    raise ValueError(f"Invalid conditional or unbounded loop: {line}")
                branch=self.add(kind,predicate,None)
                body=scope.copy()
                ending=self.block(body,depth+1)
                if kind=="WHILE":
                    if not 1<=int(limit)<=24 or self.loops>=8: raise ValueError("Loop bound must be 1–24 with at most eight loops")
                    loop=self.loops
                    self.loops+=1
                    self.add("JUMP",branch)
                    self.code[branch]=(kind,predicate,len(self.code),loop,int(limit))
                elif ending=="ELSE":
                    jump=self.add("JUMP",None)
                    self.code[branch]=(kind,predicate,len(self.code))
                    self.consume("ELSE")
                    alternative=scope.copy()
                    self.block(alternative,depth+1)
                    self.code[jump]=("JUMP",len(self.code))
                    scope.update({key:value for key,value in body.items() if alternative.get(key)==value})
                else: self.code[branch]=(kind,predicate,len(self.code))
                self.consume("END")
                continue
            match=re.fullmatch(r"LET ([a-z][\w]*) = (LOCAL_CORRECTIONS\(\)|SELECT\(([a-z][\w]*)\))",line)
            if match:
                name,expression,reference=match.groups()
                if reference is None:
                    scope[name]=("table",0)
                else:
                    if scope.get(reference)!= ("table",0): raise ValueError(f"SELECT needs a bound correction table: {line}")
                    slot=self.bindings.setdefault(name,len(self.bindings))
                    if slot>=6: raise ValueError("At most six object bindings")
                    scope[name]=("object",slot)
                    self.add("SELECT",slot)
                continue
            match=re.fullmatch(r"(APPROACH|CONTACT|PUSH|REPOSITION)\((\w+),\s*(DIRECTION|DISPLACEMENT)\) TIMEOUT (\d+)",line)
            if match:
                op,entity,parameter,timeout=match.groups()
                if entity in ("A","B","C","object_A","object_B","object_C"):
                    binding=-1-"ABC".index(entity[-1])
                elif scope.get(entity,(None,None))[0]=="object": binding=scope[entity][1]
                else: raise ValueError(f"Instruction needs a declared movable object: {line}")
                if (op=="PUSH")!=(parameter=="DISPLACEMENT") or not 1<=int(timeout)<=40:
                    raise ValueError(f"Invalid physical argument or timeout: {line}")
                self.add(op,binding,int(timeout))
                continue
            match=re.fullmatch(r"WAIT\((\w+)\) TIMEOUT (\d+)",line)
            if match and match[1] in PREDICATES and 1<=int(match[2])<=40:
                self.add("WAIT",match[1],int(match[2]))
                continue
            if line=="STOP":
                self.add("STOP")
                continue
            raise ValueError(f"Unsupported procedure line: {line}")

    def consume(self,line):
        if self.position>=len(self.lines) or self.lines[self.position]!=line: raise ValueError(f"Expected {line}")
        self.position+=1


@lru_cache(maxsize=256)
def compile_program(behavior,procedure=DEFAULT):
    if len(behavior)+len(procedure)>10000: raise ValueError("Program too long")
    goal=goals(behavior)
    if len([q for q in goal.program.rules if q.kind in ("terminal","always","eventually","until","prefer")])>RULES:
        raise ValueError("Too many observable requirements")
    if not any(q.kind in ("terminal","eventually") for q in goal.program.rules): raise ValueError("Missing mandatory objective")
    if any(n.op=="CONST" and (not np.isfinite(n.value) or abs(n.value)>100) for n in goal.program.nodes):
        raise ValueError("Unbounded or nonfinite mathematical literal")
    if any(x is not None and (not np.isfinite(x) or abs(x)>1) for x in goal.program.fixed):
        raise ValueError("Invalid fixed command")
    compiler=Compiler(procedure)
    if compiler.block({}) is not None or compiler.position!=len(compiler.lines): raise ValueError("Unexpected END or ELSE")
    if not compiler.code or compiler.code[-1]!=("STOP",): raise ValueError("Procedure must end with STOP")
    if len(compiler.code)>60: raise ValueError("Procedure exceeds 60 bytecode instructions")
    return Program(goal,behavior,procedure,tuple(compiler.code),compiler.loops,len(compiler.bindings))


def decode(source):
    text=source.strip()
    # Fences are transport markup. The content and syntax are validated verbatim.
    if text.startswith("```") and text.endswith("```"):
        text=text.split("\n",1)[1][:-3].strip()
    before,divider,after=text.partition("\nPROCEDURE\n")
    if not divider: raise ValueError("Expected a PROCEDURE separator on its own line")
    return compile_program(before,after)
