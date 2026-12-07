"""Typed, identity-preserving graph lowered from the V5 executable language."""
import ast
import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
import re
from typing import Optional

import numpy as np
from v5.dsl import parse, OPERATORS

OPS=("PAD","CONST","UNKNOWN","POSITION","VELOCITY","TIME","FORCE","PARAM","REF",
     "BIND","CALL","X","Y","ADD","SUB","MUL","DIV","NEG","POS","ABS","SIGN","SQUARE",
     "SQRT","SIN","COS","NORM","VEC","DOT","MIN","MAX","CLAMP","GT","GE","LT","LE",
     "EQ","NE","AND","OR","NOT","IF","REQUIRE","PREFERENCE","MINIMIZE","MAXIMIZE",
     "FIX","DELEGATE","DESCRIBE","LET","RET")
OP={name:i for i,name in enumerate(OPS)}
EXPR={**OPERATORS,ast.Sub:"SUB",ast.Mult:"MUL",ast.Div:"DIV"}
TYPES={"scalar":0,"vector":1,"bool":2}
UNITS={"scalar":0,"m":1,"m/s":2,"s":3,"N":4,"kg":5,"drag":6,"mixed":7,"bool":8}
AXES=("x","y")
MAX_NODES=84


@dataclass(frozen=True)
class Node:
    op: str
    typ: str="scalar"
    parents: tuple=()
    literal: float=0.
    axis: int=0
    identity: int=0
    unit: str="scalar"
    top: int=0
    role: int=0


@dataclass(frozen=True)
class Graph:
    source: str
    nodes: tuple
    rules: tuple
    fixed: tuple
    delegated: tuple
    normalized: str

    @property
    def signature(self):
        rows=[(n.op,n.typ,n.parents,n.literal,n.axis,n.identity,n.role) for n in self.nodes]
        return hashlib.sha256(repr(rows).encode()).hexdigest()

    @property
    def shape_signatures(self):
        transparent={"REF","LET","CALL","BIND","RET","PARAM"}
        def convert(i):
            n=self.nodes[i]
            if n.op in transparent: return convert(n.parents[0])
            return (n.op,n.typ,n.axis,tuple(convert(j) for j in n.parents))
        return tuple(convert(self.nodes[i].parents[0]) for i in self.rules)


def normalize(source):
    normalized=[]
    unknown=set()
    lines=source.splitlines()
    k=0
    def axes(text):
        for var in ("velocity","position","force"):
            text=re.sub(rf"\b{var}_([xy])\b",rf"{var}.\1",text)
        return text
    while k<len(lines):
        line=axes(lines[k].strip()); k+=1
        if not line: continue
        if line.startswith("OBSERVE "):
            names=[]
            for name in line[8:].split(","):
                root=name.strip().split(".")[0]
                if root not in names: names.append(root)
            line="OBSERVE "+", ".join(names)
        if line.startswith("DELEGATE "): line="PREDICT "+line[9:]
        m=re.fullmatch(r"DEFINE (\w+):\s*(.*)",line)
        if m:
            name,body=m.groups()
            if not body:
                body=axes(lines[k].strip().removeprefix("RETURN ")); k+=1
            line=f"LET {name} = {body}"
        m=re.fullmatch(r"(?:PARAMETER (\w+)\s*=\s*UNKNOWN|UNKNOWN (\w+))",line)
        if m:
            name=m.group(1) or m.group(2)
            unknown.add(name)
            line=f"PARAMETER {name} = 0"
        m=re.fullmatch(r"REQUIRE (.+?)\s*(<=|>=)\s*(.+)",line)
        if m:
            lhs,cmp,rhs=m.groups()
            delta=f"({lhs})-({rhs})" if cmp=="<=" else f"({rhs})-({lhs})"
            line=f"REQUIRE TRACK(max(0, {delta}), 0, 0)"
        normalized.append(line)
    return "\n".join(normalized),unknown


@lru_cache(maxsize=24000)
def compile_graph(source):
    text,unknown=normalize(source)
    program=parse(text)
    nodes=[Node("PAD")]
    variables={}
    functions={}
    roles={}
    rules=[]
    bindings={}
    fixed=[0,0]
    delegated=[]
    public_units={"mass":"kg","drag":"drag","external_x":"N","external_y":"N","resistance":"mixed"}
    base_ids={"position":1,"velocity":2,"time":3,"force":4,"mass":5,"drag":6,
              "external_x":7,"external_y":8,"resistance":9,"relation":10,"acceleration":11}
    cse={}

    def identity(name):
        if name in base_ids: return base_ids[name]
        if name not in roles: roles[name]=12+len(roles)
        return roles[name]

    def add(op,typ="scalar",parents=(),literal=0.,axis=0,ident=0,unit="scalar",top=0,role=0):
        item=Node(op,typ,tuple(parents),float(literal),axis,ident,unit,top,role)
        if item not in cse:
            if len(nodes)>=MAX_NODES: raise ValueError("Expanded graph exceeds node bound")
            cse[item]=len(nodes)
            nodes.append(item)
        return cse[item]

    for name in ("position","velocity","time","force"):
        unit={"position":"m","velocity":"m/s","time":"s","force":"N"}[name]
        variables[name]=add(name.upper(),"scalar" if name=="time" else "vector",ident=identity(name),unit=unit)

    def expand(expr,local,depth=0):
        if depth>32: raise ValueError("Expanded graph exceeds depth bound")
        t=expr.dsl_type
        def sub(n): return expand(n,local,depth+1)
        def operator(kind,*nodeset):
            units={nodes[j].unit for j in nodeset if nodes[j].op!="CONST"}
            unit="bool" if t=="bool" else (next(iter(units)) if len(units)==1 else "mixed" if units else "scalar")
            return add(kind,t,nodeset,unit=unit)
        if isinstance(expr,ast.Constant): return add("CONST",t,literal=expr.value,unit="bool" if t=="bool" else "scalar")
        if isinstance(expr,ast.Name):
            j=local[expr.id] if expr.id in local else variables[expr.id]
            return add("REF",t,(j,),ident=nodes[j].identity,unit=nodes[j].unit)
        if isinstance(expr,ast.Attribute):
            j=sub(expr.value); axis=AXES.index(expr.attr)+1
            return add(expr.attr.upper(),t,(j,),axis=axis,ident=nodes[j].identity,unit=nodes[j].unit)
        if isinstance(expr,ast.UnaryOp): return operator(EXPR[type(expr.op)],sub(expr.operand))
        if isinstance(expr,ast.BinOp): return operator(EXPR[type(expr.op)],sub(expr.left),sub(expr.right))
        if isinstance(expr,ast.Compare): return operator(EXPR[type(expr.ops[0])],sub(expr.left),sub(expr.comparators[0]))
        if isinstance(expr,ast.BoolOp):
            it=iter(expr.values)
            val=sub(next(it))
            for item in it: val=operator(EXPR[type(expr.op)],val,sub(item))
            return val
        if isinstance(expr,ast.IfExp): return operator("IF",sub(expr.test),sub(expr.body),sub(expr.orelse))
        if isinstance(expr,ast.Call):
            fn=expr.func.id
            args=tuple(map(sub,expr.args))
            if fn not in functions: return operator(fn.upper(),*args)
            names,body,lexical=functions[fn]
            context=dict(lexical)
            for i,(name,j) in enumerate(zip(names,args)):
                context[name]=add("BIND",nodes[j].typ,(j,),ident=identity(f"{fn}.{name}"),unit=nodes[j].unit)
            inner=expand(body,context,depth+1)
            return add("CALL",t,(inner,),ident=identity(fn),unit=nodes[inner].unit)
        raise ValueError("Unsupported typed expression")

    for line in program.statements:
        k=line.kind
        if k=="DEFINE":
            functions[line.name]=(line.args,line.trees[0],dict(variables))
            if not line.args: expand(line.trees[0],{})
            continue
        if k=="PREDICT":
            for value in line.args:
                axis=AXES.index(value[-1])+1
                delegated.append(add("DELEGATE",axis=axis,ident=4,unit="N",top=1,role=5))
            continue
        if not line.trees: continue
        if k=="PARAMETER" and line.name in unknown:
            variables[line.name]=add("UNKNOWN",ident=identity(line.name),unit=public_units.get(line.name,"scalar"),top=1)
            continue
        args=tuple(expand(x,{}) for x in line.trees)
        j=args[0]
        if k in ("PARAMETER","LET"):
            variables[line.name]=add("PARAM" if k=="PARAMETER" else "LET",nodes[j].typ,args,
                                       ident=identity(line.name),unit=public_units.get(line.name,nodes[j].unit),top=1)
        elif k=="FIX":
            axis=AXES.index(line.name[-1])+1
            fixed[axis-1]=add("FIX",parents=args,axis=axis,ident=4,unit="N",top=1,role=4)
        elif k=="REQUIRE":
            if line.name!="TRACK": raise ValueError("Unsupported mandatory objective")
            rules.append(add("REQUIRE",parents=args,unit=nodes[j].unit,top=1,role=2))
        elif k=="PREFER":
            kind="PREFERENCE" if line.name=="TRACK" else line.name
            add(kind,parents=args,unit=nodes[j].unit,top=1,role=3)
        elif k=="DESCRIBE":
            add("DESCRIBE",nodes[j].typ,args,ident=identity(line.name),unit="N",top=1,role=1)

    # Description nodes are available to the neural controller but do not evaluate a force assignment.
    return Graph(source,tuple(nodes),tuple(rules),tuple(fixed),tuple(delegated),text)


class ProgramBank:
    def __init__(self,sources):
        self.graphs=[compile_graph(src) for src in sources]
        length=max(len(g.nodes) for g in self.graphs)
        b=len(sources)
        self.code=np.zeros((b,length,9),np.int32)
        self.literal=np.zeros((b,length),np.float32)
        self.fixed=np.zeros((b,2),np.int32)
        self.rules=np.zeros((b,max(2,max(len(g.rules) for g in self.graphs))),np.int32)
        for i,g in enumerate(self.graphs):
            self.fixed[i]=g.fixed
            self.rules[i,:len(g.rules)]=g.rules
            for j,n in enumerate(g.nodes):
                padded=(*n.parents,0,0,0)[:3]
                self.code[i,j]=[OP[n.op],TYPES[n.typ],n.axis,min(n.identity,95),*padded,n.top,
                                UNITS[n.unit]+9*n.role]
                self.literal[i,j]=n.literal

    def batch(self,index):
        code=self.code[index]
        size=np.flatnonzero(np.any(code[:,:,0]>0,axis=0))[-1]+1
        return (np.ascontiguousarray(code[:,:size]),np.ascontiguousarray(self.literal[index,:size]),
                self.fixed[index],self.rules[index])
