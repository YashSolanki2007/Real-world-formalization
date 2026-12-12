"""A bounded, dimension-checked expression language for batched physics."""

import ast
from dataclasses import dataclass
from fractions import Fraction
import operator
import re

import numpy as np


class PhysicsError(ValueError):
    pass


DIMLESS = (0, 0, 0)
BASIS = {"m": (1, 0, 0), "s": (0, 1, 0), "kg": (0, 0, 1),
         "N": (1,-2,1), "rad": DIMLESS}


def dims(a, b, scale=1):
    return tuple(x+scale*y for x,y in zip(a,b))


def unit(text):
    """Use products, quotients and integer powers of SI symbols."""
    try:
        root=ast.parse(text.replace("^","**"),mode="eval").body
    except SyntaxError as error:
        raise PhysicsError(f"Invalid unit {text!r}.") from error
    def resolve(node):
        if isinstance(node,ast.Name) and node.id in BASIS:
            return BASIS[node.id]
        if isinstance(node,ast.Constant) and type(node.value) is int and node.value==1:
            return DIMLESS
        if isinstance(node,ast.BinOp):
            left=resolve(node.left)
            if isinstance(node.op,(ast.Mult,ast.Div)):
                return dims(left,resolve(node.right), -1 if isinstance(node.op,ast.Div) else 1)
            if isinstance(node.op,ast.Pow):
                power=literal(node.right)
                if power is not None and int(power)==power and abs(power)<=8:
                    return tuple(int(power)*p for p in left)
        raise PhysicsError(f"Invalid unit {text!r}.")
    return resolve(root)


@dataclass(frozen=True)
class Type:
    shape: tuple = ()
    dimensions: tuple = DIMLESS
    flag: bool = False


@dataclass(frozen=True)
class Node:
    op: str
    type: Type
    children: tuple=()
    value: object=None


@dataclass(frozen=True)
class Equation:
    name: str
    mode: str
    expression: Node


def literal(node):
    if isinstance(node,ast.Constant) and type(node.value) in (int,float) and np.isfinite(node.value):
        return node.value
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub):
        found=literal(node.operand)
        if found is not None:
            return -found
    return None


SYNTAX = re.compile(r"(INPUT|EXACT|APPROXIMATE|UNKNOWN)\s+([A-Za-z_]\w*)\[([^\]]+)\](?:\s*:\s*(\d+(?:x\d+)?))?(?:\s*=\s*(.*))?$")
FUNCTION = re.compile(r"def\s+([A-Za-z_]\w*)\(([\w, ]*)\)\s*=\s*(.+)$")


def parse(source):
    if len(source)>20_000:
        raise PhysicsError("Blueprint exceeds the source budget.")
    declarations, functions = {}, {}
    for lineno,line in enumerate(source.splitlines(),1):
        text=line.split("#",1)[0].strip()
        if not text:
            continue
        fn=FUNCTION.fullmatch(text)
        declaration=SYNTAX.fullmatch(text)
        if fn:
            name,args,body=fn.groups()
            args=tuple(i.strip() for i in args.split(",") if i.strip())
            if len(set(args))!=len(args) or any(not a.isidentifier() for a in args):
                raise PhysicsError(f"Bad function parameters at line {lineno}.")
            item=(args,body)
            block=functions
        elif declaration:
            mode,name,measure,shape,body=declaration.groups()
            shape=tuple(map(int,shape.split("x"))) if shape else ()
            if any(not 1<=n<=32 for n in shape):
                raise PhysicsError("Tensor dimension is outside the range 1–32.")
            item=(mode,Type(shape,unit(measure)),body)
            block=declarations
        else:
            raise PhysicsError(f"Invalid declaration at line {lineno}.")
        if name in declarations or name in functions:
            raise PhysicsError(f"Duplicate declaration {name}.")
        block[name]=item
    return declarations,functions


def expression(text):
    try:
        return ast.parse(text.replace("^","**"),mode="eval").body
    except (SyntaxError,RecursionError) as error:
        raise PhysicsError(f"Invalid expression {text!r}.") from error


def infer(node, lookup, functions, bindings=None, depth=0):
    if depth>35:
        raise PhysicsError("Expression expansion exceeded the depth limit.")
    env={} if bindings is None else bindings
    child=lambda item:infer(item,lookup,functions,env,depth+1)
    const=literal(node)
    if const is not None:
        return Node("literal",Type(),value=const)
    if isinstance(node,ast.Name):
        return env[node.id] if node.id in env else Node("read",lookup(node.id),value=node.id)
    if isinstance(node,(ast.List,ast.Tuple)) and node.elts:
        children=tuple(child(item) for item in node.elts)
        ty=children[0].type
        if ty.flag or any(x.type!=ty for x in children) or len(ty.shape)>=2:
            raise PhysicsError("A tensor literal needs uniform scalar or vector entries.")
        return Node("stack",Type((len(children),*ty.shape),ty.dimensions),children)
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub):
        x=child(node.operand)
        if not x.type.flag:
            return Node("neg",x.type,(x,))
    if isinstance(node,ast.Subscript):
        x,i=child(node.value),literal(node.slice)
        if x.type.shape and i is not None and int(i)==i and 0<=i<x.type.shape[0]:
            return Node("index",Type(x.type.shape[1:],x.type.dimensions,x.type.flag),(x,),int(i))
    if isinstance(node,ast.Compare) and len(node.ops)==1:
        a,b=child(node.left),child(node.comparators[0])
        comparisons={ast.Lt:"lt",ast.LtE:"le",ast.Gt:"gt",ast.GtE:"ge",ast.Eq:"eq"}
        if a.type==b.type and not a.type.flag and type(node.ops[0]) in comparisons:
            return Node(comparisons[type(node.ops[0])],Type(a.type.shape,DIMLESS,True),(a,b))
        raise PhysicsError("Comparisons need matching units and shapes.")
    if isinstance(node,ast.BinOp):
        a,b=child(node.left),child(node.right)
        ta,tb=a.type,b.type
        if ta.flag or tb.flag or (ta.shape and tb.shape and ta.shape!=tb.shape):
            raise PhysicsError("Invalid tensor arithmetic.")
        shape=ta.shape or tb.shape
        if isinstance(node.op,(ast.Add,ast.Sub)) and ta.dimensions==tb.dimensions:
            return Node("add" if isinstance(node.op,ast.Add) else "sub",Type(shape,ta.dimensions),(a,b))
        if isinstance(node.op,(ast.Mult,ast.Div)):
            multiply=isinstance(node.op,ast.Mult)
            return Node("mul" if multiply else "div",Type(shape,dims(ta.dimensions,tb.dimensions,1 if multiply else -1)),(a,b))
        p=literal(node.right)
        if isinstance(node.op,ast.Pow) and p is not None and abs(p)<=8:
            return Node("pow",Type(ta.shape,tuple(Fraction(p)*x for x in ta.dimensions)),(a,),p)
        raise PhysicsError("Incompatible arithmetic units or operator.")
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and not node.keywords:
        name=node.func.id
        args=tuple(child(x) for x in node.args)
        if name in functions:
            names,body=functions[name]
            if len(args)!=len(names):
                raise PhysicsError(f"{name} has the wrong argument count.")
            return infer(expression(body),lookup,functions,dict(zip(names,args)),depth+1)
        tys=tuple(x.type for x in args)
        if name=="select" and len(args)==3 and tys[0].flag and tys[1]==tys[2] and tys[0].shape in ((),tys[1].shape):
            return Node(name,tys[1],args)
        if tys and not any(t.flag for t in tys):
            first=tys[0]
            if name in ("min","max","hypot") and len(tys)==2 and first==tys[1]:
                return Node(name,first,args)
            if name=="clip" and len(tys)==3 and first==tys[1]==tys[2]:
                return Node(name,first,args)
            if name=="atan2" and len(tys)==2 and first==tys[1]:
                return Node(name,Type(first.shape),args)
            if len(tys)==1:
                if name=="abs":
                    return Node(name,first,args)
                if name=="sqrt":
                    return Node(name,Type(first.shape,tuple(Fraction(x,2) for x in first.dimensions)),args)
                if name in ("sin","cos","exp","tanh") and first.dimensions==DIMLESS:
                    return Node(name,first,args)
                if name in ("norm","mean") and len(first.shape)==1:
                    return Node(name,Type((),first.dimensions),args)
            if name in ("dot","matvec") and len(tys)==2 and len(tys[1].shape)==1 and first.shape[-1:]==tys[1].shape:
                if (name=="dot" and len(first.shape)==1) or (name=="matvec" and len(first.shape)==2):
                    return Node(name,Type(first.shape[:-1],dims(first.dimensions,tys[1].dimensions)),args)
        raise PhysicsError(f"Invalid arguments for {name}.")
    raise PhysicsError("Unsupported mathematical expression.")


BIN={"add":operator.add,"sub":operator.sub,"mul":operator.mul,"div":operator.truediv,
     "lt":operator.lt,"le":operator.le,"gt":operator.gt,"ge":operator.ge,"eq":operator.eq}


class Program:
    def __init__(self,source):
        declarations,functions=parse(source)
        self.inputs={name:ty for name,(mode,ty,_) in declarations.items() if mode=="INPUT"}
        self.graph=[]
        self.dependencies={}
        done,visiting=dict(self.inputs),set()
        def lookup(name):
            if name in done:
                return done[name]
            if name not in declarations or name in visiting:
                raise PhysicsError(f"Unbound input or cyclic dependency at {name}.")
            visiting.add(name)
            mode,ty,body=declarations[name]
            if mode=="UNKNOWN" and body=="?":
                tree=Node("zero",ty)
            elif mode in ("EXACT","APPROXIMATE") and body:
                pending=mode=="APPROXIMATE"
                if pending and not body.endswith("+ ?"):
                    raise PhysicsError(f"{name} must declare its additive residual with '+ ?'.")
                tree=infer(expression(body[:-3].strip() if pending else body),lookup,functions)
            else:
                raise PhysicsError(f"Wrong declaration for {name}.")
            if tree.type!=ty:
                raise PhysicsError(f"Type mismatch for {name}: declared {ty}, obtained {tree.type}.")
            def refs(x):
                return {x.value} if x.op=="read" else set().union(*(refs(c) for c in x.children))
            self.dependencies[name]=sorted(refs(tree))
            self.graph.append(Equation(name,mode,tree))
            done[name]=ty
            visiting.remove(name)
            return ty
        for name,(mode,_,body) in declarations.items():
            if mode=="INPUT" and body is not None:
                raise PhysicsError(f"Input {name} cannot bind an expression.")
            if mode!="INPUT":
                lookup(name)
        if not self.inputs:
            raise PhysicsError("At least one measured input is required.")

    def __call__(self,inputs,residuals=None,*,lib=np):
        values={name:inputs[name] for name in self.inputs}
        first,ty=next(iter(self.inputs.items()))
        batch=values[first].shape[:values[first].ndim-len(ty.shape)]
        for name,ity in self.inputs.items():
            if values[name].shape != (*batch,*ity.shape):
                raise PhysicsError(f"Wrong batch/shape for input {name}.")
        result={}
        residuals={} if residuals is None else residuals
        def compute(node):
            op=node.op
            if op=="literal":
                return lib.broadcast_to(lib.asarray(node.value,dtype=lib.float32),batch)
            if op=="zero":
                return lib.zeros((*batch,*node.type.shape),dtype=lib.float32)
            if op=="read":
                return values[node.value]
            parts=[compute(child) for child in node.children]
            if op in BIN:
                target=max(len(child.type.shape) for child in node.children)
                parts=[v.reshape((*v.shape,*((1,)*(target-len(child.type.shape)))))
                       for v,child in zip(parts,node.children)]
                return BIN[op](*parts)
            if op=="neg": return -parts[0]
            if op=="pow": return parts[0]**node.value
            if op=="index": return lib.take(parts[0],node.value,axis=len(batch))
            if op=="stack": return lib.stack(parts,axis=len(batch))
            if op=="select":
                cond=parts[0].reshape((*parts[0].shape,*((1,)*(len(node.type.shape)-len(node.children[0].type.shape)))))
                return lib.where(cond,*parts[1:])
            if op=="norm": return lib.linalg.norm(parts[0],axis=-1)
            if op=="mean": return lib.mean(parts[0],axis=-1)
            if op=="dot": return lib.sum(parts[0]*parts[1],axis=-1)
            if op=="matvec": return lib.einsum("...ij,...j->...i",*parts)
            return getattr(lib,{"min":"minimum","max":"maximum","atan2":"arctan2"}.get(op,op))(*parts)
        for row in self.graph:
            value=compute(row.expression)
            if row.mode!="EXACT" and row.name in residuals:
                correction=residuals[row.name]
                if correction.shape!=value.shape:
                    raise PhysicsError(f"Wrong shape for residual {row.name}.")
                value=value+correction
            values[row.name]=result[row.name]=value
        return result
