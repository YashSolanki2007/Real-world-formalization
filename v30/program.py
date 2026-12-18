"""No Python execution. A tiny real scalar language over SI-normalized sensors."""
import ast
from functools import lru_cache
import math
import re
import numpy as np

VARS = "xvzw"
MAX_GAIN = 32.
BASIC = ("x","v","sign(v)","v*abs(v)")
FUN = dict(abs=abs,sign=lambda t:float(t>0)-float(t<0),sin=math.sin,cos=math.cos,
           tanh=math.tanh,sqrt=math.sqrt,exp=math.exp,log=math.log,min=min,max=max)
OPS = {ast.Add:lambda a,b:a+b,ast.Sub:lambda a,b:a-b,ast.Mult:lambda a,b:a*b,
       ast.Div:lambda a,b:a/b}

def build(node,depth=0):
    if depth>9: raise ValueError("nesting")
    sub=lambda a:build(a,depth+1)
    if isinstance(node,ast.Name) and node.id in VARS and len(node.id)==1:
        i=VARS.index(node.id)
        return lambda a:a[i]
    if isinstance(node,ast.Constant) and type(node.value) in (int,float) and abs(node.value)<=20:
        val=float(node.value)
        return lambda a:val
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub):
        f=sub(node.operand)
        return lambda a:-f(a)
    if isinstance(node,ast.BinOp):
        f=sub(node.left)
        if isinstance(node.op,ast.Pow):
            if not isinstance(node.right,ast.Constant) or type(node.right.value) not in (int,float) or not .1<=node.right.value<=4:
                raise ValueError("exponent")
            p=node.right.value
            return lambda a:math.pow(f(a),p)
        if type(node.op) not in OPS: raise ValueError("operator")
        operator=OPS[type(node.op)]
        g=sub(node.right)
        return lambda a:operator(f(a),g(a))
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in FUN and not node.keywords:
        name=node.func.id
        if len(node.args)!=(2 if name in ("min","max") else 1): raise ValueError("arity")
        op=FUN[name]
        first=sub(node.args[0])
        if len(node.args)==1: return lambda a:op(first(a))
        second=sub(node.args[1])
        return lambda a:op(first(a),second(a))
    raise ValueError("invalid expression")

@lru_cache(12000)
def compile_term(source):
    if len(source)>100 or not re.fullmatch(r'[a-z0-9.*+()/, -]+',source): raise ValueError("characters")
    tree=ast.parse(source.strip(),mode="eval")
    if sum(1 for _ in ast.walk(tree))>55: raise ValueError("size")
    func=build(tree.body)
    def run(*values):
        result=func(values)
        if not math.isfinite(result) or abs(result)>1.e4: raise ValueError("range")
        return result
    return run

def parse(raw):
    items=[]
    for line in raw.strip().splitlines()[:4]:
        expr=line.strip().lower().replace("^","**")
        try: compile_term(expr)
        except (ValueError,SyntaxError,OverflowError): continue
        if expr not in items: items.append(expr)
    return tuple(items[:3])

def controller(program):
    parts=[(compile_term(t),k) for t,k in program]
    return lambda *s:sum(k*f(*s) for f,k in parts)

def design(terms,data):
    return np.array([[compile_term(t)(*map(float,row[:4])) for t in terms] for row in data])

def fit(terms,data):
    x=design(terms,data)
    g,_,rank,_=np.linalg.lstsq(x,data[:,4],rcond=None)
    if rank<len(terms) or max(abs(g))>MAX_GAIN or not np.isfinite(g).all(): raise ValueError("fit")
    return tuple(zip(terms,map(float,g)))

def residual(p,data):
    return data[:,4]-design(tuple(t for t,k in p),data)@np.array([k for t,k in p])

def rmse(v):
    return float(np.mean(v*v)**.5)

ERRORS=(ValueError,ArithmeticError,SyntaxError,np.linalg.LinAlgError)
