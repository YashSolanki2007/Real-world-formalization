"""V5.1 syntax compiler and exact trace oracle.

The compiler emits only static syntax, lexical edges and literal constants.
The oracle is a separate call used by dataset and diagnostic code.
"""
import ast
from dataclasses import dataclass
import hashlib
import math
import operator

import numpy as np

from v5.dsl import OPERATORS, Program, VOCAB, parse, tokens

OPS=("PAD","NUMBER","TRUE","FALSE","LET","REF","BIND","CALL","RETURN","ANSWER",
     "ADD","SUB","MUL","DIV","NEG","POS","LT","LE","GT","GE","EQ","NE",
     "AND","OR","NOT","IF","ABS","SIGN","SQUARE","SQRT","MIN","MAX","CLAMP","SIN","COS","FIX")
CODE={k:i for i,k in enumerate(OPS)}
STRUCTURE=("has_fixed_x","has_fixed_y","predicts_x","predicts_y","mandatory","preferred",
           "uses_let","has_nested_function","calls_function","has_conditional","edited_query","independent_output")
MAX_NODES=112
MAX_TOKENS=256
MAX_DEPTH=42

@dataclass(frozen=True)
class Node:
    op: str
    args: tuple
    literal: float
    boolean: bool
    depth: int
    scope: int
    name: str

@dataclass(frozen=True)
class Graph:
    source: str
    nodes: tuple
    roots: tuple
    features: tuple
    decl: tuple
    dependency: tuple

def signed_tokens(program):
    raw=tokens(program)
    result=[]
    i=0
    while i<len(raw):
        token,value=raw[i]
        if token==VOCAB["NEG"] and i+1<len(raw) and raw[i+1,0]==VOCAB["NUMBER"]:
            result.append((VOCAB["NUMBER"],-raw[i+1,1]))
            i+=2
            continue
        result.append((token,value))
        i+=1
    return np.asarray(result,np.float32)

def compile_program(source):
    program=parse(source)
    n=[Node("PAD",(),0.,False,0,0,"")]
    default={}
    functions={}
    names=[]
    roots=[]
    decl=[]
    fixed=set()
    predicted=set()
    body_ops=set()
    call_depth=0

    def emit(op,children=(),value=0.,boolean=False,scope=0,name=""):
        dep=max([n[x].depth+1 for x in children] or [0])
        if dep>MAX_DEPTH or len(n)>=MAX_NODES:
            raise ValueError("Compiled graph exceeds structural bound")
        n.append(Node(op,tuple(children),float(value),bool(boolean),dep,scope,name))
        return len(n)-1

    def expand(node,env,depth):
        nonlocal call_depth
        def add(op,*child,boolean=False,name="",value=0.):
            return emit(op,child,value,boolean,depth,name)
        def x(a): return expand(a,env,depth)
        binary=lambda op,child:add(op,*child,boolean=node.dsl_type=="bool")
        if isinstance(node,ast.Constant):
            if isinstance(node.value,bool): return add("TRUE" if node.value else "FALSE",boolean=True,value=float(node.value))
            return add("NUMBER",value=node.value)
        if isinstance(node,ast.Name):
            target=env[node.id]
            return add("REF",target,boolean=n[target].boolean,name=node.id)
        if isinstance(node,ast.Attribute):
            slot=node.value.id+"."+node.attr
            target=env[slot]
            return add("REF",target,boolean=n[target].boolean,name=slot)
        if isinstance(node,ast.UnaryOp):
            if isinstance(node.op,ast.USub) and isinstance(node.operand,ast.Constant):
                return add("NUMBER",value=-node.operand.value)
            return binary(OPERATORS[type(node.op)],(x(node.operand),))
        if isinstance(node,ast.BinOp):
            return binary(OPERATORS[type(node.op)],(x(node.left),x(node.right)))
        if isinstance(node,ast.Compare):
            return binary(OPERATORS[type(node.ops[0])],(x(node.left),x(node.comparators[0])))
        if isinstance(node,ast.BoolOp):
            itr=iter(node.values)
            result=x(next(itr))
            for child in itr: result=add(OPERATORS[type(node.op)],result,x(child),boolean=True)
            return result
        if isinstance(node,ast.IfExp):
            return binary("IF",(x(node.test),x(node.body),x(node.orelse)))
        if isinstance(node,ast.Call):
            sym=node.func.id
            child=tuple(x(a) for a in node.args)
            if sym in functions:
                params,expr,lexical=functions[sym]
                call_depth=max(call_depth,depth+1)
                call=add("CALL",*child,boolean=False,name=sym)
                new_env={**lexical}
                for key,val in zip(params,child):
                    new_env[key]=emit("BIND",(val,call),boolean=n[val].boolean,scope=depth+1,name=key)
                inner=expand(expr,new_env,depth+1)
                return add("RETURN",inner,call,boolean=n[inner].boolean,name=sym)
            return binary(sym.upper(),child)
        raise ValueError("Scalar graph does not support this AST node")

    for stmt in program.statements:
        if stmt.kind=="DEFINE":
            functions[stmt.name]=(stmt.args,stmt.trees[0],dict(default))
            decl.append(("function",stmt.name,tuple(stmt.args),ast.unparse(stmt.trees[0])))
        elif stmt.kind in ("LET","PARAMETER","FIX"):
            x=expand(stmt.trees[0],default,0)
            k="FIX" if stmt.kind=="FIX" else "LET"
            if k=="FIX": fixed.add(stmt.name)
            default[stmt.name]=emit(k,(x,),boolean=n[x].boolean,name=stmt.name)
            if k=="LET": names.append(stmt.name)
        elif stmt.kind=="PREDICT":
            predicted.update(stmt.args)
        elif stmt.kind in ("REQUIRE","PREFER"):
            body_ops.add(stmt.kind)
        elif stmt.kind in ("QUERY","QUERY_EDIT","EXPECT"):
            source_node=expand(stmt.trees[0],default,0)
            roots.append(emit("ANSWER",(source_node,),boolean=n[source_node].boolean,name=stmt.kind))
    if not 1<=len(roots)<=2:
        raise ValueError("One or two query outputs are required")
    def dependencies(i,found):
        if i in found: return
        found.add(i)
        for j in n[i].args:
            if j and n[j].op!="CALL": dependencies(j,found)
    dependencies_now=[]
    for root in roots:
        reached=set()
        dependencies(root,reached)
        dependencies_now.append(tuple(sorted({node.name for i,node in enumerate(n) if i in reached
                                              and node.op in ("REF","BIND","FIX") and node.name})))
    unrelated=int(len(roots)==2 and set(dependencies_now[0]).isdisjoint(dependencies_now[1]))
    features=("force.x" in fixed,"force.y" in fixed,"force.x" in predicted,"force.y" in predicted,
              "REQUIRE" in body_ops,"PREFER" in body_ops,bool(names),call_depth>1,call_depth>0,
              any(v.op=="IF" for v in n),any(v.name=="QUERY_EDIT" for v in n),bool(unrelated))
    return program,Graph(source,tuple(n),tuple(roots),features,tuple(decl),tuple(dependencies_now))

BINARY={"ADD":operator.add,"SUB":operator.sub,"MUL":operator.mul,"DIV":operator.truediv,
        "LT":operator.lt,"LE":operator.le,"GT":operator.gt,"GE":operator.ge,"EQ":operator.eq,"NE":operator.ne,
        "MIN":min,"MAX":max}
UNARY={"NEG":operator.neg,"POS":operator.pos,"NOT":operator.not_,"ABS":abs,
       "SIGN":lambda x:float(x>0)-float(x<0),"SQUARE":lambda x:x*x,"SQRT":math.sqrt,
       "SIN":math.sin,"COS":math.cos}

def trace(graph):
    """Execute query roots lazily and record numeric, Boolean and chronological targets."""
    marked={}
    events=[]
    labels=[0.]*len(graph.nodes)
    ranks=[-1]*len(graph.nodes)
    branches=[-1]*len(graph.nodes)
    def step(i):
        if i in marked: return marked[i]
        node=graph.nodes[i]
        op=node.op
        if op=="NUMBER": val=node.literal
        elif op in ("TRUE","FALSE"): val=op=="TRUE"
        elif op=="IF":
            clause=bool(step(node.args[0]))
            branches[i]=int(clause)
            val=step(node.args[1] if clause else node.args[2])
        elif op in ("AND","OR"):
            left=bool(step(node.args[0]))
            evaluate_right=left if op=="AND" else not left
            branches[i]=int(evaluate_right)
            val=bool(step(node.args[1])) if evaluate_right else left
        elif op=="CALL":
            for a in node.args: step(a)
            val=0.
        elif op in ("RETURN","BIND"):
            step(node.args[1])
            val=step(node.args[0])
        elif op in ("REF","LET","ANSWER","FIX"):
            val=step(node.args[0])
        elif op in UNARY: val=UNARY[op](step(node.args[0]))
        elif op in BINARY: val=BINARY[op](step(node.args[0]),step(node.args[1]))
        elif op=="CLAMP":
            a,b,c=[step(k) for k in node.args]
            if b>c: raise ValueError("Reversed clamp")
            val=min(max(a,b),c)
        else: raise ValueError(op)
        if not math.isfinite(val) or abs(val)>120:
            raise ValueError("Training oracle numerical envelope exceeded")
        labels[i]=float(val)
        marked[i]=val
        ranks[i]=len(events)
        events.append(i)
        return val
    for i in graph.roots: step(i)
    return np.asarray(labels,np.float32),np.asarray(ranks,np.int16),np.asarray(branches,np.int8),tuple(events)

def syntax_signature(graph,constants=False):
    h=hashlib.blake2b(digest_size=16)
    for node in graph.nodes:
        k=(node.op,node.args,node.scope,node.boolean,node.literal if constants else 0.)
        h.update(str(k).encode())
    h.update(str(graph.roots).encode())
    return h.hexdigest()

def sample_record(source):
    p,g=compile_program(source)
    values,ranks,branches,order=trace(g)
    return p,g,signed_tokens(p),values,ranks,branches,order
