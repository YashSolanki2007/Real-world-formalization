"""A bounded, typed blueprint language. Policies consume tokenized syntax only."""
from dataclasses import dataclass
import ast
import math
import re

import numpy as np

AXES = ("x", "y")
OBS = {"position":"vector","velocity":"vector","force":"vector","time":"scalar"}
OPERATORS = {ast.Add:"ADD",ast.Sub:"SUB",ast.Mult:"MUL",ast.Div:"DIV",ast.USub:"NEG",
             ast.UAdd:"POS",ast.Not:"NOT",ast.And:"AND",ast.Or:"OR",ast.Lt:"LT",ast.LtE:"LE",
             ast.Gt:"GT",ast.GtE:"GE",ast.Eq:"EQ",ast.NotEq:"NE"}
PRIMITIVES = {
    "abs":(("scalar",),"scalar"), "sign":(("scalar",),"scalar"),
    "square":(("scalar",),"scalar"), "sqrt":(("scalar",),"scalar"),
    "sin":(("scalar",),"scalar"), "cos":(("scalar",),"scalar"),
    "norm":(("vector",),"scalar"), "vec":(("scalar","scalar"),"vector"),
    "dot":(("vector","vector"),"scalar"), "min":(("scalar","scalar"),"scalar"),
    "max":(("scalar","scalar"),"scalar"), "clamp":(("scalar","scalar","scalar"),"scalar"),
}
KEYS = ("PAD CLS END NUMBER TRUE FALSE OBSERVE PARAMETER DEFINE LET RETURN "
        "FIX PREDICT REQUIRE PREFER TRACK MINIMIZE MAXIMIZE DESCRIBE QUERY EXPECT QUERY_EDIT "
        "CALL ARG BIND X Y IF ELSE position velocity force time mass drag resistance "
        "external_x external_y relation acceleration").split()
WORDS = list(dict.fromkeys(KEYS + list(OPERATORS.values()) + list(PRIMITIVES) +
                           ["ID"+str(n) for n in range(40)]))
VOCAB = {k:i for i,k in enumerate(WORDS)}
MAX_TOKENS = 256

@dataclass(frozen=True)
class Statement:
    kind: str
    name: str
    args: tuple
    trees: tuple

def expression(text):
    try:
        node=ast.parse(text.strip(),mode="eval").body
    except SyntaxError as error:
        raise ValueError("Invalid expression") from error
    if sum(1 for _ in ast.walk(node))>65:
        raise ValueError("Expression too large")
    return node

def dtype(node,names,functions,depth=0):
    resolved=_dtype(node,names,functions,depth)
    node.dsl_type=resolved
    return resolved

def _dtype(node,names,functions,depth=0):
    if depth>12: raise ValueError("Expression too deep")
    use=lambda n:dtype(n,names,functions,depth+1)
    if isinstance(node,ast.Constant):
        if type(node.value)==bool: return "bool"
        if type(node.value) not in (int,float) or not math.isfinite(node.value) or abs(node.value)>1e4:
            raise ValueError("Expected bounded numeric constant")
        return "scalar"
    if isinstance(node,ast.Name) and node.id in names: return names[node.id]
    if isinstance(node,ast.Attribute) and node.attr in AXES and use(node.value)=="vector": return "scalar"
    if isinstance(node,ast.UnaryOp):
        if isinstance(node.op,ast.Not) and use(node.operand)=="bool": return "bool"
        if type(node.op) in (ast.USub,ast.UAdd) and use(node.operand) in ("vector","scalar"):
            return use(node.operand)
    if isinstance(node,ast.BinOp):
        a,b=use(node.left),use(node.right)
        if a==b and a!="bool" and type(node.op) in (ast.Add,ast.Sub): return a
        if type(node.op)==ast.Mult and {a,b}<={"scalar","vector"} and "scalar" in (a,b):
            return "vector" if "vector" in (a,b) else "scalar"
        if type(node.op)==ast.Div and a in ("scalar","vector") and b=="scalar":
            if isinstance(node.right,ast.Constant) and node.right.value==0: raise ValueError("Division by zero")
            return a
    if isinstance(node,ast.BoolOp) and type(node.op) in (ast.And,ast.Or) and all(use(i)=="bool" for i in node.values):
        return "bool"
    if isinstance(node,ast.Compare) and len(node.ops)==1 and type(node.ops[0]) in OPERATORS:
        if use(node.left)==use(node.comparators[0])=="scalar": return "bool"
    if isinstance(node,ast.IfExp) and use(node.test)=="bool" and use(node.body)==use(node.orelse):
        return use(node.body)
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and not node.keywords:
        if node.func.id in functions:
            expected,result=functions[node.func.id]
            if tuple(map(use,node.args))==expected: return result
    raise ValueError("Invalid type, undefined identifier, unsupported syntax or function arity")

def calculate(node,env,defs,budget=None):
    if budget is None:
        budget=[8192]
    budget[0]-=1
    if budget[0]<0:
        raise ValueError("Interpreter operation budget exceeded")
    get=lambda n:calculate(n,env,defs,budget)
    if isinstance(node,ast.Constant): return node.value
    if isinstance(node,ast.Name): return env[node.id]
    if isinstance(node,ast.Attribute): return np.asarray(get(node.value))[...,AXES.index(node.attr)]
    if isinstance(node,ast.UnaryOp):
        return {ast.UAdd:lambda x:x,ast.USub:np.negative,ast.Not:np.logical_not}[type(node.op)](get(node.operand))
    if isinstance(node,ast.BinOp):
        lhs,rhs=get(node.left),get(node.right)
        if type(node.op) in (ast.Mult,ast.Div):
            if node.left.dsl_type=="vector" and node.right.dsl_type=="scalar":
                rhs=np.asarray(rhs)[...,None]
            if node.right.dsl_type=="vector" and node.left.dsl_type=="scalar":
                lhs=np.asarray(lhs)[...,None]
        if isinstance(node.op,ast.Div) and np.any(np.asarray(rhs)==0): raise ValueError("Division by zero")
        return {ast.Add:np.add,ast.Sub:np.subtract,ast.Mult:np.multiply,ast.Div:np.divide}[type(node.op)](lhs,rhs)
    if isinstance(node,ast.BoolOp):
        fn=np.logical_and if isinstance(node.op,ast.And) else np.logical_or
        return fn.reduce([get(n) for n in node.values])
    if isinstance(node,ast.Compare):
        return {ast.Lt:np.less,ast.LtE:np.less_equal,ast.Gt:np.greater,ast.GtE:np.greater_equal,
                ast.Eq:np.equal,ast.NotEq:np.not_equal}[type(node.ops[0])](get(node.left),get(node.comparators[0]))
    if isinstance(node,ast.IfExp):
        predicate=get(node.test)
        if np.ndim(predicate)==0: return get(node.body if predicate else node.orelse)
        return np.where(predicate,get(node.body),get(node.orelse))
    if isinstance(node,ast.Call):
        fn=node.func.id
        values=tuple(map(get,node.args))
        if fn in defs:
            decl,tree=defs[fn]
            return calculate(tree,{**env,**dict(zip(decl,values))},defs,budget)
        if fn=="sqrt" and np.any(np.asarray(values[0])<0): raise ValueError("Negative square root")
        if fn=="clamp" and np.any(np.asarray(values[1])>values[2]): raise ValueError("Reversed clamp")
        return {"abs":np.abs,"sign":np.sign,"square":np.square,"sqrt":np.sqrt,"sin":np.sin,"cos":np.cos,
                "norm":lambda a:np.linalg.norm(a,axis=-1),"vec":lambda a,b:np.stack((a,b),axis=-1),
                "dot":lambda a,b:np.sum(a*b,axis=-1),"min":np.minimum,"max":np.maximum,
                "clamp":np.clip}[fn](*values)
    raise ValueError("Unsupported evaluation")

@dataclass(frozen=True)
class Program:
    source: str
    statements: tuple

    def env(self,variables):
        env={**variables}
        defs={}
        for row in self.statements:
            if row.kind=="DEFINE":
                defs[row.name]=(row.args,row.trees[0])
            if row.kind in ("PARAMETER","LET"):
                env[row.name]=calculate(row.trees[0],env,defs)
        return env,defs

    def values(self,kind,variables):
        env,defs=self.env(variables)
        result=[]
        for row in self.statements:
            if row.kind==kind:
                values=tuple(calculate(x,env,defs) for x in row.trees)
                if any(not np.all(np.isfinite(x)) for x in values): raise ValueError("Nonfinite evaluation")
                result.append((row.name,values))
        return result

    def derived(self,expr):
        """Inline definitions by name for dependency auditing and split signatures."""
        bindings,functions={},{}
        for s in self.statements:
            if s.kind=="DEFINE": functions[s.name]=(s.args,s.trees[0])
            elif s.kind=="LET": bindings[s.name]=s.trees[0]
        def walk(n,local):
            if isinstance(n,ast.Name):
                if n.id in local: return local[n.id]
                if n.id in bindings: return walk(bindings[n.id],local)
                return n.id
            if isinstance(n,ast.Constant): return ("number",float(n.value))
            if isinstance(n,ast.Attribute): return (n.attr,walk(n.value,local))
            if isinstance(n,ast.Call):
                child=tuple(walk(x,local) for x in n.args)
                if n.func.id in functions:
                    names,body=functions[n.func.id]
                    return walk(body,{**local,**dict(zip(names,child))})
                return (n.func.id,*child)
            return (type(n).__name__,*(walk(c,local) for c in ast.iter_child_nodes(n) if not isinstance(c,ast.expr_context)))
        return walk(expr,{})

def parse(source):
    lines=[s.strip() for s in source.splitlines() if s.strip() and not s.lstrip().startswith("#")]
    if len(source)>6000 or not 1<=len(lines)<=32: raise ValueError("Program length")
    rows=[]
    names={}
    functions=dict(PRIMITIVES)
    fixed=set()
    predicted=set()
    skip=False
    for i,line in enumerate(lines):
        if skip:
            skip=False
            continue
        kind,_,body=line.partition(" ")
        name=""
        args=()
        trees=()
        if kind=="OBSERVE":
            args=tuple(x.strip() for x in body.split(","))
            if not args or any(x not in OBS or x=="force" for x in args): raise ValueError("Unknown observation")
            names.update({x:OBS[x] for x in args})
            names["force"]="vector"
        elif kind=="DEFINE":
            match=re.fullmatch(r"(\w+)\(([^()]*)\)\s*:\s*(.*)",body)
            if not match: raise ValueError("Expected function definition")
            name,params,text=match.groups()
            if not text and i+1<len(lines) and lines[i+1].startswith("RETURN "):
                text=lines[i+1][7:]
                skip=True
            declarations=[x.strip().split(":") for x in params.split(",") if x.strip()]
            args=tuple(x[0].strip() for x in declarations)
            argtypes=tuple(x[1].strip() if len(x)==2 else "scalar" for x in declarations)
            if (name in functions or name in names or name in OBS or not name.isidentifier() or
                len(set(args))!=len(args) or any(not x.isidentifier() for x in args) or
                any(t not in ("scalar","vector","bool") for t in argtypes)):
                raise ValueError("Invalid or duplicate function binding")
            trees=(expression(text),)
            result=dtype(trees[0],{**names,**dict(zip(args,argtypes))},functions)
            functions[name]=(argtypes,result)
        elif kind in ("PARAMETER","LET","DESCRIBE","FIX"):
            name,sep,text=map(str.strip,body.partition("="))
            if not sep: raise ValueError("Expected assignment")
            trees=(expression(text),)
            t=dtype(trees[0],names,functions)
            if kind=="FIX":
                if name not in ("force.x","force.y") or t!="scalar" or name in fixed|predicted:
                    raise ValueError("Invalid or conflicting fixed assignment")
                expand=Program(source,tuple(rows))
                if "force" in repr(expand.derived(trees[0])):
                    raise ValueError("Fixed action references the current action")
                fixed.add(name)
            elif kind=="DESCRIBE":
                if name not in ("relation","acceleration"): raise ValueError("Unknown relation")
            else:
                if not name.isidentifier() or name in names or name in functions or name in OBS:
                    raise ValueError("Invalid or duplicate variable")
                if kind=="PARAMETER" and not isinstance(trees[0],(ast.Constant,ast.UnaryOp)):
                    raise ValueError("Parameter requires numerical literal")
                names[name]=t
        elif kind=="PREDICT":
            args=tuple(x.strip() for x in body.split(","))
            if len(set(args))!=len(args) or any(n not in ("force.x","force.y") or n in fixed|predicted for n in args):
                raise ValueError("Invalid or duplicate action delegation")
            predicted.update(args)
        elif kind in ("REQUIRE","PREFER"):
            node=expression(body)
            if not isinstance(node,ast.Call) or not isinstance(node.func,ast.Name): raise ValueError("Expected objective")
            name=node.func.id.upper()
            trees=tuple(node.args)
            if node.keywords or (name=="TRACK" and len(trees) not in (2,3)) or (name in ("MINIMIZE","MAXIMIZE") and (kind!="PREFER" or len(trees) not in (1,2))) or name not in ("TRACK","MINIMIZE","MAXIMIZE"):
                raise ValueError("Invalid objective or arity")
            if any(dtype(n,names,functions)!="scalar" for n in trees): raise ValueError("Objective needs scalars")
        elif kind in ("QUERY","EXPECT","QUERY_EDIT"):
            trees=(expression(body),)
            dtype(trees[0],names,functions)
        else:
            raise ValueError("Unknown statement "+kind)
        rows.append(Statement(kind,name,args,trees))
    p=Program(source,tuple(rows))
    if fixed|predicted and fixed|predicted!={"force.x","force.y"}:
        raise ValueError("Both actions must be fixed or predicted")
    tokens(p)
    return p

def tokens(program):
    """Prefix AST serialization without expression evaluation or symbol resolution."""
    output=[(VOCAB["CLS"],0.)]
    aliases={}
    def add(key,value=0):
        if key not in VOCAB:
            if key not in aliases: aliases[key]="ID"+str(len(aliases))
            key=aliases[key]
        if key not in VOCAB: raise ValueError("Too many user identifiers")
        output.append((VOCAB[key],float(value)))
    def symbol(key):
        if "." in key:
            base,axis=key.split(".")
            add(base)
            add(axis.upper())
        elif key: add(key)
    def visit(x):
        if isinstance(x,ast.Constant):
            add(str(x.value).upper() if type(x.value)==bool else "NUMBER",
                0 if type(x.value)==bool else x.value)
        elif isinstance(x,ast.Name): symbol(x.id)
        elif isinstance(x,ast.Attribute): add(x.attr.upper()); visit(x.value)
        elif isinstance(x,ast.Call):
            add("CALL"); symbol(x.func.id)
            for arg in x.args: add("ARG"); visit(arg)
            add("END")
        elif isinstance(x,ast.IfExp):
            add("IF"); visit(x.test); visit(x.body); add("ELSE"); visit(x.orelse)
        elif isinstance(x,ast.BinOp):
            add(OPERATORS[type(x.op)]); visit(x.left); visit(x.right)
        elif isinstance(x,ast.UnaryOp):
            add(OPERATORS[type(x.op)]); visit(x.operand)
        elif isinstance(x,ast.BoolOp):
            add(OPERATORS[type(x.op)])
            for a in x.values: visit(a)
            add("END")
        else:
            add(OPERATORS[type(x.ops[0])]); visit(x.left); visit(x.comparators[0])
    for s in program.statements:
        add(s.kind)
        symbol(s.name)
        for arg in s.args:
            add("BIND"); symbol(arg)
        for tree in s.trees: visit(tree)
        add("END")
    if len(output)>MAX_TOKENS: raise ValueError("Program exceeds context length")
    return np.asarray(output,np.float32)

def pack(sequences,maximum=None):
    width=max(map(len,sequences)) if maximum is None else maximum
    ids=np.zeros((len(sequences),width),np.int16)
    numbers=np.zeros((len(sequences),width),np.float32)
    for i,v in enumerate(sequences):
        ids[i,:len(v)],numbers[i,:len(v)]=v[:,0],v[:,1]
    return ids,numbers

def numeric_channels(arr):
    """Continuous magnitude features shared by IDs for all numerical values."""
    return np.stack((arr, np.sign(arr)*np.log1p(np.abs(arr)), np.sin(arr), np.cos(arr)-1),axis=-1)
