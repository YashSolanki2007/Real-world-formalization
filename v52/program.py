"""Typed manipulation extension to the V5 language and batched monitor."""
import ast
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import re

import numpy as np

from v5.dsl import AXES, OPERATORS, PRIMITIVES, dtype, expression

ENTITIES=("pusher","object_A","object_B","object_C","obstacle_1")
REGIONS=("region_1","region_2","region_3")
PRIMITIVE_TYPES={**PRIMITIVES,
    "position":(("entity",),"vector"),"velocity":(("entity",),"vector"),
    "orientation":(("entity",),"scalar"),"center":(("region",),"vector"),
    "radius":(("region",),"scalar"),"inside":(("entity","region"),"bool"),
    "contact":(("entity","entity"),"bool"),"distance":(("vector","vector"),"scalar")}
OPS=("PAD","CONST","ENTITY","REGION","FIELD","X","Y","ADD","SUB","MUL","DIV","NEG","POS",
     "NOT","GT","GE","LT","LE","EQ","NE","AND","OR","IF","position","velocity","orientation",
     "center","radius","inside","contact","distance",*PRIMITIVES,
     "terminal","always","eventually","until","prefer","fixed","delegated","unknown")
OP_ID={name:i for i,name in enumerate(OPS)}
MAP={**OPERATORS,ast.Sub:"SUB",ast.Mult:"MUL"}
KINDS=("terminal","always","eventually","until","prefer","fixed","delegated","unknown")


@dataclass(frozen=True)
class Node:
    op: str
    typ: str
    args: tuple=()
    value: float=0
    identity: int=0


@dataclass(frozen=True)
class Rule:
    kind: str
    node: int
    guard: int=-1


@dataclass(frozen=True)
class Program:
    source: str
    nodes: tuple
    rules: tuple
    fixed: tuple
    delegated: tuple

    @property
    def signature(self):
        # Unreachable definitions are discarded. Semantic entity/axis identities
        # remain explicit, including those in the fixed/delegated action interface.
        nodes=self.nodes
        def nested(i):
            n=nodes[i]
            return (n.op,n.typ,n.value,n.identity,tuple(nested(k) for k in n.args))
        roots=[(r.kind,nested(r.node),None if r.guard<0 else nested(r.guard)) for r in self.rules]
        return hashlib.sha256(json.dumps((roots,self.fixed,self.delegated)).encode()).hexdigest()

    def enforce(self,action):
        out=action.copy()
        for j,value in enumerate(self.fixed):
            if value is not None: out[...,j]=value
        # The action space is the unit disk. Preserve exact fixed components.
        if len(self.delegated)==2:
            out/=np.maximum(1,np.linalg.norm(out,axis=-1,keepdims=True))
        elif len(self.delegated)==1:
            j=self.delegated[0]
            bound=(1-float(self.fixed[1-j])**2)**.5
            out[...,j]=np.clip(out[...,j],-bound,bound)
        return out


def syntax(text):
    aliases={"ADD":"+","SUBTRACT":"-","MULTIPLY":"*","DIVIDE":"/"}
    text=text.strip()
    for word in aliases:
        # Prefix arithmetic calls are represented by ordinary typed binary trees.
        text=re.sub(rf"\b{word}\s*\(",f"v52_{word.lower()}(",text)
    for k in PRIMITIVE_TYPES:
        text=re.sub(rf"\b{k.upper()}\s*\(",k+"(",text)
    for k in ("and","or","not","if","else"):
        text=re.sub(rf"\b{k.upper()}\b",k,text)
    node=expression(text)
    class Prefix(ast.NodeTransformer):
        def visit_Call(self,n):
            n=self.generic_visit(n)
            if isinstance(n.func,ast.Name) and n.func.id.startswith("v52_"):
                op={"add":ast.Add,"subtract":ast.Sub,"multiply":ast.Mult,"divide":ast.Div}.get(n.func.id[4:])
                if op is None or len(n.args)!=2 or n.keywords: raise ValueError("Invalid arithmetic call")
                return ast.copy_location(ast.BinOp(n.args[0],op(),n.args[1]),n)
            return n
    return Prefix().visit(node)


@lru_cache(maxsize=512)
def compile_program(source):
    if len(source)>6800: raise ValueError("Blueprint too long")
    names={**dict.fromkeys(ENTITIES,"entity"),**dict.fromkeys(REGIONS,"region"),"time":"scalar"}
    funcs=dict(PRIMITIVE_TYPES)
    defs={}
    nodes=[]
    rules=[]
    fixed=[None,None]
    delegated=set()
    unknown=set()
    explicit=False
    cached={}

    def node(op,typ,args=(),value=0,identity=0):
        key=Node(op,typ,tuple(args),value,identity)
        if key not in cached:
            cached[key]=len(nodes)
            nodes.append(key)
        return cached[key]

    def expand(n,bound,depth=0):
        if depth>20 or len(nodes)>140: raise ValueError("Expanded blueprint too complex")
        def use(m): return expand(m,bound,depth+1)
        t=n.dsl_type
        if isinstance(n,ast.Constant): return node("CONST",t,value=float(n.value))
        if isinstance(n,ast.Name):
            if n.id in bound: return bound[n.id]
            if n.id in defs:
                args,body=defs[n.id]
                return expand(body,bound,depth+1)
            if n.id in ENTITIES: return node("ENTITY",t,identity=ENTITIES.index(n.id))
            if n.id in REGIONS: return node("REGION",t,identity=REGIONS.index(n.id))
            return node("FIELD",t,identity=0 if n.id=="time" else 1)
        if isinstance(n,ast.Attribute): return node(n.attr.upper(),t,(use(n.value),),identity=AXES.index(n.attr)+1)
        if isinstance(n,ast.UnaryOp): return node(MAP[type(n.op)],t,(use(n.operand),))
        if isinstance(n,ast.BinOp): return node(MAP[type(n.op)],t,(use(n.left),use(n.right)))
        if isinstance(n,ast.Compare): return node(MAP[type(n.ops[0])],t,(use(n.left),use(n.comparators[0])))
        if isinstance(n,ast.BoolOp): return node(MAP[type(n.op)],t,tuple(map(use,n.values)))
        if isinstance(n,ast.IfExp): return node("IF",t,(use(n.test),use(n.body),use(n.orelse)))
        if isinstance(n,ast.Call):
            name=n.func.id
            args=tuple(map(use,n.args))
            if name in defs:
                keys,body=defs[name]
                return expand(body,{**bound,**dict(zip(keys,args))},depth+1)
            return node(name,t,args)
        raise ValueError("Unsupported node")

    def read(text,expected=None):
        expr=syntax(text)
        actual=dtype(expr,names,funcs)
        if expected and actual!=expected: raise ValueError(f"Expected {expected}, found {actual}")
        return expand(expr,{})

    lines=[n.strip() for n in source.splitlines() if n.strip() and not n.lstrip().startswith("#")]
    if not 1<=len(lines)<=40: raise ValueError("Invalid number of declarations")
    i=0
    while i<len(lines):
        line=lines[i]
        i+=1
        kind,_,rest=line.partition(" ")
        if kind=="OBSERVE":
            if any(x.strip() not in names for x in rest.split(",")): raise ValueError("Unknown observation")
        elif kind=="DEFINE":
            match=re.fullmatch(r"([A-Za-z_]\w*)(?:\(([^()]*)\))?\s*:\s*(.*)",rest)
            if match is None: raise ValueError("Invalid definition")
            name,params,body=match.groups()
            if not body and i<len(lines) and lines[i].startswith("RETURN "):
                body=lines[i][7:]
                i+=1
            if name in names or name in funcs: raise ValueError("Duplicate name")
            pairs=[tuple(p.strip().split(":")) for p in params.split(",") if p.strip()] if params is not None else []
            args={p[0].strip():(p[1].strip() if len(p)==2 else "scalar") for p in pairs}
            if len(args)!=len(pairs) or any(t not in ("scalar","vector","bool","entity","region") for t in args.values()):
                raise ValueError("Invalid function arguments")
            tree=syntax(body)
            typ=dtype(tree,{**names,**args},funcs)
            defs[name]=(tuple(args),tree)
            if params is None: names[name]=typ
            else: funcs[name]=(tuple(args.values()),typ)
        elif kind in ("FIX","DELEGATE","UNKNOWN"):
            explicit|=kind!="UNKNOWN"
            name,_,value=rest.partition("=")
            name=name.strip()
            if name in ("pusher_action","action") and kind!="FIX": axes=(0,1)
            elif name in ("action.x","action.y"): axes=(AXES.index(name[-1]),)
            elif kind=="UNKNOWN" and re.fullmatch(r"physical_context\.[a-z_]+",name):
                unknown.add(name)
                continue
            else: raise ValueError("Expected declared action axis or unobserved context")
            for j in axes:
                if kind=="UNKNOWN": unknown.add(j)
                elif fixed[j] is not None or j in delegated: raise ValueError("Conflicting axis declaration")
                elif kind=="DELEGATE": delegated.add(j)
                elif kind=="FIX":
                    v=ast.literal_eval(value.strip())
                    if type(v) not in (int,float) or not np.isfinite(v) or abs(v)>1: raise ValueError("Invalid fixed value")
                    fixed[j]=float(v)
        elif kind=="PREFER":
            if not (rest.startswith("MINIMIZE(") and rest.endswith(")")): raise ValueError("Expected PREFER MINIMIZE")
            rules.append(Rule("prefer",read(rest[9:-1],"scalar")))
        elif kind=="UNTIL":
            if not rest.endswith(":") or i==len(lines) or not lines[i].startswith("REQUIRE "):
                raise ValueError("Expected UNTIL guard followed by REQUIRE")
            guard=read(rest[:-1],"bool")
            rules.append(Rule("until",read(lines[i][8:],"bool"),guard))
            i+=1
        elif kind=="IF":
            if not rest.endswith(":") or i+2>=len(lines) or lines[i+1]!="ELSE:":
                raise ValueError("Expected IF / ELSE requirement block")
            if not lines[i].startswith("REQUIRE ") or not lines[i+2].startswith("REQUIRE "):
                raise ValueError("Expected two requirements")
            idx=read(f"({lines[i][8:]}) if ({rest[:-1]}) else ({lines[i+2][8:]})","bool")
            rules.append(Rule("terminal",idx))
            i+=3
        elif kind in ("REQUIRE","ALWAYS","EVENTUALLY"):
            tag="terminal"
            for pre,mode in (("ALWAYS ","always"),("EVENTUALLY ","eventually")):
                if (kind+" ").startswith(pre) or rest.startswith(pre):
                    tag=mode
                    if rest.startswith(pre): rest=rest[len(pre):]
                    break
            if rest.startswith("REQUIRE "): rest=rest[8:]
            rules.append(Rule(tag,read(rest,"bool")))
        else: raise ValueError("Unknown declaration "+kind)
    if not rules: raise ValueError("No objective")
    if not explicit: delegated={0,1}
    if delegated|{j for j,v in enumerate(fixed) if v is not None}!={0,1}:
        raise ValueError("Every action axis must be fixed or delegated")
    if sum(v*v for v in fixed if v is not None)>1: raise ValueError("Fixed action exceeds unit disk")
    interface_nodes=[node("fixed","scalar",value=v,identity=j+1) for j,v in enumerate(fixed) if v is not None]
    interface_nodes.extend(node("delegated","scalar",identity=j+1) for j in sorted(delegated))
    interface_nodes.extend(node("unknown","scalar",identity=j+1 if isinstance(j,int) else 3)
                           for j in sorted(unknown,key=str))
    for j in interface_nodes: rules.append(Rule(nodes[j].op,j))
    return Program(source,tuple(nodes),tuple(rules),tuple(fixed),tuple(sorted(delegated)))


POSITIVE=1e-5

def values(program,state,geometry,regions,step=0):
    result=[]
    for n in program.nodes:
        op=n.op
        args=[result[j] for j in n.args]
        if op in ("CONST","ENTITY","REGION","fixed","delegated","unknown"):
            if op in ("ENTITY","REGION"): y=n.identity
            elif n.typ=="bool": y=-1. if n.value else 1.
            else: y=n.value
        elif op=="FIELD": y=step*.08
        elif op in ("X","Y"): y=np.asarray(args[0])[...,n.identity-1]
        elif op in ("position","velocity","orientation"):
            ix=args[0]
            if op=="position": y=state[...,ix,:2]
            elif op=="velocity": y=state[...,ix,2:4]
            else: y=state[...,ix,4]
        elif op in ("center","radius"):
            y=regions[...,args[0],:2] if op=="center" else regions[...,args[0],2]
        elif op=="inside": y=np.linalg.norm(state[...,args[0],:2]-regions[...,args[1],:2],axis=-1)-regions[...,args[1],2]
        elif op=="contact":
            a,b=args
            # This declared predicate concerns the public circular envelopes.
            y=np.linalg.norm(state[...,a,:2]-state[...,b,:2],axis=-1)-geometry[...,a,0]-geometry[...,b,0]
        elif op in ("ADD","SUB","MUL","DIV"):
            a,b=map(np.asarray,args)
            typ=[program.nodes[j].typ for j in n.args]
            if n.typ=="vector" and typ[0]=="scalar": a=a[...,None]
            if n.typ=="vector" and typ[1]=="scalar": b=b[...,None]
            if op=="DIV" and np.any(b==0): raise ValueError("Division by zero in objective")
            y={"ADD":np.add,"SUB":np.subtract,"MUL":np.multiply,"DIV":np.divide}[op](a,b)
        elif op in ("NEG","POS","NOT"): y=args[0] if op=="POS" else -np.asarray(args[0])
        elif op in ("AND","OR"):
            fn=np.maximum if op=="AND" else np.minimum
            y=args[0]
            for other in args[1:]: y=fn(y,other)
        elif op in ("GE","GT","LE","LT","EQ","NE"):
            a,b=map(np.asarray,args)
            if op in ("GE","GT"): y=b-a+(POSITIVE if op=="GT" else 0)
            elif op in ("LE","LT"): y=a-b+(POSITIVE if op=="LT" else 0)
            elif op=="EQ": y=np.abs(a-b)
            else: y=POSITIVE-np.abs(a-b)
        elif op=="IF":
            condition=np.asarray(args[0])<=0
            if n.typ=="vector": condition=condition[...,None]
            y=np.where(condition,args[1],args[2])
        elif op in ("norm","distance"):
            y=np.linalg.norm(args[0] if op=="norm" else args[0]-args[1],axis=-1)
        elif op=="dot": y=np.sum(args[0]*args[1],axis=-1)
        elif op=="vec": y=np.stack(np.broadcast_arrays(*args),axis=-1)
        else:
            fn={"abs":np.abs,"sign":np.sign,"square":np.square,"sqrt":np.sqrt,"sin":np.sin,
                "cos":np.cos,"min":np.minimum,"max":np.maximum,"clamp":np.clip}[op]
            y=fn(*args)
        result.append(y)
    return result


def margins(program,state,geometry,regions,step=0):
    all_values=values(program,state,geometry,regions,step)
    def vector(v): return np.broadcast_to(v,state.shape[:-2]).astype(np.float32,copy=False)
    return {tag:[(vector(all_values[r.node]),None if r.guard<0 else vector(all_values[r.guard]))
                 for r in program.rules if r.kind==tag] for tag in KINDS[:5]}


@dataclass
class Monitor:
    safety: np.ndarray
    eventually: np.ndarray
    until_done: np.ndarray

    @classmethod
    def initial(cls,n,until,eventually):
        return cls(np.zeros(n,np.float32),np.full((n,eventually),np.inf,np.float32),np.zeros((n,until),bool))

    def repeat(self,n):
        return Monitor(*(np.repeat(x,n,axis=0) for x in (self.safety,self.eventually,self.until_done)))

    def advance(self,data):
        for margin,_ in data["always"]: self.safety=np.maximum(self.safety,margin)
        for j,(margin,guard) in enumerate(data["until"]):
            self.until_done[:,j]|=(guard<=0)
            self.safety=np.maximum(self.safety,np.where(self.until_done[:,j],0,margin))
        for j,(margin,_) in enumerate(data["eventually"]):
            self.eventually[:,j]=np.minimum(self.eventually[:,j],margin)
        return self

    def scores(self,data):
        terminal=[np.maximum(0,v) for v,_ in data["terminal"]]
        req=np.sum(terminal,axis=0) if terminal else np.zeros(len(self.safety),np.float32)
        progress=np.maximum(0,self.eventually).sum(axis=1)
        preference=[v for v,_ in data["prefer"]]
        return self.safety,req+progress,np.sum(preference,axis=0) if preference else np.zeros_like(req)


def graph_inputs(program,state,geometry,regions,step=0,size=72):
    data=values(program,state,geometry,regions,step)
    if len(program.nodes)+len(program.rules)>size: raise ValueError("Graph exceeds direct-executor context")
    n=len(state)
    ops=np.zeros(size,np.int64)
    ids=np.zeros(size,np.int64)
    parents=np.zeros((size,3),np.int64)
    features=np.zeros((n,size,5),np.float32)
    for j,x in enumerate(program.nodes,1):
        ops[j]=OP_ID[x.op]
        ids[j]=x.identity
        parents[j,:min(3,len(x.args))]=np.asarray(x.args[:3],dtype=np.int64)+1
        y=data[j-1]
        if x.typ=="vector": features[:,j,:2]=y
        elif x.typ in ("scalar","bool","entity","region"): features[:,j,0]=y
        features[:,j,2]=int(x.typ=="bool")
        features[:,j,3]=int(x.typ=="vector")
        features[:,j,4]=x.value if x.op in ("CONST","fixed") else 0
    for j,r in enumerate(program.rules,len(program.nodes)+1):
        ops[j]=OP_ID[r.kind]
        parents[j,:2]=(r.node+1,r.guard+1)
        features[:,j,0]=data[r.node]
    return ops,ids,parents,features


def self_check():
    from v5.dsl import parse as legacy
    simple=legacy("OBSERVE position\nFIX force.x = 0\nPREDICT force.y\nREQUIRE TRACK(velocity.x, 1, .1)")
    assert simple.values("FIX",{"velocity":[0.,0.]})[0][1]==(0,)
    p=compile_program("DEFINE midpoint: (POSITION(object_A)+POSITION(object_B))/2\nREQUIRE DISTANCE(midpoint,CENTER(region_1)) <= .05\nFIX action.x = 0\nDELEGATE action.y")
    q=compile_program(p.source.replace("action.x =","action.z =").replace("action.y","action.x").replace("action.z","action.y"))
    assert p.signature!=q.signature
    assert compile_program(p.source.replace("object_A","object_C")).signature!=p.signature
    arr=np.zeros((1,5,6),np.float32); arr[0,1,0]=.3
    region=np.zeros((1,3,3),np.float32); region[0,0,0]=.17
    g=np.full((1,5,2),.04,np.float32)
    equivalent=compile_program(p.source.replace("(POSITION(object_A)+POSITION(object_B))/2",
                                                    "0.5*POSITION(object_A)+0.5*POSITION(object_B)"))
    np.testing.assert_allclose(margins(p,arr,g,region)["terminal"][0][0],-.03,atol=1e-6)
    np.testing.assert_allclose(margins(p,arr,g,region)["terminal"][0][0],margins(equivalent,arr,g,region)["terminal"][0][0])
    assert np.all(p.enforce(np.asarray([[1.,.7]]))==[[0,.7]])
    return {"legacy_force_assignment":True,"geometric_arithmetic":True,"equivalent_rewrites":True,
            "axis_alias":False,"object_identity_alias":False,"compiled_signature":p.signature}
