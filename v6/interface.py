"""State-dependent requirement records built on the typed V5/V5.2 AST."""
from dataclasses import dataclass, replace
from functools import lru_cache
import re

import numpy as np

from v52.program import OPS, OP_ID, KINDS, Program, compile_program as prototype, margins as reference

OBJECTS=5
FIELD=6
REAL=OBJECTS*FIELD
RULES=8
NODES=64
FEATURES=16
IDENTITIES=("pusher","object_A","object_B","object_C","obstacle_1")
KIND={k:i for i,k in enumerate(KINDS)}
OPAQUE=2500.
ACTION=np.float32(.72)


@dataclass(frozen=True)
class Compiled:
    program: Program
    dependencies: tuple
    roles: tuple
    shape: tuple
    regions: tuple

    @property
    def signature(self): return self.program.signature


@lru_cache(maxsize=1024)
def compile(source):
    declarations=[]
    current=""
    unknown={}
    for line in source.splitlines():
        line=line.strip()
        if not line or line.startswith("#"): continue
        current=f"{current} {line}".strip()
        if current.count("(")!=current.count(")"): continue
        declarations.append(current)
        current=""
    if current: raise ValueError("Unbalanced blueprint expression")
    for i,line in enumerate(declarations):
        if line.startswith("DEFINE ") and line.endswith(":") and i+1<len(declarations):
            declarations[i]+=" "+declarations[i+1].removeprefix("RETURN ")
            declarations[i+1]=""
    prepared=[]
    lookup={"robot":"pusher","A":"object_A","B":"object_B","C":"object_C","robot_action":"action"}
    for line in declarations:
        line=re.sub(r"\b(robot_action|robot|A|B|C)\b",lambda m:lookup[m[0]],line)
        line=re.sub(r"DISTANCE\((object_[ABC])\s*,\s*(object_[ABC])\)",r"DISTANCE(POSITION(\1), POSITION(\2))",line)
        if line.startswith("UNKNOWN ") and re.fullmatch(r"[A-Za-z_]\w*",line[8:]) and line[8:]!="action":
            key=line[8:]
            number=OPAQUE+len(unknown)+1
            unknown[number]=key
            prepared.append(f"DEFINE {key}: {number}")
            prepared.append(f"UNKNOWN physical_context.{key.lower()}")
            continue
        if line: prepared.append(line)
    program=prototype("\n".join(prepared))
    nodes=tuple(replace(n,op="unknown") if n.op=="CONST" and n.value in unknown else n for n in program.nodes)
    program=replace(program,nodes=nodes,source=source)
    dependencies=[]
    referenced_regions=[]
    role=[]
    for n in nodes:
        dep=set.union(set(),*(set(dependencies[k]) for k in n.args))
        if n.op in ("position","velocity","orientation"):
            eid=nodes[n.args[0]].identity
            dep|={(eid,k) for k in {"position":(0,1),"velocity":(2,3),"orientation":(4,)}[n.op]}
        if n.op in ("inside","contact"):
            for k in n.args[:1] if n.op=="inside" else n.args:
                dep|={(nodes[k].identity,0),(nodes[k].identity,1)}
        if n.op in ("X","Y") and nodes[n.args[0]].op in ("position","velocity"):
            eid=nodes[nodes[n.args[0]].args[0]].identity
            dep={(eid,(2 if nodes[n.args[0]].op=="velocity" else 0)+n.identity-1)}
        dependencies.append(tuple(sorted(dep)))
        region=set.union(set(),*(set(referenced_regions[k]) for k in n.args))
        if n.op=="REGION": region.add(n.identity)
        referenced_regions.append(tuple(sorted(region)))
        role.append(next((r.kind for r in program.rules if r.node==len(role)),""))
    def tree(j):
        n=nodes[j]
        # Literals and selectors are erased for a topology-only split. Object
        # dependency IDs are audited as a separate dimension.
        return n.op,n.typ,tuple(tree(k) for k in n.args)
    shapes=tuple(tree(r.node) for r in program.rules if r.kind in KINDS[:5])
    return Compiled(program,tuple(dependencies),tuple(role),shapes,tuple(referenced_regions))


@dataclass
class Value:
    x: np.ndarray
    g: np.ndarray
    known: np.ndarray
    valid: np.ndarray


def deterministic(spec,state,geom,region,tick,derivatives=True):
    """First-order dual numbers, with known and derivative-validity masks."""
    n=len(state)
    nodes=spec.program.nodes
    work=[]
    eye=np.eye(REAL,dtype=np.float32).reshape(OBJECTS,FIELD,OBJECTS,FIELD)
    depth=REAL if derivatives else 0
    def constant(val,t="scalar",known=True):
        form=(n,2) if t=="vector" else (n,)
        return Value(np.broadcast_to(val,form).astype(np.float32,copy=False),
                     np.zeros((*form,depth),np.float32),
                     np.full(n,known,bool),np.full(n,known and t!="bool",bool))
    def binding(i,columns,which):
        value=state[:,i,columns]
        jac=eye[i,columns].reshape(*value.shape[1:],REAL)[...,:depth]
        return Value(value,np.broadcast_to(jac,(*value.shape,depth)),np.ones(n,bool),np.ones(n,bool))
    def arithmetic(a,b,op):
        ax,bx,ag,bg=a.x,b.x,a.g,b.g
        if ax.ndim<bx.ndim: ax,ag=ax[:,None],ag[:,None]
        if bx.ndim<ax.ndim: bx,bg=bx[:,None],bg[:,None]
        k=a.known&b.known; v=a.valid&b.valid
        if op=="ADD": return Value(ax+bx,ag+bg,k,v)
        if op=="SUB": return Value(ax-bx,ag-bg,k,v)
        if op=="MUL": return Value(ax*bx,ag*bx[...,None]+bg*ax[...,None],k,v)
        nz=(bx!=0)
        safe=np.where(nz,bx,1)
        return Value(ax/safe,(ag-bg*(ax/safe)[...,None])/safe[...,None],k&nz.reshape(n,-1).all(1),v&nz.reshape(n,-1).all(1))
    def norm(a):
        size=np.linalg.norm(a.x,axis=1)
        return Value(size,(a.g*a.x[...,None]).sum(1)/np.maximum(size,1e-9)[:,None],a.known,a.valid&(size>1e-8))
    def choose(mask,a,b,valid=None):
        extra=(None,)*(a.x.ndim-1)
        return Value(np.where(mask[(slice(None),*extra)],a.x,b.x),
                     np.where(mask[(slice(None),*extra,None)],a.g,b.g),np.where(mask,a.known,b.known),
                     np.where(mask,a.valid,b.valid) if valid is None else np.where(mask,a.valid,b.valid)&valid)
    for item in nodes:
        op=item.op
        keys=item.args
        operands=[work[j] for j in keys]
        if op=="CONST": x=constant((-1. if item.value else 1.) if item.typ=="bool" else item.value,item.typ)
        elif op in ("ENTITY","REGION"): x=constant(item.identity)
        elif op=="FIELD": x=constant(np.asarray(tick,dtype=np.float32)*.08)
        elif op=="unknown": x=constant(0,item.typ,known=False)
        elif op in ("fixed","delegated"): x=constant(item.value)
        elif op in ("position","velocity","orientation"):
            ix=nodes[keys[0]].identity
            x=binding(ix,{"position":slice(0,2),"velocity":slice(2,4),"orientation":4}[op],item.typ)
        elif op in ("center","radius"):
            ix=nodes[keys[0]].identity
            x=constant(region[:,ix,:2] if op=="center" else region[:,ix,2],item.typ)
        elif op=="inside":
            i,j=map(lambda k:nodes[k].identity,keys)
            x=arithmetic(norm(arithmetic(binding(i,slice(0,2),"vector"),constant(region[:,j,:2],"vector"),"SUB")),
                         constant(region[:,j,2]),"SUB")
        elif op=="contact":
            i,j=map(lambda k:nodes[k].identity,keys)
            x=arithmetic(norm(arithmetic(binding(i,slice(0,2),"vector"),binding(j,slice(0,2),"vector"),"SUB")),
                         constant(geom[:,i,0]+geom[:,j,0]),"SUB")
        elif op in ("X","Y"):
            a=operands[0]; j=item.identity-1
            x=Value(a.x[:,j],a.g[:,j],a.known,a.valid)
        elif op in ("ADD","SUB","MUL","DIV"): x=arithmetic(*operands,op)
        elif op=="distance": x=norm(arithmetic(*operands,"SUB"))
        elif op=="norm": x=norm(operands[0])
        elif op=="dot":
            a,b=operands; mul=arithmetic(a,b,"MUL")
            x=Value(mul.x.sum(1),mul.g.sum(1),mul.known,mul.valid)
        elif op=="vec":
            a,b=operands
            x=Value(np.stack((a.x,b.x),1),np.stack((a.g,b.g),1),a.known&b.known,a.valid&b.valid)
        elif op in ("LT","LE","GT","GE"):
            x=arithmetic(*(operands if op in ("LT","LE") else operands[::-1]),"SUB")
            if op in ("LT","GT"): x=replace(x,x=x.x+1e-6)
        elif op in ("EQ","NE","NOT","NEG","POS","abs","sqrt","sin","cos","sign","square"):
            a=operands[0]
            if op in ("EQ","NE"):
                a=arithmetic(*operands,"SUB"); val=np.abs(a.x); deriv=np.sign(a.x)
                if op=="NE": val,deriv=1e-6-val,-deriv
                valid=a.valid&(np.abs(a.x)>1e-8)
            else:
                val,deriv,valid=a.x,np.ones_like(a.x),a.valid
                if op in ("NOT","NEG"):
                    val,deriv=-a.x,-deriv
                    if op=="NOT": val=np.where(a.x==0,1e-6,val)
                elif op=="abs": val,deriv,valid=np.abs(a.x),np.sign(a.x),a.valid&(np.abs(a.x)>1e-8)
                elif op=="sqrt":
                    val=np.sqrt(np.maximum(a.x,0)); deriv=.5/np.maximum(val,1e-6); valid=a.valid&(a.x>0)
                    a=replace(a,known=a.known&(a.x>=0))
                elif op=="square": val,deriv=a.x*a.x,2*a.x
                elif op=="sign": val,deriv,valid=np.sign(a.x),np.zeros_like(a.x),np.zeros(n,bool)
                elif op=="sin": val,deriv=np.sin(a.x),np.cos(a.x)
                elif op=="cos": val,deriv=np.cos(a.x),-np.sin(a.x)
            x=Value(val,a.g*deriv[...,None],a.known,valid)
        elif op in ("AND","OR","min","max","clamp","IF"):
            a,b=operands[:2]
            if op=="IF":
                x=choose(a.x<=0,b,operands[2],np.abs(a.x)>1e-6)
                x=replace(x,known=x.known&a.known)
            elif op=="clamp":
                c=operands[2]
                x=choose(a.x<b.x,b,choose(a.x>c.x,c,a),np.minimum(np.abs(a.x-b.x),np.abs(a.x-c.x))>1e-7)
                x=replace(x,known=x.known&b.known&c.known&(b.x<=c.x))
            else:
                choose_first=a.x>=b.x if op in ("max","AND") else a.x<=b.x
                x=choose(choose_first,a,b,np.abs(a.x-b.x)>1e-7)
                k=a.known&b.known
                if op=="AND": k|=(a.known&(a.x>0))|(b.known&(b.x>0))
                if op=="OR": k|=(a.known&(a.x<=0))|(b.known&(b.x<=0))
                x=replace(x,known=k)
        else: raise ValueError(f"Unsupported compiled operation {op}")
        work.append(x)
    return work


@dataclass
class Temporal:
    seen: np.ndarray
    guard: np.ndarray
    failures: np.ndarray

    @classmethod
    def empty(cls,n):
        return cls(np.zeros((n,RULES),bool),np.zeros((n,RULES),bool),np.zeros((n,RULES),bool))

    def select(self,ids):
        return Temporal(self.seen[ids],self.guard[ids],self.failures[ids])

    def repeat(self,amount):
        return Temporal(*(np.repeat(v,amount,axis=0) for v in (self.seen,self.guard,self.failures)))


@dataclass
class Interface:
    records: np.ndarray
    jacobians: np.ndarray
    dependencies: np.ndarray
    mask: np.ndarray
    fixed: np.ndarray
    fixed_mask: np.ndarray
    terminal_cost: np.ndarray
    safety: np.ndarray
    success: np.ndarray
    temporal: Temporal
    values: list
    places: np.ndarray


def execute(spec,state,geometry,regions,tick=0,last=None,witness=None,derivatives=True):
    n=len(state)
    if last is None: last=Temporal.empty(n)
    monitor=Temporal(*(x.copy() for x in (last.seen,last.guard,last.failures)))
    dynamic=deterministic(spec,state,geometry,regions,tick,derivatives)
    p=spec.program
    records=np.zeros((n,RULES,FEATURES),np.float32)
    jac=np.zeros((n,RULES,OBJECTS,FIELD),np.float32)
    dep=np.zeros((RULES,OBJECTS,FIELD),np.float32)
    mask=np.zeros(RULES,bool)
    requirement=np.zeros((n,RULES),np.float32)
    places=np.zeros((n,RULES,3,4),np.float32)
    ok=np.ones((n,RULES),bool)
    fixed=np.asarray([0 if v is None else v for v in p.fixed],np.float32)
    fixed_mask=np.asarray([v is not None for v in p.fixed],bool)
    for j,r in enumerate([q for q in p.rules if q.kind in KINDS[:5]]):
        mask[j]=True
        a=dynamic[r.node]
        operation=p.nodes[r.node]
        val=a.x
        threshold=np.zeros(n,np.float32)
        if operation.op in ("LE","LT","GE","GT"):
            a0,a1=[dynamic[k] for k in operation.args]
            val,threshold=a0.x,a1.x
        elif operation.op=="inside":
            target=p.nodes[operation.args[1]].identity
            threshold=regions[:,target,2]
            val=a.x+threshold
        success=a.known & (a.x<=0)
        inner=p.nodes[operation.args[0]] if operation.op=="NOT" else None
        obstacle_watch=(inner is not None and inner.op=="contact" and
                        {p.nodes[q].identity for q in inner.args}=={0,4})
        if witness is not None and r.kind=="always" and obstacle_watch:
            success=success&~witness
        if r.kind=="always": monitor.failures[:,j]|=~success
        if r.kind=="eventually": monitor.seen[:,j]|=success
        if r.kind=="until":
            watch=dynamic[r.guard]
            monitor.guard[:,j]|=watch.known&(watch.x<=1e-6)
            monitor.failures[:,j]|=~success & ~monitor.guard[:,j]
        score=np.where(a.known,np.maximum(0,a.x),1.)
        if r.kind=="terminal": requirement[:,j]=score; ok[:,j]=success
        if r.kind=="eventually":
            requirement[:,j]=np.where(monitor.seen[:,j],0,score)
            ok[:,j]=monitor.seen[:,j]
        if r.kind in ("always","until"): ok[:,j]=~monitor.failures[:,j]
        records[:,j,0]=np.where(a.known,val,0)
        records[:,j,1]=np.where(a.known,threshold,0)
        records[:,j,2]=np.where(a.known,-a.x,0)
        records[:,j,3]=np.where(r.kind=="prefer",0,score)
        records[:,j,4]=success if r.kind!="prefer" else False
        records[:,j,5]=a.known
        records[:,j,6]=a.known&a.valid
        records[:,j,7]=r.kind!="prefer"
        records[:,j,8]=KIND[r.kind]/4.
        records[:,j,9]=monitor.seen[:,j]
        records[:,j,10]=monitor.guard[:,j]
        records[:,j,11]=monitor.failures[:,j]
        records[:,j,12:14]=fixed_mask
        records[:,j,14:16]=fixed
        if derivatives:
            jac[:,j]=np.where((a.known&a.valid)[:,None],a.g,0).reshape(n,OBJECTS,FIELD)
        for i,k in spec.dependencies[r.node]: dep[j,i,k]=1
        for target in spec.regions[r.node]:
            places[:,j,target,:3]=regions[:,target]
            places[:,j,target,3]=1
        if r.guard>=0:
            for i,k in spec.dependencies[r.guard]: dep[j,i,k]=1
    return Interface(records,jac,dep,mask,fixed,fixed_mask,requirement.sum(1),monitor.failures.any(1),ok.all(1),monitor,dynamic,places)


def enforce(raw,fixed,mask):
    action=np.asarray(raw,np.float32).copy()
    action=np.where(mask,fixed,action)
    free=~mask
    bound=np.sqrt(np.maximum(0,1-(action*mask*action).sum(-1,keepdims=True)))
    norm=np.linalg.norm(action*free,axis=-1,keepdims=True)
    return np.where(free,action*np.minimum(1.,bound/np.maximum(1e-8,norm)),action).astype(np.float32)
