"""No Python execution. A tiny real scalar language over SI-normalized sensors."""
import ast
from functools import lru_cache
import math
import re
import numpy as np

VARS = "xvauh"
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

ERRORS=(ArithmeticError,ValueError,SyntaxError,TypeError,np.linalg.LinAlgError)

@lru_cache(12000)
def feature(text):
    parts=text.split(";")
    if len(parts)==1:
        update=None
    elif len(parts)==2 and parts[0].startswith("h="):
        update=compile_term(parts[0][2:])
    else:
        raise ValueError("state syntax")
    tree=ast.parse(parts[-1],mode="eval")
    used={n.id for n in ast.walk(tree) if isinstance(n,ast.Name)}
    if ("h" in used)!=(update is not None):raise ValueError("missing or unused history")
    # Direct use of u would allow a tautology for y from nominal dynamics.
    # Permit only a saturated direction signal, or historical u in an update.
    def direct(n,gated=False):
        if isinstance(n,ast.Name) and n.id=="u" and not gated: raise ValueError("feedthrough")
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in ("sign","tanh"):
            gated=True
        for child in ast.iter_child_nodes(n): direct(child,gated)
    direct(tree)
    return update,compile_term(parts[-1])

def parse(reply):
    out=[]
    for raw in reply.splitlines()[:8]:
        t=raw.lower().replace(" ","").replace("^","**").strip()
        t=t.removeprefix("y=").replace(";output=",";").replace(";y=",";")
        if not t or len(t)>200:continue
        try: feature(t)
        except ERRORS:continue
        if t not in out:out.append(t)
    return tuple(out[:4])

def series(term,rows):
    update,f=feature(term)
    h=0.
    values=[]
    for x,v,a,u in rows:
        values.append(f(x,v,a,u,h))
        if update:h=update(x,v,a,u,h)
    return np.asarray(values),h

def synthesize():
    # A fixed grid of scalar transforms, filters and products. No simulator imports.
    out=list(BASIC)+["a"]
    for t in ("x","v"):
        for b in (.25,.5,1,2,4,6):
            out.extend([f"sin({b}*{t})",f"tanh({b}*{t})",f"{t}/({b}+{t}**2)"])
        for b in (1,4,6):
            for g in ("x","v","tanh(6*v)","sign(v)"):
                out.append(f"tanh({b}*{t})*{g}")
    for alpha in (.5,.8,.9,.96):
        for t in ("x","v","u","u**2"):
            pre=f"h={alpha}*h+{round(1-alpha,2)}*{t};"
            for output in ("h","v-h","x-h","h*sign(u)","h*v"):
                out.append(pre+output)
    return tuple(dict.fromkeys(out))
GRID=synthesize()

class Evidence:
    def __init__(self,data):
        self.data=data
        self.rows=data[:,:4].tolist()
        self.y=data[:,4]
        self.cols={}
    def col(self,t):
        if t not in self.cols:
            try:self.cols[t]=series(t,self.rows)[0]
            except ERRORS:self.cols[t]=None
        return self.cols[t]

    def best(self,terms=(),fixed=()):
        # All singles and unordered pairs solved on the first 56 samples using
        # 2x2 normal equations. Shortlist by training error before validation.
        terms=tuple(dict.fromkeys(t for t in terms if self.col(t) is not None))
        proposals=list(fixed)
        if terms:
            mat=np.array([self.col(t)[:56] for t in terms])
            y=self.y[:56]
            gram=np.einsum("ij,kj->ik",mat,mat)
            diag=gram.diagonal()
            dots=np.einsum("ij,j->i",mat,y)
            i,j=np.triu_indices(len(terms))
            single=i==j
            d=diag[i]*diag[j]-gram[i,j]**2
            ok=np.where(single,diag[i]>1.e-5,d>1.e-5*diag[i]*diag[j]+1.e-8)
            denom=np.where(ok,np.where(single,diag[i],d),1.)
            a=np.where(single,dots[i],diag[j]*dots[i]-gram[i,j]*dots[j])/denom
            b=np.where(single,0.,diag[i]*dots[j]-gram[i,j]*dots[i])/denom
            err=(y@y-a*dots[i]-b*dots[j])/56.+np.where(single,0.,.001)
            ok&=(np.maximum(abs(a),abs(b))<=MAX_GAIN)
            for k in np.argsort(np.where(ok,err,np.inf))[:12]:
                if not ok[k]:break
                p=((terms[i[k]],float(a[k])),)
                if not single[k]:p+=((terms[j[k]],float(b[k])),)
                proposals.append(p)
        leaders=[]
        for p in proposals:
            if any(self.col(t) is None for t,g in p):continue
            error=sum(self.col(t)*g for t,g in p)-self.y
            train,valid=(float(np.mean(e**2)**.5) for e in (error[:56],error[56:76]))
            leaders.append((max(train,valid)+.01*len(p),p,train,valid))
        if not leaders:return None
        _,p,train,valid=min(leaders)
        error=(sum(self.col(t)*g for t,g in p)-self.y)[76:]
        confirm=float(np.mean(error**2)**.5)
        return dict(program=p,fit=train,validation=valid,confirmation=confirm,
                    passed=max(train,valid,confirm)<=.34)

def recursive(data):
    # Fixed-basis recursive least squares with exponential forgetting.
    P=10*np.eye(5)
    theta=np.zeros(5)
    for x,v,a,u,y in data:
        z=np.array([x,v,np.sign(v),v*abs(v),a])
        gain=P@z/(.99+z@P@z)
        theta+=gain*(y-z@theta)
        P=(P-np.outer(gain,z)@P)/.99
    return tuple(zip(BASIC+("a",),map(float,np.clip(theta,-32,32))))
