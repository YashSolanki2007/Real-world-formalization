"""Deterministic symbolic regression via a small beam of algebraic expressions.
Expansion reads only the training matrix, with no device labels or simulator access.
"""
import numpy as np
from .program import VARS

def discover(train,width=16,steps=3):
    y=train[:,4]
    initial=list(zip(VARS,train[:,:4].T))
    beam=initial
    seen=set()
    leaders=[]
    evaluated=0
    for step in range(steps):
        pool=[]
        def add(expr,col):
            if len(expr)>96 or expr in seen: return
            seen.add(expr)
            pool.append((expr,col))
        for term,col in beam:
            add(term,col)
            a="("+term+")"
            for name,op in (("abs",np.abs),("sign",np.sign)):
                add(name+a,op(col))
            add("max(0,"+term+")",np.maximum(col,0))
            add("min(0,"+term+")",np.minimum(col,0))
            for k in (.25,.5,1,2,3,4):
                add(f"sin({k}*{a})",np.sin(k*col))
                add(f"tanh({k}*{a})",np.tanh(k*col))
                add(f"{a}+{k}",col+k)
                add(f"{a}-{k}",col-k)
            add(f"1/(1+abs{a})",1/(1+abs(col)))
            for other,w in initial:
                add(f"{a}*{other}",col*w)
                add(f"{a}+{other}",col+w)
                add(f"{a}-{other}",col-w)
        # Combine the best previous expressions without using true physical coefficients.
        if step:
            for name,x in beam:
                for other,z in beam:
                    add(f"({name})*({other})",x*z)
                    add(f"({name})-({other})",x-z)
        evaluated+=len(pool)
        mat=np.array([x for _,x in pool])
        sq=(mat*mat).sum(axis=1)
        dots=(mat*y).sum(axis=1)
        gain=dots/np.maximum(1.e-10,sq)
        errs=np.mean((mat*gain[:,None]-y)**2,axis=1)
        scores=errs+.000002*np.array([len(t) for t,_ in pool])
        scores[(abs(gain)>32)|(sq<1.e-10)]=np.inf
        beam=[]; features=set()
        for j in np.argsort(scores):
            if not np.isfinite(scores[j]): break
            key=(gain[j]*mat[j]).round(5).tobytes()
            if key in features: continue
            features.add(key)
            beam.append(pool[j])
            leaders.append((scores[j],pool[j][0],key))
            if len(beam)==width: break
        if not beam: break
    best=[]; distinct=set()
    for _,t,key in sorted(leaders):
        if key not in distinct:
            best.append((t,))
            distinct.add(key)
        if len(best)==3: break
    return tuple(best), evaluated
