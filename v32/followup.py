"""Exploratory guard, changed tracking task and local wall-clock costs."""
import time, numpy as np
from v31.world import SEEDS,prefix,N
from v31.feedback import fresh
from .study import save,load,select
from .model import Fit,GRID
from .control import safe
from .metrics import table,groups,scores
from .benchmark import frozen

def brake(i,g):
    return (g,0.,-.6*g)[min(2,(i-N)//40)]

def main():
    rows=[]
    for s in SEEDS:
        library=frozen(s)
        for c in fresh(s):
            packet=prefix(c)
            begin=time.perf_counter()
            p=select(Fit(packet[0],72).rank(GRID))
            full_ms=1000*(time.perf_counter()-begin)
            begin=time.perf_counter()
            book=select(Fit(packet[0],72).rank(library))
            archive_ms=1000*(time.perf_counter()-begin)
            for name,program,opts in (("fit",p,{}),("guard",p,dict(guard=True)),("observer",(),{}),
                    ("archive",book,{}),("mpc",p,dict(mpc=True)),("brake_observer",(),dict(command=brake)),
                    ("brake_archive",book,dict(command=brake))):
                t=time.perf_counter()
                result=safe(c,packet,program,force=7,**opts)
                elapsed=(time.perf_counter()-t)*1.e6/120
                rows.append(dict(key=c.key,mode=name,full_ms=full_ms,archive_ms=archive_ms,
                           tick_us=elapsed,**result))
    table("followup",[dict(**g,**scores(rs),disabled=sum(r.get("disabled") is not None for r in rs),
        mean_tick_us=round(np.mean([r["tick_us"] for r in rs]),2),
        median_fit_ms=round(np.median([r["full_ms"] for r in rs]),3),
        median_archive_ms=round(np.median([r["archive_ms"] for r in rs]),3))
        for g,rs in groups(rows,"mode")])
    save("followup",rows)
if __name__=="__main__":main()
