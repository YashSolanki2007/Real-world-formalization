"""Regenerate baselines and replay all decisions inside the inference container."""
import numpy as np
from .online import sequential
from .validate import check_online
from .metrics import load
def main():
    print("NumPy",np.__version__)
    for name in ("none","refit","numeric"):
        sequential(name)
    for name in ("none","refit","numeric","teacher","hybrid"):
        check_online(name)
    numeric,hybrid=(load(f"online-{name}.json.gz") for name in ("numeric","hybrid"))
    print("Identical hybrid/numeric action traces",sum(x["key"]==y["key"] and x["trace"]==y["trace"] for x,y in zip(numeric,hybrid)))
if __name__=="__main__": main()
