"""Length-framed artifacts allow Slurm to run without writing large files to GPFS."""
from io import BytesIO
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys

class Artifacts:
    def __init__(self,root=None,stream=None):
        self.root=Path(root) if root is not None else None
        self.stream=stream
    def data(self,name,data):
        if self.stream is not None:
            tag=json.dumps({"path":name,"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()})
            self.stream.write(("V5 "+tag+"\n").encode())
            self.stream.write(data)
            self.stream.flush()
        else:
            save(self.root,name,data)
    def json(self,name,data):
        self.data(name,(json.dumps(data,allow_nan=False,indent=2)+"\n").encode())
    def tensor(self,name,value):
        import torch
        buf=BytesIO()
        torch.save(value,buf)
        raw=buf.getvalue()
        self.data(name,raw)
        return {"file":name,"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest()}
    def arrays(self,name,**records):
        import numpy as np
        buf=BytesIO()
        np.savez_compressed(buf,**records)
        raw=buf.getvalue()
        self.data(name,raw)
        return {"file":name,"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest()}

def save(root,name,body):
    path=PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Artifact destination outside study directory")
    output=root/path
    output.parent.mkdir(parents=True,exist_ok=True)
    draft=output.with_suffix(output.suffix+".part")
    draft.write_bytes(body)
    draft.replace(output)

def receive(root):
    for line in sys.stdin.buffer:
        if not line.startswith(b"V5 "):
            raise RuntimeError(f"Unexpected artifact stream header {line[:150]!r}")
        item=json.loads(line[3:])
        if not 0<=item["bytes"]<=2**31:
            raise ValueError("Artifact frame exceeds two GiB")
        body=sys.stdin.buffer.read(item["bytes"])
        if len(body)!=item["bytes"] or hashlib.sha256(body).hexdigest()!=item["sha256"]:
            raise ValueError("Incomplete or invalid streamed artifact")
        save(root,item["path"],body)
        name=item["path"]
        if name.endswith(".trace.json"):
            from .media import render_trace
            render_trace(root/name)

if __name__=="__main__":
    receive(Path(sys.argv[1]))
