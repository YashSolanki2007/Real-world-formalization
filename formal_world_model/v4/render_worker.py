"""Isolate EGL contexts from the CUDA trainer and recycle render workers."""
import multiprocessing as mp
import os
from pathlib import Path
import traceback


def capture(pipe, parent):
    parent.close()
    from .media import Encoding
    from .rollout import episode
    from .sim import Simulation

    renderer=Simulation(render=True)
    encoder=Encoding()
    try:
        while True:
            try:
                request=pipe.recv()
            except EOFError:
                break
            if request is None:
                break
            try:
                batch,actor,arch,retain=request
                outputs=[]
                for case,path,meta in batch:
                    if path.exists():
                        continue
                    metrics,frames,trace=episode(renderer,case,actor,arch,render=True,retain=retain)
                    if len(frames)!=100:
                        raise RuntimeError("Periodic rollout did not produce 100 true simulation frames")
                    encoder.submit(path,frames,meta)
                    outputs.append({"metrics":metrics,"trace":trace})
                pipe.send((outputs,encoder.wait(),None))
            except Exception:
                pipe.send((None,None,traceback.format_exc()))
                break
    finally:
        encoder.close()
        renderer.close()
        pipe.close()


class RenderService:
    """Reuse a short-lived EGL process while recovering from native driver exits."""

    def __init__(self,max_batches=8):
        self.context=mp.get_context("spawn")
        self.max_batches=max_batches
        self.pipe=self.process=None
        self.batches=0
        self.restart_count=0

    def start(self):
        parent,child=self.context.Pipe()
        self.process=self.context.Process(target=capture,args=(child,parent),name="v4-egl")
        self.process.start()
        child.close()
        self.pipe=parent
        self.batches=0

    def close(self):
        if self.process is None:
            return
        try:
            if self.process.is_alive():
                self.pipe.send(None)
        except (BrokenPipeError,EOFError,OSError):
            pass
        finally:
            self.pipe.close()
        self.process.join(10)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(10)
        self.pipe=self.process=None

    def record(self,batch,actor,architecture,retain=False):
        if not any(not path.exists() for _,path,_ in batch):
            return [],[]
        for _ in range(3):
            if self.process is None or self.batches>=self.max_batches:
                self.close()
                self.start()
            try:
                self.pipe.send((batch,actor,architecture,retain))
                if not self.pipe.poll(90):
                    raise TimeoutError("EGL recording worker did not respond")
                outcomes,media,error=self.pipe.recv()
                if error:
                    raise RuntimeError(error)
                self.batches+=1
                return outcomes,media
            except (BrokenPipeError,EOFError,OSError,TimeoutError) as err:
                code=self.process.exitcode
                self.close()
                self.restart_count+=1
                print(f"RECOVERING_RENDER_WORKER pid exit={code} error={err!r}",flush=True)
        raise RuntimeError(f"EGL worker failed repeatedly on {batch[0][1]}")
