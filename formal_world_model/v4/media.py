"""In-training MuJoCo recording and lossless schedule accounting."""
from concurrent.futures import ThreadPoolExecutor
import subprocess
from threading import local
import time

import imageio_ffmpeg
from PIL import Image,ImageDraw,ImageFont

from .sim import FPS

LABELS={"A":"Compact end-to-end","B":"Complete program","C":"Executed condition","D":"Formal residual",
        "E":"Procedural teacher","F":"Numeric oscillator","G":"SAC reference","PD":"PD tracking",
        "CPG":"Open-loop CPG","L1":"Phase only","L2":"Phase and parameters","L3":"Joint references"}
FONTS=local()


def schedule(epoch,final,every,new_best=False):
    if epoch==0: return "epoch_000_untrained"
    if epoch in (1,5,10,final) or epoch%every==0 or new_best:
        return f"epoch_{epoch:03d}"
    return None


def canvas(frame,row,meta):
    if not hasattr(FONTS,"font"):
        FONTS.font=ImageFont.load_default()
    font=FONTS.font
    width,height=frame.shape[1],frame.shape[0]
    image=Image.new("RGB",(width,height+122),"#0c1421")
    image.paste(Image.fromarray(frame), (0,57))
    pen=ImageDraw.Draw(image)
    arch=LABELS.get(meta["arch"],meta["arch"])
    title=f"{arch} | {meta['parameters']:,} params | epoch {meta['epoch']}"
    pen.text((5,5),title,font=font,fill="#e9f2ff")
    loss="untrained" if meta["loss"] is None else f"{meta['loss']:.5f}"
    pen.text((5,20),f"{meta['condition'].replace('_',' ')} | train loss {loss}",font=font,fill="#b5c8db")
    pen.text((5,35),f"target {row['target']:.2f} m/s | actual {row['velocity']:+.2f} m/s | {row['time']:.1f} s",
             font=font,fill="#c8eec8")
    y=height+60
    def numbers(k):
        return " ".join(f"{value:+.2f}" for value in row[k])
    pen.text((5,y),f"distance {row['distance']:+.2f} m | return {row['return']:+.1f} | phase {row['phase']:.2f}",
             font=font,fill="#e9f2ff")
    pen.text((5,y+13),f"{'RECOVER' if row['recover'] else 'TRACK'} | gait frequency {row['freq']:.2f} Hz",
             font=font,fill="#c8eec8")
    pen.text((5,y+26),"A "+numbers("amp"),font=font,fill="#b5c8db")
    pen.text((5,y+38),"b "+numbers("bias"),font=font,fill="#b5c8db")
    pen.text((5,y+50),"d "+numbers("offset"),font=font,fill="#b5c8db")
    return image


def gif(path,frames,metadata):
    start=time.perf_counter()
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Preserving existing periodic visualization at {path}")
    palette=Image.new("P",(1,1))
    base=canvas(*frames[0],metadata).quantize(colors=120,dither=Image.Dither.NONE)
    palette.putpalette(base.getpalette())
    images=[canvas(frame,row,metadata).quantize(palette=palette,dither=Image.Dither.NONE) for frame,row in frames]
    target=path.with_suffix(".gif.new")
    images[0].save(target,format="GIF",save_all=True,append_images=images[1:],
                   duration=int(1000/FPS),loop=0,optimize=True,disposal=1)
    temporary=target.stat().st_size
    with Image.open(target) as check:
        if check.n_frames!=len(frames) or abs(sum(_frame_time(check) for _ in range(check.n_frames))/1000-10)>0.11:
            raise RuntimeError("Unexpected number of frames or simulated duration")
    target.replace(path)
    return {"path":str(path),"frames":len(frames),"fps":FPS,"simulated_seconds":len(frames)/FPS,
            "bytes":temporary,"encode_seconds":time.perf_counter()-start}


def _frame_time(obj):
    value=obj.info.get("duration",0)
    if obj.tell()+1<obj.n_frames:
        obj.seek(obj.tell()+1)
    return value


def movie(gifs,path,cols=None):
    sources=[Image.open(f) for f in gifs]
    try:
        n=sources[0].n_frames
        if any(im.n_frames!=n for im in sources):
            raise ValueError("Progression panels must have synchronized frame counts")
        width,height=sources[0].size
        cols=cols or len(sources)
        rows=(len(sources)+cols-1)//cols
        w,h=width*cols,height*rows
        proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),"-hide_banner","-loglevel","error","-nostdin",
                               "-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{w}x{h}","-r",str(FPS),
                               "-i","pipe:0","-an","-c:v","libx264","-threads","2","-preset","veryfast",
                               "-crf","22","-pix_fmt","yuv420p","-movflags","+faststart",str(path)],
                              stdin=subprocess.PIPE)
        for t in range(n):
            panel=Image.new("RGB",(w,h),"#0c1421")
            for i,im in enumerate(sources):
                im.seek(t)
                panel.paste(im.convert("RGB"),(i%cols*width,i//cols*height))
            proc.stdin.write(panel.tobytes())
        proc.stdin.close()
        if proc.wait()!=0: raise RuntimeError(f"FFmpeg could not encode {path}")
    finally:
        for im in sources: im.close()


class Encoding:
    def __init__(self,workers=2):
        self.pool=ThreadPoolExecutor(max_workers=workers,thread_name_prefix="v4-gif")
        self.queue=[]
        self.completed=[]

    def submit(self,path,frames,meta):
        if len(self.queue)>=4:
            self.completed.append(self.queue.pop(0).result())
        self.queue.append(self.pool.submit(gif,path,frames,meta))

    def wait(self):
        for item in self.queue:
            self.completed.append(item.result())
        self.queue.clear()
        records,self.completed=self.completed,[]
        return records

    def close(self):
        records=self.wait()
        self.pool.shutdown()
        return records
