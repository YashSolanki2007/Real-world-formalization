"""Render recorded simulator trajectories and matched blueprint edits to GIFs."""

import argparse
import json
import math
from pathlib import Path
from textwrap import wrap

from PIL import Image, ImageDraw, ImageFont

from v21.environment import DT, ZONES, ZONE_RADIUS
from v21.evaluate import encode_frames, run_one
from v21.tasks import suite

SIZE = (420, 492)
COLORS = {"Red": "#f17c70", "Blue": "#699cfa", "Green": "#69d3a0", "Purple": "#ad8fed",
          "Yellow": "#f0ce6a", "Orange": "#eda871"}
PAIRS = {"red-blue": ("red", "blue"), "nearest-farthest": ("nearest", "farthest"),
         "zone-a-b": ("red_a", "red_b"), "single-sequence": ("red_a", "two_place"),
         "fixed-repeat": ("fixed_nested_two", "repeat_reds")}


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


TITLE, BODY, SMALL = font(15), font(12), font(10)


def world_xy(x, y):
    return 210 + 43 * x, 219 - 43 * y


def circle(draw, x, y, radius, *, fill=None, outline=None, width=1):
    draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=fill, outline=outline, width=width)


def frame(record, index, label):
    item = record["frames"][min(index, len(record["frames"])-1)]
    im = Image.new("RGB", SIZE, "#122027")
    draw = ImageDraw.Draw(im)
    draw.text((13, 10), label, font=TITLE, fill="#e9f0ee")
    for line, text in enumerate(wrap(item.get("program", record["program"]), 56)[:4]):
        draw.text((13, 33 + 12 * line), text, font=SMALL, fill="#a8cbc0")
    draw.rounded_rectangle((57, 74, 363, 370), radius=6, fill="#1e3037", outline="#38545f")
    for name, (px, py) in ZONES.items():
        x, y = world_xy(px, py)
        circle(draw, x, y, 43*ZONE_RADIUS, outline="#6e9d8f", width=2)
        draw.text((x-14, y-6), name, font=SMALL, fill="#9ecabf")
    scene, op = item["scene"], item["request"]
    target = op["target"] if op else None
    for px, py, radius in scene["obstacles"]:
        circle(draw, *world_xy(px, py), radius*43, fill="#435863", outline="#889ba1")
    for obj in scene["objects"]:
        x, y = world_xy(*obj["position"])
        radius = max(5, obj["size"]*37)
        color = COLORS[obj["color"]]
        if obj["id"] == target:
            circle(draw, x, y, radius+4, outline="#f5f5ed", width=2)
        if obj["shape"] == "Square":
            draw.rectangle((x-radius, y-radius, x+radius, y+radius), fill=color)
        else:
            circle(draw, x, y, radius, fill=color)
        draw.text((x-3, y-5), str(obj["id"]), font=SMALL, fill="#152128")
    x, y, theta, _, _, angle, reach, _, _, grip = scene["state"]
    base = world_xy(x, y)
    tip = world_xy(x + reach*math.cos(theta+angle), y + reach*math.sin(theta+angle))
    circle(draw, *base, 10, fill="#9bbfc3", outline="#e7f1ef")
    draw.line((base, world_xy(x+.32*math.cos(theta), y+.32*math.sin(theta))), fill="#132126", width=3)
    draw.line((base, tip), fill="#b1e1d9", width=4)
    circle(draw, *tip, 5, fill="#ffdaa0" if grip > .5 else "#d9f5ed")
    if op:
        goal = world_xy(op["goal"]["x"], op["goal"]["y"])
        for d in ((-5, 0, 5, 0), (0, -5, 0, 5)):
            draw.line((goal[0]+d[0], goal[1]+d[1], goal[0]+d[2], goal[1]+d[3]), fill="#f0ce6a", width=2)
    status = record.get("final_status", item["status"]) if index >= len(record["frames"])-1 else item["status"]
    draw.text((13, 378), f"t={scene['version']*DT:5.1f}s   {op['skill'] if op else 'End'}   target {target}   held {scene['held']}   {status}",
              font=BODY, fill="#e4eee9")
    if op:
        draw.text((13, 398), f"Goal x={op['goal']['x']:+.2f} y={op['goal']['y']:+.2f} theta={op['goal']['heading']:+.2f}",
                  font=BODY, fill="#f0ce6a")
    for y, prefix, values in ((421, "PREDICT", item["command"]), (442, "EXECUTE", item["motor"])):
        draw.text((13, y), prefix + "   " + "  ".join(f"{v:+.2f}" for v in values), font=BODY, fill="#bbd7d2")
    if item["predicate"]:
        _, kind, value = item["predicate"]
        draw.text((13, 465), f"Runtime event   {kind} -> {value}", font=SMALL, fill="#a8cbc0")
    return im


def movie(path, panels):
    length = max(len(record["frames"]) for _, record in panels)
    stride = max(2, math.ceil(length / 94))
    rendered = []
    for index in (*range(0, length, stride), length - 1):
        canvas = Image.new("RGB", (SIZE[0] * len(panels), SIZE[1]))
        for i, (label, record) in enumerate(panels):
            canvas.paste(frame(record, index, label), (i * SIZE[0], 0))
        rendered.append(canvas.convert("P", palette=Image.Palette.ADAPTIVE, colors=96))
    rendered[0].save(path, save_all=True, append_images=rendered[1:], duration=int(1000 * DT * stride), loop=0,
                     optimize=False)


def render(out, models):
    target = out / "videos"
    target.mkdir(exist_ok=True)
    data = json.loads((out / "evaluation.json").read_text())
    primary = next(row for row in data["runs"] if row["method"] == "E")
    traces = json.loads((out / "replays/primary.json").read_text())
    for row in primary["rows"]:
        if row["case"] in traces:
            traces[row["case"]]["final_status"] = "verified success" if row["success"] else "verified failure"
    output = []
    for name, pair in PAIRS.items():
        movie(target / f"{name}.gif", [(key.replace("_", " ").title(), traces[key]) for key in pair])
        output.append(name)
    failure = next((row["case"] for row in primary["rows"] if not row["success"] and row["case"] in traces), None)
    if failure:
        movie(target / "failure.gif", [(failure.title(), traces[failure])])
        output.append("failure")
    live = json.loads((out / "replays/live_edit.json").read_text())
    for key, metric in (("red", "original_success"), ("blue", "edited_success")):
        live[key]["final_status"] = "verified success" if data["live_edit"][metric] else "verified failure"
    movie(target / "live-edit.gif", [("Original program", live["red"]), ("Edit at reach boundary", live["blue"])])
    output.append("live-edit")
    width, seed = primary["width"], primary["seed"]
    case = next(row for row in suite(seed) if row.name == "red_a")
    training = json.loads((models / f"training/instructor-{width}-{seed}.json").read_text())
    steps = training["updates"]
    panels = []
    for label, step in (("Early", steps//10), ("Mid", steps//2), ("Final", steps)):
        outcome, frames = run_one("E", width, seed, models, [case], film=True, checkpoints=str(step))
        single = encode_frames([case], frames)[case.name]
        single["final_status"] = "verified success" if outcome["rows"][0]["success"] else "verified failure"
        panels.append((f"{label} · {step:,} updates", single))
    movie(target / "training-progression.gif", panels)
    output.append("training-progression")
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--models", type=Path, required=True)
    args = cli.parse_args()
    print(render(args.out, args.models))


if __name__ == "__main__":
    main()
