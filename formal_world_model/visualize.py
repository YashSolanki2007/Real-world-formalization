"""Render experiment plots and representative rollout movies from saved records."""
import argparse
import gzip
from io import BytesIO
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from .report import SPLITS, VARIANTS, group_primary, load, value

COLORS = ("#4c566a", "#8c6bb1", "#397ba7", "#136f58", "#b65b34")
ACTION_LABELS = ("Up", "Down", "Left", "Right", "Pick", "Drop", "Stay")


def rate(rows, fn):
    return 100 * value(rows, fn)


def save_chart(fig, path):
    for dpi in (120, 105, 90, 75):
        raster, encoded = BytesIO(), BytesIO()
        fig.savefig(raster, format="png", dpi=dpi)
        with Image.open(raster) as image:
            image.convert("RGB").quantize(colors=96).save(encoded, format="PNG", optimize=True)
        if encoded.tell() < 100 * 1024 or dpi == 75:
            path.write_bytes(encoded.getvalue())
            return


def comparison(folder, manifest, groups, primary):
    _, axes = plt.subplots(3, 2, figsize=(12, 13), layout="constrained")
    fig = axes[0, 0].figure
    fig.suptitle("Formal strategy–conditioned world models\nRaw policies on held-out gridworlds", fontsize=19)
    ax = axes[0,0]
    for offset, split, shade in ((-.18, "iid", "#397ba7"), (.18, "composition", "#b65b34")):
        values = [rate(primary[v], lambda r: r["raw"][split]["success"]) for v in VARIANTS]
        errors = [np.std([100*r["raw"][split]["success"] for r in primary[v]], ddof=1)
                  if len(primary[v]) > 1 else 0 for v in VARIANTS]
        ax.bar(np.arange(5)+offset, values, .33, yerr=errors, capsize=3, color=shade, label=split.capitalize())
    ax.set(title="Greedy success by model", ylabel="Successful episodes (%)", ylim=(0, 105))
    ax.set_xticks(range(5), VARIANTS)
    ax.legend(frameon=False)

    ax = axes[0, 1]
    reverse = [r for r in groups["pilot"] if r["config"]["regularizer"] == "reverse"]
    for key, name, shade in (("success", "Success", "#397ba7"), ("compliance", "Compliance", "#136f58")):
        ax.plot(range(len(reverse)), [100*r["validation_task"][key] for r in reverse],
                marker="o", color=shade, label=name)
    forward = next(r for r in groups["pilot"] if r["config"]["regularizer"] == "forward")
    ax.scatter([2], [100*forward["validation_task"]["success"]], marker="D", color="#b65b34", label="Forward KL success")
    ax.set_xticks(range(len(reverse)), [f"{r['config']['beta']:g}" for r in reverse])
    ax.set(title="KL pilot on the validation split", xlabel="KL coefficient β", ylabel="Episodes (%)", ylim=(0, 105))
    ax.legend(frameon=False)

    ax = axes[1, 0]
    seed = manifest["seeds"][0]
    for variant, color in zip("ABCD", COLORS):
        rows = sorted([r for r in groups["samples"] + groups["primary"]
                       if r["config"]["variant"] == variant and r["config"]["seed"] == seed],
                      key=lambda r: r["config"]["fraction"])
        ax.plot([100*r["config"]["fraction"] for r in rows], [100*r["raw"]["composition"]["success"] for r in rows],
                marker="o", color=color, label=variant)
    ax.set(title="Sample efficiency at fixed optimizer steps", xlabel="Training trajectories available (%)",
           ylabel="Compositional success (%)", ylim=(0, 105), xticks=(25, 50, 100))
    ax.legend(frameon=False, ncols=4)

    ax = axes[1, 1]
    matrix = np.array([[rate(primary[v], lambda r: r["raw"][s]["success"]) for s in SPLITS] for v in VARIANTS])
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i, row in enumerate(matrix):
        for j, cell in enumerate(row):
            ax.text(j,i,f"{cell:.1f}",ha="center",va="center",color="white" if cell > 60 else "#1a2432")
    ax.set_xticks(range(5), ("IID", "Layout\nOOD", "Composition", "Longer", "10×10"))
    ax.set_yticks(range(5), VARIANTS)
    ax.set(title="Generalization success (%)")

    ax = axes[2, 0]
    for offset, key, shade, display in ((-.18, "edited_success", "#397ba7", "Edited success"),
                                      (.18, "appropriate_change", "#136f58", "Appropriate change")):
        ax.bar(np.arange(5)+offset, [rate(primary[v], lambda r: np.mean([
            edit["paired"][key] for edit in r["editing"].values()])) for v in VARIANTS],
               .33, color=shade, label=display)
    ax.set_xticks(range(5), VARIANTS)
    ax.set(title="Paired edits with frozen weights", ylabel="Paired episodes (%)", ylim=(0, 105))
    ax.legend(frameon=False)

    ax = axes[2, 1]
    marks = ("o", "s", "D", "^", "P")
    for variant, color, marker in zip(VARIANTS, COLORS, marks):
        ax.scatter(rate(primary[variant], lambda r: r["raw"]["iid"]["compliance"]),
                   value(primary[variant], lambda r: r["diversity"]["distinct_successes"]),
                   color=color, marker=marker, s=60, label=variant)
    ax.set(title="Compliance and successful trajectory yield", xlabel="Greedy IID compliance (%)",
           ylabel="Distinct successes per layout")
    ax.legend(frameon=False, ncols=5)
    for ax in (axes[0,0], axes[0, 1], axes[1, 0], axes[2, 0], axes[2, 1]):
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y", color="#dfe5eb", linewidth=.7)
        ax.set_axisbelow(True)
    save_chart(fig, folder / "comparison.png")
    plt.close(fig)


def pmf_figure(folder, traces):
    pair = [trace for trace in traces if trace["variant"] == "D" and "initial_pmfs" in trace]
    if not pair:
        return
    fig, axes = plt.subplots(2, len(pair), figsize=(4.6*len(pair), 6), squeeze=False, layout="constrained")
    fig.suptitle("Model D on the same starting layout")
    for slot, trace in enumerate(pair):
        pmf = trace["initial_pmfs"]
        for row, (keys, labels) in enumerate(((("p","q"), ACTION_LABELS),
                                                     (("p_abstract","q_abstract"),
                                                      [str(i) for i in range(len(pmf["p_abstract"]))]))):
            x = np.arange(len(labels))
            ax = axes[row, slot]
            ax.bar(x-.18, pmf[keys[0]], .35, color="#397ba7", label="Neural")
            ax.bar(x+.18, pmf[keys[1]], .35, color="#b65b34", label="Formal reference")
            ax.set_xticks(x, labels, rotation=25 if row == 0 else 0)
            ax.set_ylim(0, 1)
            ax.set_ylabel("Probability")
            ax.set_title(("Original " if slot == 0 else "Edited ") + trace["task"] if row == 0
                         else "Abstract successor groups")
            ax.legend(frameon=False)
            ax.spines[["right","top"]].set_visible(False)
    save_chart(fig, folder / "policy-pmf.png")
    plt.close(fig)


def gif(trace, path):
    size = trace["size"]
    frames = []
    terrain = trace["terrain"]
    palette = ("#fafbfc", "#3b4654", "#fce5b1", "#b9d8ec")
    items = ("#f5f6f7", "#ca4f49", "#40815f", "#497bbd")
    all_states = trace["actual_states"]
    indices = np.unique(np.linspace(0, len(all_states)-1, min(76, len(all_states))).round().astype(int))
    unit, top = 22, 34
    for turn in indices:
        grid, state = all_states[turn]
        frame = Image.new("RGB", (unit*size+16, top+unit*size+24), "#ffffff")
        draw = ImageDraw.Draw(frame)
        title = f"{trace['variant']}  {trace['task']}   t={turn}"
        draw.text((8,6), title, fill="#253344")
        draw.text((8,19), "Step 0" if turn == 0 else ACTION_LABELS[trace["chosen_actions"][turn-1]],
                  fill="#4c566a")
        for row in range(size):
            for col in range(size):
                idx = 10*row+col
                x,y = 8+unit*col,top+unit*row
                draw.rectangle((x,y,x+unit,y+unit), fill=palette[terrain[idx]], outline="#d8dce2")
                if grid[idx]:
                    draw.ellipse((x+6,y+6,x+unit-6,y+unit-6), fill=items[grid[idx]])
                if idx == state[0]:
                    draw.rectangle((x+2,y+2,x+unit-2,y+unit-2), outline="#1c324b", width=3)
                    if state[1]:
                        draw.ellipse((x+7,y+7,x+unit-7,y+unit-7), fill=items[state[1]])
        draw.text((8,top+unit*size+6), "Deposits R/G/B " + "/".join(map(str,state[2:])), fill="#253344")
        frames.append(frame)
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=[140]*(len(frames)-1)+[800], loop=0, optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    folder = parser.parse_args().results
    manifest, groups = load(folder)
    comparison(folder, manifest, groups, group_primary(groups))
    with gzip.open(folder / "traces.jsonl.gz", "rt") as stream:
        traces = [trace for line in stream for trace in json.loads(line)["traces"]]
    pmf_figure(folder, traces)
    for success, label in ((True,"success"), (False,"failure")):
        pool = [trace for trace in traces if trace["verification"]["success"] == success and "edit" not in trace]
        if pool:
            chosen = next((trace for trace in pool if trace["variant"] == "D"), pool[0])
            gif(chosen, folder / f"example-{label}.gif")


if __name__ == "__main__":
    main()
