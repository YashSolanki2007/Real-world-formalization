"""Render a synchronized replay and paired outcome chart from archived runs."""

import zipfile
from io import BytesIO

import matplotlib
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont

from .archive import ROOT, rows
from .metrics import MODELS, report

INK = "#142a40"
BLUE = "#2f69a1"
RED = "#b14d35"
TEAL = "#007b70"
PAPER = "#f4f6f8"


def label(d, x, y, text, size, colour=INK, bold=False):
    font = ImageFont.truetype(
        findfont(
            FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")
        ),
        size,
    )
    d.text((x, y), text, font=font, fill=colour)


def replay(data):
    index = {
        (r["model"], r["method"]): r
        for r in data
        if (r["case"], r["init"], r["level"]) == (0, 1, "ordinary")
    }
    cols = [
        ("original", "Normal arm", BLUE),
        ("none", "Fault, no fix", RED),
        ("search", "Fault, fitted rule", TEAL),
    ]
    with zipfile.ZipFile(ROOT / "replay.zip") as z:
        frames = {
            k: [
                Image.open(BytesIO(z.read(f))).convert("RGB")
                for f in sorted(z.namelist())
                if f.startswith(r["tag"] + "/")
            ]
            for k, r in index.items()
            if k[1] in ("original", "none", "search")
        }
    movie = []
    for i in range(max(map(len, frames.values()))):
        im = Image.new("RGB", (868, 627), PAPER)
        d = ImageDraw.Draw(im)
        label(d, 20, 14, "Soup can into basket", 26, bold=True)
        label(
            d,
            20,
            51,
            "LIBERO   /   First matched start   /   Sideways motion also drives the x axis",
            16,
        )
        label(d, 737, 20, f"{i / 4:05.2f} s", 21, bold=True)
        for c, (arm, heading, color) in enumerate(cols):
            x = 123 + 246 * c
            label(d, x, 87, heading, 19, color, True)
            for j, (name, m) in enumerate(zip(["SmolVLA", "π0.5"], MODELS)):
                y = 121 + 239 * j
                if c == 0:
                    label(d, 13, y + 89, name, 19, bold=True)
                key = m, arm
                seq = frames[key]
                im.paste(
                    seq[min(i, len(seq) - 1)].resize(
                        (230, 230), Image.Resampling.LANCZOS
                    ),
                    (x, y),
                )
                if i >= len(seq) - 1:
                    done = index[key]["ok"]
                    d.rectangle(
                        (x, y + 201, x + 229, y + 229), fill=TEAL if done else RED
                    )
                    label(
                        d,
                        x + 8,
                        y + 205,
                        "Task completed" if done else "Time limit",
                        15,
                        "white",
                        True,
                    )
        label(
            d,
            20,
            600,
            "Camera samples every 5 steps. Each view holds its last sample when the trial ends.",
            15,
        )
        movie.append(im)
    movie[-1].save(ROOT / "comparison.png")
    movie[0].save(
        ROOT / "replay.gif",
        save_all=True,
        append_images=movie[1:],
        duration=[250] * (len(movie) - 1) + [1800],
        loop=0,
        optimize=True,
    )


def chart(data):
    summary, _ = report(data)
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5.5), gridspec_kw={"width_ratios": [1.14, 1]}
    )
    fig.subplots_adjust(left=0.16, right=0.96, bottom=0.21, top=0.74, wspace=0.6)
    fig.patch.set_facecolor(PAPER)
    fig.text(
        0.035,
        0.9,
        "How many trials did each frozen policy complete?",
        size=21,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.035,
        0.83,
        "Each pair uses the same simulated start. The second panel combines both blind selection tests.",
        size=12,
        color=INK,
    )
    for ax, section, title, items in zip(
        axes,
        ["primary", "transfer"],
        ["Four tasks   /   12 starts", "Six tasks   /   24 new starts"],
        [
            [
                ("none", "No correction"),
                ("linear", "Linear fit"),
                ("qwen4", "Qwen 4B"),
                ("qwen27", "Qwen 27B"),
                ("search", "Rule search"),
                ("original", "Healthy arm"),
            ],
            [
                ("none", "No correction"),
                ("blind", "Blind selection"),
                ("calibrated", "Known fault"),
            ],
        ],
    ):
        ax.set_facecolor(PAPER)
        ax.set_title(
            title, loc="left", fontsize=13, color=INK, fontweight="bold", pad=12
        )
        n = 12 if section == "primary" else 24
        for j, (m, color, name) in enumerate(
            zip(MODELS, [TEAL, BLUE], ["SmolVLA", "π0.5"])
        ):
            if section == "primary":
                vals = [summary[m][section][k]["success"] for k, _ in items]
            else:
                vals = [
                    sum(
                        summary[m][cohort]["blind"]["baseline"]
                        if k == "none"
                        else summary[m][cohort][k]["success"]
                        for cohort in ("transfer", "check")
                    )
                    for k, _ in items
                ]
            y = [i + (-0.18 if j == 0 else 0.18) for i in range(len(items))]
            bars = ax.barh(y, vals, height=0.29, color=color, label=name)
            ax.bar_label(bars, padding=4, color=INK, fontsize=10, weight="bold")
        ax.set_xlim(0, n * 1.14)
        ax.set_yticks(range(len(items)), labels=[s for _, s in items], color=INK)
        ax.set_xticks([])
        ax.tick_params(length=0, pad=7)
        ax.spines[:].set_visible(False)
        ax.invert_yaxis()
    axes[0].legend(
        loc="upper left",
        bbox_to_anchor=(-0.48, -0.035),
        ncol=2,
        frameon=False,
        fontsize=11,
    )
    fig.text(
        0.035,
        0.045,
        "The left panel uses preselected corrections. Blind selection on the right uses the first 24 movements.",
        size=11,
        color=INK,
    )
    fig.savefig(ROOT / "outcomes.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    data = list(rows())
    chart(data)
    replay(data)
