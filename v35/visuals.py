"""Study figure from paired simulator outcomes and chronological routing decisions."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .metrics import ARMS, ROOT, read

INK = "#152b41"
GREEN = "#006d60"
GOLD = "#b75224"
GRAY = "#637486"
BLUE = "#306599"
PAPER = "#f7f8f9"


def chart():
    s = read("summary")
    fig = plt.figure(figsize=(13, 8), facecolor=PAPER)

    def label(x, y, text, size=12, col=INK, bold=False):
        fig.text(
            x,
            y,
            text,
            fontsize=size,
            color=col,
            fontweight="bold" if bold else "normal",
        )

    label(
        0.05,
        0.932,
        "V35   /   LIBERO      •      504 matched starts across six tasks",
        12,
        GREEN,
        True,
    )
    label(
        0.05,
        0.865,
        "Calibration helped, but the extra movements mattered",
        23,
        INK,
        True,
    )
    label(0.05, 0.804, "Completed tasks out of 504", 14, INK, True)
    ax = fig.add_axes([0.225, 0.425, 0.70, 0.34], facecolor=PAPER)
    y = np.arange(6)
    methods = [
        "SmolVLA",
        "π0.5",
        "V34",
        "V35 without Qwen",
        "V35 without memory",
        "V35 full",
    ]
    for j, (color, caption) in enumerate(
        [
            (GREEN, "220 task steps after calibration"),
            (GOLD, "220 steps including diagnostic movements"),
        ]
    ):
        counts = [
            s["overall"][a] if j == 0 else s["budget"][a]["within_220"] for a in ARMS
        ]
        bar = ax.barh(
            y + (-0.17 if j == 0 else 0.17),
            counts,
            height=0.28,
            color=color,
            label=caption,
        )
        ax.bar_label(bar, padding=4, color=color, fontsize=10, weight="bold")
    ax.set_yticks(y, methods, color=INK, fontsize=12)
    ax.tick_params(length=0, pad=9)
    ax.set_xlim(0, 345)
    ax.set_xticks([])
    ax.invert_yaxis()
    ax.spines[:].set_visible(False)
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1.05, 1.065),
        ncol=2,
        frameon=False,
        fontsize=10,
        labelcolor=INK,
    )
    label(0.05, 0.35, "When did V35 request Qwen?", 14, INK, True)
    label(0.56, 0.35, "Which conditions remained hard?", 14, INK, True)
    ax = fig.add_axes([0.08, 0.122, 0.37, 0.164], facecolor=PAPER)
    for method, c in [("no_memory", GRAY), ("full", GREEN)]:
        nums = [r[method]["asked"] for r in s["cycles"]]
        ax.plot(range(1, 8), nums, "o-", lw=2.3, color=c)
        for i, n in enumerate(nums):
            ax.text(
                i + 1,
                n + (1.9 if method == "no_memory" else -3.4),
                str(n),
                color=c,
                ha="center",
                size=10,
            )
    ax.set_xlim(0.7, 7.3)
    ax.set_ylim(20, 45)
    ax.set_xticks(range(1, 8))
    ax.tick_params(colors=GRAY, length=0, pad=4)
    ax.set_yticks([])
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#ccd4da")
    label(0.05, 0.307, "Starts per cycle of 72", 10, INK)
    label(0.226, 0.307, "Without memory", 10, GRAY, True)
    label(0.37, 0.307, "Full V35", 10, GREEN, True)
    label(0.218, 0.06, "Cycle in order", 10, GRAY)
    ax = fig.add_axes([0.658, 0.092, 0.254, 0.209], facecolor=PAPER)
    keys = ["healthy", "known", "new", "switch"]
    for i, key in enumerate(keys):
        r = s["groups"][key]["scores"]
        pct = 100 * r["full"] / r["n"]
        ax.barh(i, pct, height=0.49, color=BLUE)
        ax.text(
            pct + 2,
            i,
            f"{pct:.1f}%   ({r['full']}/{r['n']})",
            va="center",
            color=INK,
            size=10,
        )
    ax.set_yticks(
        range(4),
        ["Healthy", "Familiar faults", "New fault types", "Mid-task switch"],
        color=INK,
    )
    ax.set_xticks([])
    ax.set_xlim(0, 106)
    ax.tick_params(length=0, pad=8)
    ax.invert_yaxis()
    ax.spines[:].set_visible(False)
    label(0.56, 0.052, "Full V35 with 220 task steps after calibration", 10, GRAY)
    fig.savefig(ROOT / "outcomes.png", dpi=150, facecolor=PAPER)
    plt.close(fig)


if __name__ == "__main__":
    chart()
