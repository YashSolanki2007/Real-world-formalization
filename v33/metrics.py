"""Matched counts and diagnostics. All task scores are physical successes."""

import csv
import json

import numpy as np

from .arena import ROOT, SEEDS, TASKS
from .clone import BUDGETS


def table(name, data):
    with (ROOT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, list(data[0]))
        w.writeheader()
        w.writerows(data)


def compute(rows):
    summary = []
    for method in rows[0]["methods"]:

        def count(group):
            return sum(r["methods"][method]["ok"] for r in group)

        passes = count(rows)
        d = [r["methods"][method] for r in rows]
        summary.append(
            dict(
                method=method,
                passed=passes,
                total=len(rows),
                pct=round(100 * passes / len(rows), 2),
                **{
                    group: count([r for r in rows if r["case"]["key"].startswith(group)])
                    for group in ["test", "transfer"]
                },
                **{
                    f"seed{s}": count([r for r in rows if r["case"]["key"].split("-")[1] == str(s)])
                    for s in SEEDS
                },
                **{t: count([r for r in rows if r["case"]["task"] == t]) for t in TASKS},
                rejected=sum(q["plan"] is None for q in d),
                probes=sum(q["mode"] != "N" for q in d),
                probe_seconds=round(0.02 * sum(q["probe_ticks"] for q in d), 2),
                wins_over_strict=sum(
                    a["ok"] and not r["methods"]["strict"]["ok"] for a, r in zip(d, rows)
                ),
                losses_to_strict=sum(
                    not a["ok"] and r["methods"]["strict"]["ok"] for a, r in zip(d, rows)
                ),
            )
        )
    table("metrics.csv", summary)
    return {item["method"]: item for item in summary}


def repair_table(repairs):
    out = []
    for p, events in repairs.items():
        out.append(
            dict(
                policy=p,
                first=sum(e["first"] for e in events),
                passed=sum(e["ok"] for e in events),
                calls4=sum("4B" in e["calls"] for e in events),
                calls27=sum("27B" in e["calls"] for e in events),
                retries=sum(len(e["edits"]) for e in events),
                wrote=sum(bool(e["saved"]) for e in events),
                reused=sum(bool(e["prior"]) for e in events),
                probe_seconds=round(0.02 * sum(e["probe_ticks"] for e in events), 2),
            )
        )
    table("repair_metrics.csv", out)


def plot(scores, joined):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    main = "#132e42"
    teal = "#087f76"
    blue = "#4373ab"
    sand = "#b85e27"
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": main,
            "axes.labelcolor": main,
            "axes.titleweight": "bold",
            "ytick.color": main,
            "xtick.color": main,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.9), gridspec_kw={"width_ratios": [1.1, 1]})
    fig.subplots_adjust(left=0.18, right=0.965, bottom=0.21, top=0.72, wspace=0.32)
    fig.text(0.035, 0.9, "V33    |    What changed the outcome?", fontsize=18, weight="bold")
    fig.text(
        0.035,
        0.82,
        "420 simulated Panda trials across seven goals and two gripper configurations",
        fontsize=11,
    )
    methods = [
        "firm_tap",
        "calibrated",
        "firm",
        "random_500",
        "mpc",
        "menu_q27",
        "strict",
        "menu_q4",
    ]
    labels = [
        "Firm grip + tap",
        "Full calibration",
        "Firm grip",
        "Randomized BC, 500",
        "Tracking MPC",
        "27B menu",
        "Nominal blueprint",
        "4B menu",
    ]
    v = [scores[k]["pct"] for k in methods]
    y = np.arange(len(methods))
    a.barh(y, v, height=0.63, color=[teal, teal, blue, blue, blue, sand, blue, sand])
    a.set_yticks(y, labels)
    a.set_xlim(0, 114)
    a.set_xticks([0, 25, 50, 75, 100])
    a.invert_yaxis()
    for i, n in enumerate(v):
        a.text(n + 1.1, i, f"{n:.1f}%", va="center", fontsize=9)
    a.set_xlabel("Physical success (%)")
    a.set_title("Matched trials", loc="left", pad=10)
    x = np.arange(len(BUDGETS))
    for k, name, color in [
        ("train", "Fixed physics", sand),
        ("random", "Randomized physics", blue),
    ]:
        b.plot(
            x,
            [scores[f"{k}_{n}"]["pct"] for n in BUDGETS],
            marker="o",
            label=name,
            color=color,
            lw=2,
        )
    b.axhline(scores["firm_tap"]["pct"], ls="--", color=teal, lw=2)
    b.text(0.02, 94, "Firm grip + tap, zero demos", color=teal, va="top")
    b.set_xticks(x, BUDGETS)
    b.set_yticks([40, 60, 80, 100], ["40%", "60%", "80%", "100%"])
    b.set_ylim(38, 104)
    b.legend(frameon=False, loc="lower right", fontsize=9)
    b.set_title("Behavior cloning", loc="left", pad=10)
    b.set_xlabel("Successful demonstrations per seed")
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.grid(axis="x" if ax == a else "y", color="#dce7ec")
        ax.tick_params(length=0, pad=5)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.text(
        0.035,
        0.035,
        "All methods share scripted motor skills. Tap calibration uses one reset probe on each of the 60 slide trials.",
        fontsize=9,
    )
    fig.savefig(ROOT / "results.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    rows = [json.loads(line) for line in (ROOT / "trials.jsonl").read_text().splitlines()]
    scores = compute(rows)
    repair_table(json.loads((ROOT / "repairs.json").read_text()))
    plot(scores, json.loads((ROOT / "joined.json").read_text()))
