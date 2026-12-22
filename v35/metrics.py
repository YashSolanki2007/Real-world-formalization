"""Only aggregate complete, paired trial logs. Outcomes are never inputs to discovery."""

import csv
import json
from collections import Counter, defaultdict

import numpy as np

from .solver import read
from .world import ARMS, FAULTS, ROOT, schedule

NOVEL = FAULTS[5:11]


def group(f):
    if f in NOVEL:
        return "new"
    if f in "ABCD":
        return "known"
    return f


def trials():
    records = {}
    for f in sorted(ROOT.glob("*.jsonl")):
        for r in map(json.loads, f.read_text().splitlines()):
            key = (r["arm"], r["id"])
            if key in records:
                # Retain the first write only. Different physical outcomes are an error.
                original = records[key]
                assert set(original) == set(r)
                assert all(
                    v == original[k]
                    for k, v in r.items()
                    if k not in ("elapsed", "ms", "job")
                ), key
                continue
            assert r["arm"] in ARMS and r["id"] in range(504)
            assert 0 < r["ticks"] <= 220 and (r["ok"] or r["ticks"] == 220)
            records[key] = r
    return records


def tabulate(records, plan, partial=False):
    table = []
    for s in schedule():
        i = s["id"]
        if partial and any((a, i) not in records for a in ARMS):
            continue
        sub = {a: records[a, i] for a in ARMS}
        for key in ("initial", "state", "task"):
            assert len({r[key] for r in sub.values()}) == 1, (i, key)
        assert sub["smolvla"]["prefix"] == sub["v34"]["prefix"], i
        row = dict(s, group=group(s["fault"]))
        row.update({arm: int(r["ok"]) for arm, r in sub.items()})
        for arm, r in sub.items():
            plan_row = plan[arm][i] if arm in plan else {}
            extra = plan_row.get("steps", 0)
            row[arm + "_task_ticks"] = r["ticks"]
            row[arm + "_within_budget"] = int(r["ok"] and r["ticks"] + extra <= 220)
            settle = 15 * ({0: 0, 24: 1, 160: 4, 200: 5}[extra])
            row[arm + "_including_settle"] = int(
                r["ok"] and r["ticks"] + extra + settle <= 220
            )
        row["v34_active"] = int(sub["v34"]["label"] != "factory")
        for arm in plan:
            r = plan[arm][i]
            assert r["id"] == i
            row[arm + "_active"] = int(bool(r["rule"]))
            row[arm + "_steps"] = r["steps"]
            row[arm + "_calls"] = len(r["queries"])
            row[arm + "_stage"] = r["stage"]
            row[arm + "_kind"] = r["rule"]["kind"] if r["rule"] else "none"
            row[arm + "_changed"] = int(bool(sub[arm]["events"]))
            row[arm + "_source"] = r["from_id"]
        table.append(row)
    return table


def totals(data):
    return dict(n=len(data), **{m: sum(r[m] for r in data) for m in ARMS})


def comparisons(data):
    out = {}
    for method in ARMS[:-1]:
        diff = [r["full"] - r[method] for r in data]
        # Each cell contains all 7 repeats for the same task and perturbation.
        bycell = defaultdict(list)
        for r, d in zip(data, diff):
            bycell[r["case"], r["fault"]].append(d)
        cells = np.array([np.mean(x) for x in bycell.values()])
        sims = np.random.default_rng(3507).choice(cells, (10000, len(cells))).mean(1)
        out[method] = dict(
            wins=diff.count(1),
            losses=diff.count(-1),
            pp=100 * float(np.mean(diff)),
            interval_pp=(100 * np.percentile(sims, [2.5, 97.5])).tolist(),
        )
    return out


def routing(data, arm="full"):
    return dict(
        active=sum(r[arm + "_active"] for r in data),
        reused=sum(r[arm + "_stage"] == "reuse" for r in data),
        verified_new=sum(r[arm + "_stage"] == "discovery" for r in data),
        changed=sum(r[arm + "_changed"] for r in data),
        asked=sum(r[arm + "_calls"] > 0 for r in data),
        prompts=sum(r[arm + "_calls"] for r in data),
        steps=sum(r[arm + "_steps"] for r in data),
        kinds=dict(Counter(r[arm + "_kind"] for r in data)),
    )


def aggregate(data, plan):
    assert len(data) == 504
    bygroup = {}
    for name in ("healthy", "known", "new", "switch"):
        sub = [r for r in data if r["group"] == name]
        bygroup[name] = dict(
            scores=totals(sub),
            routing=routing(sub),
            v34_active=sum(r["v34_active"] for r in sub),
            paired=comparisons(sub),
        )
    cycles = []
    for c in range(7):
        sub = [r for r in data if r["cycle"] == c]
        cycles.append(
            dict(
                scores=totals(sub),
                full=routing(sub),
                no_memory=routing(sub, "no_memory"),
                no_lm=routing(sub, "no_lm"),
            )
        )
    repeat = [r for r in data if r["id"] >= 12 and r["group"] != "healthy"]
    reuse = [r for r in data if r["full_stage"] == "reuse"]
    diff = [
        r
        for r in data
        if plan["no_lm"][r["id"]]["rule"] != plan["full"][r["id"]]["rule"]
    ]
    budget = {
        arm: dict(
            within_220=sum(r[arm + "_within_budget"] for r in data),
            including_settle=sum(r[arm + "_including_settle"] for r in data),
            mean_ticks=float(
                np.mean(
                    [r[arm + "_task_ticks"] + r.get(arm + "_steps", 0) for r in data]
                )
            ),
        )
        for arm in ARMS
    }
    return dict(
        overall=totals(data),
        budget=budget,
        paired=comparisons(data),
        groups=bygroup,
        faults={f: totals([r for r in data if r["fault"] == f]) for f in FAULTS},
        tasks=[totals([r for r in data if r["case"] == i]) for i in range(6)],
        cycles=cycles,
        routing={a: routing(data, a) for a in plan},
        repeats=dict(n=len(repeat), asked=routing(repeat)["asked"]),
        reuse=dict(
            scores=totals(reuse),
            other_task=sum(data[r["full_source"]]["case"] != r["case"] for r in reuse),
            other_fault=sum(
                data[r["full_source"]]["fault"] != r["fault"] for r in reuse
            ),
        ),
        different_from_no_lm=totals(diff),
    )


def main():
    plan = read("plan")
    records = trials()
    table = tabulate(records, plan)
    summary = aggregate(table, plan)
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (ROOT / "scores.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(table)
    print(summary["overall"], summary["paired"])


if __name__ == "__main__":
    main()
