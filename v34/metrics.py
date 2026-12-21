"""Reconstruct paired comparisons from unique simulations. No policy dependencies."""

import csv
import json
from collections import defaultdict

import numpy as np

from .archive import rows
from .identify import ROOT

MODELS = ["smolvla", "pi05"]
ARMS = ["none", "linear", "qwen4", "qwen27", "cascade", "search"]


def read(filename):
    return json.loads((ROOT / filename).read_text())


def paired(a, b):
    return dict(
        n=len(a),
        baseline=sum(a),
        success=sum(b),
        gains=sum(y and not x for x, y in zip(a, b)),
        losses=sum(x and not y for x, y in zip(a, b)),
    )


def choose(k, arm, bank):
    options = bank[k]
    if arm == "cascade":
        arm = "qwen4"
        if (
            options[arm]["validation"] > 0.5
            and options["qwen27"]["validation"] < options[arm]["validation"]
        ):
            arm = "qwen27"
    return options[arm]


def expand(data, bank):
    # Index by all factors that define a shared start, including perturbation family.
    groups = defaultdict(list)
    for r in data:
        groups[r["level"], r["case"], r["init"]].append(r)
    out = []
    for (level, case, i), group in sorted(groups.items()):
        assert len({r["numeric"] for r in group}) == 1, (level, case, i, "state")
        assert len({r["initial"] for r in group}) == 1, (level, case, i, "camera")
        for model in MODELS:
            sub = [r for r in group if r["model"] == model]
            row = {r["method"]: r for r in sub}
            assert len(row) == len(sub) > 0
            key = row.get("none", sub[0])["key"]
            if level == "ordinary":
                assert key == "ABCD"[(case + i - 1) % 4]
                for arm in ARMS:
                    opts = choose(key, arm, bank)
                    match = [
                        r for r in sub if r["key"] == key and r["rule"] == opts["rule"]
                    ]
                    assert len(match) == 1
                    row[arm] = match[0]
            entry = dict(model=model, level=level, case=case, init=i, key=key)
            entry.update({m: int(r["ok"]) for m, r in row.items()})
            if "blind" in row:
                entry["selected"] = row["blind"]["selected"]
            out.append(entry)
    return out


def compare(g, a, b):
    return paired([r[a] for r in g], [r[b] for r in g])


def report(records):
    fits = read("fits.json")["library"]
    table = expand(records, fits)
    summary = {"unique_runs": len(records)}
    for model in MODELS:
        for level, n in [
            ("ordinary", 51),
            ("contact", 18),
            ("transfer", 28),
            ("stress", 24),
            ("check0", 32),
            ("check1", 32),
        ]:
            count = sum(r["model"] == model and r["level"] == level for r in records)
            assert count == n, (model, level, count, n)
    for name in MODELS:
        data = [r for r in records if r["model"] == name]
        g = [r for r in table if r["model"] == name]

        def subset(*levels):
            return [r for r in g if r["level"] in levels]

        main = subset("ordinary")
        durations = np.array([d for r in data for d in r["chunk_seconds"][1:]]) * 1000
        res = dict(
            params=data[0]["params"],
            runs=len(data),
            chunk_ms=np.percentile(durations, [50, 95]).tolist(),
            peak_GB=max(r["peakGB"] for r in data),
        )
        res["primary"] = {m: compare(main, "none", m) for m in ["original", *ARMS]}
        res["by_fault"] = {
            k: compare([r for r in main if r["key"] == k], "none", "search")
            for k in "ABCD"
        }
        res["contact"] = compare(subset("contact"), "contact", "guard")
        res["stress"] = {
            m: compare([r for r in subset("stress") if m in r], "original", m)
            for m in ("delay", "dim", "compliance", "damping")
        }
        for stage, sel in [
            ("transfer", subset("transfer")),
            ("check", subset("check0", "check1")),
        ]:
            known = [r for r in sel if r["key"] in fits]
            res[stage] = dict(
                blind=compare(known, "none", "blind"),
                calibrated=compare(known, "none", "calibrated"),
                recognized=sum(r["selected"] == r["key"] for r in known),
                factory=compare(
                    [r for r in sel if r["key"] == "factory"], "none", "blind"
                ),
                false_activations=sum(
                    r["key"] == "factory" and r["selected"] != "factory" for r in sel
                ),
                unseen=compare(
                    [r for r in sel if r["key"] == "unseen"], "none", "blind"
                ),
            )
        summary[name] = res
    mem = read("memory.json")
    summary["memory"] = dict(
        n=len(mem),
        correct=sum(r["actual"] == r["selected"] for r in mem),
        rmse_mm={
            m: float(np.mean([r["rmse_mm"][m] for r in mem])) for m in mem[0]["rmse_mm"]
        },
    )
    summary["heldout_mm"] = {
        m: float(np.mean([choose(k, m, fits)["heldout"] for k in fits])) for m in ARMS
    }
    return summary, table


def main():
    summary, table = report(list(rows()))
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (ROOT / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in table for k in r))
        )
        writer.writeheader()
        writer.writerows(table)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
