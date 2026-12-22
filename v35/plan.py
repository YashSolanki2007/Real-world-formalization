"""Causal routing. No fault labels, task success or future probes enter the decisions."""

import json
import sys
import time

import numpy as np

from .solver import error, read, split
from .verify import audit
from .world import ROOT


def replay(
    arm, probes, pre, messages, advanced, retries, simple_checks, advanced_checks
):
    bank = []
    results = []
    for i, p in enumerate(probes):
        key = str(i)
        screen, _, _, hold = split(p)
        item = pre[key]
        row = dict(
            id=i,
            stage=item["stage"],
            rule=item["rule"],
            steps=24,
            queries=[],
            from_id=None,
            bank=len(bank),
        )
        results.append(row)
        if item["stage"] != "probe":
            continue
        # Test only rules accepted in earlier environments. Screen on a fresh trajectory.
        if bank:
            candidate = min(bank, key=lambda t: error(t[1], screen))
            idx, r = candidate
            if error(r, screen) < min(0.33, 0.50 * error(None, screen)):
                row.update(stage="reuse", from_id=idx, rule=r)
                continue
        row.update(steps=160, stage="discovery")
        fit = item["fit"]
        if arm != "no_lm" and key in messages:
            row["queries"] = ["4"] + (["27"] if key in retries else [])
            fit = advanced[key]
        r = fit["rule"]
        if r:
            checks = advanced_checks if r != item["fit"]["rule"] else simple_checks
            validation = audit(p, r, checks[key])
            row.update(audit=validation, steps=200, candidate=r)
            if validation["accept"]:
                row["rule"] = r
                if arm != "no_memory":
                    bank.append((i, r))
        if not row["rule"]:
            row["stage"] = "abstain"
    return results


def build(only=False):
    probes = np.load(ROOT / "probes.npz")["probes"]
    pre = read("preflight")
    simple = read("verify_simple")
    args = (
        ({}, {}, {}, simple, {})
        if only
        else (
            read("messages"),
            read("fits27"),
            read("messages27"),
            simple,
            read("verify_advanced"),
        )
    )
    plan = {}
    for arm in ["no_lm"] if only else ["no_lm", "no_memory", "full"]:
        t = time.perf_counter()
        rows = replay(arm, probes, pre, *args)
        print(
            arm,
            round(time.perf_counter() - t, 2),
            "queries",
            sum(bool(r["queries"]) for r in rows),
            "bank",
            rows[-1]["bank"],
            "reuse",
            sum(r["stage"] == "reuse" for r in rows),
        )
        plan[arm] = rows
    if not only and (ROOT / "early.json").exists():
        assert read("early")["no_lm"] == plan["no_lm"]
    (ROOT / ("early.json" if only else "plan.json")).write_text(json.dumps(plan))


if __name__ == "__main__":
    build(len(sys.argv) > 1)
