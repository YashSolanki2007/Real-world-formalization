"""Post hoc sensitivity to requiring a relative improvement over no correction.

Each possible branch was physically simulated in LIBERO. No new policy rollouts.
"""

import csv

from .archive import ROOT, rows


def sweep(data):
    saved = {r["tag"]: r for r in data}
    for cohort in ("transfer", "check"):
        for model in ("smolvla", "pi05"):
            pairs = [
                (r, saved[r["tag"].removesuffix("blind") + "none"])
                for r in data
                if r["level"].startswith(cohort)
                and r["model"] == model
                and r["method"] == "blind"
            ]
            for threshold in (0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
                record = {"set": cohort, "model": model, "threshold": threshold}
                for name, keys in [
                    ("known", list("ABCD")),
                    ("healthy", ["factory"]),
                    ("novel", ["unseen"]),
                ]:
                    subset = [(r, base) for r, base in pairs if r["key"] in keys]
                    activations = success = gains = losses = 0
                    for r, base in subset:
                        s = r["scores"]
                        active = s[r["selected"]] < (1 - threshold) * s["factory"]
                        ok = (r if active else base)["ok"]
                        activations += active
                        success += ok
                        gains += ok and not base["ok"]
                        losses += base["ok"] and not ok
                    for suffix, v in [
                        ("n", len(subset)),
                        ("active", activations),
                        ("ok", success),
                        ("wins", gains),
                        ("losses", losses),
                    ]:
                        record[name + "_" + suffix] = v
                yield record


if __name__ == "__main__":
    table = list(sweep(list(rows())))
    with (ROOT / "gating.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(table[0]))
        out.writeheader()
        out.writerows(table)
