"""Discover nonlinear primitives on the training split. Validate on independent motions."""

import hashlib
import json
import sys

import numpy as np

from .language import compile_term, proposals, sequence
from .learn import (
    BASE,
    BASE_RULES,
    FIR,
    ROOT,
    TERMS,
    feature,
    lag,
    matrix,
    rms,
    split,
    unpack,
)


def predict(rule, d):
    y = np.zeros_like(d["x"])
    if rule:
        for name, w in rule["terms"].items():
            y += w * feature(name, d)
        if "expr" in rule:
            y += rule["w"] * sequence(rule["expr"], d, rule["k"])
    return lag(y) @ FIR


def error(rule, block):
    d, y = unpack(block)
    return rms(y - predict(rule, d))


def fit_expr(a, b, candidates, source, incumbent):
    X, y = matrix(a)
    V, z = matrix(b)
    da, _ = unpack(a)
    db, _ = unpack(b)
    best = incumbent
    for term in candidates:
        _, names = compile_term(term)
        for k in (
            [0.08, 0.12, 0.15, 0.18, 0.20, 0.22, 0.24, 0.28, 0.32, 0.4]
            if "k" in names
            else [0.0]
        ):
            train = lag(sequence(term, da, k)) @ FIR
            val = lag(sequence(term, db, k)) @ FIR
            # The new expression can stand alone or be combined with any one old term.
            den = train @ train
            if den < 0.05:
                continue
            a1 = train @ y / den
            others = X - train[:, None] * (train @ X / den)
            w = (others.T @ y) / (np.sum(others**2, axis=0) + 1.0e-7)
            ww = np.r_[a1 - w * (train @ X) / den, a1]
            w = np.r_[w, 0.0]
            pred = val[:, None] * ww + np.column_stack((V, np.zeros(len(z)))) * w
            loss = np.sqrt(np.mean((z[:, None] - pred) ** 2, axis=0))
            score = loss + 0.035 * np.r_[np.full(len(TERMS), 2), 1] + 0.015
            score[(abs(w) > 1.4) | (abs(ww) > 1.4)] = np.inf
            j = int(score.argmin())
            if score[j] < best["score"]:
                rule = dict(
                    kind=source,
                    terms={TERMS[j]: float(w[j])} if j < len(TERMS) else {},
                    expr=term,
                    k=k,
                    w=float(ww[j]),
                )
                best = dict(rule=rule, val=float(loss[j]), score=float(score[j]))
    return best


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def solve(size):
    suffix = "" if size == "4" else "27"
    raw = read("qwen" + size + suffix)
    source = ROOT / ("messages" + suffix + ".json")
    assert hashlib.sha256(source.read_bytes()).hexdigest() == raw["sha256"]
    messages = read("messages" + suffix)
    assert set(messages) == set(raw["answers"])
    pre = read("preflight")
    probes = np.load(ROOT / "probes.npz")["probes"]
    fit = {} if size == "4" else read("fits4")
    retry = {}
    for key, ans in raw["answers"].items():
        _, a, b, _ = split(probes[int(key)])
        inc = pre[key]["fit"] if size == "4" else fit[key]
        terms = proposals(ans["raw"])
        result = fit_expr(a, b, terms, "qwen" + size, inc)
        fit[key] = result
        if size == "4" and result["val"] > 0.30:
            retry[key] = messages[key] + [
                dict(role="assistant", content=ans["raw"][:340]),
                dict(
                    role="user",
                    content="That proposal left high validation error. Suggest up to three alternative expressions. Find the strongest input in the binned means and check its shape. Try magnitude thresholds, clipping or memory if supported. Numeric literals other than 0 and 1 are INVALID, use k for thresholds. Output JSON list only.",
                ),
            ]
    (ROOT / f"fits{size}.json").write_text(json.dumps(fit))
    if size == "4":
        (ROOT / "messages27.json").write_text(json.dumps(retry))
    print("solved", len(fit), "escalations", len(retry))


class Controller:
    def __init__(self, rule):
        self.rule = rule
        self.state = 0.0
        self.last = np.zeros(3)
        self.events = []

    def action(self, u, trace):
        if self.rule and len(trace) >= 48 and len(trace) % 24 == 0:
            block = np.array(trace[-30:])[:, :4]
            d, y = unpack(block)
            current = rms((predict(self.rule, d) - y)[6:])
            if current > 1.0:
                alternatives = [None] + BASE_RULES
                errs = [rms((predict(r, d) - y)[6:]) for r in alternatives]
                j = int(np.argmin(errs))
                if errs[j] < 0.43 * current and errs[j] < 0.65:
                    self.events.append([len(trace), j, current, errs[j]])
                    self.rule = alternatives[j]
                    self.state = 0.0
        v = u.copy()
        r = self.rule
        if r:
            grid = np.linspace(-1.0, 1.0, 401)
            d = dict(zip(BASE, (*u[:3], *self.last)))
            d["x"] = grid
            pred = grid + sum(w * feature(t, d) for t, w in r["terms"].items())
            if "expr" in r:
                fn, _ = compile_term(r["expr"])
                s = fn(dict(d, s=self.state, k=r["k"]))
                pred += r["w"] * s
            j = int(np.argmin((pred - u[0]) ** 2 + 0.001 * (grid - u[0]) ** 2))
            v[0] = grid[j]
            if "expr" in r:
                self.state = float(s if np.ndim(s) == 0 else s[j])
        self.last = v[:3].copy()
        return v


if __name__ == "__main__":
    solve(sys.argv[1])
