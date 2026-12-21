"""Use a nominal impulse response to infer missing terms in the commanded x axis."""

import hashlib
import itertools
import json

import numpy as np

from .identify import ROOT

BASE = ("x", "y", "z", "prev_x", "prev_y", "prev_z")
TERMS = (
    BASE
    + tuple(f"abs({k})" for k in BASE)
    + tuple(f"{k}*{v}" for k, v in itertools.combinations_with_replacement(BASE, 2))
    + tuple(f"prev_{k}-{k}" for k in "xyz")
)


def feature(term, d):
    if term in BASE:
        return d[term]
    if term.startswith("abs("):
        return abs(d[term[4:-1]])
    if "*" in term:
        a, b = term.split("*")
        return d[a] * d[b]
    a, b = term.split("-")
    return d[a] - d[b]


def lag(x):
    return np.stack([np.r_[np.zeros(j), x][: len(x)] for j in range(6)], 1)


def measurements(rows):
    series = {}
    for r in rows:
        series.setdefault((r["key"], r["sample"]), []).append(r)

    def xy(g):
        return np.array([r["command"] + r["last"] for r in g]), np.array(
            [r["after"][0] - r["pos"][0] for r in g]
        )

    x, y = xy(series["factory", 0])
    fir = np.linalg.lstsq(lag(x[:, 0]), y, rcond=None)[0]
    out = {}
    for k, g in series.items():
        X, y = xy(g)
        d = dict(zip(BASE, X.T))
        features = np.stack([lag(feature(term, d)) @ fir for term in TERMS], 1)
        out[k] = (features * 1000, (y - lag(d["x"]) @ fir) * 1000)
    return out, fir


def evidence(X, y):
    # Use the first 64 transitions for proposal and fitting. Hide the rest.
    corr = np.array([np.corrcoef(col, y)[0, 1] for col in X.T])
    ranked = np.argsort(-abs(corr))[:12]
    return dict(
        residual_rms_mm=round(float(np.mean(y**2) ** 0.5), 4),
        correlations={TERMS[j]: round(float(corr[j]), 3) for j in ranked},
        sample_rows=[
            [round(float(f), 3) for f in row]
            for row in np.column_stack((X[:12, :6], y[:12]))
        ],
    )


def packets():
    data, _ = measurements(json.loads((ROOT / "probes.json").read_text()))
    messages = {}
    for i, key in enumerate("ABCD"):
        X, y = data[key, 0]
        e = evidence(X[:64], y[:64])
        messages[str(i)] = [
            dict(
                role="system",
                content="""You diagnose a robot servo. Propose a sparse symbolic formula for the missing additive correction to the x command. Coefficients will be fitted automatically. Only return a JSON list of 1 to 3 strings. Valid symbols: x,y,z (current commands), prev_x,prev_y,prev_z (previous commands). Each term is a symbol, abs(symbol), symbol*symbol or prev_x-x (also valid for y,z). No numbers, explanations or other syntax.""",
            ),
            dict(
                role="user",
                content="""We estimated nominal motor dynamics from free motion. The measured residual is actual minus predicted x displacement. Columns were filtered with that nominal impulse response before correlating with the residual. Prefer strong positive OR negative absolute correlation. Choose independent terms. If a difference explains opposite present/previous correlations use one difference term. A single term often suffices. Last column in the sample rows is residual, first six are filtered x,y,z,prev_x,prev_y,prev_z. """
                + json.dumps(e),
            ),
        ]
    return messages


if __name__ == "__main__":
    (ROOT / "messages.json").write_text(json.dumps(packets(), indent=1))


def fit(X, y, allowed):
    # All subsets through size three, complexity penalty in millimetres.
    best = None
    for n in range(4):
        for ix in itertools.combinations(allowed, n):
            A = X[:, ix]
            w = np.linalg.lstsq(A[:64], y[:64], rcond=None)[0]
            if np.any(abs(w) > 1.4):
                continue
            rms = float(np.mean((y[64:] - A[64:] @ w) ** 2) ** 0.5)
            score = rms + 0.035 * n
            if best is None or score < best[0]:
                best = (score, ix, w, rms)
    score, ix, w, rms = best
    return {TERMS[j]: float(v) for j, v in zip(ix, w)}, rms


def parse(raw):
    try:
        terms = json.loads(raw)
        if not isinstance(terms, list) or not 1 <= len(terms) <= 3:
            return []
        return sorted({TERMS.index(s.replace(" ", "")) for s in terms})
    except (AttributeError, ValueError):
        return []


def solve(use_models=False):
    data, fir = measurements(json.loads((ROOT / "probes.json").read_text()))
    models = {}
    if use_models:
        f = ROOT / "messages.json"
        assert json.loads(f.read_text()) == packets()
        for name in ("qwen4", "qwen27"):
            record = json.loads((ROOT / (name + ".json")).read_text())
            assert record["sha256"] == hashlib.sha256(f.read_bytes()).hexdigest()
            models[name] = record["answers"]
    library = {}
    for i, k in enumerate("ABCD"):
        X, y = data[k, 0]
        x, t = data[k, 1]
        best = {}
        choices = {"none": [], "linear": [0, 1, 2], "search": list(range(len(TERMS)))}
        for name, replies in models.items():
            choices[name] = parse(replies[str(i)]["raw"])
        for name, allowed in choices.items():
            rule, rms = fit(X, y, allowed)
            v = np.array([rule.get(term, 0.0) for term in TERMS])
            best[name] = dict(
                rule=rule,
                validation=rms,
                heldout=float(np.mean((t - np.sum(x * v, axis=1)) ** 2) ** 0.5),
            )
        library[k] = best
    file = "fits.json" if use_models else "search.json"
    (ROOT / file).write_text(
        json.dumps(dict(fir=fir.tolist(), library=library), indent=2)
    )
    return library


def adjust(u, last, rule):
    # Invert the fitted transfer along x on a bounded grid.
    if not rule:
        return u.copy()
    grid = np.linspace(-1, 1, 401)
    d = dict(zip(BASE, (*u[:3], *last[:3])))
    d["x"] = grid
    pred = grid + sum(v * feature(k, d) for k, v in rule.items())
    j = np.argmin((pred - u[0]) ** 2 + 0.001 * (grid - u[0]) ** 2)
    v = u.copy()
    v[0] = grid[j]
    return v
