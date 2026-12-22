"""Fit the V34 language and build anonymous evidence packets for syntax expansion."""

import json
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from v34.discover import BASE, TERMS, feature, lag

from .world import ROOT

old = json.loads(Path("results/v34/fits.json").read_text())
FIR = np.array(old["fir"]) * 1000
BASE_RULES = [
    dict(kind="v34", terms=v["search"]["rule"]) for v in old["library"].values()
]


def split(data):
    return np.split(data, [24, 88, 120])


def unpack(block):
    x = block[:, :3]
    d = dict(zip(BASE, np.column_stack((x, np.vstack((np.zeros(3), x[:-1])))).T))
    return d, block[:, 3] - lag(x[:, 0]) @ FIR


def matrix(block):
    d, y = unpack(block)
    return np.stack([lag(feature(t, d)) @ FIR for t in TERMS], 1), y


def rms(y):
    return float(np.sqrt(np.mean(y * y)))


@lru_cache(None)
def groups(n):
    return np.array(list(combinations(range(len(TERMS)), n)))


def search(a, b):
    # Solve the small normal equations in batches. A tiny ridge stabilizes dependent columns.
    X, y = matrix(a)
    V, z = matrix(b)
    H = X.T @ X + 1.0e-7 * np.eye(X.shape[1])
    xy = X.T @ y
    best = dict(score=rms(z), val=rms(z), rule=None)
    for n in range(1, 4):
        g = groups(n)
        w = np.linalg.solve(H[g[:, :, None], g[:, None, :]], xy[g][..., None])[..., 0]
        loss = np.sqrt(
            np.mean((z[:, None] - np.einsum("ijk,jk->ij", V[:, g], w)) ** 2, 0)
        )
        loss[np.max(np.abs(w), 1) > 1.4] = np.inf
        j = loss.argmin()
        score = float(loss[j] + 0.035 * n)
        if score < best["score"]:
            rule = dict(
                kind="search", terms={TERMS[k]: float(v) for k, v in zip(g[j], w[j])}
            )
            best = dict(score=score, val=float(loss[j]), rule=rule)
    return best


def initial(screen):
    X, y = matrix(screen)
    if rms(y) <= 0.39:
        return "healthy", None
    scores = [
        rms(y - X @ np.array([r["terms"].get(t, 0.0) for t in TERMS]))
        for r in BASE_RULES
    ]
    j = int(np.argmin(scores))
    if scores[j] < min(0.30, 0.55 * rms(y)):
        return "known", BASE_RULES[j]
    return "probe", None


def prompt(block, fit):
    d, y = unpack(block)
    # Regularized inverse of the healthy response for a readable approximate command residual.
    T = np.array([np.convolve(col, FIR)[: len(y)] for col in np.eye(len(y))]).T
    est = np.linalg.solve(T.T @ T + 1.2 * np.eye(len(y)), T.T @ y)

    def bins(x):
        out = []
        for lo in np.arange(-0.7, 0.7, 0.1):
            mask = (x >= lo) & (x < lo + 0.1)
            if mask.sum() > 0:
                out.append(
                    [
                        round(float(np.mean(x[mask])), 2),
                        round(float(np.mean(est[mask])), 2),
                    ]
                )
        return out

    packet = dict(
        conditional_means={k: bins(d[k]) for k in "xyz"},
        ordered=np.round(np.column_stack((block[:30, :3], est[:30])), 2).tolist(),
        approximation=fit["rule"]["terms"] if fit["rule"] else {},
    )
    return [
        dict(
            role="system",
            content="""You propose new mathematical features for a robot actuator from measured trajectories. Return only a JSON list of 1-3 short formula strings, each an alternative nonlinear feature. Each feature may be combined with a linear or quadratic term by the fitter. Allowed symbols x,y,z,prev_x,prev_y,prev_z, k (threshold fitted from data), s (last output of THIS feature, initialized to zero), 0 and 1. Operators + - * and functions abs(a), sign(a), max(a,b), min(a,b), clip(a,lo,hi), gt(a,b), lt(a,b), where(condition,a,b). gt and lt return 0 or 1. No other syntax. Coefficients and polarity are fitted separately. Propose nonlinear structures beyond simple polynomials. Include a recurrent feature using s if signs or values persist over time.""",
        ),
        dict(
            role="user",
            content="""Predict the missing additive x command. Each conditional mean is [command, deconvolved residual]. Ordered examples are [x,y,z,noisy residual]. The simple polynomial approximation is insufficient. Which shapes explain the data? """
            + json.dumps(packet, separators=(",", ":")),
        ),
    ]


def prepare():
    probes = np.load(ROOT / "probes.npz")["probes"]
    assert len(probes) == 504
    mats = {}
    messages = {}
    for i, p in enumerate(probes):
        screen, a, b, _ = split(p)
        stage, rule = initial(screen)
        row = dict(stage=stage, rule=rule)
        if stage == "probe":
            fit = search(a, b)
            row["fit"] = fit
            if fit["val"] > 0.30:
                messages[str(i)] = prompt(a, fit)
        mats[str(i)] = row
    (ROOT / "preflight.json").write_text(json.dumps(mats))
    (ROOT / "messages.json").write_text(json.dumps(messages))
    print("packets", len(messages))


if __name__ == "__main__":
    prepare()
