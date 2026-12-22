"""Exact replay with shared expression evaluation and vectorized scoring."""

import numpy as np

from .language import sequence
from .learn import BASE, BASE_RULES, FIR, TERMS, feature, rms


class Index:
    def __init__(self):
        self.keys = []
        self.ids = []
        self.matrix = np.zeros((0, len(TERMS)))
        self.conv = np.stack([np.convolve(x, FIR)[:24] for x in np.eye(24)], 1)
        for r in BASE_RULES:
            self.add(-1, r)

    def add(self, i, r):
        if "expr" in r:
            key = (r["expr"], r["k"])
            if key not in self.keys:
                self.keys.append(key)
                self.matrix = np.pad(self.matrix, ((0, 0), (0, 1)))
        row = np.zeros(self.matrix.shape[1])
        for t, w in r["terms"].items():
            row[TERMS.index(t)] = w
        if "expr" in r:
            row[len(TERMS) + self.keys.index(key)] = r["w"]
        self.matrix = np.vstack([self.matrix, row])
        self.ids.append(i)

    def select(self, screen):
        x = screen[:, :3]
        d = dict(zip(BASE, (*x.T, *np.vstack((np.zeros(3), x[:-1])).T)))
        y = screen[:, 3] - self.conv @ d["x"]
        baseline = rms(y)
        if baseline <= 0.39:
            return "healthy", None
        base = np.stack([feature(k, d) for k in TERMS])

        def scores(f, w):
            pred = (w @ f) @ self.conv.T
            return np.sqrt(np.mean((pred - y) ** 2, axis=1))

        val = scores(base, self.matrix[:4, : len(TERMS)])
        j = int(val.argmin())
        if val[j] < min(0.30, 0.55 * baseline):
            return "known", j
        if len(self.ids) > 4:
            if self.keys:
                base = np.vstack(
                    [base] + [sequence(term, d, k) for term, k in self.keys]
                )
            val = scores(base, self.matrix[4:])
            j = int(val.argmin())
            if val[j] < min(0.33, 0.5 * baseline):
                return "reuse", self.ids[4 + j]
        return "probe", None
