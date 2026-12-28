"""Scores with paired bootstrap samples.

All scores of one test part use the same bootstrap samples of patients. Thus the difference between
two training sets, or two models, has a correct (paired) interval.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

METRICS = {"c_index": True, "auc": True, "brier": False}  # True = higher is better
CHUNK = 256  # events in one step; keeps the memory small


def weighted_log_loss(risk, y, w) -> float:
    p = np.clip(risk, 1e-4, 1 - 1e-4)
    return float(-(w * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum() / w.sum())


def bootstrap_counts(n: int, samples: int, seed) -> np.ndarray:
    """How many times each patient is in each bootstrap sample (samples x patients)."""
    return np.random.default_rng(seed).multinomial(n, np.ones(n) / n, samples).astype(np.float32)


def model_sets(n_models: int, max_size: int | None = None, limit: int = 5000) -> np.ndarray:
    """All sets of models, as a 0/1 matrix (sets x models)."""
    sizes = range(1, min(max_size or n_models, n_models) + 1)
    sets = []
    for size in sizes:
        for members in combinations(range(n_models), size):
            sets.append(members)
            if len(sets) > limit:
                raise ValueError(f"More than {limit} model sets. Give a smaller max_set_size.")
    mask = np.zeros((len(sets), n_models), bool)
    for row, members in enumerate(sets):
        mask[row, list(members)] = True
    return mask


def _wins(first, second):
    """1 if first is larger, 0.5 if equal, for all pairs."""
    a, b = first[:, None], second[None]
    return ((a > b) + 0.5 * (a == b)).astype(np.float32)


class Scorer:
    """Scores of one test part.

    time, event: follow-up, stopped at the horizon. y, w: label and weight at the horizon.
    counts: bootstrap samples for these patients. group: only pairs in the same group count.
    """

    def __init__(self, time, event, y, w, counts=None, group=None):
        self.time, self.event, self.y, self.w = time, event, y, w
        self.group = np.zeros(len(time)) if group is None else np.unique(group, return_inverse=True)[1]
        self.counts = np.zeros((0, len(time)), np.float32) if counts is None else counts
        self.cases = np.flatnonzero(event == 1)
        self.positive = np.flatnonzero((w > 0) & (y == 1))
        self.negative = np.flatnonzero((w > 0) & (y == 0))
        self.pairs = 0
        self.boot_pairs = np.zeros(len(self.counts))
        for rows, valid in self._chunks():
            self.pairs += int(valid.sum())
            self.boot_pairs += self._boot(rows, valid.astype(np.float32))
        self.boot_w = self.counts * w.astype(np.float32)

    def _chunks(self):
        """Pairs that can be compared: the first patient has an event, the second is event-free then."""
        for start in range(0, len(self.cases), CHUNK):
            rows = self.cases[start : start + CHUNK]
            t = self.time[rows][:, None]
            valid = (t < self.time[None]) | ((t == self.time[None]) & (self.event[None] == 0))
            yield rows, valid & (self.group[rows][:, None] == self.group[None])

    def _boot(self, rows, matrix):
        return np.einsum("ij,ij->i", self.counts[:, rows] @ matrix, self.counts, dtype=float)

    @staticmethod
    def _divide(a, b):
        with np.errstate(all="ignore"):
            return np.where(np.asarray(b) > 0, np.divide(a, b), np.nan)

    def c_index(self, risk):
        """Harrell C-index. Gives the value and the bootstrap values."""
        total, boot = 0.0, np.zeros(len(self.counts))
        for rows, valid in self._chunks():
            wins = _wins(risk[rows], risk) * valid
            total += wins.sum(dtype=float)
            boot += self._boot(rows, wins)
        return float(self._divide(total, self.pairs)), self._divide(boot, self.boot_pairs)

    def auc(self, risk):
        """AUC at the horizon, with weights for unknown labels."""
        p, n = self.positive, self.negative
        wins = _wins(risk[p], risk[n])
        value = self._divide(self.w[p] @ wins @ self.w[n], self.w[p].sum() * self.w[n].sum())
        a, b = self.boot_w[:, p], self.boot_w[:, n]
        top = np.einsum("ij,ij->i", a @ wins, b, dtype=float)
        return float(value), self._divide(top, a.sum(1, dtype=float) * b.sum(1, dtype=float))

    def brier(self, risk):
        """Brier score at the horizon (mean squared error of the risk), with weights."""
        error = (self.y - risk) ** 2
        value = self._divide((self.w * error).sum(), self.w.sum())
        return float(value), self._divide(self.boot_w @ error, self.boot_w.sum(1, dtype=float))

    def c_index_of_sets(self, risks, sets, mean_boot: bool = True):
        """C-index of the mean risk of each model set, and the bootstrap values of their mean.

        risks: patients x models. Uses 32-bit numbers, so almost equal risks count as equal.
        """
        blend = (risks @ (sets / sets.sum(1, keepdims=True)).T).astype(np.float32)
        total = np.zeros(len(sets), np.int64)
        boot = np.zeros(len(self.counts))
        for g in np.unique(self.group):
            # Sort by time, events first. Then the pairs of an event are all patients after a point.
            order = np.flatnonzero(self.group == g)
            order = order[np.lexsort((1 - self.event[order], self.time[order]))]
            time, event, ranked = self.time[order], self.event[order], blend[order]
            cases = np.flatnonzero(event == 1)
            if len(cases) == 0:
                continue
            first = np.searchsorted(time[cases], time[cases], side="right")
            starts = cases[first - 1] + 1  # after the last event at the same time
            for block in range(0, len(cases), CHUNK):
                part = slice(block, block + CHUNK)
                share = np.zeros((len(cases[part]), len(self.time)), np.float32)
                for i, (case, start) in enumerate(zip(cases[part], starts[part], strict=True)):
                    # 2 = correct order, 1 = equal risk, 0 = wrong order
                    points = (ranked[case] > ranked[start:]).view(np.uint8)
                    points += (ranked[case] >= ranked[start:]).view(np.uint8)
                    for k in range(0, len(points), 127):  # 127 x 2 still fits in 8 bits
                        total += np.add.reduce(points[k : k + 127], axis=0, dtype=np.uint8)
                    if mean_boot:
                        share[i, order[start:]] = points.sum(1, dtype=np.int64) / (2 * len(sets))
                if mean_boot:
                    boot += self._boot(order[cases[part]], share)
        return self._divide(total / 2, self.pairs), self._divide(boot, self.boot_pairs)
