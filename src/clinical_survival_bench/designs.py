"""Designs: which patients train, which patients test, and which training sets are compared.

A design is a list of tasks (train on these rows, test on those rows) and a list of comparisons.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .data import SurvivalData

COMBINED = "combined"
SAME_SIZE = "combined, same size"
OTHERS = "others only"


@dataclass(frozen=True)
class Task:
    """Train on `train` and test on `test` (row numbers). All test rows are from one cohort.

    group separates parts of a design that are not compared, for example two sample sizes.
    arm is the name of the training set. split is the number of the repeat.
    """

    group: str
    test_cohort: str
    arm: str
    split: int
    train: np.ndarray
    test: np.ndarray


@dataclass(frozen=True)
class Comparison:
    """`arm` minus `minus`. in_rule: this comparison is part of the main answer."""

    group: str
    test_cohort: str
    arm: str
    minus: str
    in_rule: bool = True


@dataclass
class Design:
    name: str
    question: str
    tasks: list[Task]
    comparisons: list[Comparison]

    def check(self, data: SurvivalData) -> None:
        """Stop if a patient is in the training and the test part of one task."""
        arms = set()
        for t in self.tasks:
            where = f"{self.name}, test {t.test_cohort}, arm {t.arm}, split {t.split}"
            if len(t.train) == 0 or len(t.test) == 0:
                raise ValueError(f"{where}: empty training or test part")
            if np.intersect1d(t.train, t.test).size:
                raise ValueError(f"{where}: some patients are in training and test")
            if len(np.unique(t.train)) < len(t.train) or len(np.unique(t.test)) < len(t.test):
                raise ValueError(f"{where}: some patients are repeated")
            if set(data.cohort[t.test]) != {t.test_cohort}:
                raise ValueError(f"{where}: the test part must hold only patients of this cohort")
            key = (t.group, t.test_cohort, t.arm)
            if (*key, t.split) in arms:
                raise ValueError(f"{where}: this task is in the design two times")
            arms |= {key, (*key, t.split)}
        for c in self.comparisons:
            for arm in (c.arm, c.minus):
                if (c.group, c.test_cohort, arm) not in arms:
                    raise ValueError(f"A comparison uses an arm that has no task: {c}")


def _need(data: SurvivalData, n: int) -> None:
    if len(data.cohorts) < n:
        raise ValueError(f"This design needs {n} or more cohorts, but the data has {data.cohorts}")


def cross_cohort(data: SurvivalData, same_size_repeats: int = 0, seed: int = 0) -> Design:
    """Test on a cohort that no model has seen. Each cohort is the test cohort one time.

    Arms: each other cohort alone, and all other cohorts combined. The rule: combined must be better
    than EACH single cohort.

    same_size_repeats
        If above 0, also train on this number of random combined sets that have the size of the
        largest single cohort. This separates "more patients" from "more variety".
    """
    _need(data, 3)
    rng = np.random.default_rng(seed)
    tasks, comparisons = [], []
    for test in data.cohorts:
        sources = [c for c in data.cohorts if c != test]
        target = data.rows(test)
        for s in sources:
            tasks.append(Task("", test, s, 0, data.rows(s), target))
            comparisons.append(Comparison("", test, COMBINED, s))
        both = np.flatnonzero(data.cohort != test)
        tasks.append(Task("", test, COMBINED, 0, both, target))
        if same_size_repeats:
            parts = [data.rows(s) for s in sources]
            sizes = _balanced_sizes([len(p) for p in parts], max(map(len, parts)))
            for i in range(same_size_repeats):
                picks = [rng.choice(p, n, replace=False) for p, n in zip(parts, sizes, strict=True)]
                rows = np.sort(np.concatenate(picks))
                tasks.append(Task("", test, SAME_SIZE, i, rows, target))
            comparisons.append(Comparison("", test, COMBINED, SAME_SIZE, in_rule=False))
            comparisons += [Comparison("", test, SAME_SIZE, s, in_rule=False) for s in sources]
    question = "Is a model that learns from combined cohorts better than from each single cohort?"
    return Design("cross_cohort", question, tasks, comparisons)


def _balanced_sizes(available: Sequence[int], total: int) -> list[int]:
    """Divide `total` as equally as possible. A small cohort gives all its patients."""
    sizes = [0] * len(available)
    for place, i in enumerate(np.argsort(available, kind="stable")):
        sizes[i] = min(available[i], (total - sum(sizes)) // (len(available) - place))
    return sizes


def stratified(folds: int, seed: int, strata):
    """Stratified folds. A group with fewer patients than folds is normal here, so no warning."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class", category=UserWarning)
        yield from StratifiedKFold(folds, shuffle=True, random_state=seed).split(strata, strata)


def _folds(data: SurvivalData, horizon: float, folds: int, seeds: Sequence[int]):
    y, w = data.labels(horizon)
    status = (y + 2 * (w == 0)).astype(int).astype(str)
    strata = data.cohort + status.astype(object)
    for seed in seeds:
        yield from stratified(folds, seed, strata)


def split(
    data: SurvivalData,
    horizon: float,
    folds: int = 5,
    seeds: Sequence[int] = (11, 12),
    combine: bool = True,
) -> Design:
    """Divide each cohort into a training and a test part (5 folds = 80:20), for each seed.

    Arms: the training part of the same cohort ("own"), and the training parts of all cohorts
    ("combined"). With combine=False there is only "own". Use this to compare models.
    """
    _need(data, 2 if combine else 1)
    tasks, comparisons = [], []
    for i, (train, test) in enumerate(_folds(data, horizon, folds, seeds)):
        for c in data.cohorts:
            target = test[data.cohort[test] == c]
            tasks.append(Task("", c, "own", i, train[data.cohort[train] == c], target))
            if combine:
                tasks.append(Task("", c, COMBINED, i, train, target))
    if combine:
        comparisons = [Comparison("", c, COMBINED, "own") for c in data.cohorts]
        question = "Does a model for one cohort become better if other cohorts are added?"
    else:
        question = "Which model is best inside each cohort?"
    return Design("split", question, tasks, comparisons)


def learning_curve(
    data: SurvivalData,
    horizon: float,
    sizes: Sequence[int] = (100, 200, 400),
    folds: int = 5,
    seeds: Sequence[int] = (11, 12),
    include_others: bool = False,
) -> Design:
    """Change the number of own patients. When do other cohorts help?

    Arms for each size n: n patients of the same cohort ("own"), and the same n patients plus all
    patients of the other cohorts ("combined"). A larger set includes the smaller one. A size is
    not used for a cohort that has too few training patients.

    include_others
        Also train on the other cohorts with no own patient ("others only"). It shows if the own
        patients add something to the combined data. This comparison is not part of the rule.
    """
    _need(data, 2)
    tasks, used = [], {}
    for i, (train, test) in enumerate(_folds(data, horizon, folds, seeds)):
        for c in data.cohorts:
            target = test[data.cohort[test] == c]
            others = np.flatnonzero(data.cohort != c)
            order = np.random.default_rng([i, data.cohorts.index(c)]).permutation(
                train[data.cohort[train] == c]
            )
            for n in sorted(sizes):
                if n > len(order):
                    continue
                own = np.sort(order[:n])
                group = f"n = {n}"
                tasks.append(Task(group, c, "own", i, own, target))
                tasks.append(Task(group, c, COMBINED, i, np.sort(np.concatenate([own, others])), target))
                if include_others:
                    tasks.append(Task(group, c, OTHERS, i, others, target))
                used[group, c] = None
    if not tasks:
        raise ValueError("All sizes are larger than the training part of each cohort")
    comparisons = [Comparison(g, c, COMBINED, "own") for g, c in used]
    if include_others:
        comparisons += [Comparison(g, c, COMBINED, OTHERS, in_rule=False) for g, c in used]
    question = "At which number of own patients do other cohorts help?"
    return Design("learning_curve", question, tasks, comparisons)
