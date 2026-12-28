"""The 12 built-in models, and the classes to add more.

Each model gives one number for each patient: the risk of an event by the horizon.
"""

from __future__ import annotations

import importlib.util
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import product

import numpy as np

from .censoring import cut_at


@dataclass(frozen=True)
class TrainingSet:
    """All that a model can use. `linear` and `plain` are the two feature matrices.

    y is the label at the horizon and w its weight. A weight of 0 means that the label is unknown.
    time and event are the full follow-up.
    """

    linear: np.ndarray
    plain: np.ndarray
    y: np.ndarray
    w: np.ndarray
    time: np.ndarray
    event: np.ndarray
    cohort: np.ndarray
    horizon: float

    def known(self) -> TrainingSet:
        """Only the patients with a known label."""
        k = self.w > 0
        names = ("linear", "plain", "y", "w", "time", "event", "cohort")
        return replace(self, **{n: getattr(self, n)[k] for n in names})


class Model:
    """Base class. A new model needs `name` and `predict_risk`."""

    name: str = "model"
    grid: Sequence[dict] = ({},)  # settings to try
    requires: tuple[str, ...] = ()  # import names of extra libraries
    version: int = 1  # increase it if the model changes, so that stored results are not used

    def predict_risk(self, train: TrainingSet, linear, plain, **settings) -> np.ndarray:
        """Learn from `train`. Give the risk for the patients in `linear` / `plain`."""
        raise NotImplementedError

    def missing_libraries(self) -> list[str]:
        return [r for r in self.requires if importlib.util.find_spec(r) is None]

    def __repr__(self):
        return f"<{type(self).__name__} {self.name}: {len(self.grid)} settings>"


def grid(**options) -> list[dict]:
    """All combinations of the options."""
    return [dict(zip(options, values, strict=True)) for values in product(*options.values())]


def _scaled(train, test):
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(train)
    return scaler.transform(train), scaler.transform(test)


class ClassifierModel(Model):
    """Use any scikit-learn style classifier that accepts sample_weight.

    factory
        A function that takes the settings and gives a new classifier.
    matrix
        "plain" (trees, networks) or "linear" (splines and 0/1 group columns).
    """

    def __init__(
        self,
        name: str,
        factory: Callable,
        grid: Sequence[dict] = ({},),
        matrix: str = "plain",
        scale: bool = False,
        requires: tuple[str, ...] = (),
    ):
        if matrix not in ("plain", "linear"):
            raise ValueError('matrix must be "plain" or "linear"')
        self.name, self.factory, self.grid = name, factory, list(grid)
        self.matrix, self.scale, self.requires = matrix, scale, requires

    def predict_risk(self, train, linear, plain, **settings):
        train = train.known()
        X, Z = (train.linear, linear) if self.matrix == "linear" else (train.plain, plain)
        if self.scale:
            X, Z = _scaled(X, Z)
        model = self.factory(**settings).fit(X, train.y.astype(int), sample_weight=train.w)
        return np.asarray(model.predict_proba(Z)[:, 1], float)


def _logistic(**settings):
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(solver="saga", max_iter=10_000, random_state=0, **settings)


def _extra_trees(**settings):
    from sklearn.ensemble import ExtraTreesClassifier

    return ExtraTreesClassifier(500, random_state=0, n_jobs=1, **settings)


def _xgboost(**settings):
    from xgboost import XGBClassifier

    return XGBClassifier(
        learning_rate=0.05, subsample=0.8, min_child_weight=5, n_jobs=1, random_state=0, **settings
    )


def _catboost(**settings):
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        learning_rate=0.05,
        verbose=0,
        thread_count=1,
        random_seed=0,
        allow_writing_files=False,
        **settings,
    )


def _lightgbm(**settings):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        learning_rate=0.05, min_child_samples=20, n_jobs=1, verbose=-1, random_state=0, **settings
    )


class SupportVectorMachine(Model):
    """Support vector machine. A logistic curve on cross-validated scores gives the risk."""

    name = "SVM"
    grid = grid(C=(0.03, 0.3, 3.0))

    def predict_risk(self, train, linear, plain, **settings):
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold
        from sklearn.svm import SVC

        train = train.known()
        X, Z = _scaled(train.plain, plain)
        y, w = train.y.astype(int), train.w

        def fit(rows):
            return SVC(gamma="scale", **settings).fit(X[rows], y[rows], sample_weight=w[rows])

        score = np.zeros(len(y))
        for a, b in StratifiedKFold(3, shuffle=True, random_state=0).split(X, y):
            score[b] = fit(a).decision_function(X[b])
        curve = LogisticRegression(C=1e4).fit(score[:, None], y, sample_weight=w)
        final = fit(np.arange(len(y))).decision_function(Z)
        return curve.predict_proba(final[:, None])[:, 1]


class NeuralNetwork(Model):
    """Mean of three small networks (one hidden layer, 16 units)."""

    name = "NeuralNet"
    grid = grid(alpha=(0.1, 3.0, 30.0))

    def predict_risk(self, train, linear, plain, **settings):
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.neural_network import MLPClassifier

        train = train.known()
        X, Z = _scaled(train.plain, plain)
        risks = []
        with warnings.catch_warnings():
            # The first study used the same limit of 500 steps, and had the same warnings.
            warnings.simplefilter("ignore", ConvergenceWarning)
            for seed in range(3):
                net = MLPClassifier((16,), solver="lbfgs", max_iter=500, random_state=seed, **settings)
                net.fit(X, train.y.astype(int), sample_weight=train.w)
                risks.append(net.predict_proba(Z)[:, 1])
        return np.mean(risks, 0)


class TabICL(Model):
    """TabICL v2, a pre-trained model for tables. The first use downloads its weights.

    TabICL accepts no patient weights. Thus patients are removed at random in proportion to their
    weight, inside each cohort, four times, and the mean is used. No patient is repeated, because
    repeated patients make the model too sure.
    """

    name = "TabICL"
    requires = ("tabicl",)
    checkpoint = "tabicl-classifier-v2-20260212.ckpt"

    def predict_risk(self, train, linear, plain, **settings):
        import torch
        from tabicl import TabICLClassifier

        torch.set_num_threads(1)
        train = train.known()
        keep = np.zeros(len(train.w))
        for c in dict.fromkeys(train.cohort):
            r = train.cohort == c
            keep[r] = train.w[r] / train.w[r].max()
        risks = []
        for seed in range(4):
            rows = np.random.default_rng(seed).random(len(keep)) < keep
            y = train.y[rows]
            if len(np.unique(y)) < 2:  # small training sets: nothing to learn from this sample
                risks.append(np.full(len(plain), y.mean()))
                continue
            model = TabICLClassifier(
                n_estimators=1, random_state=seed, device="cpu", checkpoint_version=self.checkpoint
            )
            model.fit(train.plain[rows], y.astype(int))
            risks.append(model.predict_proba(plain)[:, 1])
        return np.mean(risks, 0).astype(float)


def _cox_loss(columns, time, event, cohort, penalty):
    """Negative log partial likelihood for each patient (Efron, one baseline for each cohort)."""
    order = np.argsort(-time, kind="stable")
    parts = []
    for c in np.unique(cohort):
        rows = order[cohort[order] == c]
        z, t, e = columns[rows], time[rows], event[rows] == 1
        parts.append(
            (z, [(np.searchsorted(-t, -u, "right"), np.flatnonzero((t == u) & e)) for u in np.unique(t[e])])
        )

    def loss(b):
        value, slope = 0.0, np.zeros(len(b))
        for z, steps in parts:
            eta = z @ b
            top = eta.max()
            risk = np.exp(eta - top)
            total, weighted = np.cumsum(risk), np.cumsum(risk[:, None] * z, 0)
            for at_risk, d in steps:
                share = np.arange(len(d)) / len(d)
                below = total[at_risk - 1] - share * risk[d].sum()
                above = weighted[at_risk - 1] - share[:, None] * (risk[d][:, None] * z[d]).sum(0)
                value += eta[d].sum() - (np.log(below) + top).sum()
                slope += z[d].sum(0) - (above / below[:, None]).sum(0)
        n = len(time)
        return penalty / 2 * b @ b - value / n, penalty * b - slope / n

    return loss


def _cox_solution(loss, size):
    """The minimum of the loss, or None if there is no finite one (a group without an event)."""
    from scipy.optimize import minimize

    options = {"gtol": 1e-8, "maxiter": 2000}
    b = minimize(loss, np.zeros(size), jac=True, method="BFGS", options=options).x
    slope = loss(b)[1]
    step = 1e-4 * np.eye(size)
    curve = np.array([(loss(b + s)[1] - loss(b - s)[1]) / 2e-4 for s in step])
    try:  # near a finite minimum, the next Newton step is almost 0. If not, it stays near 1.
        newton = np.linalg.solve(curve, slope)
    except np.linalg.LinAlgError:
        return None
    return b if np.abs(newton).max() < 0.01 else None


class Cox(Model):
    """Cox model. Each cohort has its own baseline risk; a new patient gets the mean of them.

    The fit of `lifelines` can fail, or stop too early, for example with strongly related columns
    or few events. Each fit is thus checked: at the correct solution, the slope of the likelihood
    is 0. If the check fails, a slower method finds the solution. If there is no finite solution
    (one group has no event), a small ridge penalty is used, with a warning.
    """

    name = "Cox"
    requires = ("lifelines",)
    version = 2
    penalty = 0.1
    max_slope = 1e-4

    def predict_risk(self, train, linear, plain, **settings):
        import pandas as pd

        varies = train.linear.std(0) > 0
        center = train.linear[:, varies].mean(0)
        time, event = cut_at(train.time, train.event, train.horizon)
        frame = pd.DataFrame(train.linear[:, varies] - center).add_prefix("x")
        fit = self._fit(frame.assign(_time=time, _event=event, _cohort=train.cohort))
        names = [c for c in frame if c.startswith("x")]
        score = (linear[:, varies] - center) @ fit.params_[names].to_numpy()
        hazard = fit.baseline_cumulative_hazard_
        curves = [np.exp(-hazard[c].dropna().max() * np.exp(score)) for c in hazard]
        return 1 - np.mean(curves, 0)

    def _fit(self, frame):
        from lifelines import CoxPHFitter
        from lifelines.exceptions import ConvergenceError

        columns = frame.filter(regex="^x").to_numpy()
        spread = columns.std(0, ddof=1)
        outcome = (frame._time.to_numpy(), frame._event.to_numpy(), frame._cohort.to_numpy().astype(str))

        def fit(penalty, start=None):
            try:
                model = CoxPHFitter(penalizer=penalty)
                model.fit(frame, "_time", "_event", strata=["_cohort"], initial_point=start)
            except (ConvergenceError, np.linalg.LinAlgError):
                return None
            slope = _cox_loss(columns / spread, *outcome, penalty)(model.params_.to_numpy() * spread)[1]
            return model if np.abs(slope).max() < self.max_slope else None

        for penalty in (0.0, self.penalty):
            if penalty:
                text = f"The Cox model did not converge. A ridge penalty of {penalty} is used."
                warnings.warn(text, stacklevel=3)
            model = fit(penalty)
            if model is None:
                start = _cox_solution(_cox_loss(columns / spread, *outcome, penalty), len(spread))
                model = None if start is None else fit(penalty, start)
            if model is not None:
                return model
        raise RuntimeError("the Cox model did not converge, also with a ridge penalty")


class SurvivalForest(Model):
    """Random survival forest. Times are rounded up to `time_step` to make it faster.

    time_step has the unit of the data. The default is 1/36 of the horizon.
    """

    name = "Forest"
    grid = grid(min_samples_leaf=(15, 50))
    requires = ("sksurv",)

    def __init__(self, time_step: float | None = None):
        self.time_step = time_step

    def predict_risk(self, train, linear, plain, **settings):
        from sksurv.ensemble import RandomSurvivalForest
        from sksurv.util import Surv

        step = self.time_step or train.horizon / 36
        time, event = cut_at(train.time, train.event, train.horizon)
        target = Surv.from_arrays(event.astype(bool), np.ceil(time / step) * step)
        forest = RandomSurvivalForest(
            n_estimators=300,
            max_features=min(2, train.plain.shape[1]),
            random_state=0,
            n_jobs=1,
            **settings,
        ).fit(train.plain, target)
        return 1 - forest.predict_survival_function(plain, return_array=True)[:, -1]


def _built_in() -> list[Model]:
    strengths = np.logspace(-3, 1, 6).tolist()
    linear = {"matrix": "linear", "scale": True}
    return [
        ClassifierModel("L1", _logistic, grid(C=strengths, l1_ratio=(1.0,)), **linear),
        ClassifierModel("ElasticNet", _logistic, grid(C=strengths, l1_ratio=(0.25, 0.5, 0.75)), **linear),
        ClassifierModel(
            "Ridge", _logistic, grid(C=np.logspace(-4, 1, 6).tolist(), l1_ratio=(0.0,)), **linear
        ),
        ClassifierModel(
            "ExtraTrees", _extra_trees, grid(min_samples_leaf=(5, 20, 50), max_features=(2, 1.0))
        ),
        ClassifierModel(
            "XGBoost",
            _xgboost,
            grid(max_depth=(2, 4), n_estimators=(60, 150, 400)),
            requires=("xgboost",),
        ),
        ClassifierModel(
            "CatBoost", _catboost, grid(depth=(2, 4), iterations=(100, 300)), requires=("catboost",)
        ),
        ClassifierModel(
            "LightGBM",
            _lightgbm,
            grid(num_leaves=(4, 12), n_estimators=(60, 150, 400)),
            requires=("lightgbm",),
        ),
        SupportVectorMachine(),
        NeuralNetwork(),
        TabICL(),
        Cox(),
        SurvivalForest(),
    ]


def available_models() -> dict[str, bool]:
    """All built-in models. The value is False if a library is not installed."""
    return {m.name: not m.missing_libraries() for m in _built_in()}


def get_models(names: str | Sequence[str] = "installed") -> list[Model]:
    """Built-in models by name. "installed" gives all that can run, "all" gives the full list."""
    models = {m.name: m for m in _built_in()}
    if names == "all":
        return list(models.values())
    if names == "installed":
        return [m for m in models.values() if not m.missing_libraries()]
    names = [names] if isinstance(names, str) else list(names)
    unknown = [n for n in names if n not in models]
    if unknown:
        raise ValueError(f"Unknown models {unknown}. Choose from {list(models)}")
    return [models[n] for n in names]
