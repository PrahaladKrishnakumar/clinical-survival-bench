"""Run a benchmark: select settings, train, predict, score, compare."""

from __future__ import annotations

import datetime
import hashlib
import io
import os
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import cloudpickle
import joblib
import numpy as np
import pandas as pd

from .censoring import cut_at, kaplan_meier
from .data import SurvivalData
from .designs import Design, stratified
from .features import Encoder
from .metrics import METRICS, Scorer, bootstrap_counts, model_sets, weighted_log_loss
from .models import Model, TrainingSet, get_models

MEAN = "Mean of models"
BLEND = "Blend of all models"
BEST = "Best set by cross-validation"
SETS = "Mean of all model sets"
ALL_COHORTS = "Mean of cohorts"
SUMMARIES = (MEAN, BLEND, BEST, SETS)
_LIBRARIES = (
    "clinical-survival-bench",
    "numpy",
    "scikit-learn",
    "lifelines",
    "scikit-survival",
    "xgboost",
    "catboost",
    "lightgbm",
    "tabicl",
)


def _versions() -> dict[str, str]:
    found = {}
    for name in _LIBRARIES:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            pass
    return found


def _fit_predict(data, model, settings, train, test, horizon):
    """Learn from the rows `train`, give the risk for the rows `test`."""
    encoder = Encoder(data.features).fit(data.X.iloc[train])
    a, b = data.X.iloc[train], data.X.iloc[test]
    y, w = data.labels(horizon, train)
    known = TrainingSet(
        encoder.linear(a),
        encoder.plain(a),
        y,
        w,
        data.time[train],
        data.event[train],
        data.cohort[train],
        horizon,
    )
    risk = np.asarray(model.predict_risk(known, encoder.linear(b), encoder.plain(b), **settings), float)
    if risk.shape != (len(test),) or not np.isfinite(risk).all():
        raise ValueError("the model did not give one finite risk for each patient")
    if risk.min() < -1e-9 or risk.max() > 1 + 1e-9:
        raise ValueError("a risk must be between 0 and 1")
    return risk


def _inner_folds(data, train, horizon, folds):
    y, w = data.labels(horizon, train)
    if min(y.sum(), ((y == 0) & (w > 0)).sum()) < folds:
        raise ValueError(f"fewer than {folds} training patients with, or without, an event")
    status = (y + 2 * (w == 0)).astype(int).astype(str)
    strata = data.cohort[train] + status.astype(object)
    return stratified(folds, 0, strata)


def _run_job(data, model, train, test, horizon, folds, need_cv, cache):
    """Select the settings with the training rows only. Then train on all of them and predict."""
    if cache and cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    try:
        best, best_loss, best_cv = 0, np.nan, np.zeros(0)
        if len(model.grid) > 1 or need_cv:
            y, w = data.labels(horizon, train)
            parts = list(_inner_folds(data, train, horizon, folds))
            best_loss = np.inf
            for i, settings in enumerate(model.grid):
                cv = np.zeros(len(train))
                for a, b in parts:
                    cv[b] = _fit_predict(data, model, settings, train[a], train[b], horizon)
                loss = weighted_log_loss(cv, y, w)
                if loss < best_loss:
                    best, best_loss, best_cv = i, loss, cv
        risk = _fit_predict(data, model, model.grid[best], train, test, horizon)
    except Exception as error:
        cohorts = ", ".join(dict.fromkeys(data.cohort[train]))
        raise RuntimeError(
            f"Model {model.name} failed on {len(train)} training patients ({cohorts}): {error}"
        ) from error
    out = {"risk": risk, "best": np.array(best), "cv_loss": np.array(best_loss), "cv": best_cv}
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **out)
        part = cache.with_name(f"{cache.name}.{os.getpid()}.part")
        part.write_bytes(buffer.getvalue())
        part.replace(cache)
    return out


class Benchmark:
    """A benchmark of models and training sets.

    data
        SurvivalData.
    design
        From cross_cohort, split or learning_curve, or your own Design.
    horizon
        The time point of the prediction, in the unit of the data.
    models
        "installed", "all", a list of built-in names, or a list of Model objects (you can mix them).
    folds
        Folds to select the settings, in the training data only.
    bootstrap
        Number of bootstrap samples for the 95% intervals.
    all_sets
        Also score the equal-weight mean of all sets of models.
    max_set_size
        Largest set. Necessary if there are more than 12 models.
    best_set
        Also select one set with cross-validation on the training data, and score it. Slower.
    cache
        A folder. Finished models are kept there, so a stopped run can continue. A model that you
        import from your own file is known by its name: delete the folder if you change that file.
    jobs
        Number of processor cores. -1 uses all.
    """

    def __init__(
        self,
        data: SurvivalData,
        design: Design,
        horizon: float,
        models: str | Sequence[str | Model] = "installed",
        folds: int = 5,
        bootstrap: int = 2000,
        all_sets: bool = True,
        max_set_size: int | None = None,
        best_set: bool = False,
        cache: str | Path | None = None,
        jobs: int = -1,
        seed: int = 0,
    ):
        data.check_horizon(horizon)
        design.check(data)
        if isinstance(models, str):
            models = get_models(models)
        else:
            models = [m if isinstance(m, Model) else get_models(m)[0] for m in models]
        names = [m.name for m in models]
        if not names or len(set(names)) != len(names) or set(names) & set(SUMMARIES):
            raise ValueError(f"Give one or more models, each with a different name: {names}")
        lacking = {m.name: m.missing_libraries() for m in models if m.missing_libraries()}
        if lacking:
            message = f"Libraries not installed: {lacking}. "
            raise ImportError(message + "Use: pip install 'clinical-survival-bench[all]'")
        if best_set and not all_sets:
            raise ValueError("best_set needs all_sets=True")
        self.data, self.design, self.horizon, self.models = data, design, float(horizon), models
        self.folds, self.bootstrap, self.seed, self.jobs = folds, bootstrap, seed, jobs
        self.best_set = best_set and len(models) > 1
        self.sets = model_sets(len(models), max_set_size) if all_sets and len(models) > 1 else None
        self.cache = Path(cache) if cache else None
        if self.best_set or any(len(m.grid) > 1 for m in models):
            self._check_training_size()

    def _check_training_size(self):
        """Stop before the first model if a training set is too small to select the settings."""
        small: dict[str, list[int]] = defaultdict(list)
        for t in self.design.tasks:
            y, w = self.data.labels(self.horizon, t.train)
            n = int(min(y.sum(), ((y == 0) & (w > 0)).sum()))
            if n < self.folds:
                where = ", ".join(x for x in (t.group, f"test {t.test_cohort}", f"train {t.arm}") if x)
                small[where].append(n)
        if small:
            places = "; ".join(f"{k} ({min(v)})" for k, v in list(small.items())[:5])
            raise ValueError(
                f"{self.folds} folds need {self.folds} or more training patients with an event, "
                f"and the same number without. Too few in {len(small)} training sets: {places}. "
                "Use larger training sets, fewer folds or a later horizon."
            )

    def plan(self) -> str:
        """The plan as Markdown text. Save it before you see a score."""
        from .report import plan_text

        return plan_text(self)

    def _cache_file(self, model, train, test):
        if self.cache is None:
            return None
        frame = self.data.X
        key = joblib.hash(
            [
                cloudpickle.dumps(model),
                _versions(),
                [repr(f) for f in self.data.features],
                [frame[c].to_numpy() for c in frame],
                [self.data.time, self.data.event, list(self.data.cohort)],
                [train, test, self.horizon, self.folds, self.best_set],
                *([model.version] if model.version > 1 else []),
            ]
        )
        return self.cache / f"{model.name}-{key}.npz".replace(" ", "_").replace("/", "_")

    def run(self, verbose: bool = True) -> Results:
        """Train all models and score them. Returns a Results object."""
        # Tasks with the same training rows share one model.
        groups: dict[str, list[int]] = defaultdict(list)
        for i, task in enumerate(self.design.tasks):
            groups[hashlib.sha256(np.sort(task.train).tobytes()).hexdigest()].append(i)
        jobs, owners = [], []
        for members in groups.values():
            tasks = [self.design.tasks[i] for i in members]
            train = np.sort(tasks[0].train)
            test = np.unique(np.concatenate([t.test for t in tasks]))
            for model in self.models:
                file = self._cache_file(model, train, test)
                jobs.append((self.data, model, train, test, self.horizon, self.folds, self.best_set, file))
                owners.append((members, test))
        if verbose:
            print(f"{len(self.models)} models x {len(groups)} training sets = {len(jobs)} jobs")
        done = joblib.Parallel(self.jobs, batch_size=1, verbose=5 if verbose else 0)(
            joblib.delayed(_run_job)(*job) for job in jobs
        )

        risks = [np.empty((len(t.test), len(self.models))) for t in self.design.tasks]
        inner = [[] for _ in self.design.tasks]
        settings = []
        for job, (members, test), out in zip(jobs, owners, done, strict=True):
            column = self.models.index(job[1])
            for i in members:
                task = self.design.tasks[i]
                risks[i][:, column] = out["risk"][np.searchsorted(test, task.test)]
                inner[i].append(out["cv"])
                settings.append(
                    {
                        "group": task.group,
                        "test": task.test_cohort,
                        "train": task.arm,
                        "split": task.split,
                        "n_train": len(task.train),
                        "model": job[1].name,
                        "settings": str(job[1].grid[int(out["best"])]),
                        "cv_log_loss": float(out["cv_loss"]),
                    }
                )
        return self._score(risks, inner, pd.DataFrame(settings), verbose)

    def _score(self, risks, inner, settings, verbose) -> Results:
        data, h = self.data, self.horizon
        y, w = data.labels(h)
        time, event = cut_at(data.time, data.event, h)
        rows = {c: data.rows(c) for c in data.cohorts}
        counts = {
            c: bootstrap_counts(len(r), self.bootstrap, [self.seed, i])
            for i, (c, r) in enumerate(rows.items())
        }
        parts = defaultdict(list)  # the same test part is used by more than one arm
        for i, task in enumerate(self.design.tasks):
            parts[task.test_cohort, np.sort(task.test).tobytes()].append(i)

        def choose_set(members):
            """The best set in the cross-validated predictions of one training set."""
            train = np.sort(self.design.tasks[members[0]].train)
            scorer = Scorer(time[train], event[train], y[train], w[train], group=data.cohort[train])
            cv = np.column_stack(inner[members[0]])
            return self.sets[int(np.argmax(scorer.c_index_of_sets(cv, self.sets, mean_boot=False)[0]))]

        chosen = {}
        if self.best_set:
            same_train = defaultdict(list)
            for i, task in enumerate(self.design.tasks):
                same_train[np.sort(task.train).tobytes()].append(i)
            found = joblib.Parallel(self.jobs, prefer="threads", batch_size=1)(
                joblib.delayed(choose_set)(m) for m in same_train.values()
            )
            chosen = {i: s for m, s in zip(same_train.values(), found, strict=True) for i in m}

        def score_part(cohort, members):
            test = self.design.tasks[members[0]].test
            place = np.searchsorted(rows[cohort], test)
            scorer = Scorer(time[test], event[test], y[test], w[test], counts[cohort][:, place])
            position = {row: k for k, row in enumerate(test)}
            result = []
            for i in members:
                order = [position[row] for row in self.design.tasks[i].test]
                risk = np.empty_like(risks[i])
                risk[order] = risks[i]
                result.append((i, *self._score_task(scorer, risk, chosen.get(i))))
            return result

        done = joblib.Parallel(self.jobs, prefer="threads", batch_size=1)(
            joblib.delayed(score_part)(c, m) for (c, _), m in parts.items()
        )
        by_arm = defaultdict(list)
        for i, scores, sets, best in (r for part in done for r in part):
            t = self.design.tasks[i]
            by_arm[t.group, t.test_cohort, t.arm].append((t.split, scores, sets, best))

        values, sets, best_sets = {}, {}, {}
        for key, items in by_arm.items():
            items.sort(key=lambda item: item[0])
            for name in items[0][1]:
                point = np.nanmean([s[1][name][0] for s in items])
                boot = _mean([s[1][name][1] for s in items])
                values[(*key, *name)] = (float(point), boot)
            if self.sets is not None:
                sets[key] = np.nanmean([s[2] for s in items], 0)
                best_sets[key] = [s[3] for s in items]
        observed = {c: 1 - kaplan_meier(data.time[r], data.event[r])(h) for c, r in rows.items()}
        order = {(t.group, t.test_cohort, t.arm): None for t in self.design.tasks}
        return Results(self, values, list(order), sets, best_sets, observed, settings, risks)

    def _score_task(self, scorer, risk, members):
        candidates = {m.name: risk[:, k] for k, m in enumerate(self.models)}
        set_scores, best = None, ""
        if len(self.models) > 1:
            candidates[BLEND] = risk.mean(1)
        if members is not None:
            candidates[BEST] = risk[:, members].mean(1)
            best = ", ".join(m.name for m, used in zip(self.models, members, strict=True) if used)
        scores = {}
        for name, p in candidates.items():
            for metric in METRICS:
                scores[name, metric] = getattr(scorer, metric)(p)
            scores[name, "predicted"] = (float(p.mean()), np.zeros(0))
        if len(self.models) > 1:
            for metric in METRICS:
                items = [scores[m.name, metric] for m in self.models]
                scores[MEAN, metric] = (
                    float(np.mean([v for v, _ in items])),
                    np.mean([b for _, b in items], 0),
                )
        if self.sets is not None:
            set_scores, boot = scorer.c_index_of_sets(risk, self.sets)
            scores[SETS, "c_index"] = (float(set_scores.mean()), boot)
        return scores, set_scores, best


def _mean(arrays):
    """Mean over the splits. A bootstrap value that cannot be calculated is left out."""
    a = np.asarray(arrays)
    known = np.isfinite(a)
    with np.errstate(all="ignore"):
        return np.where(known, a, 0).sum(0) / known.sum(0)


def _interval(boot):
    boot = boot[np.isfinite(boot)]
    if len(boot) == 0:
        return np.nan, np.nan
    low, high = np.percentile(boot, [2.5, 97.5])
    return float(low), float(high)


def _verdict(low, high, higher_is_better):
    if not np.isfinite(low):
        return "unclear"
    if low > 0:
        return "better" if higher_is_better else "worse"
    if high < 0:
        return "worse" if higher_is_better else "better"
    return "unclear"


@dataclass
class Results:
    """Scores and comparisons. The tables are pandas DataFrames."""

    benchmark: Benchmark
    values: dict = field(repr=False)
    arms: list = field(repr=False)
    set_scores: dict = field(repr=False)
    best_sets: dict = field(repr=False)
    observed: dict = field(repr=False)
    settings: pd.DataFrame = field(repr=False)
    risks: list = field(repr=False)  # one array (test patients x models) for each task

    @property
    def main_model(self) -> str:
        """The row that gives the main answer: the mean of the models."""
        models = self.benchmark.models
        return MEAN if len(models) > 1 else models[0].name

    @property
    def model_names(self) -> list[str]:
        names = [m.name for m in self.benchmark.models]
        extra = [s for s in SUMMARIES if any(k[3] == s for k in self.values)]
        return names + extra

    def scores(self) -> pd.DataFrame:
        """Score of each model, for each training set and test cohort, with 95% intervals."""
        table = []
        for arm in self.arms:
            for model in self.model_names:
                row = dict(zip(("group", "test", "train"), arm, strict=True)) | {"model": model}
                for metric in METRICS:
                    if (*arm, model, metric) in self.values:
                        value, boot = self.values[(*arm, model, metric)]
                        low, high = _interval(boot)
                        row |= {metric: value, f"{metric}_low": low, f"{metric}_high": high}
                if (*arm, model, "predicted") in self.values:
                    row["predicted_risk"] = self.values[(*arm, model, "predicted")][0]
                row["observed_risk"] = self.observed[arm[1]]
                table.append(row)
        return pd.DataFrame(table)

    def _difference(self, first, second, metric):
        a, b = self.values[(*first, metric)], self.values[(*second, metric)]
        return a[0] - b[0], a[1] - b[1]

    def _row(self, value, boot, metric):
        low, high = _interval(boot)
        verdict = _verdict(low, high, METRICS[metric])
        return {"metric": metric, "difference": value, "low": low, "high": high, "verdict": verdict}

    def differences(self) -> pd.DataFrame:
        """Each comparison of the design (training set minus training set), with 95% intervals.

        For the Brier score a value below 0 is better. The verdict column takes care of this.
        """
        table, pooled = [], defaultdict(list)
        for c in self.benchmark.design.comparisons:
            for model in self.model_names:
                for metric in METRICS:
                    a = (c.group, c.test_cohort, c.arm, model)
                    if (*a, metric) not in self.values:
                        continue
                    b = (c.group, c.test_cohort, c.minus, model)
                    value, boot = self._difference(a, b, metric)
                    head = {"group": c.group, "test": c.test_cohort, "train": c.arm, "minus": c.minus}
                    head |= {"in_rule": c.in_rule, "model": model}
                    table.append(head | self._row(value, boot, metric))
                    pooled[c.group, c.arm, c.minus, model, metric].append((value, boot))
        for (group, arm, minus, model, metric), items in pooled.items():
            tests = {k[1] for k in self.arms}
            if len(tests) < 2 or len(items) < len(tests):
                continue  # only if all test cohorts have this comparison, in this group
            head = {"group": group, "test": ALL_COHORTS, "train": arm, "minus": minus}
            head |= {"in_rule": False, "model": model}
            value, boot = np.mean([v for v, _ in items]), np.mean([b for _, b in items], 0)
            table.append(head | self._row(float(value), boot, metric))
        columns = "group test train minus in_rule model metric difference low high verdict".split()
        return pd.DataFrame(table, columns=columns)

    def compare_models(self, reference: str = "Cox") -> pd.DataFrame:
        """Each model minus the reference model, with the same training set and test cohort."""
        if reference not in self.model_names:
            raise ValueError(f"{reference!r} is not in {self.model_names}")
        table = []
        for arm in self.arms:
            for model in self.model_names:
                for metric in METRICS:
                    pair = (*arm, model), (*arm, reference)
                    if model == reference or any((*p, metric) not in self.values for p in pair):
                        continue
                    row = dict(zip(("group", "test", "train"), arm, strict=True))
                    row |= {"model": model, "minus": reference}
                    table.append(row | self._row(*self._difference(*pair, metric), metric))
        return pd.DataFrame(table)

    def answer(self, metric: str = "c_index") -> pd.DataFrame:
        """The main answer for each test cohort.

        "better" needs an interval on the good side of 0 against ALL training sets in the rule.
        "worse" needs an interval on the bad side against one or more of them.
        """
        d = self.differences()
        if d.empty:
            return pd.DataFrame(columns=["group", "test", "answer"])
        d = d[d.in_rule & (d.model == self.main_model) & (d.metric == metric)]
        table = []
        for (group, test), part in d.groupby(["group", "test"], sort=False):
            v = set(part.verdict)
            word = "better" if v == {"better"} else "worse" if "worse" in v else "not proved"
            table.append({"group": group, "test": test, "answer": word})
        return pd.DataFrame(table)

    def sets(self) -> pd.DataFrame:
        """C-index of each set of models."""
        if not self.set_scores:
            return pd.DataFrame()
        names = [m.name for m in self.benchmark.models]
        labels = [" + ".join(n for n, u in zip(names, s, strict=True) if u) for s in self.benchmark.sets]
        parts = []
        for arm, c in self.set_scores.items():
            head = dict(zip(("group", "test", "train"), arm, strict=True))
            parts.append(pd.DataFrame(head | {"set": labels, "c_index": c}))
        return pd.concat(parts, ignore_index=True)

    def predictions(self) -> pd.DataFrame:
        """Predicted risk of each test patient. `row` is the row number in the input table."""
        names = [m.name for m in self.benchmark.models]
        parts = []
        for task, risk in zip(self.benchmark.design.tasks, self.risks, strict=True):
            part = pd.DataFrame(risk, columns=names)
            part.insert(0, "row", task.test)
            for k, v in [
                ("split", task.split),
                ("train", task.arm),
                ("test", task.test_cohort),
                ("group", task.group),
            ]:
                part.insert(0, k, v)
            parts.append(part)
        return pd.concat(parts, ignore_index=True)

    def save(self, folder: str | Path) -> Path:
        """Write the report, the figures and all tables. Returns the path of the report."""
        from .report import write_report

        return write_report(self, Path(folder))


def now() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d %H:%M UTC")
