"""Checks of the calculations against other libraries, and against simple slow code."""

import warnings

import numpy as np
import pandas as pd
import pytest
from lifelines import KaplanMeierFitter
from lifelines.utils import concordance_index
from sklearn.metrics import roc_auc_score

from clinical_survival_bench import Feature, SurvivalData, simulate_cohorts
from clinical_survival_bench.censoring import cut_at, horizon_labels, kaplan_meier
from clinical_survival_bench.features import Encoder, restricted_cubic_spline
from clinical_survival_bench.metrics import Scorer, bootstrap_counts, model_sets


@pytest.fixture
def follow_up():
    rng = np.random.default_rng(1)
    return rng.integers(1, 40, 250).astype(float), rng.binomial(1, 0.5, 250), rng.random(250).round(2)


def test_kaplan_meier_agrees_with_lifelines(follow_up):
    time, event, _ = follow_up
    grid = np.linspace(0.5, 45, 90)
    expected = KaplanMeierFitter().fit(time, event).predict(grid).to_numpy()
    np.testing.assert_allclose(kaplan_meier(time, event)(grid), expected, atol=1e-12)
    before = KaplanMeierFitter().fit(time, event).predict(grid - 1e-6).to_numpy()
    np.testing.assert_allclose(kaplan_meier(time, event)(grid, before=True), before, atol=1e-12)


def test_labels_and_weights():
    time = np.array([1.0, 2, 3, 4, 5])
    event = np.array([1, 0, 1, 0, 1])
    y, w = horizon_labels(time, event, np.array(["a"] * 5), 3.5)
    assert y.tolist() == [1, 0, 1, 0, 0]
    # One of the four patients at risk at time 2 is censored: 3/4 stay in follow-up.
    np.testing.assert_allclose(w, [1, 0, 4 / 3, 4 / 3, 4 / 3])
    assert w.sum() == pytest.approx(5)


def test_weights_are_calculated_in_each_cohort(follow_up):
    time, event, _ = follow_up
    cohort = np.repeat(["a", "b"], 125)
    _, both = horizon_labels(time, event, cohort, 20)
    _, first = horizon_labels(time[:125], event[:125], cohort[:125], 20)
    np.testing.assert_array_equal(both[:125], first)


def test_c_index_agrees_with_lifelines(follow_up):
    time, event, risk = follow_up
    t, e = cut_at(time, event, 25)
    value, _ = Scorer(t, e, e, np.ones(250)).c_index(risk)
    assert value == pytest.approx(concordance_index(t, -risk, e), abs=1e-12)


def test_auc_agrees_with_scikit_learn(follow_up):
    time, event, risk = follow_up
    y, w = horizon_labels(time, event, np.array(["a"] * 250), 20)
    t, e = cut_at(time, event, 20)
    known = w > 0
    expected = roc_auc_score(y[known], risk[known], sample_weight=w[known])
    assert Scorer(t, e, y, w).auc(risk)[0] == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("metric", ["c_index", "auc", "brier"])
def test_bootstrap_is_equal_to_repeated_patients(follow_up, metric):
    """The fast bootstrap must give the score of a table in which patients are really repeated."""
    time, event, risk = follow_up
    y, w = horizon_labels(time, event, np.array(["a"] * 250), 20)
    t, e = cut_at(time, event, 20)
    counts = bootstrap_counts(250, 5, 0)
    _, boot = getattr(Scorer(t, e, y, w, counts), metric)(risk)
    for row, value in zip(counts, boot, strict=True):
        i = np.repeat(np.arange(250), row.astype(int))
        slow, _ = getattr(Scorer(t[i], e[i], y[i], w[i]), metric)(risk[i])
        assert value == pytest.approx(slow, abs=1e-5)


def test_c_index_of_sets(follow_up):
    time, event, _ = follow_up
    t, e = cut_at(time, event, 25)
    risks = np.random.default_rng(2).random((250, 4))
    sets = model_sets(4)
    assert len(sets) == 15
    scorer = Scorer(t, e, e, np.ones(250), bootstrap_counts(250, 4, 0))
    values, boot = scorer.c_index_of_sets(risks, sets)
    single = [scorer.c_index(risks[:, s].mean(1)) for s in sets]
    np.testing.assert_allclose(values, [v for v, _ in single], atol=1e-6)
    np.testing.assert_allclose(boot, np.mean([b for _, b in single], 0), atol=1e-5)


def test_only_pairs_in_the_same_group_count():
    time, event = np.array([1.0, 2, 1, 2]), np.array([1, 0, 1, 0])
    risk = np.array([0.4, 0.3, 0.9, 0.8])  # correct inside a and inside b
    scorer = Scorer(time, event, event, np.ones(4), group=np.array(["a", "a", "b", "b"]))
    assert scorer.pairs == 2 and scorer.c_index(risk)[0] == 1


def test_too_many_sets():
    with pytest.raises(ValueError, match="max_set_size"):
        model_sets(13)
    assert len(model_sets(13, 2)) == 13 + 78


def test_spline_is_linear_outside_the_knots():
    knots = [36, 50, 60, 75]
    for ends in (np.linspace(0, 36, 20), np.linspace(75, 120, 20)):
        curve = restricted_cubic_spline(ends, knots)
        assert curve.shape == (20, 3)
        np.testing.assert_allclose(np.diff(curve, 2, axis=0), 0, atol=1e-9)


def test_encoder_learns_only_from_training_data():
    features = [
        Feature("x", spline=True),
        Feature("stage", kind="ordinal", levels=["I", "II", "III"]),
        Feature("site", kind="nominal"),
    ]
    train = pd.DataFrame(
        {"x": [1.0, 2, 3, 4, None], "stage": list(["I", "II", "II", "III", None]), "site": list("aabbb")}
    )
    test = pd.DataFrame({"x": [1000.0, None], "stage": [None, "III"], "site": ["c", "b"]})
    encoder = Encoder(features).fit(train)
    with pytest.warns(UserWarning, match="not in the training data"):
        plain = encoder.plain(test)
    assert plain.tolist() == [[1000, 1, 0, 0], [2.5, 2, 0, 1]]
    assert encoder.linear(train).shape == (5, 3 + 2 + 1)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"event": 2}, "event column"),
        ({"time": -1}, "not negative"),
        ({"marker": 3}, "0 and 1"),
        ({"stage": "IV"}, "not in levels"),
        ({"nodes": -1}, "not finite"),
        ({"age": np.nan}, "Missing values"),
        ({"cohort": np.nan}, "missing values"),
    ],
)
def test_bad_data_stops(change, message):
    data = simulate_cohorts({"A": 30, "B": 30})
    frame = data.X.assign(cohort=data.cohort, time=data.time, event=data.event)
    column, value = next(iter(change.items()))
    frame[column] = frame[column].astype(object)
    frame.loc[3, column] = value
    if not isinstance(value, str) and column not in ("cohort",):
        frame[column] = frame[column].astype(float)
    with np.errstate(all="ignore"), pytest.raises(ValueError, match=message):
        SurvivalData(frame, data.features)


def test_c_index_of_sets_with_groups(follow_up):
    time, event, _ = follow_up
    risks, group = np.random.default_rng(2).random((250, 3)), np.arange(250) % 3
    sets = model_sets(3)
    scorer = Scorer(time, event, event, np.ones(250), group=group)
    values, _ = scorer.c_index_of_sets(risks, sets, mean_boot=False)
    np.testing.assert_allclose(values, [scorer.c_index(risks[:, s].mean(1))[0] for s in sets], atol=1e-6)


def test_cox_with_perfect_separation():
    from clinical_survival_bench.models import Cox, TrainingSet

    n = 40
    event = np.repeat([1, 0], n // 2)
    X = event[:, None].astype(float)
    time = np.where(event == 1, np.linspace(0.1, 1, n), 5.0)
    train = TrainingSet(X, X, event, np.ones(n), time, event, np.array(["a"] * n), 3.0)
    risk = Cox().predict_risk(train, X, X)
    assert np.isfinite(risk).all() and risk[0] > risk[-1]


def test_cox_checks_each_fit():
    """Few events and rare groups: the normal fit often stops at a wrong solution."""
    pytest.importorskip("lifelines")
    from clinical_survival_bench.models import Cox, _cox_loss

    penalized = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        age, group = rng.normal(size=60), rng.integers(0, 3, 60)
        x = np.c_[age, age**2, rng.random(60) < 0.1, group == 1, group == 2].astype(float)
        time = rng.exponential(np.exp(-age))
        end = np.quantile(time, 0.05)
        x = x[:, x.std(0) > 0] - x[:, x.std(0) > 0].mean(0)
        frame = pd.DataFrame(x).add_prefix("x")
        frame = frame.assign(_time=np.minimum(time, end), _event=(time < end) * 1.0, _cohort="a")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = Cox()._fit(frame)
        spread = x.std(0, ddof=1)
        outcome = (frame[c].to_numpy() for c in ("_time", "_event", "_cohort"))
        slope = _cox_loss(x / spread, *outcome, fit.penalizer)(fit.params_.to_numpy() * spread)[1]
        assert np.abs(slope).max() < 1e-4
        said = any("ridge penalty" in str(w.message) for w in caught)
        assert said == (fit.penalizer > 0)
        penalized += said
    assert 0 < penalized < 20


def test_cox_with_strongly_related_columns():
    """Spline columns of a skewed feature: a finite solution exists, so no ridge penalty is needed."""
    pytest.importorskip("lifelines")
    from clinical_survival_bench.models import Cox, _cox_loss

    rng = np.random.default_rng(2)
    months = rng.gamma(1.6, 25, 1500)
    z = np.c_[months, months**1.05, months**1.1]  # correlation above 0.99
    z = (z - z.mean(0)) / z.std(0, ddof=1)
    time = rng.exponential(np.exp(-0.5 * z[:, 0])) * 8
    frame = pd.DataFrame(z).add_prefix("x")
    frame = frame.assign(_time=np.minimum(time, 1), _event=(time < 1) * 1.0, _cohort="a")
    fit = Cox()._fit(frame)
    outcome = (frame[c].to_numpy() for c in ("_time", "_event", "_cohort"))
    slope = _cox_loss(z, *outcome, 0)(fit.params_.to_numpy())[1]
    assert fit.penalizer == 0
    assert np.abs(slope).max() < 1e-4


def test_tabicl_sample_without_an_event(monkeypatch):
    """One event with a low weight: some of the four samples have no event. The model must not stop."""
    import sys
    from types import SimpleNamespace

    from clinical_survival_bench.models import TabICL, TrainingSet

    class Classifier:
        def __init__(self, **settings): ...

        def fit(self, x, y):
            assert len(np.unique(y)) == 2

        def predict_proba(self, x):
            return np.tile([0.2, 0.8], (len(x), 1))

    monkeypatch.setitem(sys.modules, "tabicl", SimpleNamespace(TabICLClassifier=Classifier))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda n: None))
    x, y = np.zeros((20, 2)), np.r_[1.0, np.zeros(19)]
    w = np.r_[0.4, np.ones(19)]
    train = TrainingSet(x, x, y, w, np.ones(20), y, np.full(20, "a"), 1.0)
    risk = TabICL().predict_risk(train, x, x)
    assert set(np.round(risk / 0.2, 6)) <= {1.0, 2.0, 3.0}  # one to three of the four samples have the event
