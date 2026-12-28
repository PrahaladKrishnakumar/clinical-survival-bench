import warnings

import numpy as np
import pandas as pd
import pytest

import clinical_survival_bench as csb
from clinical_survival_bench.benchmark import _verdict
from clinical_survival_bench.cli import main
from clinical_survival_bench.designs import SAME_SIZE, Design, Task, _balanced_sizes
from clinical_survival_bench.models import Model


class OneColumn(Model):
    """Fast model: the risk comes from the number of nodes. It counts its calls."""

    def __init__(self, name="OneColumn", sign=1.0, grid=({},)):
        self.name, self.sign, self.grid = name, sign, list(grid)

    def predict_risk(self, train, linear, plain, noise=0.0):
        rng = np.random.default_rng(0)
        return 1 / (1 + np.exp(-self.sign * plain[:, 1] - noise * rng.normal(size=len(plain))))


@pytest.fixture(scope="module")
def data():
    return csb.simulate_cohorts({"A": 220, "B": 160, "C": 180}, seed=3)


def bench(data, design, models=None, **options):
    options = {"bootstrap": 200, "jobs": 1} | options
    models = models or [OneColumn(), OneColumn("Second", 0.5), OneColumn("Wrong", -1)]
    return csb.Benchmark(data, design, 3, models, **options)


def test_cross_cohort_design(data):
    design = csb.cross_cohort(data, same_size_repeats=3)
    design.check(data)
    assert len(design.tasks) == 3 * (2 + 1 + 3)
    for t in design.tasks:
        assert t.test_cohort not in data.cohort[t.train]
        if t.arm == SAME_SIZE:
            assert len(t.train) == max(len(data.rows(c)) for c in data.cohorts if c != t.test_cohort)
    assert sum(c.in_rule for c in design.comparisons) == 6


def test_balanced_sizes():
    assert _balanced_sizes([1000, 100], 1000) == [900, 100]
    assert _balanced_sizes([1000, 800], 1000) == [500, 500]
    assert _balanced_sizes([50, 700, 900], 901) == [50, 425, 426]


def test_split_design_uses_each_patient_one_time_per_round(data):
    design = csb.split(data, 3, seeds=(1,))
    design.check(data)
    for arm in ("own", "combined"):
        tested = np.concatenate([t.test for t in design.tasks if t.arm == arm])
        assert sorted(tested) == list(range(len(data)))


def test_learning_curve_sets_are_nested(data):
    with_sizes = csb.learning_curve(data, 3, sizes=(40, 80, 140), seeds=(1,))
    with_sizes.check(data)
    own = {
        (t.group, t.split): set(t.train) for t in with_sizes.tasks if t.test_cohort == "A" and t.arm == "own"
    }
    assert own["n = 40", 0] < own["n = 80", 0] < own["n = 140", 0]
    assert not [t for t in with_sizes.tasks if t.test_cohort == "B" and t.group == "n = 140"]
    others = csb.learning_curve(data, 3, sizes=(40,), seeds=(1,), include_others=True)
    others.check(data)
    assert all(t.test_cohort not in data.cohort[t.train] for t in others.tasks if t.arm == "others only")


def test_a_patient_in_training_and_test_stops(data):
    a, b = data.rows("A"), data.rows("B")
    bad = Design("mine", "?", [Task("", "A", "x", 0, np.r_[b, a[:1]], a)], [])
    with pytest.raises(ValueError, match="training and test"):
        bad.check(data)


def test_scores_and_differences(data):
    results = bench(data, csb.cross_cohort(data), best_set=True).run(verbose=False)
    scores = results.scores().set_index(["test", "train", "model"])
    t = data.rows("A")
    time, event = csb.censoring.cut_at(data.time[t], data.event[t], 3)
    from lifelines.utils import concordance_index

    expected = concordance_index(time, -data.X.nodes[t], event)
    assert scores.loc[("A", "B", "OneColumn"), "c_index"] == pytest.approx(expected)
    assert scores.loc[("A", "B", "Wrong"), "c_index"] == pytest.approx(1 - expected)
    assert (scores.c_index_low <= scores.c_index).all()
    assert (scores.c_index_high >= scores.c_index).all()
    # The model does not learn, so all training sets are equal.
    d = results.differences()
    assert (d.difference.abs() < 1e-12).all() and (d.verdict == "unclear").all()
    assert set(results.answer().answer) == {"not proved"}
    worse = results.compare_models("OneColumn").query("model == 'Wrong' and metric == 'c_index'")
    assert (worse.verdict == "worse").all()
    # Cross-validation on the training data must not select the wrong model.
    assert all("Wrong" not in s for sets in results.best_sets.values() for s in sets)


def test_verdict_knows_the_good_direction():
    assert _verdict(0.1, 0.2, True) == "better" and _verdict(0.1, 0.2, False) == "worse"
    assert _verdict(-0.2, -0.1, False) == "better" and _verdict(-0.1, 0.1, True) == "unclear"


class Oracle(OneColumn):
    """Good only if the training data has two or more cohorts."""

    def predict_risk(self, train, linear, plain):
        good = len(set(train.cohort)) > 1
        return super().predict_risk(train, linear, plain) if good else np.full(len(plain), 0.5)


def test_a_real_gain_is_found(data):
    results = bench(data, csb.cross_cohort(data), [Oracle()]).run(verbose=False)
    assert results.main_model == "OneColumn"
    assert set(results.answer().answer) == {"better"}


def test_settings_are_selected_with_training_data(data):
    model = OneColumn(grid=[{"noise": 5.0}, {"noise": 0.0}])
    results = bench(data, csb.cross_cohort(data), [model]).run(verbose=False)
    assert set(results.settings.settings) == {"{'noise': 0.0}"}


def test_test_outcomes_do_not_change_predictions(data):
    """Change all outcomes of cohort A. Predictions for A from the other cohorts must stay equal."""
    frame = data.X.assign(cohort=data.cohort, time=data.time, event=data.event)
    changed = frame.copy()
    a = changed.cohort == "A"
    changed.loc[a, "time"] = changed.loc[a, "time"].to_numpy()[::-1]
    changed.loc[a, "event"] = changed.loc[a, "event"].to_numpy()[::-1]
    out = []
    for f in (frame, changed):
        d = csb.SurvivalData(f, data.features)
        p = bench(d, csb.cross_cohort(d), ["Ridge", "Cox"], bootstrap=20).run(verbose=False).predictions()
        out.append(p[p.test == "A"][["Ridge", "Cox"]].to_numpy())
    np.testing.assert_allclose(out[0], out[1], atol=1e-10)


def test_cache_gives_the_same_result(data, tmp_path):
    design = csb.cross_cohort(data)
    first = bench(data, design, cache=tmp_path).run(verbose=False)
    files = {f: f.stat().st_mtime_ns for f in tmp_path.iterdir()}
    second = bench(data, design, cache=tmp_path).run(verbose=False)
    assert {f: f.stat().st_mtime_ns for f in tmp_path.iterdir()} == files and len(files) == 18
    pd.testing.assert_frame_equal(first.scores(), second.scores())
    bench(data, design, [OneColumn(sign=0.7)], cache=tmp_path).run(verbose=False)
    assert len(list(tmp_path.iterdir())) == 24  # a different model does not use the old files


def test_a_model_error_names_the_model(data):
    class Broken(OneColumn):
        def predict_risk(self, train, linear, plain):
            return np.full(len(plain), 7.0)

    with pytest.raises(RuntimeError, match="OneColumn failed.*between 0 and 1"):
        bench(data, csb.cross_cohort(data), [Broken()]).run(verbose=False)


def test_horizon_after_the_follow_up_stops(data):
    with pytest.raises(ValueError, match="no patient has follow-up"):
        csb.Benchmark(data, csb.cross_cohort(data), 50, [OneColumn()])


@pytest.mark.parametrize("name", list(csb.available_models()))
def test_each_built_in_model(name):
    if name == "TabICL" or not csb.available_models()[name]:
        pytest.skip("needs a download or a library")
    data = csb.simulate_cohorts({"A": 300, "B": 250, "C": 250}, seed=1)
    model = csb.get_models(name)[0]
    model.grid = list(model.grid)[-1:]  # the first L1 setting removes all features
    tasks = [t for t in csb.cross_cohort(data).tasks if t.test_cohort == "A" and t.arm == "combined"]
    results = bench(data, Design("one", "?", tasks, []), [model], bootstrap=20).run(verbose=False)
    assert results.scores().c_index[0] > 0.55


def test_report_for_each_design(data, tmp_path):
    designs = {
        "cross": csb.cross_cohort(data, same_size_repeats=2),
        "split": csb.split(data, 3, seeds=(1,)),
        "models": csb.split(data, 3, seeds=(1,), combine=False),
        "curve": csb.learning_curve(data, 3, sizes=(40, 80), seeds=(1,), include_others=True),
    }
    for name, design in designs.items():
        b = bench(data, design, bootstrap=50)
        assert design.question in b.plan()
        text = b.run(verbose=False).save(tmp_path / name).read_text()
        assert ("## Answer" in text) == (name != "models")
        assert "nan" not in text
        assert (tmp_path / name / "scores.png").stat().st_size > 5000
        assert (tmp_path / name / "learning_curve.png").exists() == (name == "curve")


def test_command_line(data, tmp_path, capsys):
    data.X.assign(cohort=data.cohort, time=data.time, event=data.event).to_csv(tmp_path / "d.csv")
    (tmp_path / "study.toml").write_text(
        """
output = "out"
[data]
path = "d.csv"
[[features]]
name = "nodes"
transform = "log2p1"
[[features]]
name = "marker"
kind = "binary"
[benchmark]
horizons = [3]
models = ["Cox"]
bootstrap = 50
jobs = 1
"""
    )
    main(["run", str(tmp_path / "study.toml"), "--plan-only"])
    assert not (tmp_path / "out/horizon-3/report.md").exists()
    main(["run", str(tmp_path / "study.toml")])
    assert (tmp_path / "out/horizon-3/report.md").exists()
    main(["models"])
    assert "Cox" in capsys.readouterr().out


def test_mean_of_cohorts_needs_all_cohorts(data):
    """Cohort B is too small for n = 140, so this size has no mean of the cohorts."""
    design = csb.learning_curve(data, 3, sizes=(40, 140), seeds=(1,))
    d = bench(data, design).run(verbose=False).differences()
    assert set(d[d.test == "Mean of cohorts"].group) == {"n = 40"}


def test_design_without_comparisons_reports_the_models(data, tmp_path):
    design = csb.split(data, 3, seeds=(11,), combine=False)
    results = bench(data, design, ["Cox", "Ridge"]).run(verbose=False)
    text = results.save(tmp_path).read_text(encoding="utf-8")
    assert "Each model minus Cox" in text and "proved better" not in text


def test_rare_groups_and_odd_names(tmp_path):
    """A small cohort gives no scikit-learn warning. A "|" in a name does not break the tables."""
    d = csb.simulate_cohorts({"A": 150, "B | x": 150, "C": 30}, seed=3)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="The least populated class")
        text = bench(d, csb.cross_cohort(d)).run(verbose=False).save(tmp_path).read_text(encoding="utf-8")
    assert "| B \\| x |" in text


def test_feature_without_values_in_a_cohort(data):
    frame = data.X.assign(cohort=data.cohort, time=data.time, event=data.event)
    frame.loc[frame.cohort == "B", "age"] = np.nan
    with pytest.raises(ValueError, match="no known value in"):
        csb.SurvivalData(frame, data.features, missing="impute")


def test_too_small_training_sets_stop_at_the_start(data):
    design = csb.learning_curve(data, 3, sizes=(8, 60), seeds=(1,))
    with pytest.raises(ValueError, match="Too few in .* training sets: n = 8"):
        bench(data, design, ["Ridge"])
