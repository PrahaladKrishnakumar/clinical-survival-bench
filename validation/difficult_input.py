"""Test 8: difficult input. Each case gives a correct result or a clear message."""

import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import clinical_survival_bench as csb

F = csb.Feature
D0 = csb.simulate_cohorts({"A": 200, "B": 150, "C": 120}, seed=3)
FE = D0.features
base = D0.X.assign(cohort=D0.cohort, time=D0.time, event=D0.event)


def bench(d, f=FE, h=4.0, des=csb.cross_cohort, m=("Cox", "Ridge", "LightGBM"), **k):
    s = csb.SurvivalData(d, f, **k)
    return csb.Benchmark(s, des(s), h, models=list(m), bootstrap=200, jobs=1).run(verbose=False)


def sc(r):
    return r.scores().c_index.round(6).tolist()


ref = sc(bench(base))
C = {}


def case(n):
    def w(f):
        C[n] = f
        return f

    return w


@case("time in days, same results")
def _():
    d = base.copy()
    d["time"] *= 365.25
    r = sc(bench(d, h=4 * 365.25))
    return f"max C difference {max(abs(a - b) for a, b in zip(r, ref)):.6f}"


@case("duplicate row labels, same results")
def _():
    d = base.copy()
    d.index = np.zeros(len(d), int)
    return f"max C difference {max(abs(a - b) for a, b in zip(sc(bench(d)), ref)):.6f}"


@case("nullable and category column types")
def _():
    d = base.convert_dtypes()
    d["stage"] = d.stage.astype("category")
    d["cohort"] = d.cohort.astype("category")
    return f"max C difference {max(abs(a - b) for a, b in zip(sc(bench(d)), ref)):.6f}"


@case("event as True/False")
def _():
    d = base.copy()
    d["event"] = d.event.astype(bool)
    return f"max C difference {max(abs(a - b) for a, b in zip(sc(bench(d)), ref)):.6f}"


@case("binary feature as True/False")
def _():
    d = base.copy()
    d["marker"] = d.marker.astype(bool)
    return f"max C difference {max(abs(a - b) for a, b in zip(sc(bench(d)), ref)):.6f}"


@case("cohort names are numbers")
def _():
    d = base.copy()
    d["cohort"] = d.cohort.map(dict(A=1, B=2, C=3))
    return f"max C difference {max(abs(a - b) for a, b in zip(sc(bench(d)), ref)):.6f}"


@case("ties: times rounded to full years")
def _():
    d = base.copy()
    d["time"] = np.ceil(d.time)
    r = bench(d, h=4, m=("Cox", "Ridge", "Forest"))
    return f"finite {np.isfinite(sc(r)).all()}"


@case("some times are 0")
def _():
    d = base.copy()
    d.loc[::25, "time"] = 0
    return f"finite {np.isfinite(sc(bench(d))).all()}"


@case("missing values, default")
def _():
    d = base.copy()
    d.loc[::7, "age"] = np.nan
    return bench(d)


@case("missing values, impute")
def _():
    d = base.copy()
    d.loc[::7, "age"] = np.nan
    d.loc[::9, "stage"] = None
    d.loc[::11, "marker"] = np.nan
    return f"finite {np.isfinite(sc(bench(d, missing='impute'))).all()}"


@case("a feature is missing in one complete cohort")
def _():
    d = base.copy()
    d.loc[d.cohort == "B", "age"] = np.nan
    return bench(d, missing="impute")


@case("a nominal group that only one cohort has")
def _():
    d = base.copy()
    d["site"] = np.where((d.cohort == "C") & (np.arange(len(d)) % 3 == 0), "x", "y")
    return f"finite {np.isfinite(sc(bench(d, FE + [F('site', kind='nominal')]))).all()}"


@case("a feature with one value in a cohort")
def _():
    d = base.copy()
    d.loc[d.cohort == "A", "marker"] = 1
    return f"finite {np.isfinite(sc(bench(d))).all()}"


@case("two equal features")
def _():
    d = base.copy()
    d["age2"] = d.age
    return f"finite {np.isfinite(sc(bench(d, FE + [F('age2')]))).all()}"


@case("very large feature values")
def _():
    d = base.copy()
    d["big"] = d.age * 1e9
    return f"finite {np.isfinite(sc(bench(d, [f for f in FE if f.name != 'age'] + [F('big')]))).all()}"


@case("very small cohort (25 patients)")
def _():
    d = pd.concat([base[base.cohort != "C"], base[base.cohort == "C"].head(25)])
    return bench(d)


@case("cohort of 60 patients")
def _():
    d = pd.concat([base[base.cohort != "C"], base[base.cohort == "C"].head(60)])
    return f"finite {np.isfinite(sc(bench(d))).all()}"


@case("a cohort with no event")
def _():
    d = base.copy()
    d.loc[d.cohort == "C", "event"] = 0
    return bench(d)


@case("horizon after all follow-up")
def _():
    return bench(base, h=50.0)


@case("event coded 1/2")
def _():
    d = base.copy()
    d["event"] += 1
    return bench(d)


@case("negative time")
def _():
    d = base.copy()
    d.loc[3, "time"] = -1
    return bench(d)


@case("text in a numeric feature")
def _():
    d = base.copy()
    d["age"] = d.age.astype(str)
    return bench(d)


@case("wrong column name")
def _():
    return bench(base.rename(columns=dict(time="t")))


@case("group not in levels")
def _():
    d = base.copy()
    d.loc[0, "stage"] = "IV"
    return bench(d)


@case("cross_cohort with two cohorts")
def _():
    return bench(base[base.cohort != "C"])


@case("cohort names with space, slash, Unicode; save")
def _():
    d = base.copy()
    d["cohort"] = d.cohort.map(dict(A="Hôpital A / 1", B='B | "x"', C="東京"))
    r = bench(d)
    t = Path(tempfile.mkdtemp())
    r.save(t)
    s = (t / "report.md").read_text()
    return f"saved; table lines broken: {'| B | ' in s}"


@case("one model only; save")
def _():
    r = bench(base, m=["Cox"])
    t = Path(tempfile.mkdtemp())
    r.save(t)
    return r.answer().answer.tolist()


@case("8 cohorts")
def _():
    s = csb.simulate_cohorts({f"c{i}": 90 for i in range(8)}, seed=1)
    r = csb.Benchmark(s, csb.cross_cohort(s), 4.0, models=["Cox", "Ridge"], bootstrap=200, jobs=1).run(
        verbose=False
    )
    t = Path(tempfile.mkdtemp())
    r.save(t)
    return f"answers {len(r.answer())}"


def go(n):
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try:
            o = "OK", str(C[n]())
        except Exception as e:
            o = "ERROR " + type(e).__name__, str(e)
    ws = sorted(
        {
            str(w.message)[:110]
            for w in W
            if not any(k in str(w.message) for k in ("Matplotlib", "pandas version 4", "utcnow"))
        }
    )
    return dict(case=n, result=o[0], detail=o[1][:260], warning=" || ".join(ws)[:300])


if __name__ == "__main__":
    from joblib import Parallel, delayed

    names = list(C)
    T = pd.DataFrame(Parallel(int(sys.argv[2]), backend="multiprocessing")(delayed(go)(n) for n in names))
    T.to_csv(sys.argv[1], index=False)
    for r in T.itertuples():
        print(r.case, "|", r.result, "|", r.detail, "|", r.warning)
