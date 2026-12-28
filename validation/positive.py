"""Added test (not in the plan): the effects are equal in all cohorts and the training cohorts are small.
Combined data is then truly better. Does the package say so?"""

import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from study import HERE

import clinical_survival_bench as csb

F = [csb.Feature(f"x{i}") for i in range(12)]


def one(s, n):
    warnings.filterwarnings("ignore")
    g = np.random.default_rng([31, s, n])
    P = []
    for c, m in (("A", n), ("B", n), ("C", n), ("test", 1500)):
        x = g.normal(size=(m, 12))
        t = g.exponential(1 / (0.12 * np.exp(x @ np.r_[np.full(6, 0.25), np.zeros(6)])))
        q = g.uniform(2, 12, m)
        P.append(
            pd.DataFrame(x, columns=[f.name for f in F]).assign(
                cohort=c, time=np.minimum(t, q), event=(t <= q) * 1
            )
        )
    d = csb.SurvivalData(pd.concat(P, ignore_index=True), F)
    T = [t for t in csb.cross_cohort(d).tasks if t.test_cohort == "test"]
    T = [t for t in T if "same size" not in t.arm]
    des = csb.Design(
        "positive control", "cross-cohort", T, [csb.Comparison("", "test", "combined", a) for a in "ABC"]
    )
    r = csb.Benchmark(d, des, 5.0, models=["Cox", "Ridge"], jobs=1, bootstrap=500).run(verbose=False)
    D = r.differences()
    return dict(
        n=n,
        rep=s,
        answer=r.answer().answer.iloc[0],
        mean_gain=D[(D.model == r.main_model) & (D.metric == "c_index")].difference.mean(),
    )


if __name__ == "__main__":
    T = pd.DataFrame(Parallel(1)(delayed(one)(s, n) for n in (60, 120, 400) for s in range(20)))
    T.to_csv(HERE / "res" / "positive.csv", index=False)
    print(pd.crosstab(T.n, T.answer))
    print(T.groupby("n").mean_gain.mean())
