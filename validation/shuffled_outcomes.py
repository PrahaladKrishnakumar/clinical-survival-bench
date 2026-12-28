"""Test 5: outcomes shuffled between the patients of each cohort. No model can be truly better than another."""

import sys, warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from study import HERE, data

import clinical_survival_bench as csb


def one(name, s):
    warnings.filterwarnings("ignore")
    d, h = data(name)
    g = np.random.default_rng([99, s])
    d.time, d.event = d.time.copy(), d.event.copy()
    for c in d.cohorts:
        r = d.rows(c)
        p = g.permutation(r)
        d.time[r], d.event[r] = d.time[p].copy(), d.event[p].copy()
    r = csb.Benchmark(d, csb.cross_cohort(d), h, models=["Cox", "Ridge"], jobs=1).run(verbose=False)
    return (
        r.differences().assign(data=name, rep=s),
        r.answer().assign(data=name, rep=s),
        r.scores().assign(data=name, rep=s),
    )


if __name__ == "__main__":
    Z = Parallel(int(sys.argv[1]))(delayed(one)(n, s) for n in ("lung", "aids") for s in range(20))
    D, A, S = [pd.concat([z[i] for z in Z]) for i in range(3)]
    D.to_csv(HERE / "res" / "null_differences.csv", index=False)
    A.to_csv(HERE / "res" / "null_answers.csv", index=False)
    D = D[(D.test != "All test cohorts") & (D.minus != "")]
    print(sorted(D.test.unique()))
    D["out"] = (D.low > 0) | (D.high < 0)
    print(D.groupby(["metric", "model"]).out.agg(["mean", "size"]))
    print(D.groupby(["metric", "data"]).out.mean())
    print(A.answer.value_counts())
    print(S[S.model.isin(["Cox", "Ridge"])].groupby(["data", "model"])[["c_index", "auc"]].mean())
