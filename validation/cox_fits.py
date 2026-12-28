"""How large is the slope of the likelihood at right and wrong fits? Does the corrected model find the optimum?"""

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lifelines import CoxPHFitter
from lifelines.exceptions import ConvergenceError
from scipy.optimize import minimize
from study import HERE, data

import clinical_survival_bench.models as M
from clinical_survival_bench.censoring import cut_at
from clinical_survival_bench.features import Encoder


def two(name, n, s):
    warnings.filterwarnings("ignore")
    d, h = data(name)
    g = np.random.default_rng([5, s, n])
    c = d.cohorts[s % len(d.cohorts)]
    r = g.choice(d.rows(c), n, replace=False)
    A = Encoder(d.features).fit(d.X.iloc[r]).linear(d.X.iloc[r])
    k = A.std(0) > 0
    t, e = cut_at(d.time[r], d.event[r], h)
    if e.sum() < 5:
        return []
    C = A[:, k] - A[:, k].mean(0)
    sd = C.std(0, ddof=1)
    fr = pd.DataFrame(C).add_prefix("x").assign(_time=t, _event=e, _cohort="a")
    R = []
    for p in (0, 0.1):
        F = M._cox_loss(C / sd, t, e, np.full(n, "a"), p)
        best = minimize(F, np.zeros(k.sum()), jac=True, method="BFGS").fun
        try:
            b = CoxPHFitter(penalizer=p).fit(fr, "_time", "_event", strata=["_cohort"]).params_.values * sd
            v, q = F(b)
            R.append(
                dict(data=name, n=n, rep=s, what=f"lifelines {p}", gap=(v - best) * n, slope=abs(q).max())
            )
        except ConvergenceError:
            pass
    try:
        m = M.Cox()._fit(fr)
        b = m.params_.values * sd
        p = m.penalizer
        F = M._cox_loss(C / sd, t, e, np.full(n, "a"), p)
        R.append(
            dict(
                data=name,
                n=n,
                rep=s,
                what=f"corrected {p}",
                gap=(F(b)[0] - minimize(F, np.zeros(k.sum()), jac=True, method="BFGS").fun) * n,
                slope=abs(F(b)[1]).max(),
            )
        )
    except RuntimeError:
        R.append(dict(data=name, n=n, rep=s, what="corrected FAILED", gap=np.nan, slope=np.nan))
    return R


if __name__ == "__main__":
    J = [
        (x, n, s)
        for x in ("colorectal", "wilms", "aids", "lung", "pbc", "colon_trial", "veteran")
        for n in (25, 50, 100)
        for s in range(60)
    ]
    T = pd.DataFrame(sum(Parallel(2)(delayed(two)(*j) for j in J), []))
    T.to_csv(HERE / "res" / "cox_fits.csv", index=False)
    T["wrong"] = T.gap > 0.01
    print(
        T.groupby(["what", "wrong"])
        .agg(n=("n", "size"), gap=("gap", "max"), slope_min=("slope", "min"), slope_max=("slope", "max"))
        .to_string()
    )
