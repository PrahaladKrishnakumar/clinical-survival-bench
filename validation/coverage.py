"""Test 6: simulated studies with a known true difference. How often does the 95% interval contain it?"""

import sys, warnings, ast

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lifelines.utils import concordance_index
from sklearn.metrics import roc_auc_score
from study import HERE

import clinical_survival_bench as csb
from clinical_survival_bench.benchmark import _fit_predict

H = 5.0
F = [
    csb.Feature("x1"),
    csb.Feature("x2"),
    csb.Feature("x3", kind="binary"),
    csb.Feature("x4", kind="nominal"),
]
BETA = dict(
    A=[0.6, 0.0, 0.5, 0.0], B=[0.2, 0.5, 0.2, 0.4], C=[0.5, 0.3, 0.4, 0.2]
)  # different effects, so the true differences are not 0


def make(g, c, n):
    x = np.c_[g.normal(size=n), g.normal(size=n), g.random(n) < 0.4]
    k = g.choice(["a", "b", "c"], n)
    b = BETA[c]
    t = g.exponential(1 / (0.1 * np.exp(x @ np.array(b[:3]) + b[3] * (k == "b") - 0.3)))
    q = g.uniform(1, 12, n)
    return pd.DataFrame(
        dict(
            cohort=c,
            x1=x[:, 0],
            x2=x[:, 1],
            x3=x[:, 2],
            x4=k,
            time=np.minimum(t, q),
            event=(t <= q) * 1,
            true=t,
        )
    )


def one(s):
    warnings.filterwarnings("ignore")
    g = np.random.default_rng([7, s])
    small = pd.concat([make(g, "A", 200), make(g, "B", 200), make(g, "C", 300)], ignore_index=True)
    big = make(g, "C", 40000)
    d = csb.SurvivalData(small, F)
    T = [t for t in csb.cross_cohort(d).tasks if t.test_cohort == "C"]
    des = csb.Design(
        "one test cohort",
        "coverage",
        T,
        [csb.Comparison("", "C", "combined", "A"), csb.Comparison("", "C", "combined", "B")],
    )
    r = csb.Benchmark(d, des, H, models=["Cox", "Ridge"], jobs=1).run(verbose=False)
    D = r.differences()
    S = r.scores()
    al = csb.SurvivalData(pd.concat([small, big], ignore_index=True), F)
    te = np.arange(len(small), len(al))
    true = {}
    for t in T:
        rk = {}
        for m in csb.get_models(["Cox", "Ridge"]):
            q = r.settings[(r.settings.train == t.arm) & (r.settings.model == m.name)].settings.iloc[0]
            rk[m.name] = _fit_predict(al, m, ast.literal_eval(q), t.train, te, H)
        for m, p in rk.items():
            y = big.true.values <= H
            tt = np.minimum(big.time, H)
            ee = np.where(big.time > H, 0, big.event)
            true[t.arm, m, "c_index"] = concordance_index(tt, -p, ee)
            true[t.arm, m, "auc"] = roc_auc_score(y, p)
            true[t.arm, m, "brier"] = ((y - p) ** 2).mean()
    o = []
    for x in D[D.model.isin(["Cox", "Ridge"]) & (D.test == "C")].itertuples():
        v = true[x.train, x.model, x.metric] - true[x.minus, x.model, x.metric]
        o.append(
            dict(
                rep=s,
                what="difference",
                train=x.train,
                minus=x.minus,
                model=x.model,
                metric=x.metric,
                estimate=x.difference,
                low=x.low,
                high=x.high,
                true=v,
            )
        )
    for x in S[S.model.isin(["Cox", "Ridge"])].to_dict("records"):
        for k in ("c_index", "auc", "brier"):
            o.append(
                dict(
                    rep=s,
                    what="score",
                    train=x["train"],
                    minus="",
                    model=x["model"],
                    metric=k,
                    estimate=x[k],
                    low=x[k + "_low"],
                    high=x[k + "_high"],
                    true=true[x["train"], x["model"], k],
                )
            )
    return o


if __name__ == "__main__":
    n = int(sys.argv[2])
    Z = pd.DataFrame(sum(Parallel(int(sys.argv[1]))(delayed(one)(s) for s in range(n)), []))
    Z.to_csv(HERE / "res" / "coverage.csv", index=False)
    Z["cover"] = (Z.low <= Z.true) & (Z.true <= Z.high)
    Z["bias"] = Z.estimate - Z.true
    print(Z.groupby(["what", "metric", "model"])[["cover", "bias", "true"]].mean().round(4))
    print(Z.groupby("what").cover.mean(), len(Z))
