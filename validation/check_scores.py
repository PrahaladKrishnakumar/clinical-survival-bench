"""Test 2 and 3: scores of all predictions against scikit-survival, and Cox against an independent fit."""

import sys, warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sksurv.linear_model import CoxPHSurvivalAnalysis as SKCox
from sksurv.metrics import brier_score as bs
from sksurv.metrics import concordance_index_censored as cic
from sksurv.metrics import cumulative_dynamic_auc as cda
from sksurv.util import Surv
from study import HERE, data, design, models

from clinical_survival_bench.features import Encoder
from clinical_survival_bench.models import Cox


def cut(d, r, h):
    return np.minimum(d.time[r], h), np.where(d.time[r] > h, 0, d.event[r])


def direct(y, w, p):  # AUC from its definition: all pairs with weights, a tie counts one half
    a, b = (y == 1) & (w > 0), (y == 0) & (w > 0)
    o = np.argsort(p[b], kind="stable")
    q, v = p[b][o], np.r_[0, np.cumsum(w[b][o])]
    lo, hi = v[np.searchsorted(q, p[a], "left")], v[np.searchsorted(q, p[a], "right")]
    return (w[a] * (lo + hi) / 2).sum() / (w[a].sum() * v[-1])


def one(name, kind, n_cox=6):
    d, h = data(name)
    out = HERE / "res" / f"{name}_{kind}"
    P = pd.read_csv(out / "tables" / "predictions.csv.gz")
    S = pd.read_csv(out / "tables" / "scores.csv")
    P["group"] = P.group.fillna("")
    S["group"] = S.group.fillna("")
    M = [m for m in models(name)]
    R = []
    LAB = d.labels(h, np.arange(len(d.time)))
    whole = {c: Surv.from_arrays(d.event[d.rows(c)] == 1, d.time[d.rows(c)]) for c in d.cohorts}
    for (g, te, tr, sp), q in P.groupby(["group", "test", "train", "split"], sort=False):
        r = q.row.values
        t, e = cut(d, r, h)
        y = Surv.from_arrays(d.event[r] == 1, d.time[r])
        for m in M:
            p = q[m].values
            row = dict(
                group=g, test=te, train=tr, split=sp, model=m, c_index=cic(e == 1, t, p, tied_tol=0)[0]
            )
            try:
                row["auc"] = cda(whole[te], y, p, [h])[0][0]
            except ValueError as x:
                row["auc"] = np.nan
            row["auc_def"] = direct(*[v[r] for v in LAB], p)
            row["brier"] = bs(whole[te], y, (1 - p)[:, None], [h])[1][0]
            R.append(row)
    R = (
        pd.DataFrame(R)
        .groupby(["group", "test", "train", "model"])[["c_index", "auc", "brier", "auc_def"]]
        .mean()
        .reset_index()
    )
    X = S.merge(R, on=["group", "test", "train", "model"], suffixes=("", "_sk"))
    assert len(X) == len(R)
    o = dict(
        data=name,
        design=kind,
        scores=len(X),
        nan_auc=int(X.auc_sk.isna().sum()),
        auc_def=float((X.auc - X.auc_def).abs().max()),
        **{k: float((X[k] - X[k + "_sk"]).abs().max()) for k in ("c_index", "auc", "brier")},
    )
    D = []
    for t in design(d, h, kind).tasks:  # Cox, training sets of one cohort only (no strata), same columns
        if len(set(d.cohort[t.train])) > 1 or t.split > 4:
            continue
        enc = Encoder(d.features).fit(d.X.iloc[t.train])
        A, B = enc.linear(d.X.iloc[t.train]), enc.linear(d.X.iloc[t.test])
        k = A.std(0) > 0
        mu, sd = A[:, k].mean(0), A[:, k].std(0)
        tt, ee = cut(d, t.train, h)
        fr = pd.DataFrame(A[:, k] - mu).add_prefix("x").assign(_time=tt, _event=ee, _cohort="a")
        if Cox()._fit(fr).penalizer > 0:
            D.append(dict(ref="ridge"))
            continue  # no finite normal solution
        try:
            f = SKCox(ties="efron", alpha=0, n_iter=200).fit(
                (A[:, k] - mu) / sd, Surv.from_arrays(ee == 1, tt)
            )
        except Exception as x:
            D.append(dict(ref=str(x)[:50]))
            continue
        s = 1 - np.array([fn(min(h, fn.x[-1])) for fn in f.predict_survival_function((B[:, k] - mu) / sd)])
        q = (
            P[(P.group == t.group) & (P.test == t.test_cohort) & (P.train == t.arm) & (P.split == t.split)]
            .set_index("row")
            .loc[t.test, "Cox"]
            .values
        )
        T, E = cut(d, t.test, h)
        D.append(
            dict(
                test=t.test_cohort,
                train=t.arm,
                dC=abs(cic(E == 1, T, s, tied_tol=0)[0] - cic(E == 1, T, q, tied_tol=0)[0]),
                dr=np.abs(s - q).max(),
            )
        )
    D = pd.DataFrame(D)
    if "dC" in D:
        o.update(
            cox_fits=int(D.dC.notna().sum()),
            cox_no_ref=int(D.dC.isna().sum()),
            cox_dC=D.dC.max(),
            cox_drisk=D.dr.max(),
        )
    return o, D


if __name__ == "__main__":
    J = [a.split("_") if a.count("_") == 1 else a.rsplit("_", 1) for a in sys.argv[1:]]
    Z = Parallel(int(1))(delayed(one)(*j) for j in J)
    T = pd.DataFrame([z[0] for z in Z])
    print(T.to_string())
    for j, z in zip(J, Z):
        w = z[1]
        if "dC" in w:
            print(j, w.sort_values("dr", ascending=False).head(3).to_string())
    f = HERE / "res" / "check_scores.csv"
    T.to_csv(f, mode="a", header=not f.exists(), index=False)
