"""The 12 models of studies 1, 2, 3 and 6, exactly as they ran for the paper.

The package `clinical_survival_bench` has the same models with a general interface. The scores agree within 0.003.
"""

import os, warnings, numpy as np, pandas as pd, time as tm

warnings.filterwarnings("ignore")
from lifelines import CoxPHFitter, KaplanMeierFitter
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv

YR = 365.25
KN = np.array([36.0, 50.0, 60.0, 75.0])


def rcs(x):
    k = KN
    p = lambda u: np.clip(u, 0, None) ** 3
    f = lambda j: (
        (
            p(x - k[j])
            - p(x - k[2]) * (k[3] - k[j]) / (k[3] - k[2])
            + p(x - k[3]) * (k[2] - k[j]) / (k[3] - k[2])
        )
        / (k[3] - k[0]) ** 2
    )
    return np.c_[x / 10, f(0), f(1)]


def lin(d):  # age as a spline, for linear models
    s = rcs(d.age.values.astype(float))
    return np.c_[
        s, np.log2(d.nodes + 1), d["size"] == "20-50", d["size"] == ">50", d.grade3, d.er_pos, d.hormon
    ].astype(float)


def raw(d):
    return np.c_[
        d.age,
        np.log2(d.nodes + 1),
        d["size"].map({"<=20": 0, "20-50": 1, ">50": 2}),
        d.grade3,
        d.er_pos,
        d.hormon,
    ].astype(float)


def cut(d, h):
    t = d.time.values.astype(float)
    e = d.event.values.astype(int)
    return np.minimum(t, h), np.where(t > h, 0, e)


def ipcw(d, h):
    """label (event by h) and censoring weight, weights calculated inside each dataset"""
    y = np.zeros(len(d))
    w = np.zeros(len(d))
    ds = d.dataset.values
    T = d.time.values.astype(float)
    E = d.event.values
    for g in np.unique(ds):
        i = ds == g
        t, e = T[i], E[i]
        c = KaplanMeierFitter().fit(t, 1 - e)
        G = lambda x: np.maximum(c.predict(np.asarray(x, float)).values, 0.02)
        ev = (t <= h) & (e == 1)
        al = t > h
        ww = np.zeros(i.sum())
        ww[ev] = 1 / G(np.maximum(t[ev] - 1e-6, 0))
        ww[al] = 1 / max(float(c.predict(h)), 0.02)
        w[i] = ww
        y[i] = ev
    return y, w


GRID = dict(
    L1=[dict(C=c, l1_ratio=1.0) for c in np.logspace(-3, 1, 6)],
    ElasticNet=[dict(C=c, l1_ratio=r) for c in np.logspace(-3, 1, 6) for r in (0.25, 0.5, 0.75)],
    Ridge=[dict(C=c, l1_ratio=0.0) for c in np.logspace(-4, 1, 6)],
    ExtraTrees=[dict(min_samples_leaf=l, max_features=m) for l in (5, 20, 50) for m in (2, 1.0)],
    XGBoost=[dict(max_depth=d, n_estimators=n) for d in (2, 4) for n in (60, 150, 400)],
    CatBoost=[dict(depth=d, iterations=n) for d in (2, 4) for n in (100, 300)],
    LightGBM=[dict(num_leaves=l, n_estimators=n) for l in (4, 12) for n in (60, 150, 400)],
    SVM=[dict(C=c) for c in (0.03, 0.3, 3.0)],
    NeuralNet=[dict(alpha=a) for a in (0.1, 3.0, 30.0)],
    TabICL=[{}],
    Cox=[{}],
    Forest=[dict(min_samples_leaf=l) for l in (15, 50)],
)
MODELS = list(GRID)


def tabicl(tr, y, w, te):
    """no patient weights in TabICL: thin each dataset in proportion to the weight, 4 times, take the mean (no repeated rows)"""
    from tabicl import TabICLClassifier

    ds = tr.dataset.values
    q = w / pd.Series(w).groupby(ds).transform("max").values
    X = raw(tr)
    out = []
    for r in range(4):
        i = np.random.default_rng(r).random(len(q)) < q
        m = TabICLClassifier(
            n_estimators=1,
            random_state=r,
            device="cpu",
            checkpoint_version="tabicl-classifier-v2-20260212.ckpt",
        ).fit(X[i], y[i].astype(int))
        out.append(m.predict_proba(raw(te))[:, 1])
    return np.mean(out, 0)


def fitpred(k, par, tr, te, h):
    """fit on tr, give the predicted risk of an event by h for te"""
    if k == "Cox":
        X = pd.DataFrame(lin(tr))
        X.columns = [f"x{i}" for i in range(X.shape[1])]
        t, e = cut(tr, h)
        m = CoxPHFitter().fit(X.assign(t=t, e=e, ds=tr.dataset.values), "t", "e", strata=["ds"])
        b = m.params_.values
        mu = m._norm_mean[X.columns].values @ b
        s = lin(te) @ b - mu
        B = m.baseline_cumulative_hazard_
        return 1 - np.mean([np.exp(-B[c].dropna().max() * np.exp(s)) for c in B.columns], 0)
    if k == "Forest":
        t, e = cut(tr, h)
        t = np.ceil(t / 30) * 30
        m = RandomSurvivalForest(n_estimators=300, max_features=2, random_state=0, n_jobs=1, **par).fit(
            raw(tr), Surv.from_arrays(e.astype(bool), t)
        )
        return 1 - m.predict_survival_function(raw(te), return_array=True)[:, -1]
    y, w = ipcw(tr, h)
    a = w > 0
    if k == "TabICL":
        return tabicl(tr[a], y[a], w[a], te)
    tr = tr[a]
    y = y[a].astype(int)
    w = w[a]
    if k in ("L1", "ElasticNet", "Ridge"):
        s = StandardScaler().fit(lin(tr))
        return (
            LogisticRegression(solver="saga", max_iter=10000, random_state=0, **par)
            .fit(s.transform(lin(tr)), y, sample_weight=w)
            .predict_proba(s.transform(lin(te)))[:, 1]
        )
    if k == "ExtraTrees":
        return (
            ExtraTreesClassifier(500, random_state=0, n_jobs=1, **par)
            .fit(raw(tr), y, sample_weight=w)
            .predict_proba(raw(te))[:, 1]
        )
    if k == "XGBoost":
        from xgboost import XGBClassifier

        return (
            XGBClassifier(
                learning_rate=0.05, subsample=0.8, min_child_weight=5, n_jobs=1, random_state=0, **par
            )
            .fit(raw(tr), y, sample_weight=w)
            .predict_proba(raw(te))[:, 1]
            .astype(float)
        )
    if k == "CatBoost":
        from catboost import CatBoostClassifier

        return (
            CatBoostClassifier(
                learning_rate=0.05, verbose=0, thread_count=1, random_seed=0, allow_writing_files=False, **par
            )
            .fit(raw(tr), y, sample_weight=w)
            .predict_proba(raw(te))[:, 1]
        )
    if k == "LightGBM":
        from lightgbm import LGBMClassifier

        return (
            LGBMClassifier(
                learning_rate=0.05, min_child_samples=20, n_jobs=1, verbose=-1, random_state=0, **par
            )
            .fit(raw(tr), y, sample_weight=w)
            .predict_proba(raw(te))[:, 1]
        )
    s = StandardScaler().fit(raw(tr))
    Z = s.transform(raw(tr))
    Q = s.transform(raw(te))
    if k == "SVM":
        f = lambda i: SVC(gamma="scale", **par).fit(Z[i], y[i], sample_weight=w[i])
        dv = np.zeros(len(y))
        for u, v in StratifiedKFold(3, shuffle=True, random_state=0).split(Z, y):
            dv[v] = f(u).decision_function(Z[v])
        P = LogisticRegression(C=1e4).fit(dv[:, None], y, sample_weight=w)
        return P.predict_proba(f(np.arange(len(y))).decision_function(Q)[:, None])[:, 1]
    if k == "NeuralNet":
        return np.mean(
            [
                MLPClassifier((16,), solver="lbfgs", max_iter=500, random_state=r, **par)
                .fit(Z, y, sample_weight=w)
                .predict_proba(Q)[:, 1]
                for r in range(3)
            ],
            0,
        )


def folds(d, h):
    y, w = ipcw(d, h)
    s = d.dataset.astype(str) + (y + 2 * (w == 0)).astype(int).astype(str)
    return list(StratifiedKFold(5, shuffle=True, random_state=0).split(d, s))


def cvpred(k, par, d, h):
    o = np.zeros(len(d))
    for u, v in folds(d, h):
        o[v] = fitpred(k, par, d.iloc[u], d.iloc[v], h)
    return o


def wll(p, y, w):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -(w * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum() / w.sum()


def job(k, src, h_y, A):
    """tune on the training data, cross-validated predictions, and predictions for every other dataset"""
    t0 = tm.time()
    h = h_y * YR
    tr = A[A.dataset.isin(src)].reset_index(drop=True)
    y, w = ipcw(tr, h)
    best = None
    for par in GRID[k]:
        o = cvpred(k, par, tr, h)
        l = wll(o, y, w)
        if best is None or l < best[0]:
            best = (l, par, o)
    out = {
        d: fitpred(k, best[1], tr, A[A.dataset == d].reset_index(drop=True), h)
        for d in ["Rotterdam", "GBSG2", "METABRIC"]
        if d not in src
    }
    return dict(
        model=k,
        src="+".join(src),
        h=h_y,
        par=best[1],
        cv_ll=best[0],
        oof=best[2],
        pred=out,
        sec=tm.time() - t0,
    )
