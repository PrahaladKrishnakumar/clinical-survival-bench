"""Study 1: does a Cox model that learns from two cohorts work in the third? Factor effects and checks."""

from settings import *
import time as tm
from style import apply_figure_style, panel_letter, goodness_arrow
from clinical_survival_bench.datasets import _metabric
import numpy as np, pandas as pd

A = table()
F, CACHE = folder("1_transfer")
Y = 5 * 365.25


def km(t, e, at):
    s = 1
    for u in np.unique(t[(e == 1) & (t <= at)]):
        s *= 1 - ((t == u) & (e == 1)).sum() / (t >= u).sum()
    return s


def rkm(t, e):  # reverse KM median
    s = 1
    for u in np.unique(t[e == 0]):
        s *= 1 - ((t == u) & (e == 0)).sum() / (t >= u).sum()
        if s <= 0.5:
            return u / 365.25


rows = {}
for d, g in list(A.groupby("dataset", sort=False)) + [("Total", A)]:
    t, e = g.time.values.astype(float), g.event.values
    rows[d] = dict(
        patients=len(g),
        events=e.sum(),
        events_5y=((t <= Y) & (e == 1)).sum(),
        median_followup_y=round(rkm(t, e), 1),
        RFS5=round(100 * km(t, e, Y), 1),
        RFS5_nodepos=round(100 * km(*[x[g.nodes.values > 0] for x in (t, e)], Y), 1),
        age_med=g.age.median(),
        post_meno=100 * g.meno.mean(),
        node_pos=100 * (g.nodes > 0).mean(),
        nodes_mean=g.nodes.mean(),
        size_le20=100 * (g["size"] == "<=20").mean(),
        size_20_50=100 * (g["size"] == "20-50").mean(),
        size_gt50=100 * (g["size"] == ">50").mean(),
        grade3=100 * g.grade3.mean(),
        er_pos=100 * g.er_pos.mean(),
        pr_pos=100 * g.pr_pos.mean(),
        hormon=100 * g.hormon.mean(),
        chemo=100 * g.chemo.mean() if d != "Total" else np.nan,
    )
T = pd.DataFrame(rows).round(1)
print(T.to_string())
T.to_csv(F / "table1_comparison.csv")
pd.DataFrame(_metabric(DATA)[1], columns=["step", "n"]).to_csv(F / "metabric_selection.csv", index=False)
from lifelines import CoxPHFitter, KaplanMeierFitter
from scipy import stats
from sksurv.metrics import concordance_index_censored as cic
from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
from sksurv.util import Surv
from sklearn.model_selection import StratifiedKFold
from joblib import Parallel, delayed

Y5 = 5 * 365.25
DS = ["Rotterdam", "GBSG2", "METABRIC"]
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


def design(d, er="er_pos"):
    s = rcs(d.age.values.astype(float))
    return pd.DataFrame(
        dict(
            age1=s[:, 0],
            age2=s[:, 1],
            age3=s[:, 2],
            lnodes=np.log2(d.nodes.values + 1),
            size2050=(d["size"] == "20-50").values * 1.0,
            size50=(d["size"] == ">50").values * 1.0,
            grade3=d.grade3.values * 1.0,
            er_pos=d[er].values * 1.0,
            hormon=d.hormon.values * 1.0,
        ),
        index=d.index,
    )


def outc(d, h=Y5, lib=False):
    t = (d.time_lib if lib else d.time).values.astype(float)
    e = (d.event_lib if lib else d.event).values.astype(int)
    if h:
        e = np.where(t > h, 0, e)
        t = np.minimum(t, h)
    return t, e


def fit(d, cols=None, er="er_pos", h=Y5, lib=False):
    X = design(d, er)
    X = X[cols] if cols else X
    t, e = outc(d, h, lib)
    f = X.assign(t=t, e=e, ds=d.dataset.values)
    return CoxPHFitter().fit(f, "t", "e", strata=["ds"]), list(X)


def lp(m, cols, d, er="er_pos"):
    return design(d, er)[cols].values @ m.params_[cols].values


def cidx(d, s, h=Y5, lib=False):
    t, e = outc(d, h, lib)
    return cic(e.astype(bool), t, s)[0]


def slope(d, s, h=Y5, lib=False):
    t, e = outc(d, h, lib)
    m = CoxPHFitter().fit(pd.DataFrame(dict(s=s, t=t, e=e)), "t", "e")
    return m.params_["s"], m.standard_errors_["s"]


def pred5(m, cols, s):
    b = m.baseline_cumulative_hazard_  # at centred covariates
    c = (m._norm_mean[cols].values * m.params_[cols].values).sum()
    H = [b[k].loc[:Y5].max() for k in b.columns]
    return 1 - np.mean([np.exp(-h * np.exp(s - c)) for h in H], axis=0), H


def km5(d):
    t, e = outc(d, None)
    return 1 - float(KaplanMeierFitter().fit(t, e).predict(Y5))


def lodo(A, te, cols=None, er="er_pos", h=Y5, lib=False):
    tr = A[A.dataset != te]
    d = A[A.dataset == te].reset_index(drop=True)
    m, c = fit(tr, cols, er, h, lib)
    s = lp(m, c, d, er)
    return d, s, m, c


rng = np.random.default_rng(0)
res = []
LP = {}


def homecv(d, cols=None, rep=10):
    d = d.reset_index(drop=True)
    L = np.zeros((rep, len(d)))
    for r in range(rep):
        for a, b in StratifiedKFold(5, shuffle=True, random_state=r).split(d, outc(d)[1]):
            m, c = fit(d.iloc[a], cols)
            L[r, b] = lp(m, c, d.iloc[b]) - 0
    return L.mean(0)


def boots(d, ss, B=1000, seed=1):
    rg = np.random.default_rng(seed)
    t, e = outc(d)
    out = []
    for _ in range(B):
        i = rg.integers(0, len(d), len(d))
        out.append([cic(e[i].astype(bool), t[i], s[i])[0] for s in ss])
    return np.array(out)


def raw(d):
    return np.c_[
        d.age,
        np.log2(d.nodes + 1),
        d["size"].map({"<=20": 0, "20-50": 1, ">50": 2}),
        d.grade3,
        d.er_pos,
        d.hormon,
    ].astype(float)


def one(te):
    d, s, m, c = lodo(A, te)
    tr = A[A.dataset != te]
    p, H = pred5(m, c, s)
    s_n = lodo(A, te, ["lnodes"])[1]
    hm = homecv(A[A.dataset == te])
    t, e = outc(tr)
    yt = Surv.from_arrays(e.astype(bool), t)
    gbm = (
        GradientBoostingSurvivalAnalysis(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=2,
            subsample=0.5,
            min_samples_leaf=20,
            random_state=0,
        )
        .fit(raw(tr), yt)
        .predict(raw(d))
    )
    rsf = (
        RandomSurvivalForest(
            n_estimators=500, min_samples_leaf=20, max_features="sqrt", random_state=0, n_jobs=1
        )
        .fit(raw(tr), yt)
        .predict(raw(d))
    )
    ss = dict(cox=s, home=hm, nodes=s_n, gbm=gbm, rsf=rsf)
    B = boots(d, list(ss.values()))
    r = dict(test=te, n=len(d), events5=outc(d)[1].sum())
    for j, k in enumerate(ss):
        r["C_" + k] = cidx(d, ss[k])
        r[f"C_{k}_lo"], r[f"C_{k}_hi"] = np.percentile(B[:, j], [2.5, 97.5])
        if k != "cox":
            q = B[:, 0] - B[:, j]
            r["cox_minus_" + k] = r["C_cox"] - r["C_" + k]
            r[f"cox_minus_{k}_lo"], r[f"cox_minus_{k}_hi"] = np.percentile(q, [2.5, 97.5])
    b, se = slope(d, s)
    r.update(slope=b, slope_lo=b - 1.96 * se, slope_hi=b + 1.96 * se, obs5=km5(d), pred5=p.mean())
    r["OE"] = r["obs5"] / r["pred5"]
    d = d.assign(lp=s, p5=p, lp_home=hm, s_gbm=gbm, s_rsf=rsf, s_nodes=s_n)
    return r, d


t0 = tm.time()
out = Parallel(min(3, JOBS))(delayed(one)(te) for te in DS)
print("s", tm.time() - t0)
main = pd.DataFrame([o[0] for o in out])
preds = pd.concat([o[1] for o in out])
main.to_csv(F / "main_transfer_results.csv", index=False)
preds.to_csv(CACHE / "preds.csv", index=False)
print(main.set_index("test").T.round(3).to_string())

# effects per dataset, meta-analysis
con = {
    "Age 35 vs 55": ("age", 35, 55),
    "Age 75 vs 55": ("age", 75, 55),
    "Nodes: doubling of (n+1)": "lnodes",
    "Size 20-50 vs up to 20 mm": "size2050",
    "Size >50 vs up to 20 mm": "size50",
    "Grade 3 vs 1-2": "grade3",
    "ER positive": "er_pos",
    "Hormone therapy": "hormon",
}


def eff(d, h=Y5):
    m, c = fit(d, h=h)
    b = m.params_[c].values
    V = m.variance_matrix_.loc[c, c].values
    o = {}
    for k, v in con.items():
        w = np.zeros(len(c))
        if isinstance(v, tuple):
            w[:3] = (rcs(np.array([float(v[1])])) - rcs(np.array([float(v[2])])))[0]
        else:
            w[c.index(v)] = 1
        o[k] = (w @ b, np.sqrt(w @ V @ w))
    return o


def dl(b, s):
    w = 1 / s**2
    m = (w * b).sum() / w.sum()
    Q = (w * (b - m) ** 2).sum()
    k = len(b)
    t2 = max(0, (Q - (k - 1)) / (w.sum() - (w**2).sum() / w.sum()))
    w2 = 1 / (s**2 + t2)
    mu = (w2 * b).sum() / w2.sum()
    return mu, w2.sum() ** -0.5, t2, max(0, (Q - (k - 1)) / Q) * 100 if Q > 0 else 0


E = {d: eff(A[A.dataset == d]) for d in DS}
X = design(A)
t, e = outc(A)
base = X.assign(t=t, e=e, ds=A.dataset)
L0 = CoxPHFitter().fit(base, "t", "e", strata=["ds"]).log_likelihood_
grp = {
    "Age": ["age1", "age2", "age3"],
    "Nodes": ["lnodes"],
    "Size": ["size2050", "size50"],
    "Grade 3": ["grade3"],
    "ER positive": ["er_pos"],
    "Hormone therapy": ["hormon"],
}
I = []
for g, cs in grp.items():
    f = base.copy()
    for ds in DS[1:]:
        for c in cs:
            f[c + "_" + ds] = f[c] * (f.ds == ds)
    ll = CoxPHFitter().fit(f, "t", "e", strata=["ds"]).log_likelihood_
    k = 2 * len(cs)
    I.append(dict(factor=g, chi2=2 * (ll - L0), df=k, p=stats.chi2.sf(2 * (ll - L0), k)))
I = pd.DataFrame(I)
o = I.p.argsort().values
a = np.empty(6)
a[o] = np.minimum(1, np.maximum.accumulate(I.p.values[o] * (6 - np.arange(6))))
I["p_holm"] = a
print(I.to_string())
I.to_csv(F / "interaction_tests.csv", index=False)
M = []
for k in con:
    b = np.array([E[d][k][0] for d in DS])
    s = np.array([E[d][k][1] for d in DS])
    mu, se, t2, i2 = dl(b, s)
    r = dict(factor=k)
    for d, x, y in zip(DS, b, s):
        r[d] = np.exp(x)
        r[d + "_lo"] = np.exp(x - 1.96 * y)
        r[d + "_hi"] = np.exp(x + 1.96 * y)
    r.update(pooled=np.exp(mu), pooled_lo=np.exp(mu - 1.96 * se), pooled_hi=np.exp(mu + 1.96 * se), I2=i2)
    M.append(r)
M = pd.DataFrame(M)
print(M.round(2).to_string())
M.to_csv(F / "factor_effects.csv", index=False)


# sensitivity
def summ(name, A_, er="er_pos", h=Y5, lib=False, tes=DS, cols=None):
    o = []
    for te in tes:
        d, s, m, c = lodo(A_, te, cols, er, h, lib)
        b, se = slope(d, s, h, lib)
        o.append(
            dict(
                check=name,
                test=te,
                n=len(d),
                C=cidx(d, s, h, lib),
                slope=b,
                lo=b - 1.96 * se,
                hi=b + 1.96 * se,
            )
        )
    return o


S = (
    summ("main", A)
    + summ("node-positive only", A[A.nodes > 0].reset_index(drop=True))
    + summ("ER limit 20", A, er="er_pos20")
    + summ("late Rotterdam deaths counted", A, lib=True)
    + summ("full follow-up", A, h=None)
    + summ(
        "no hormone therapy",
        A,
        cols=["age1", "age2", "age3", "lnodes", "size2050", "size50", "grade3", "er_pos"],
    )
)
# imputation of METABRIC
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

W = _metabric(DATA, complete=False)[0].reset_index(drop=True)
cc = ["age", "size_mm", "grade3", "nodes", "er_pos", "hormon", "chemo", "pr_pos", "event", "time"]
Z = W[cc].copy()
Z["nodes"] = np.log2(Z.nodes + 1)
Z["time"] = np.log(Z.time)
Z["size_mm"] = np.log(Z.size_mm)
im = []
for r in range(10):
    q = pd.DataFrame(
        IterativeImputer(sample_posterior=True, random_state=r, max_iter=15).fit_transform(Z), columns=cc
    )
    w = W.copy()
    w["nodes"] = np.where(W.nodes.isna(), np.clip(np.round(2**q.nodes - 1), 0, 45), W.nodes)
    w["grade3"] = np.where(W.grade3.isna(), (q.grade3 >= 0.5) * 1, W.grade3)
    mm = np.exp(q.size_mm)
    w["size"] = np.select([mm <= 20, mm <= 50], ["<=20", "20-50"], ">50")
    im += summ("imputed", pd.concat([A[A.dataset != "METABRIC"], w[A.columns]], ignore_index=True))
im = (
    pd.DataFrame(im).groupby(["check", "test"], sort=False).mean(numeric_only=True).reset_index()
)  # interval shown = mean of the ten intervals
S = pd.concat([pd.DataFrame(S), im])
print(S.round(3).to_string())
S.to_csv(F / "sensitivity.csv", index=False)
# recalibrated baseline is trivial; exploratory: effect by period
P = []
for d in DS + ["All"]:
    g = A if d == "All" else A[A.dataset == d]
    for a, b in [(0, 2), (2, 5), (5, 10)]:
        q = g[g.time > a * 365.25].reset_index(drop=True)
        t = q.time.values
        ev = q.event.values
        ev = np.where(t > b * 365.25, 0, ev)
        t = np.minimum(t, b * 365.25) - a * 365.25
        if ev.sum() < 30:
            continue
        X = design(q)
        m = CoxPHFitter().fit(X.assign(t=t, e=ev, ds=q.dataset), "t", "e", strata=["ds"])
        for v in ["er_pos", "grade3", "lnodes"]:
            x, y = m.params_[v], m.standard_errors_[v]
            P.append(
                dict(
                    dataset=d,
                    period=f"{a}-{b} y",
                    factor=v,
                    events=ev.sum(),
                    HR=np.exp(x),
                    lo=np.exp(x - 1.96 * y),
                    hi=np.exp(x + 1.96 * y),
                )
            )
P = pd.DataFrame(P)
print(P.round(2).to_string())
P.to_csv(F / "effects_by_period_exploratory.csv", index=False)
# naive row pooling vs stratified, calibration table by fifth
c = preds.groupby("dataset").apply(
    lambda g: (
        g.assign(q=pd.qcut(g.p5, 5, labels=False))
        .groupby("q")
        .apply(lambda h: pd.Series(dict(n=len(h), pred=h.p5.mean(), obs=km5(h))))
    )
)
print(c.round(3))
c.to_csv(F / "calibration_fifths.csv")
import os
import matplotlib.pyplot as plt

apply_figure_style()
COL = dict(Rotterdam="#0072B2", GBSG2="#D55E00", METABRIC="#6A3D9A")
MK = dict(Rotterdam="o", GBSG2="s", METABRIC="^")
LS = dict(Rotterdam="-", GBSG2="--", METABRIC="-.")


def grab(fn, fig):
    fig.savefig(F / fn)
    plt.close(fig)


# Methods: fig1_survival.png
# 1. Relapse-free survival is the time to the first relapse or death from any cause.
# 2. Kaplan-Meier curves with 95% confidence bands for each dataset.
# 3. Panel b keeps only patients with cancer in the lymph nodes.
# 4. The table gives the number of patients still followed.
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.6), sharey=True)
fig.subplots_adjust(bottom=0.36, wspace=0.12, left=0.13)
for a, (ttl, g0) in zip(ax, [("All patients", A), ("Node-positive patients only", A[A.nodes > 0])]):
    for j, d in enumerate(DS):
        g = g0[g0.dataset == d]
        t = g.time / 365.25
        km = KaplanMeierFitter().fit(t, g.event)
        s = km.survival_function_.iloc[:, 0]
        ci = km.confidence_interval_
        k = s.index <= (6 if d == "GBSG2" else 10)
        a.step(s.index[k], 100 * s[k], where="post", color=COL[d], ls=LS[d], lw=1.5, label=d)
        a.fill_between(
            s.index[k], 100 * ci.iloc[k, 0], 100 * ci.iloc[k, 1], step="post", color=COL[d], alpha=0.15, lw=0
        )
        for y in (0, 2, 4, 6, 8, 10):
            a.text(
                y,
                -0.36 - 0.075 * j,
                str((t >= y).sum()),
                transform=a.get_xaxis_transform(),
                ha="center",
                fontsize=7,
            )
        if a is ax[0]:
            a.text(-1.0, -0.36 - 0.075 * j, d, transform=a.get_xaxis_transform(), ha="right", fontsize=7)
    a.set(title=ttl, xlabel="Years", xlim=(-0.4, 10.4), ylim=(0, 103), xticks=range(0, 11, 2))
    a.text(-0.4, -0.285, "Patients still followed", transform=a.get_xaxis_transform(), fontsize=7)
ax[0].set_ylabel("Alive without relapse (%)")
ax[0].legend(loc="lower left")
panel_letter(ax[0], "a", dx=-0.16)
panel_letter(ax[1], "b", dx=-0.08)
grab("fig1_survival.png", fig)
# Methods: fig2_factors.png
# 1. One Cox model in each dataset with all factors together, follow-up stopped at 5 years.
# 2. Points are hazard ratios; lines are 95% confidence intervals.
# 3. The black diamond is a random-effects meta-analysis of the three datasets.
fig, a = plt.subplots(figsize=(7.0, 4.6))
fig.subplots_adjust(left=0.27)
lab = [
    "Age 35 against 55",
    "Age 75 against 55",
    "Nodes, count + 1 doubled",
    "Size 20-50 mm against ≤20",
    "Size >50 mm against ≤20",
    "Grade 3 against 1-2",
    "Estrogen receptor positive",
    "Hormone therapy",
]
for i, r in M.iterrows():
    for j, (d, c, mk) in enumerate([(d, COL[d], MK[d]) for d in DS] + [("pooled", "black", "D")]):
        y = i + (j - 1.5) * 0.19
        a.plot([r[d + "_lo"], r[d + "_hi"]], [y, y], color=c, lw=1.3)
        a.plot(r[d], y, mk, color=c, ms=4.5, label=("Pooled" if d == "pooled" else d) if i == 0 else None)
    if i:
        a.axhline(i - 0.5, color=".9", lw=0.6, zorder=0)
a.axvline(1, color=".5", lw=0.8, zorder=0)
a.set_xscale("log")
tk = [0.3, 0.5, 0.7, 1, 1.5, 2, 3]
a.set_xticks(tk, [str(x) for x in tk])
a.xaxis.set_minor_locator(plt.NullLocator())
a.set(
    xlim=(0.28, 3.2),
    ylim=(7.6, -0.6),
    yticks=range(8),
    xlabel="Hazard ratio of relapse or death (left = lower risk, right = higher risk)",
)
a.set_yticklabels(lab, fontsize=8)
fig.legend(loc="upper center", ncols=4, bbox_to_anchor=(0.58, 0.96))
grab("fig2_factors.png", fig)
# Methods: fig3_transfer.png
# 1. A Cox model learned from two datasets and was scored on the third.
# 2. The home model is the same model with cross-validation inside the test dataset.
# 3. Panel a: C-index at 5 years; lines are 95% bootstrap intervals from 1,000 samples.
# 4. Panel b: patients in five equal groups by predicted risk; observed risk is a Kaplan-Meier estimate with 95% interval.
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.5))
fig.subplots_adjust(wspace=0.3, bottom=0.27)
a = ax[0]
for j, (k, l, mk, c) in enumerate(
    [
        ("cox", "Learned from the other two", "o", "#0072B2"),
        ("home", "Learned at home", "D", "#6B6B6B"),
        ("nodes", "Lymph nodes only", "v", "#D55E00"),
    ]
):
    x = np.arange(3) + (j - 1) * 0.2
    v = main["C_" + k]
    a.errorbar(
        x, v, yerr=[v - main[f"C_{k}_lo"], main[f"C_{k}_hi"] - v], fmt=mk, color=c, ms=5, lw=1.2, label=l
    )
a.set(
    xticks=range(3),
    xticklabels=[f"{d}\n(n = {n})" for d, n in zip(main.test, main.n)],
    ylabel="C-index in the test dataset",
    ylim=(0.57, 0.73),
    xlim=(-0.5, 2.5),
)
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2, columnspacing=1, handletextpad=0.3)
goodness_arrow(a, "higher = better")
a = ax[1]
a.plot([0, 100], [0, 100], color=".6", lw=0.8, ls=":", label="Perfect agreement")
for d in DS:
    g = preds[preds.dataset == d]
    g = g.assign(q=pd.qcut(g.p5, 5, labels=False))
    xs = []
    ys = []
    lo = []
    hi = []
    for q, h in g.groupby("q"):
        km = KaplanMeierFitter().fit(h.time, h.event)
        ci = km.confidence_interval_
        r = ci[ci.index <= Y5].iloc[-1]
        xs.append(100 * h.p5.mean())
        y = 100 * (1 - km.predict(Y5))
        ys.append(y)
        lo.append(y - 100 * (1 - r.iloc[1]))
        hi.append(100 * (1 - r.iloc[0]) - y)
    a.errorbar(xs, ys, yerr=[lo, hi], fmt=MK[d], ls=LS[d], color=COL[d], ms=4.5, lw=1.1, label=d)
a.set(xlabel="Predicted 5-year risk (%)", ylabel="Observed 5-year risk (%)", xlim=(0, 100), ylim=(0, 100))
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2, columnspacing=1, handletextpad=0.3)
panel_letter(ax[0], "a")
panel_letter(ax[1], "b")
grab("fig3_transfer.png", fig)
# Methods: fig4_er_time.png
# 1. A separate Cox model for each period, with only patients still without relapse at its start.
# 2. Adjusted for age, nodes, size, grade and hormone therapy; lines are 95% confidence intervals.
# 3. This check was added after the plan, so it is exploratory. GBSG2 follow-up is too short for years 5-10.
fig, a = plt.subplots(figsize=(5.4, 3.3))
Q = P[P.factor == "er_pos"]
pr = ["0-2 y", "2-5 y", "5-10 y"]
for j, d in enumerate(DS + ["All"]):
    g = Q[Q.dataset == d]
    x = np.array([pr.index(p) for p in g.period]) + (j - 1.5) * 0.15
    a.errorbar(
        x,
        g.HR,
        yerr=[g.HR - g.lo, g.hi - g.HR],
        fmt=MK.get(d, "D"),
        color=COL.get(d, "black"),
        ms=5,
        lw=1.3,
        label="All three" if d == "All" else d,
    )
a.axhline(1, color=".5", lw=0.8, zorder=0)
a.set_yscale("log")
tk = [0.4, 0.6, 1, 1.5, 2, 2.5]
a.set_yticks(tk, [str(x) for x in tk])
a.yaxis.set_minor_locator(plt.NullLocator())
a.set(
    xticks=range(3),
    xticklabels=["Years 0 to 2", "Years 2 to 5", "Years 5 to 10"],
    xlim=(-0.5, 2.5),
    ylim=(0.35, 2.8),
    ylabel="Hazard ratio, ER positive\nagainst ER negative",
)
a.legend(loc="upper left")
fig.savefig(F / "fig4_er_time.png")
plt.close(fig)
q = preds.assign(q=1)
print(A.groupby("dataset").apply(lambda g: (g.time[g.event == 0] / 365.25).max()))
