"""Study 2: cross-cohort benchmark. 12 models, all 4,095 model sets, each cohort is the test cohort one time."""

from settings import *
import glob, pickle
from paper_models import *
import paper_models as bench
from joblib import Parallel, delayed
from style import apply_figure_style

A = table()
F, CA = folder("2_benchmark")
SRC = [
    ["METABRIC"],
    ["GBSG2"],
    ["Rotterdam"],
    ["METABRIC", "GBSG2"],
    ["METABRIC", "Rotterdam"],
    ["Rotterdam", "GBSG2"],
]


def run1(k, s, h):
    import torch

    torch.set_num_threads(1)
    fn = CA / f"bench_{k}_{'-'.join(s)}_{h}.pkl"
    if fn.exists():
        return
    r = bench.job(k, s, h, A)
    pickle.dump(r, open(str(fn) + ".t", "wb"))
    os.replace(str(fn) + ".t", fn)


J = [
    (k, s, h)
    for h in (3, 5)
    for k in [
        "TabICL",
        "ExtraTrees",
        "Forest",
        "SVM",
        "XGBoost",
        "CatBoost",
        "LightGBM",
        "NeuralNet",
        "ElasticNet",
        "L1",
        "Ridge",
        "Cox",
    ]
    for s in SRC[::-1]
]
Parallel(JOBS, batch_size=1, verbose=5)(delayed(run1)(*j) for j in J)

RES = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(str(CA / "bench_*.pkl")))]
print(len(RES))
RD = {(r["model"], r["src"], r["h"]): r for r in RES}
EX = {
    1: ("Rotterdam", ["METABRIC", "GBSG2"]),
    2: ("GBSG2", ["METABRIC", "Rotterdam"]),
    3: ("METABRIC", ["Rotterdam", "GBSG2"]),
}
MSK = ((np.arange(1, 4096)[:, None] >> np.arange(12)) & 1).astype(np.float64)
PM = MSK / MSK.sum(1, keepdims=True)
key = lambda s: "+".join(next(q for q in SRC if set(q) == set(s)))


def prep(t, e):
    i = np.where(e == 1)[0]
    return i, ((t[i][:, None] < t[None]) | ((t[i][:, None] == t[None]) & (e[None] == 0)))


def Cs(s, i, P):
    return ((s[i][:, None] > s[None]) & P).sum() + 0.5 * ((s[i][:, None] == s[None]) & P).sum()


def allsets(Q, i, P, mean=False):
    """C-index of the 4,095 sets; and for each pair of patients, the share of sets that order it correctly"""
    S = (Q @ PM.T).astype(np.float32)
    c = np.zeros(4095)
    M = np.zeros(P.shape, np.float32) if mean else None
    for a, k in enumerate(i):
        j = np.where(P[a])[0]
        if len(j) == 0:
            continue
        B = S[j]
        g = (S[k] > B).astype(np.uint8) * 2 + (S[k] == B)
        c += g.sum(0, dtype=np.int64) / 2
        if mean:
            M[a, j] = g.sum(1, dtype=np.int64) / 2 / 4095
    return c / P.sum(), M


def one(x, h):
    te, sr = EX[x]
    H = h * YR
    d = A[A.dataset == te].reset_index(drop=True)
    n = len(d)
    t, e = cut(d, H)
    i, P = prep(t, e)
    y, w = ipcw(d, H)
    names = sr + [key(sr)]
    obs = 1 - float(KaplanMeierFitter().fit(d.time, d.event).predict(H))
    W = np.random.default_rng(7).multinomial(n, np.ones(n) / n, 2000).astype(np.float32)
    den = ((W[:, i] @ P.astype(np.float32)) * W).sum(1)
    bo = lambda Cm: ((W[:, i] @ Cm) * W).sum(1) / den
    cm = lambda s: (((s[i][:, None] > s[None]) + 0.5 * (s[i][:, None] == s[None])) * P).astype(np.float32)
    pos = np.where((w > 0) & (y == 1))[0]
    neg = np.where((w > 0) & (y == 0))[0]

    def auc(s):
        Z = (s[pos][:, None] > s[neg][None]) + 0.5 * (s[pos][:, None] == s[neg][None])
        return w[pos] @ Z @ w[neg] / (w[pos].sum() * w[neg].sum())

    rows = []
    BO = {}
    MC = {}
    SET = {}
    L = {}
    for s in names:
        Q = np.column_stack([RD[m, s, h]["pred"][te] for m in MODELS])
        trd = A[A.dataset.isin(s.split("+"))].reset_index(drop=True)
        O = np.column_stack([RD[m, s, h]["oof"] for m in MODELS])
        tt, ee = cut(trd, H)
        ii, PP = prep(tt, ee)
        g = trd.dataset.to_numpy(object)
        PP = PP & (g[ii][:, None] == g[None])  # pairs inside the same source dataset
        cv, _ = allsets(O, ii, PP)
        SET[s], M = allsets(Q, i, P, True)
        MC[s] = bo(M)
        L[s] = np.array([(w * (y - b) ** 2).sum() / w.sum() for b in PM @ Q.T])
        best = int(cv.argmax())
        cand = {m: Q[:, j] for j, m in enumerate(MODELS)}
        cand["Blend of all 12"] = Q.mean(1)
        cand["Best set by cross-validation"] = Q @ PM[best]
        for m, p in cand.items():
            C = cm(p)
            b = bo(C)
            BO[m, s] = (C.sum() / P.sum(), b)
            rows.append(
                dict(
                    expt=x,
                    test=te,
                    h=h,
                    train=s,
                    n_train=len(trd),
                    model=m,
                    C=C.sum() / P.sum(),
                    lo=np.percentile(b, 2.5),
                    hi=np.percentile(b, 97.5),
                    AUC=auc(p),
                    brier=(w * (y - p) ** 2).sum() / w.sum(),
                    pred=p.mean(),
                    obs=obs,
                    members=", ".join(np.array(MODELS)[MSK[best] == 1]) if m.startswith("Best") else "",
                )
            )
    dif = []
    q = names[2]
    iv = lambda g: dict(lo=np.percentile(g, 2.5), hi=np.percentile(g, 97.5))
    for s in sr:
        b0 = dict(expt=x, test=te, h=h, minus=s)
        for m in cand:
            dif.append(b0 | dict(what=m, dC=BO[m, q][0] - BO[m, s][0]) | iv(BO[m, q][1] - BO[m, s][1]))
        dif.append(
            b0
            | dict(what="MEAN OF 12 MODELS", dC=np.mean([BO[m, q][0] - BO[m, s][0] for m in MODELS]))
            | iv(np.mean([BO[m, q][1] - BO[m, s][1] for m in MODELS], 0))
        )
        dif.append(b0 | dict(what="MEAN OF 4095 SETS", dC=SET[q].mean() - SET[s].mean()) | iv(MC[q] - MC[s]))
    nm = lambda s: "combined" if s == q else s
    S = pd.DataFrame({"C_" + nm(s): SET[s] for s in names} | {"brier_" + nm(s): L[s] for s in names})
    S.insert(0, "n_models", MSK.sum(1).astype(int))
    S.insert(0, "set", ["|".join(np.array(MODELS)[r == 1]) for r in MSK])
    S.insert(0, "h", h)
    S.insert(0, "test", te)
    return rows, dif, S


t0 = tm.time()
O = Parallel(JOBS)(delayed(one)(x, h) for h in (3, 5) for x in EX)
print("s", tm.time() - t0)
SC = pd.DataFrame(sum([o[0] for o in O], []))
DI = pd.DataFrame(sum([o[1] for o in O], []))
ST = {(o[2].test[0], o[2].h[0]): o[2] for o in O}
SC.to_csv(F / "benchmark_scores.csv", index=False)
DI.to_csv(F / "benchmark_differences.csv", index=False)
pd.concat([o[2].melt(id_vars=["test", "h", "set", "n_models"]) for o in O]).to_csv(
    F / "benchmark_all_4095_sets.csv.gz", index=False, float_format="%.5f"
)
pd.DataFrame(
    [
        dict(model=r["model"], train=r["src"], h=r["h"], settings=str(r["par"]), cv_logloss=r["cv_ll"])
        for r in RES
    ]
).to_csv(F / "benchmark_settings.csv", index=False)
for h in (3, 5):
    for x in EX:
        g = SC[(SC.h == h) & (SC.expt == x)]
        print("\nH", h, "EXPT", x, "test", EX[x][0], "obs", g.obs.iloc[0].round(3))
        print(
            pd.concat(
                {
                    c: g.pivot(index="model", columns="train", values=c).reindex(list(dict.fromkeys(g.model)))
                    for c in ("C", "brier", "pred")
                },
                axis=1,
            )
            .round(3)
            .to_string()
        )
DI.assign(sig=(DI.lo > 0) * 1 - (DI.hi < 0) * 1).pipe(
    lambda D: print(D[D.what.str.contains("MEAN|Blend|Best")].round(4).to_string())
)
DD = DI[~DI.what.str.contains("MEAN|Blend|Best")]
print(
    DD.assign(up=DD.dC > 0, su=DD.lo > 0, sd=DD.hi < 0)
    .groupby(["h", "expt", "minus"])[["up", "su", "sd"]]
    .sum()
)
for k, S in ST.items():
    c = [x for x in S if x.startswith("C_")]
    b = [x for x in S if x.startswith("brier_")]
    print(
        k,
        S[c].agg(["min", "median", "max"]).round(3).to_dict(),
        {s: round(float((S.C_combined > S[s]).mean()), 3) for s in c[:2]},
        "beats both",
        round(float(((S[c[2]] > S[c[0]]) & (S[c[2]] > S[c[1]])).mean()), 3),
        "brier",
        S[b].median().round(4).to_dict(),
    )


def ss(x, r, h=3):
    te, sr = EX[x]
    g = np.random.default_rng(100 * x + r)
    T = sorted([A[A.dataset == s] for s in sr], key=len)
    N = len(T[1])
    a = min(N // 2, len(T[0]))
    H = h * YR
    tr = pd.concat([T[0].sample(a, random_state=g), T[1].sample(N - a, random_state=g)]).reset_index(
        drop=True
    )
    d = A[A.dataset == te].reset_index(drop=True)
    t, e = cut(d, H)
    i, P = prep(t, e)
    return [
        dict(
            expt=x,
            rep=r,
            model=m,
            n=N,
            n_small=a,
            C=Cs(fitpred(m, RD[m, key(sr), h]["par"], tr, d, H), i, P) / P.sum(),
        )
        for m in ("Cox", "L1", "XGBoost")
    ]


t0 = tm.time()
SZ = pd.DataFrame(sum(Parallel(JOBS)(delayed(ss)(x, r) for x in EX for r in range(100)), []))
print("s", tm.time() - t0)
SZ.to_csv(F / "benchmark_same_size.csv", index=False)
z = (
    SZ.groupby(["expt", "model"])
    .agg(
        n=("n", "first"),
        n_small=("n_small", "first"),
        C=("C", "mean"),
        lo=("C", lambda v: np.percentile(v, 2.5)),
        hi=("C", lambda v: np.percentile(v, 97.5)),
    )
    .reset_index()
)
q = SC[SC.h == 3].set_index(["expt", "model", "train"]).C
big = {1: "METABRIC", 2: "Rotterdam", 3: "Rotterdam"}
z["full_combined"] = [q[r.expt, r.model, key(EX[r.expt][1])] for r in z.itertuples()]
z["larger_single"] = [q[r.expt, r.model, big[r.expt]] for r in z.itertuples()]
print(z.round(4).to_string())
z.to_csv(F / "benchmark_same_size_summary.csv", index=False)


rows = []
for h in (3, 5):
    for x, (te, sr) in EX.items():
        d = A[A.dataset == te].reset_index(drop=True)
        y, w = ipcw(d, h * YR)
        n = len(d)
        W = np.random.default_rng(7).multinomial(n, np.ones(n) / n, 2000)
        L = {s: np.mean([w * (y - RD[m, s, h]["pred"][te]) ** 2 for m in MODELS], 0) for s in sr + [key(sr)]}
        b = {s: (W @ L[s]) / (W @ w) for s in L}
        for s in sr:
            g = b[key(sr)] - b[s]
            rows.append(
                dict(
                    expt=x,
                    test=te,
                    h=h,
                    minus=s,
                    dBrier=(L[key(sr)].sum() - L[s].sum()) / w.sum(),
                    lo=np.percentile(g, 2.5),
                    hi=np.percentile(g, 97.5),
                )
            )
BD = pd.DataFrame(rows)
BD.to_csv(F / "benchmark_brier_differences.csv", index=False)
print(BD.round(4).to_string())
print(
    SC[SC.model.isin(MODELS)]
    .groupby(["h", "expt", "train"], sort=False)[["C", "AUC", "brier", "pred", "obs"]]
    .mean()
    .round(3)
)
for x in EX:
    g = SC[(SC.h == 3) & (SC.expt == x)]
    print(x)
    print(
        g.pivot(index="model", columns="train", values="C")
        .reindex(list(dict.fromkeys(g.model)))
        .round(3)
        .to_string()
    )
print(
    DI[(DI.h == 3) & (DI.lo > 0) & DI.what.isin(MODELS)]
    .round(3)[["expt", "minus", "what", "dC", "lo", "hi"]]
    .to_string()
)


import matplotlib.pyplot as plt

apply_figure_style()
COL = dict(Rotterdam="#0072B2", GBSG2="#D55E00", METABRIC="#6A3D9A", Combined="black")
MK = dict(Rotterdam="o", GBSG2="s", METABRIC="^", Combined="D")
NM = {
    "L1": "L1 logistic (LASSO)",
    "Ridge": "Ridge logistic",
    "NeuralNet": "Neural network",
    "Forest": "Survival forest",
    "Cox": "Cox model",
    "ElasticNet": "ElasticNet logistic",
}
odr = [
    "L1",
    "ElasticNet",
    "Ridge",
    "ExtraTrees",
    "XGBoost",
    "CatBoost",
    "LightGBM",
    "SVM",
    "NeuralNet",
    "TabICL",
    "Cox",
    "Forest",
    "Blend of all 12",
    "Best set by cross-validation",
]
# Methods: bench_models.png
# 1. Each model learned from one dataset, or from two combined, and was scored on the third dataset.
# 2. Settings were selected with five-fold cross-validation on the training data only.
# 3. The label is relapse or death within 3 years; points are C-index values in the test dataset.
fig, ax = plt.subplots(1, 3, figsize=(7.0, 4.4), sharey=True)
fig.subplots_adjust(left=0.25, wspace=0.1, bottom=0.2, top=0.88)
for a, x in zip(ax, EX):
    te, sr = EX[x]
    g = SC[(SC.h == 3) & (SC.expt == x)].set_index(["model", "train"]).C
    for j, m in enumerate(odr):
        for s, o in [(sr[0], -0.17), (sr[1], 0.0), ("Combined", 0.17)]:
            a.plot(g[m, key(sr) if s == "Combined" else s], j + o, MK[s], color=COL[s], ms=4)
        if j % 2:
            a.axhspan(j - 0.5, j + 0.5, color=".95", zorder=0, lw=0)
    a.set(
        title=f"Experiment {x}\nTest on {te}", ylim=(13.6, -0.6), xlim=(0.56, 0.73), xticks=[0.6, 0.65, 0.7]
    )
    a.xaxis.grid(True, color=".88", lw=0.5)
    a.set_axisbelow(True)
ax[0].set_yticks(
    range(14),
    [
        NM.get(m, m).replace("Best set by cross-validation", "Best set (selected\nby cross-validation)")
        for m in odr
    ],
)
ax[1].set_xlabel("C-index at 3 years (higher = better)")
H = [
    plt.Line2D(
        [],
        [],
        color=COL[s],
        marker=MK[s],
        ls="",
        ms=5,
        label=("Two datasets combined" if s == "Combined" else s + " only"),
    )
    for s in MK
]
fig.legend(
    handles=H, loc="lower center", ncols=4, bbox_to_anchor=(0.55, 0.02), columnspacing=1.2, handletextpad=0.3
)
fig.savefig(F / "bench_models.png")
plt.close(fig)
# Methods: bench_differences.png
# 1. Difference in C-index at 3 years, combined training minus training on one dataset.
# 2. Three summaries: mean of the 12 models, one blend of all 12, and the mean of all 4,095 sets.
# 3. Lines are 95% intervals from 2,000 paired bootstrap samples of test patients.
fig, a = plt.subplots(figsize=(6.4, 3.6))
fig.subplots_adjust(left=0.3, bottom=0.27)
y = 0
yt = []
yl = []
for x in EX:
    for s in EX[x][1]:
        for o, (w_, mk, c, l) in zip(
            (-0.22, 0, 0.22),
            [
                ("MEAN OF 12 MODELS", "o", "#0072B2", "Mean of 12 models"),
                ("Blend of all 12", "D", "black", "Blend of all 12"),
                ("MEAN OF 4095 SETS", "^", "#D55E00", "Mean of 4,095 sets"),
            ],
        ):
            r = DI[(DI.h == 3) & (DI.expt == x) & (DI.minus == s) & (DI.what == w_)].iloc[0]
            a.plot([r.lo, r.hi], [y + o] * 2, color=c, lw=1.4)
            a.plot(r.dC, y + o, mk, color=c, ms=4.5, label=l if y == 0 else None)
        yt.append(y)
        yl.append(f"Exp. {x}, {EX[x][0]}: against {s}")
        y += 1
    if x < 3:
        a.axhline(y - 0.5, color=".85", lw=0.7)
a.axvline(0, color=".5", lw=0.8, zorder=0)
a.set(
    yticks=yt,
    yticklabels=yl,
    ylim=(5.6, -0.6),
    xlabel="C-index, combined minus single dataset (right = combined is better)",
)
a.legend(loc="upper center", bbox_to_anchor=(0.35, -0.2), ncols=3, columnspacing=1.2, handletextpad=0.3)
fig.savefig(F / "bench_differences.png")
plt.close(fig)
# Methods: bench_4095_sets.png
# 1. A set is the equal-weight mean of the predicted risks of 1 to 12 models; all 4,095 sets are shown.
# 2. No model was trained again.
# 3. C-index at 3 years in the test dataset; the vertical line is the median. Sets below the axis range are counted in the first bar.
fig, ax = plt.subplots(3, 3, figsize=(7.0, 4.0), sharex="col", sharey="row")
fig.subplots_adjust(hspace=0.12, wspace=0.1, bottom=0.13, left=0.14)
R = {1: (0.68, 0.715), 2: (0.68, 0.705), 3: (0.655, 0.695)}
for c, x in enumerate(EX):
    te, sr = EX[x]
    S = ST[te, 3]
    lo, hi = R[x]
    for r, s in enumerate(sr + ["Combined"]):
        a = ax[r, c]
        v = S["C_" + s.replace("Combined", "combined")]
        a.hist(
            np.clip(v, lo, hi),
            bins=np.linspace(lo, hi, 41),
            weights=np.full(4095, 100 / 4095),
            color=COL[s],
            alpha=0.75,
        )
        a.axvline(v.median(), color="black", lw=1, ls="--")
        a.text(
            0.03,
            0.95,
            (f"{s} only" if s != "Combined" else "Combined") + f"\nmedian {v.median():.3f}",
            transform=a.transAxes,
            va="top",
            fontsize=8,
        )
        a.set_ylim(0, 62)
    ax[0, c].set_title(f"Experiment {x}: {te}")
ax[1, 0].set_ylabel("Share of the 4,095 sets (%)")
ax[2, 1].set_xlabel("C-index at 3 years (higher = better)")
fig.savefig(F / "bench_4095_sets.png")
plt.close(fig)
for x in EX:
    S = ST[EX[x][0], 3]
    print(
        x,
        {c: (round(float((np.clip(S[c], *R[x]) != S[c]).mean()), 3)) for c in S if c.startswith("C_")},
        S[[c for c in S if c.startswith("C_")]].idxmax().map(S["set"]).to_dict(),
    )
print(SC[(SC.h == 3) & (SC.members != "")][["expt", "train", "members"]].to_string())
