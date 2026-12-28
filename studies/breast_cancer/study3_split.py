"""Study 3: ten 80:20 splits. Own patients against own patients plus the other cohorts.

Run study 2 first: one extra comparison uses its models."""

from settings import *
import pickle
from paper_models import *
from joblib import Parallel, delayed
from style import apply_figure_style

A = table()
F, CB = folder("3_split")
BENCH = folder("2_benchmark")[1]
H = 3 * YR
DS = ["Rotterdam", "GBSG2", "METABRIC"]
# ten 80:20 splits = 2 rounds of 5, stratified by dataset and 3-year label (event / no event / unknown)
y, w = ipcw(A, H)
strat = A.dataset + (y + 2 * (w == 0)).astype(int).astype(str)
SPL = [(u, v) for r in (11, 12) for u, v in StratifiedKFold(5, shuffle=True, random_state=r).split(A, strat)]
print(
    "test sizes",
    [A.dataset.iloc[v].value_counts().reindex(DS).tolist() for u, v in SPL[:5]],
    "ratio",
    round(len(SPL[0][0]) / len(A), 3),
)


def run80(k, sp, own):
    import torch

    torch.set_num_threads(1)
    fn = CB / f"{k}_{sp}_{own}.pkl"
    if os.path.exists(fn):
        return pickle.load(open(fn, "rb"))
    t0 = tm.time()
    u, v = SPL[sp]
    tr = A.iloc[u]
    te = A.iloc[v]
    if own != "all":
        tr = tr[tr.dataset == own]
        te = te[te.dataset == own]
    tr = tr.reset_index(drop=True)
    y, w = ipcw(tr, H)
    best = (None, GRID[k][0])
    if len(GRID[k]) > 1:  # settings from 5 folds inside the 80% only
        best = min(((wll(cvpred(k, p, tr, 3 * YR), y, w), i) for i, p in enumerate(GRID[k])))
        best = (best[0], GRID[k][best[1]])
    r = dict(
        model=k,
        split=sp,
        own=own,
        par=best[1],
        cv_ll=best[0],
        idx=te.index.values,
        pred=fitpred(k, best[1], tr, te.reset_index(drop=True), H),
        n_train=len(tr),
        sec=tm.time() - t0,
    )
    pickle.dump(r, open(str(fn) + ".t", "wb"))
    os.replace(str(fn) + ".t", fn)
    return r


J = [
    (k, s, o)
    for s in range(10)
    for k in [
        "TabICL",
        "ExtraTrees",
        "Forest",
        "SVM",
        "NeuralNet",
        "ElasticNet",
        "XGBoost",
        "CatBoost",
        "LightGBM",
        "L1",
        "Ridge",
        "Cox",
    ]
    for o in ["all"] + DS
]
t0 = tm.time()
R8 = Parallel(JOBS, batch_size=1)(delayed(run80)(*j) for j in J)
print("total s", tm.time() - t0)
print(pd.DataFrame(R8).groupby("model").sec.sum().round(0).to_dict())
MSK = ((np.arange(1, 4096)[:, None] >> np.arange(12)) & 1).astype(np.float64)
PM = MSK / MSK.sum(1, keepdims=True)
NB = 2000
G8 = {(r["model"], r["split"], r["own"]): r for r in R8}
assert len(G8) == 480
yA, wA = ipcw(A, H)
tA, eA = cut(A, H)
pc = lambda k, sp, arm: pd.Series(G8[k, sp, arm]["pred"], index=G8[k, sp, arm]["idx"])
# extra arm, not in the plan: models of the first benchmark that never saw this dataset
OTH = {
    d: "-".join(
        next(
            s
            for s in [["METABRIC", "GBSG2"], ["METABRIC", "Rotterdam"], ["Rotterdam", "GBSG2"]]
            if d not in s
        )
    )
    for d in DS
}
EXT = {
    (m, d): pickle.load(open(BENCH / f"bench_{m}_{OTH[d]}_3.pkl", "rb"))["pred"][d]
    for m in MODELS
    for d in DS
}
IDX = {d: A.index[A.dataset == d].values for d in DS}
WB = {
    d: np.random.default_rng(7)
    .multinomial(len(IDX[d]), np.ones(len(IDX[d])) / len(IDX[d]), NB)
    .astype(np.float32)
    for d in DS
}


def cell(d, sp):
    v = SPL[sp][1]
    v = v[A.dataset.values[v] == d]
    loc = np.searchsorted(IDX[d], v)
    t, e = tA[v], eA[v]
    i = np.where(e == 1)[0]
    P = (t[i][:, None] < t[None]) | ((t[i][:, None] == t[None]) & (e[None] == 0))
    W = WB[d][:, loc]
    den = ((W[:, i] @ P.astype(np.float32)) * W).sum(1)
    y, w = yA[v], wA[v]
    Wb = W * w
    pos = np.where((w > 0) & (y == 1))[0]
    neg = np.where((w > 0) & (y == 0))[0]
    Z = t[None] > -1
    out = {}
    for arm in ("own", "all", "ext"):
        Q = np.column_stack(
            [
                EXT[m, d][loc] if arm == "ext" else pc(m, sp, d if arm == "own" else "all").reindex(v).values
                for m in MODELS
            ]
        )
        assert np.isfinite(Q).all()
        for nm, s in [*zip(MODELS, Q.T), ("Blend of all 12", Q.mean(1))]:
            C = (((s[i][:, None] > s[None]) + 0.5 * (s[i][:, None] == s[None])) * P).astype(np.float32)
            a = (s[pos][:, None] > s[neg][None]) + 0.5 * (s[pos][:, None] == s[neg][None])
            out[nm, arm] = dict(
                C=C.sum() / P.sum(),
                bC=((W[:, i] @ C) * W).sum(1) / den,
                AUC=w[pos] @ a @ w[neg] / (w[pos].sum() * w[neg].sum()),
                br=(w * (y - s) ** 2).sum() / w.sum(),
                bB=(Wb @ ((y - s) ** 2)) / Wb.sum(1),
                pred=s.mean(),
            )
        if arm == "ext":
            continue
        S = (Q @ PM.T).astype(np.float32)
        c = np.zeros(4095)
        M = np.zeros(P.shape, np.float32)
        for a_, k in enumerate(i):
            j = np.where(P[a_])[0]
            if len(j) == 0:
                continue
            B = S[j]
            g = (S[k] > B).astype(np.uint8) * 2 + (S[k] == B)
            c += g.sum(0, dtype=np.int64) / 2
            M[a_, j] = g.sum(1, dtype=np.int64) / 8190
        out["SETS", arm] = dict(C=c / P.sum(), bC=((W[:, i] @ M) * W).sum(1) / den)
    return d, sp, out


t0 = tm.time()
O8 = Parallel(JOBS, batch_size=1, backend="threading")(delayed(cell)(d, s) for d in DS for s in range(10))
print("s", round(tm.time() - t0))
OUT = {(d, s): o for d, s, o in O8}
NM = MODELS + ["Blend of all 12"]
av = lambda d, m, arm, k: np.mean([OUT[d, s][m, arm][k] for s in range(10)], 0)
S8 = pd.DataFrame(
    [
        dict(
            test=d,
            model=m,
            arm=arm,
            C=av(d, m, arm, "C"),
            AUC=av(d, m, arm, "AUC"),
            brier=av(d, m, arm, "br"),
            pred=av(d, m, arm, "pred"),
        )
        for d in DS
        for m in NM
        for arm in ("own", "all", "ext")
    ]
)
rows = []
ci = lambda b: dict(lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5))
BB = {}
for base in ("own", "ext"):
    for met, pt, bk in (("C", "C", "bC"), ("brier", "br", "bB")):
        for d in DS:
            for m in NM:
                BB[base, met, d, m] = (
                    av(d, m, "all", pt) - av(d, m, base, pt),
                    av(d, m, "all", bk) - av(d, m, base, bk),
                )
            BB[base, met, d, "MEAN OF 12"] = tuple(
                np.mean([BB[base, met, d, m][q] for m in MODELS], 0) for q in (0, 1)
            )
            if met == "C" and base == "own":
                BB[base, met, d, "MEAN OF 4095 SETS"] = (
                    np.mean(
                        [
                            OUT[d, s]["SETS", "all"]["C"].mean() - OUT[d, s]["SETS", "own"]["C"].mean()
                            for s in range(10)
                        ]
                    ),
                    av(d, "SETS", "all", "bC") - av(d, "SETS", "own", "bC"),
                )
        for m in NM + ["MEAN OF 12"] + (["MEAN OF 4095 SETS"] if met == "C" and base == "own" else []):
            BB[base, met, "MEAN OF 3", m] = tuple(
                np.mean([BB[base, met, d, m][q] for d in DS], 0) for q in (0, 1)
            )
D8 = pd.DataFrame(
    [dict(minus=k[0], score=k[1], test=k[2], what=k[3], diff=v[0], **ci(v[1])) for k, v in BB.items()]
)
print(S8[S8.model.isin(MODELS)].groupby(["test", "arm"])[["C", "AUC", "brier", "pred"]].mean().round(3))
print(
    {
        d: round(
            1 - float(KaplanMeierFitter().fit(A.time[A.dataset == d], A.event[A.dataset == d]).predict(H)), 3
        )
        for d in DS
    }
)
print(S8.pivot(index="model", columns=["test", "arm"], values="C").reindex(NM).round(3).to_string())
print(D8[D8.what.str.contains("MEAN|Blend")].round(4).to_string())
q = D8[D8.what.isin(MODELS) & (D8.test != "MEAN OF 3")]
print(
    q.assign(up=q["diff"] > 0, su=q.lo > 0, sd=q.hi < 0)
    .groupby(["minus", "score", "test"])[["up", "su", "sd"]]
    .sum()
)
sd = pd.DataFrame(
    {
        d: [np.mean([OUT[d, s][m, "all"]["C"] - OUT[d, s][m, "own"]["C"] for m in MODELS]) for s in range(10)]
        for d in DS
    }
)
cc = pd.DataFrame({d: [np.mean([OUT[d, s][m, "all"]["C"] for m in MODELS]) for s in range(10)] for d in DS})
print(sd.round(4).to_string())
print(cc.round(3).to_string())
SET8 = {
    (d, a): np.mean([OUT[d, s]["SETS", a]["C"] for s in range(10)], 0) for d in DS for a in ("own", "all")
}
for d in DS:
    print(
        d,
        {a: np.round(np.percentile(SET8[d, a], [0, 50, 100]), 4) for a in ("own", "all")},
        "share better",
        round((SET8[d, "all"] > SET8[d, "own"]).mean(), 3),
    )
S8.to_csv(F / "split8020_scores.csv", index=False)
D8.to_csv(F / "split8020_differences.csv", index=False)
pd.concat(
    [
        pd.DataFrame(
            dict(
                test=d,
                set=["|".join(np.array(MODELS)[r == 1]) for r in MSK],
                own=SET8[d, "own"],
                combined=SET8[d, "all"],
            )
        )
        for d in DS
    ]
).to_csv(F / "split8020_4095_sets.csv.gz", index=False, float_format="%.5f")
pd.concat([sd.assign(value="difference"), cc.assign(value="combined C")]).to_csv(
    F / "split8020_each_split.csv", index_label="split"
)
pd.DataFrame(
    [
        dict(model=r["model"], split=r["split"], train=r["own"], n_train=r["n_train"], settings=str(r["par"]))
        for r in R8
    ]
).to_csv(F / "split8020_settings.csv", index=False)

import matplotlib.pyplot as plt

apply_figure_style()
for d in DS + ["MEAN OF 3"]:
    z = [np.mean([BB["own", "C", d, m][q] for m in MODELS if m != "SVM"], 0) for q in (0, 1)]
    print("without SVM", d, round(float(z[0]), 4), np.percentile(z[1], [2.5, 97.5]).round(4))
g = D8[(D8.minus == "own") & (D8.score == "C")].set_index(["test", "what"])
print({d: [m for m in MODELS if g.lo[d, m] > 0] for d in DS})
LB = {
    "L1": "L1 logistic (LASSO)",
    "ElasticNet": "ElasticNet logistic",
    "Ridge": "Ridge logistic",
    "NeuralNet": "Neural network",
    "Forest": "Survival forest",
    "Cox": "Cox model",
    "MEAN OF 12": "Mean of 12 models",
}
od = MODELS + ["Blend of all 12", "MEAN OF 12"]
# Methods: split8020_differences.png
# 1. Each dataset was divided 80:20 into training and test patients, ten times.
# 2. Each model learned from the 80% of one dataset (own) or of all three (combined).
# 3. Both versions were scored on the same 20% test patients; label is relapse or death within 3 years.
# 4. Points are the mean difference in C-index over the ten splits.
# 5. Lines are 95% intervals from 2,000 paired bootstrap samples of patients.
fig, ax = plt.subplots(1, 3, figsize=(7.0, 4.2), sharey=True)
fig.subplots_adjust(left=0.23, wspace=0.1, bottom=0.13, top=0.88)
for a, d in zip(ax, DS):
    for j, m in enumerate(od):
        r = g.loc[(d, m)]
        c = "#D55E00" if m == "MEAN OF 12" else "#0072B2" if m in MODELS else "black"
        a.plot([r.lo, r.hi], [j, j], color=c, lw=2 if j > 11 else 1.2)
        a.plot(r["diff"], j, "D" if j > 11 else "o", color=c, ms=5 if j > 11 else 4)
    a.axvline(0, color=".5", lw=0.8, zorder=0)
    a.axhline(11.5, color=".8", lw=0.7)
    a.set(
        title=f"Test on 20% of\n{d}", ylim=(13.6, -0.6), xlim=(-0.032, 0.062), xticks=[-0.02, 0, 0.02, 0.04]
    )
    a.xaxis.grid(True, color=".92", lw=0.5)
    a.set_axisbelow(True)
ax[0].set_yticks(range(14), [LB.get(m, m) for m in od])
ax[1].set_xlabel("C-index, combined minus own data (right = combined is better)")
fig.savefig(F / "split8020_differences.png")
plt.close(fig)
print(g.loc[[(d, m) for d in DS for m in od]][["lo", "hi"]].agg(["min", "max"]))
