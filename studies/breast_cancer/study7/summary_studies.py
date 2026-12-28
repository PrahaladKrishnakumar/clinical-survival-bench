"""Tables of the training uncertainty (Studies 1 to 3) and of the Holm correction (all studies)"""

import warnings

warnings.filterwarnings("ignore")
from common import *
from scipy.stats import norm, t as tdist

B = PUBLISHED
R = lambda p: pd.read_csv(B + p)
DS = ["Rotterdam", "GBSG2", "METABRIC"]
MOD = "L1 ElasticNet Ridge ExtraTrees XGBoost CatBoost LightGBM SVM NeuralNet TabICL Cox Forest".split()


def nb(x):
    """mean of ten overlapping splits, 95% interval of Nadeau and Bengio (test part 20%, training part 80%)"""
    x = np.asarray(x)
    se = x.std(ddof=1) * np.sqrt(1 / len(x) + 0.25)
    q = tdist.ppf(0.975, len(x) - 1)
    return dict(
        diff=x.mean(),
        se=se,
        lo=x.mean() - q * se,
        hi=x.mean() + q * se,
        p=2 * tdist.sf(abs(x.mean()) / se, len(x) - 1),
    )


rows = []
# ten splits, all models
e = R("3_split/split8020_each_split.csv")
e = e[e.value == "difference"]
for d in DS:
    rows.append(dict(study="2", n="80%", test=d, models="mean of 12", method="ten splits", **nb(e[d])))
rows.append(
    dict(
        study="2",
        n="80%",
        test="Mean of 3",
        models="mean of 12",
        method="ten splits",
        **nb(e[DS].mean(axis=1)),
    )
)
L = pd.read_csv(T + "learning_curve_each_split.csv.gz")
P = L.pivot_table(index=["n", "test", "split", "arm"], columns="model", values="C")
P["mean of 12"] = P[MOD].mean(axis=1)
P["without SVM"] = P[[m for m in MOD if m != "SVM"]].mean(axis=1)
G = P.xs("combined", level="arm") - P.xs("own", level="arm")
for n in (100, 200, 400, 800, 1400):
    for m in ("mean of 12", "without SVM", "Cox", "blend"):
        ts = [d for d in DS if (n, d) in G.index.droplevel(2)]
        for d in ts:
            rows.append(dict(study="3", n=n, test=d, models=m, method="ten splits", **nb(G.loc[(n, d)][m])))
        if len(ts) == 3:
            rows.append(
                dict(
                    study="3",
                    n=n,
                    test="Mean of 3",
                    models=m,
                    method="ten splits",
                    **nb(np.mean([G.loc[(n, d)][m].values for d in ts], 0)),
                )
            )
O = P.xs("combined", level="arm") - P.xs("others only", level="arm")
for n in (100, 200, 400):
    rows.append(
        dict(
            study="3",
            n=n,
            test="Mean of 3",
            models="mean of 12",
            method="ten splits, combined minus others only",
            **nb(np.mean([O.loc[(n, d)]["mean of 12"].values for d in DS], 0)),
        )
    )
# full bootstrap, Cox
U = pd.read_pickle(W + "/unc_boot.pkl")
U["compared"] = U.compared.astype(str)
bd = R("2_benchmark/benchmark_differences.csv")
s2 = R("3_split/split8020_differences.csv")
lc = R("4_learning_curve/summary.csv")
for (st_, d, k), q in U.groupby(["study", "test", "compared"]):
    if st_ == "1":
        r = bd[(bd.test == d) & (bd.h == 3) & (bd.minus == k) & (bd.what == "Cox")].iloc[0]
        v, a, b = r.dC, r.lo, r.hi
    elif st_ == "2":
        r = s2[(s2.minus == "own") & (s2.score == "C") & (s2.test == d) & (s2.what == "Cox")].iloc[0]
        v, a, b = r["diff"], r.lo, r.hi
    else:
        r = lc[(lc.minus == "own") & (lc.models == "Cox only") & (lc.test == d) & (lc.n == f"n = {k}")].iloc[
            0
        ]
        v, a, b = r.difference, r.low, r.high
    o = out(v, q["diff"].std(ddof=1))
    rows.append(
        dict(
            study=st_,
            n=k,
            test=d,
            models="Cox",
            method="full bootstrap",
            diff=v,
            se=o["se"],
            lo=o["lo"],
            hi=o["hi"],
            p=2 * norm.sf(abs(o["z"])),
            old_lo=a,
            old_hi=b,
            boot_mean=q["diff"].mean(),
            width_ratio=(o["hi"] - o["lo"]) / (b - a),
        )
    )
for st_, k in [("2", "2"), ("3", "100"), ("3", "200"), ("3", "400")]:
    q = (
        U[(U.study == st_) & (U.compared == k)]
        .pivot(index="boot", columns="test", values="diff")
        .mean(axis=1)
    )
    r = (
        s2[(s2.minus == "own") & (s2.score == "C") & (s2.test == "MEAN OF 3") & (s2.what == "Cox")].iloc[0]
        if st_ == "2"
        else lc[
            (lc.minus == "own") & (lc.models == "Cox only") & (lc.test == "MEAN OF 3") & (lc.n == f"n = {k}")
        ].iloc[0]
    )
    v, a, b = (r["diff"], r.lo, r.hi) if st_ == "2" else (r.difference, r.low, r.high)
    o = out(v, q.std(ddof=1))
    rows.append(
        dict(
            study=st_,
            n=k,
            test="Mean of 3",
            models="Cox",
            method="full bootstrap",
            diff=v,
            se=o["se"],
            lo=o["lo"],
            hi=o["hi"],
            p=2 * norm.sf(abs(o["z"])),
            old_lo=a,
            old_hi=b,
            boot_mean=q.mean(),
            width_ratio=(o["hi"] - o["lo"]) / (b - a),
        )
    )
Z = pd.DataFrame(rows)
Z.to_csv(T + "training_uncertainty.csv", index=False, float_format="%.6f")
if __name__ == "__main__":
    pd.set_option("display.width", 250)
    print(Z.round(4).to_string())
    D = pd.read_csv(T + "draws_of_100_own_patients.csv")
    D["gain"] = D.combined - D.own
    print(
        D.groupby("test")
        .agg(
            ev=("events", "median"),
            evlo=("events", "min"),
            evhi=("events", "max"),
            mean=("gain", "mean"),
            sd=("gain", "std"),
            lo=("gain", lambda x: x.quantile(0.025)),
            hi=("gain", lambda x: x.quantile(0.975)),
            share=("gain", lambda x: (x > 0).mean()),
        )
        .round(3)
    )
