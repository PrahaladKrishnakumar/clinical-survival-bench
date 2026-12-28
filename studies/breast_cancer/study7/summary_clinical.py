"""Tables of the calibration and decision curves. Exploratory"""

from common import *
from scipy.stats import t as td

DS = ["Rotterdam", "GBSG2", "METABRIC"]
MOD = "L1 ElasticNet Ridge ExtraTrees XGBoost CatBoost LightGBM SVM NeuralNet TabICL Cox Forest".split()
A3 = ["own", "others only", "combined"]
rows = []


def add(study, what, where, models, v, se=np.nan, q=1.96):
    rows.append(
        dict(
            study=study,
            what=what,
            where=str(where),
            models=models,
            value=v,
            se=se,
            lo=v - q * se,
            hi=v + q * se,
        )
    )


def nbi(x):
    x = np.asarray(x)
    return x.mean(), x.std(ddof=1) * np.sqrt(1 / len(x) + 0.25), td.ppf(0.975, len(x) - 1)


# Study 3, 12 models, ten splits
D = pd.read_csv(T + "decision_each_split.csv.gz")
D["pt"] = D.pt.round(2)
K = pd.read_csv(T + "calibration_each_split.csv")
allp = D[D.arm == "all"].pivot_table(index=["test", "split"], columns="pt", values="nb")
cur = []
for m in ("mean of 12", "blend", "Cox"):
    q = (
        D[(D.arm != "all") & (D.model.isin(MOD) if m == "mean of 12" else D.model == m)]
        .groupby(["arm", "test", "split", "pt"])
        .nb.mean()
        .unstack("pt")
    )
    G = lambda a: q.loc[a] if a != "all" else allp
    for a in A3 + ["all"]:
        c = G(a).groupby("test").mean()
        for d in DS:
            cur += [(m, a, d, p, v) for p, v in c.loc[d].items()]
        for p in (0.1, 0.2, 0.3, 0.4):
            add("3", f"net benefit: {a}", int(round(100 * p)), m, c[p].mean())
        add("3", f"net benefit: {a}", "mean 10-40", m, c.mean(axis=1).mean())
    for a, b in (
        ("combined", "own"),
        ("others only", "own"),
        ("combined", "others only"),
        ("combined", "all"),
        ("own", "all"),
    ):
        e = G(a) - G(b)
        s = lambda v: np.mean([v.xs(d, level="test").sort_index().values for d in DS], 0)
        for l, v in [("mean 10-40", e.mean(axis=1))] + [
            (int(round(100 * p)), e[p]) for p in (0.1, 0.2, 0.3, 0.4)
        ]:
            add("3", f"{a} minus {b}", l, m, *nbi(s(v)))
            if l == "mean 10-40" or b == "own":
                for d in DS:
                    add("3", f"{a} minus {b}", f"{d}, {l}", m, *nbi(v.xs(d, level="test").values))
    k = (
        K[K.model.isin(MOD) if m == "mean of 12" else K.model == m]
        .groupby(["arm", "test"])[["oe", "slope"]]
        .mean()
    )
    for a in A3:
        for d in DS:
            for c in ("oe", "slope"):
                add("3", f"{c}: {a}", d, m, k.loc[(a, d), c])
pd.DataFrame(cur, columns="models arm test pt nb".split()).to_csv(
    T + "decision_curve.csv", index=False, float_format="%.6f"
)
# Study 3, Cox, full bootstrap
if os.path.exists(W + "/cv_boot3.pkl"):
    b = pd.read_pickle(W + "/cv_boot3.pkl")
    N = [c for c in b if c.startswith("nb")]
    b["mean"] = b[N].mean(axis=1)
    z = b.pivot_table(index="boot", columns=["arm", "test"], values="mean")
    o = pd.DataFrame(rows)
    for x, y in (("combined", "own"), ("others only", "own"), ("combined", "all")):
        v = o[
            (o.study == "3")
            & (o.what == f"{x} minus {y}")
            & (o["where"] == "mean 10-40")
            & (o.models == "Cox")
        ].value.item()
        add(
            "3",
            f"{x} minus {y}, full bootstrap",
            "mean 10-40",
            "Cox",
            v,
            (z[x] - z[y]).mean(axis=1).std(ddof=1),
        )


# Study 6
def six(f, study, rng, pts, weights=None):
    b = pd.read_pickle(W + "/" + f)
    N = [c for c in b if c.startswith("nb")]
    b["mean"] = b[N].mean(axis=1)
    C = [("mean", "mean " + rng)] + [(f"nb{p}", p) for p in pts]

    def tab(q, c):
        if weights is None:
            return q.pivot_table(index="seed", columns="arm", values=c)
        u = q.pivot_table(index=["seed", "g"], columns="arm", values=c)
        w = weights / weights.sum()
        return sum(u.xs(g, level="g") * w[g] for g in weights.index)

    p, q = b[b.boot == 0], b[b.boot == 1]
    arms = [a for a in ("own", "others only", "others only, shifted", "combined", "all")]
    print(study, "repeats", q.seed.nunique())
    for c, l in C:
        x, y = tab(p, c), tab(q, c)
        for a in arms:
            add(study, f"net benefit: {a}", l, "Cox", x[a].mean())
        for a, r in (
            ("combined", "own"),
            ("others only", "own"),
            ("others only, shifted", "own"),
            ("others only, shifted", "others only"),
            ("combined", "all"),
            ("own", "all"),
            ("others only", "all"),
        ):
            add(study, f"{a} minus {r}", l, "Cox", (x[a] - x[r]).mean(), (y[a] - y[r]).std(ddof=1))
    for c in ("oe", "slope"):
        x = tab(p, c)
        for a in arms[:-1]:
            add(study, f"{c}: {a}", "mean", "Cox", x[a].mean())


if os.path.exists(W + "/cv_scanb.pkl"):
    six("cv_scanb.pkl", "6, SCAN-B", "5-20", (5, 10, 15, 20))
if os.path.exists(W + "/cv_small.pkl"):
    s = pd.read_csv(T + "small_cohorts_scores.csv", index_col=0).events
    six("cv_small.pkl", "6, small cohorts", "10-40", (10, 20, 30, 40), s)
R = pd.DataFrame(rows)
R.to_csv(T + "clinical_value.csv", index=False, float_format="%.6f")
if __name__ == "__main__":
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 400)
    print(R[~R["where"].str.contains(", [0-9]")].round(4).to_string())
