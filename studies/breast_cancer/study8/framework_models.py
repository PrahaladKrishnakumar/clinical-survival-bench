"""More tests of the framework (exploratory, after all results were known). 100 own patients (SCAN-B also 400).
data B: Study 3 design (ridge Cox) after a change of the data. models B: 11 types of model with useless external data (outcomes exchanged). scanb B: SCAN-B with other types of model.
simmodels a b: simulated studies with four types of model; is the interval of ten splits correct?"""

import collections, ast
from framework import *
import paper_models as BN

ST = pd.read_csv(PUBLISHED + "4_learning_curve/settings.csv")
ST = ST[ST.group == "n = 100"]
PAR = {
    (a, m): ast.literal_eval(collections.Counter(q.settings).most_common(1)[0][0])
    if isinstance(q.settings.iloc[0], str)
    else {}
    for (a, m), q in ST.groupby(["train", "model"])
}
FAST = [
    "L1",
    "ElasticNet",
    "Ridge",
    "ExtraTrees",
    "XGBoost",
    "CatBoost",
    "LightGBM",
    "SVM",
    "NeuralNet",
    "Cox",
    "Forest",
]


def fp(m, arm, tr, te, H):
    if m == "Cox":
        X = x6(tr)
        t, e = cut(tr.time.values, tr.event.values, H)
        return x6(te) @ cox(
            X, t, e, tr.dataset.values.astype(str), np.full(X.shape[1], 1e-3 if arm == "combined" else 1.0)
        )  # own Cox code, which finds the solution also with few events
    p = PAR.get((arm, m), {})
    p = {
        k: v
        for k, v in p.items()
        if k
        in (
            "C",
            "l1_ratio",
            "min_samples_leaf",
            "max_features",
            "max_depth",
            "n_estimators",
            "depth",
            "iterations",
            "num_leaves",
            "alpha",
        )
    }
    return BN.fitpred(m, p, tr.reset_index(drop=True), te.reset_index(drop=True), H)


def ds(b, s):
    X, t, e = b
    return X, t, e


# ---------- data ----------
def variants():
    A = three()
    Z = {g: z for g, z in problems().items() if z[7] < 10}
    r = rotterdam()
    V = {}
    V["as in the study"] = Z
    for g in Z:  # one external cohort at a time
        D, E, X, XE, P, H, S, c = Z[g]
        for h in E.coh.unique():
            i = (E.coh == h).values
            V.setdefault("external: " + h, {})[g] = (D, E[i].reset_index(drop=True), X, XE[i], P, H, S, c)
    for q in (
        0.2,
        0.4,
    ):  # missing values in the hospital, replaced by the most frequent value or the median of the hospital
        O = {}
        for g, (D, E, X, XE, P, H, S, c) in Z.items():
            rg = np.random.default_rng([71, c, int(q * 10)])
            d = D.copy()
            d["nodes"] = d.nodes.astype(float)
            d["age"] = d.age.astype(float)
            for k in ("age", "nodes", "size", "grade3", "er_pos", "hormon"):
                d.loc[rg.random(len(d)) < q, k] = np.nan
            for k in ("age", "nodes"):
                d[k] = d[k].fillna(d[k].median())
            for k in ("size", "grade3", "er_pos", "hormon"):
                d[k] = d[k].fillna(d[k].mode()[0])
            d["sg"] = d["size"]
            O[g] = (D, E, x6(d), XE, npi(d, d.nodes.values), H, S, c)
        V[f"{int(q * 100)}% missing values in the hospital"] = O
    O = {}
    for g, (
        D,
        E,
        X,
        XE,
        P,
        H,
        S,
        c,
    ) in Z.items():  # the hospital measures with errors: 20% of grade, 10% of ER, 20% of the size groups
        rg = np.random.default_rng([72, c])
        d = D.copy()
        n = len(d)
        u = rg.random(n) < 0.2
        d.loc[u, "grade3"] = 1 - d.grade3[u]
        u = rg.random(n) < 0.1
        d.loc[u, "er_pos"] = 1 - d.er_pos[u]
        L = ["<=20", "20-50", ">50"]
        k = d["size"].map({x: i for i, x in enumerate(L)}).values
        u = rg.random(n) < 0.2
        k = np.where(u, np.where(k == 1, rg.choice([0, 2], n), 1), k)
        d["size"] = np.array(L)[k]
        d["sg"] = d["size"]
        O[g] = (D, E, x6(d), XE, npi(d, d.nodes.values), H, S, c)
    V["measurement errors in the hospital"] = O
    a = A[A.coh != "GBSG2"].copy()
    R = a.coh == "Rotterdam"
    m = metabric("PATIENT")  # relapse only: deaths without a relapse are censored
    a.loc[R, "time"] = r.rtime.reindex(a.id[R]).values.astype(float)
    a.loc[R, "event"] = r.recur.reindex(a.id[R]).values
    a.loc[~R, "time"] = pd.to_numeric(m.RFS_MONTHS.reindex(a.id[~R])).values * 30.4375
    a.loc[~R, "event"] = m.RFS_STATUS.reindex(a.id[~R]).str.startswith("1").astype(float).values
    a = a.dropna(subset=["time", "event"])
    a = a[a.time > 0]
    O = {}
    for c, g in ((0, "Rotterdam"), (2, "METABRIC")):
        D, E = a[a.coh == g].reset_index(drop=True), a[a.coh != g].reset_index(drop=True)
        O[g] = (D, E, x6(D), x6(E), npi(D, D.nodes.values), 3 * YR, (100,), c)
    V["relapse only"] = O
    return V, r


def vjob(v, g, z, k):
    D, E, X, XE, P, H, S, c = z
    return [dict(version=v, test=g, **q) for q in one(D, E, X, XE, P, H, k, (100,), c)]


def small(g, z, k):
    """local models with fewer factors"""
    D, E, X, XE, P, H, S, c = z
    rg = np.random.default_rng([73, c, k])
    t, e = cut(D.time.values, D.event.values, H)
    f = folds(D.id.values, e, 5, rg)
    v = f == 0
    a = rg.permutation(np.where(~v)[0])[:100]
    s = np.full(len(D), "o")
    Y = dict(all=X, linear_age=np.delete(X, [1, 2], 1), nodes_size_grade=X[:, 3:7], nodes_only=X[:, 3:4])
    T, V = cut(E.time.values, E.event.values, H)
    r = dict(
        version="local model",
        test=g,
        seed=k,
        external=cs(t[v], e[v], s[v], lin(XE, T, V, E.coh.values.astype(str), E.id.values, rg)[0](X[v])),
    )
    for n, Q in Y.items():
        r[n] = cs(t[v], e[v], s[v], lin(Q[a], t[a], e[a], s[a], D.id.values[a], rg)[0](Q[v]))
    r["nodes_no_training"] = cs(t[v], e[v], s[v], X[v][:, 3])
    return r


def temporal(z, r, k):
    """Rotterdam: own patients from the years up to 1987, test patients from the years after"""
    D, E, X, XE, P, H, S, c = z
    rg = np.random.default_rng([74, k])
    y = r.year.reindex(D.id).values
    t, e = cut(D.time.values, D.event.values, H)
    s = np.full(len(D), "o")
    old = np.where(y <= 1987)[0]
    v = y > 1987
    a = rg.permutation(old)[:100]
    T, V = cut(E.time.values, E.event.values, H)
    ec = E.coh.values.astype(str)
    fe, ms = lin(XE, T, V, ec, E.id.values, rg)
    C = lambda q: cs(t[v], e[v], s[v], q)
    ext = fe(X)
    u, _ = update(X[a], t[a], e[a], D.id.values[a], ext[a], ms, rg)
    return dict(
        version="own patients until 1987, test after 1987",
        test="Rotterdam",
        seed=k,
        points=C(P[v]),
        own=C(lin(X[a], t[a], e[a], s[a], D.id.values[a], rg)[0](X[v])),
        external=C(ext[v]),
        pooled=C(
            lin(
                np.r_[X[a], XE],
                np.r_[t[a], T],
                np.r_[e[a], V],
                np.r_[s[a], ec],
                np.r_[D.id.values[a], E.id.values].astype(str),
                rg,
            )[0](X[v])
        ),
        update=C(u(X[v], ext[v])),
    )


# ---------- models ----------
def mjob(g, m, k):
    A = three()
    D, E = A[A.coh == g].reset_index(drop=True), A[A.coh != g].reset_index(drop=True)
    H = 3 * YR
    rg = np.random.default_rng([75, k])
    t, e = cut(D.time.values, D.event.values, H)
    f = folds(D.id.values, e, 5, rg)
    v = f == 0
    a = rg.permutation(np.where(~v)[0])[:100]
    F = E.copy()
    for c in F.coh.unique():
        i = np.where(F.coh == c)[0]
        F.iloc[i, [F.columns.get_loc("time"), F.columns.get_loc("event")]] = E.iloc[rg.permutation(i)][
            ["time", "event"]
        ].values
    C = lambda q: cs(t[v], e[v], np.full(v.sum(), "o"), q)
    te = D[v]
    return dict(
        test=g,
        model=m,
        seed=k,
        own=C(fp(m, "own", D.iloc[a], te, H)),
        useless=C(fp(m, "combined", pd.concat([D.iloc[a], F]), te, H)),
        combined=C(fp(m, "combined", pd.concat([D.iloc[a], E]), te, H)),
    )


def sjob(m, n, k):
    S, _ = scanb()
    E = deaths()
    fx = lambda d: d.assign(nodes=d.node, size=d.sg, er_pos=d.er, hormon=0.0, dataset=d.coh)
    S, E = fx(S), fx(E)
    H = 5 * YR
    rg = np.random.default_rng([76, k])
    t, e = cut(S.time.values, S.event.values, H)
    f = folds(S.id.values, e, 5, rg)
    v = f == 0
    a = rg.permutation(np.where(~v)[0])[:n]
    C = lambda q: cs(t[v], e[v], np.full(v.sum(), "o"), q)
    return dict(
        model=m,
        n=n,
        seed=k,
        own=C(fp(m, "own", S.iloc[a], S[v], H)),
        combined=C(fp(m, "combined", pd.concat([S.iloc[a], E]), S[v], H)),
    )


def simm(O, seed, M=("Ridge", "XGBoost", "LightGBM", "Cox")):
    rg = np.random.default_rng([77, seed])
    B = three()
    H = 3 * YR
    Z = {}
    o = []
    for g in O:
        x, b, u, Hz, c = O[g]
        d = B[B.coh == g].reset_index(drop=True)
        n = len(d)
        i = rg.integers(n, size=n)
        q = -np.log(rg.random(n)) / np.exp(x[i] @ b)
        k = np.searchsorted(Hz, q)
        T_ = np.where(k < len(u), u[np.minimum(k, len(u) - 1)], 1e9)
        C = rg.permutation(c)
        Z[g] = (
            d.iloc[i]
            .reset_index(drop=True)
            .assign(
                time=np.minimum(np.minimum(T_, C), H + 1 * (np.minimum(T_, C) > H)),
                event=((T_ <= C) & (T_ <= H)).astype(int),
                id=np.arange(n),
            )
        )
        z = Z[g]
        z.loc[(z.event == 0) & (z.time >= H), "time"] = H + 1
    for g in O:
        D = Z[g]
        E = pd.concat([Z[h] for h in O if h != g])
        t, e = cut(D.time.values, D.event.values, H)
        d = []
        for r in range(2):
            f = folds(np.arange(len(t)), e, 5, rg)
            for k in range(5):
                v = f == k
                a = rg.permutation(np.where(~v)[0])[:100]
                C = lambda q: cs(t[v], e[v], np.full(v.sum(), "o"), q)
                d.append(
                    np.mean(
                        [
                            C(fp(m, "combined", pd.concat([D.iloc[a], E]), D[v], H))
                            - C(fp(m, "own", D.iloc[a], D[v], H))
                            for m in M
                        ]
                    )
                )
        o.append(dict(seed=seed, test=g, diff=np.mean(d), var=np.var(d, ddof=1)))
    return o


if __name__ == "__main__":
    mode, B = sys.argv[1], int(sys.argv[2])
    warnings = __import__("warnings")
    warnings.filterwarnings("ignore")
    G3 = ("Rotterdam", "GBSG2", "METABRIC")
    par = Parallel(JOBS)
    if mode == "data":
        V, r = variants()
        d = pd.DataFrame(
            sum(par(delayed(vjob)(v, g, z, k) for v in V for g, z in V[v].items() for k in range(B)), [])
            + par(delayed(temporal)(V["as in the study"]["Rotterdam"], r, k) for k in range(B))
        )
        d.to_csv(T + "framework_models_data.csv", index=False, float_format="%.6f")
        q = d.groupby(["version", "test"], sort=False)[
            ["points", "own", "external", "pooled", "update"]
        ].mean()
        q["gain"] = q.pooled - q.own
        print(q.round(3).to_string())
        print(q.groupby(level=0, sort=False).mean().round(3).to_string())
        l = pd.DataFrame(
            par(delayed(small)(g, z, k) for g, z in V["as in the study"].items() for k in range(B))
        )
        l.to_csv(T + "framework_models_local.csv", index=False, float_format="%.6f")
        print(l.drop(columns=["version", "seed"]).groupby("test").mean().round(3).to_string())
    elif mode == "models":
        d = pd.DataFrame(
            par(
                delayed(mjob)(g, m, k)
                for m in (sys.argv[3].split(",") if len(sys.argv) > 3 else FAST)
                for g in G3
                for k in range(B)
            )
        )
        d.to_csv(T + "framework_models_models.csv", index=False, float_format="%.6f")
        print(d.groupby("model")[["own", "useless", "combined"]].mean().round(3).to_string())
    elif mode == "scanb":
        d = pd.DataFrame(
            par(delayed(sjob)(m, n, k) for m in FAST if m != "Cox" for n in (100, 400) for k in range(B))
        )
        d.to_csv(T + "framework_models_scanb.csv", index=False, float_format="%.6f")
        d["diff"] = d.combined - d.own
        print(d.groupby(["n", "model"])[["own", "combined", "diff"]].mean().round(3).to_string())
    else:
        a, b = B, int(sys.argv[3])
        O = simset()
        d = pd.DataFrame(sum(par(delayed(simm)(O, k) for k in range(a, b)), []))
        d.to_csv(f"{W}/framework_models_sim_{a}.csv", index=False)
