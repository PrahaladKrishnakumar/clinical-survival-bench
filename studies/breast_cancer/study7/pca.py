"""How much do the patients of the cohorts overlap? PCA of the five shared factors (11 cohorts) and of the genes (9 cohorts), with numbers for the overlap. Descriptive, no outcome is used."""

from common import *
from scipy.stats import gaussian_kde
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score

MAIN = ["Rotterdam", "GBSG2", "METABRIC"]
LAB = ["Age", "Positive nodes", "Tumor size", "Grade 3", "ER positive"]


def table():
    S, _ = scanb()
    P = (
        [three()[F5 + ["coh", "id"]]]
        + [d[F5 + ["coh", "id"]] for d in geo().values()]
        + [S[F5 + ["coh", "id"]]]
    )
    d = pd.concat(P, ignore_index=True)
    d["coh"] = d.coh.replace("SCANB", "SCAN-B")
    return d


def pca(X, w):
    """PCA after standardization; w = weight of each patient (each cohort has the same total weight)"""
    w = w / w.sum()
    m = w @ X
    s = np.sqrt(w @ (X - m) ** 2)
    Z = (X - m) / s
    l, V = np.linalg.eigh((Z * w[:, None]).T @ Z)
    o = np.argsort(-l)
    l, V = l[o], V[:, o]
    V = V * np.sign(V.sum(0))
    return Z @ V, V, l / l.sum()


def area(a, b, g):
    """shared area of two smooth densities in the PCA plane (1 = equal, 0 = no overlap)"""
    p, q = (gaussian_kde(x.T, 0.35)(g) for x in (a, b))
    return np.minimum(p / p.sum(), q / q.sum()).sum()


def grid(P):
    lo, hi = P.min(0) - 1, P.max(0) + 1
    return np.array(np.meshgrid(*[np.linspace(lo[k], hi[k], 70) for k in (0, 1)])).reshape(2, -1)


def auc(X, y):
    """can a model tell the two groups apart? 0.5 = no"""
    w = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    p = np.zeros(len(y))
    for k in range(5):
        p += cross_val_predict(
            LogisticRegression(max_iter=10000),
            X,
            y,
            cv=StratifiedKFold(5, shuffle=True, random_state=k),
            method="predict_proba",
            params=dict(sample_weight=w),
        )[:, 1]
    return roc_auc_score(y, p)


def twin(a, b):
    """share of the patients of a with a patient in b who has the same node status, size group, grade 3 and ER, and an age that differs by 2 years or less"""
    k = lambda d: (d.node * 24 + d.sg.map({"<=20": 0, "20-50": 1, ">50": 2}) * 4 + d.grade3 * 2 + d.er).values
    kb, ab = k(b), b.age.values
    return np.mean([(np.abs(ab[kb == u] - v) <= 2).any() for u, v in zip(k(a), a.age.values)])


if __name__ == "__main__":
    d = table()
    C = list(dict.fromkeys(d.coh))
    c = d.coh.values
    X = np.c_[d.age, d.node, d.sg.map({"<=20": 0, "20-50": 1, ">50": 2}), d.grade3, d.er].astype(float)
    w = 1 / d.coh.map(d.coh.value_counts()).values
    P, V, l = pca(X, w)
    g = grid(P[:, :2])
    rg = np.random.default_rng(0)
    pd.DataFrame(V[:, :2], LAB, ["PC1", "PC2"]).assign(part=pd.Series(l, LAB)).to_csv(
        T + "pca_directions.csv"
    )
    Q = (X - X.mean(0)) / X.std(0)
    F = np.c_[Q, Q[:, 0] ** 2]
    r = []
    for t in C:
        a = c == t
        ref = np.isin(c, [m for m in MAIN if m != t])
        n = min(a.sum(), 10**9)
        y = np.r_[np.ones(a.sum()), np.zeros(ref.sum())].astype(int)
        R = P[ref][:, :2]
        top = [area(R[rg.choice(len(R), a.sum())], R, g) for _ in range(20)]
        r.append(
            dict(
                cohort=t,
                patients=int(a.sum()),
                reference=" + ".join(m for m in MAIN if m != t),
                area=area(P[a][:, :2], R, g),
                area_random=np.mean(top),
                twin=twin(d[a], d[ref]),
                auc=auc(np.r_[F[a], F[ref]], y),
                pc1=P[a, 0].mean(),
                pc2=P[a, 1].mean(),
            )
        )
    r = pd.DataFrame(r)
    r.to_csv(T + "pca_overlap.csv", index=False, float_format="%.4f")
    e = [
        1
        - sum(w[c == t] @ (P[c == t, k] - np.average(P[c == t, k], weights=w[c == t])) ** 2 for t in C)
        / (w @ (P[:, k] - np.average(P[:, k], weights=w)) ** 2)
        for k in (0, 1)
    ]
    print(r.round(3).to_string())
    print("share of variance", l.round(3))
    print(pd.DataFrame(V[:, :2], LAB).round(2))
    print("share of the variance of PC1, PC2 between cohorts", np.round(e, 3))
    pickle.dump(dict(P=P[:, :2], c=c, l=l, V=V, C=C, e=e), open(W + "/pca_clin.pkl", "wb"))
    # genes
    E = pickle.load(open(C6 + "/geo_cohorts.pkl", "rb"))
    m = pd.DataFrame(json.load(open(C6 + "/metabric_expr.json")))
    sb = pd.read_pickle(C6 + "/scanb_expr.pkl")
    A = three()
    m = m.reindex(A[A.dataset == "METABRIC"].id)
    m = m.loc[:, m.isna().mean() < 0.05]
    m = m.fillna(m.median())
    D = {"METABRIC": m} | {q: E[q][1].loc[E[q][0].index] for q in GEO} | {"SCAN-B": sb.loc[scanb()[0].id]}
    gs = sorted(set.intersection(*[set(x.columns[x.std() > 0]) for x in D.values()]))
    D = {k: x[gs].values.astype(float) for k, x in D.items()}
    c = np.concatenate([[k] * len(x) for k, x in D.items()])
    w = np.concatenate([np.full(len(x), 1 / len(x)) for x in D.values()])
    o = {}
    for n, f in (("before", lambda x: x), ("after", lambda x: (x - x.mean(0)) / x.std(0, ddof=1))):
        P, V, l = pca(np.vstack([f(x) for x in D.values()]), w)
        e = [
            1
            - sum(w[c == t] @ (P[c == t, k] - P[c == t, k].mean()) ** 2 for t in D)
            / (w @ (P[:, k] - w @ P[:, k] / w.sum()) ** 2)
            for k in (0, 1)
        ]
        g = grid(P[:, :2])
        ar = {t: area(P[c == t][:, :2], P[c != t][:, :2], g) for t in D}
        o[n] = dict(P=P[:, :2], l=l[:2], e=e, area=ar)
        print(
            n,
            len(gs),
            "genes",
            len(c),
            "patients, share",
            l[:2].round(3),
            "between cohorts",
            np.round(e, 3),
            {k: round(v, 2) for k, v in ar.items()},
        )
    # the same patient in two cohorts? highest correlation of the gene profile with a patient of another cohort
    Z = {
        k: (lambda z: (z - z.mean(1, keepdims=True)) / z.std(1, keepdims=True))(
            (x - x.mean(0)) / x.std(0, ddof=1)
        )
        for k, x in D.items()
    }
    q = []
    for i, a in enumerate(D):
        for b in list(D)[i + 1 :]:
            K = Z[a] @ Z[b].T / len(gs)
            q.append(
                dict(a=a, b=b, highest=K.max(), above_08=int((K > 0.8).sum()), p999=np.quantile(K, 0.999))
            )
    q = pd.DataFrame(q)
    q.to_csv(T + "pca_same_patient.csv", index=False, float_format="%.4f")
    print(q.sort_values("highest").tail(8).round(2).to_string())
    # for comparison: tumors that SCAN-B measured two times
    z = ((sb - sb.mean()) / sb.std()).loc[:, sb.std() > 0]
    k = [(i, i.split("repl")[0]) for i in sb.index if "repl" in i]
    k = pd.DataFrame(
        [dict(sample=x, correlation=np.corrcoef(z.loc[x], z.loc[y])[0, 1]) for x, y in k if y in z.index]
    ).correlation
    pd.DataFrame([dict(tumors=len(k), q05=k.quantile(0.05), median=k.median())]).to_csv(
        T + "pca_repeated_samples.csv", index=False, float_format="%.4f"
    )
    o["c"] = c
    o["genes"] = len(gs)
    pickle.dump(o, open(W + "/pca_genes.pkl", "wb"))
    pd.DataFrame(
        [
            dict(
                version=n,
                genes=len(gs),
                patients=len(c),
                share_pc1=o[n]["l"][0],
                share_pc2=o[n]["l"][1],
                between_pc1=o[n]["e"][0],
                between_pc2=o[n]["e"][1],
                **{f"area {k}": v for k, v in o[n]["area"].items()},
            )
            for n in ("before", "after")
        ]
    ).to_csv(T + "pca_genes.csv", index=False, float_format="%.4f")
