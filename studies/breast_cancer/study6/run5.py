"""Option 5: trains the Cox models and keeps every risk score. No score is shown here."""

from opt5 import *

ARMS5 = ["clin", "clin+genes", "genes", "clin+one", "clin+pcs"]


def pcs(Z, tr, k=200):
    """principal components from the training rows only"""
    mu = Z[tr].mean(0)
    U, S, V = (
        np.linalg.svd(Z[tr] - mu, full_matrices=False)
        if len(tr) <= Z.shape[1]
        else (None, None, np.linalg.eigh((Z[tr] - mu).T @ (Z[tr] - mu))[1].T[::-1])
    )
    return (Z - mu) @ V[:k].T


def design(arm, cl, G, pro, Pc):
    return dict(
        [
            ("clin", (cl, None)),
            ("clin+genes", (cl, G)),
            ("genes", (None, G)),
            ("clin+one", (np.c_[cl, pro], None)),
            ("clin+pcs", (cl, Pc)),
        ]
    )[arm]


def loco(D, out, years=(3, 5), arms=ARMS5, shuffle=None):
    """train on all cohorts but one, risk score for the cohort that was left out"""
    B_, cl, G, pro, Z = D[:5]
    s = B_.coh.values
    t0, e0 = B_.time.values, B_.event.values.astype(int)
    n = np.arange(len(s))
    if shuffle is not None:  # check: gene rows given to other patients of the same cohort
        rg = np.random.default_rng(shuffle)
        p = n.copy()
        for c in np.unique(s):
            i = n[s == c]
            p[i] = rg.permutation(i)
        G, pro = G[p], pro[p]

    def one(d, h):
        t, e = cut_(t0, e0, h * YR)
        tr, te = n[(s != d) & (s != "SCANB")], n[s == d]
        Pc = pcs(Z, tr) if "clin+pcs" in arms else None
        return [
            dict(test=d, years=h, arm=a, lam=l, idx=te, r=r)
            for a in arms
            for r, l in [fit(*design(a, cl, G, pro, Pc), t, e, s, tr, te)]
        ]

    R = sum(Parallel(JOBS)(delayed(one)(d, h) for h in years for d in np.unique(s)), [])
    pickle.dump(R, open(f"{C}/{out}.pkl", "wb"))
    return R


def met10(D, out, years=(3,)):
    """METABRIC, the same ten splits. The extra clinical factors are only in METABRIC; they are constant in the other cohorts, so they have no effect there"""
    B_, cl, G, pro, Z, _, A = D
    s = B_.coh.values
    m = s == "METABRIC"
    a = A.loc[B_.row.values[m]]
    ex = np.zeros((len(s), 4))
    ex[m] = np.c_[np.log2(a.nodes + 1), a.hormon, a.meno, a.pr_pos]
    X8 = np.c_[cl, ex]
    pos = pd.Series(np.where(m)[0], index=B_.row.values[m])
    SP = splits(A)
    geo = np.where(~np.isin(s, ["METABRIC", "SCANB"]))[0]
    t0, e0 = B_.time.values, B_.event.values.astype(int)

    def one(i, h):
        u, v = [pos.reindex(x[A.dataset.values[x] == "METABRIC"]).values.astype(int) for x in SP[i]]
        t, e = cut_(t0, e0, h * YR)
        both = np.r_[u, geo]
        return [
            dict(split=i, years=h, arm=n_, lam=l, idx=v, r=r)
            for n_, g, tr in (
                ("8 own", None, u),
                ("8+genes own", G, u),
                ("8 all", None, both),
                ("8+genes all", G, both),
            )
            for r, l in [fit(X8, g, t, e, s, tr, v)]
        ]

    R = sum(Parallel(JOBS)(delayed(one)(i, h) for h in years for i in range(10)), [])
    pickle.dump(R, open(f"{C}/{out}.pkl", "wb"))
    return R
