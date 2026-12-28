"""Exploratory checks of option 5 (3 years, clinical + genes): other divisions of the inner folds, cohorts removed, fixed penalties"""

from eval5 import *

H3 = 3 * YR


def arrays(without):
    B_, cl, G, *_ = data(without=without)
    return cl, G, *cut_(B_.time.values, B_.event.values.astype(int), H3), B_.coh.values


def genes_score(P, d, seed=0, lam=None):
    """risk score of cohort d from the other cohorts, and the penalty; lam = fixed penalty"""
    cl, G, t, e, s = P
    tr, te = np.where(s != d)[0], np.where(s == d)[0]
    if lam is None:
        return fit(cl, G, t, e, s, tr, te, seed)
    X = np.hstack([cl, G])
    m, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
    pen = np.r_[np.full(cl.shape[1], 1e-3), np.full(G.shape[1], float(lam))]
    return ((X[te] - m) / sd) @ cox((X[tr] - m) / sd, t[tr], e[tr], s[tr], pen), lam


def clinical_score(P, d):
    cl, _, t, e, s = P
    return fit(cl, None, t, e, s, np.where(s != d)[0], np.where(s == d)[0])[0]


def point(P, d, **k):
    te = P[4] == d
    t, e = P[2][te], P[3][te]
    r, lam = genes_score(P, d, **k)
    good, n = pairs(t, e, r)
    good0, _ = pairs(t, e, clinical_score(P, d))
    return dict(
        test=d,
        events=int(e.sum()),
        lam=float(lam),
        C_clinical=good0 / n,
        C_genes=good / n,
        diff=(good - good0) / n,
    )


def checks(P):
    """P: {removed cohort or None: arrays}"""
    J = [(x, d, "drop one", {}) for x in P for d in np.unique(P[x][4])]
    for x in (None, "GSE19615"):
        for d in np.unique(P[x][4]):
            J += [(x, d, "seed", dict(seed=k)) for k in range(1, 21)]
            J += [(x, d, "fixed penalty", dict(lam=v)) for v in LAM]
    one = lambda x, d, what, k: dict(
        check=what, removed=x or "none", seed=k.get("seed", 0), **point(P[x], d, **k)
    )
    return pd.DataFrame(Parallel(JOBS, batch_size=4)(delayed(one)(*j) for j in J))


def seeds(P, d):
    te = P[4] == d
    t, e = P[2][te], P[3][te]
    W = boots(len(t))
    c0, b0 = cboot(t, e, clinical_score(P, d), W)
    known, out = {}, []
    for k in range(21):
        r, lam = genes_score(P, d, seed=k)
        if lam not in known:
            known[lam] = cboot(t, e, r, W)
        out.append(known[lam])
    return int(e.sum()), np.array([c - c0 for c, _ in out]), np.array([b - b0 for _, b in out])


def seed_intervals(P):
    T = []
    for x in (None, "GSE19615"):
        R = Parallel(JOBS)(delayed(seeds)(P[x], d) for d in np.unique(P[x][4]))
        w = np.array([r[0] for r in R], float)
        w /= w.sum()
        v = sum(a * r[1] for a, r in zip(w, R))
        b = sum(a * r[2] for a, r in zip(w, R))
        for k in range(21):
            T.append((x or "none", str(k), v[k], *ci(b[k]), *ci(b[k], 99)))
        T.append((x or "none", "mean of 21", v.mean(), *ci(b.mean(0)), *ci(b.mean(0), 99)))
    return pd.DataFrame(T, columns=["removed", "inner_fold_seed", "diff", "lo95", "hi95", "lo99", "hi99"])
