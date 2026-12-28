"""Main test 1: seven real small cohorts (GEO). own, combined and external training data"""

from common import *
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

H = 3 * YR
D = geo()
A = three()
EX = x5(A)
et, ee = cut(A.time.values, A.event.values, H)
ec, ei = A.coh.values, A.id.values


def risk(model, X, t0, e0, s, ident, Xte, rg):
    """model trained on X; t0, e0 are not cut"""
    if model == "Cox":
        t, e = cut(t0, e0, H)
        return fitcox(X, t, e, s, ident, Xte, rg)
    y, w = np.zeros(len(s)), np.zeros(len(s))
    for g in np.unique(s):
        i = s == g
        y[i], w[i] = ipcw(t0[i], e0[i], H)
    k = w > 0
    X, y, w, s, ident = X[k], y[k], w[k], s[k], ident[k]
    if model == "Ridge":
        a, b = st(X, Xte)
        P = [dict(C=c) for c in np.logspace(-4, 1, 6)]
        F = lambda p, X, y, w: LogisticRegression(max_iter=10000, **p).fit(X, y, sample_weight=w)
    else:
        a, b = X, Xte
        P = [dict(max_depth=d, n_estimators=n) for d in (2, 4) for n in (60, 150)]
        F = lambda p, X, y, w: XGBClassifier(
            learning_rate=0.05, subsample=0.8, min_child_weight=5, n_jobs=1, random_state=0, **p
        ).fit(X, y, sample_weight=w)
    f = folds(ident, np.unique(s, return_inverse=True)[1] * 2 + y.astype(int), 5, rg)
    L = []
    for p in P:
        o = np.zeros(len(y))
        for j in range(5):
            o[f == j] = F(p, a[f != j], y[f != j], w[f != j]).predict_proba(a[f == j])[:, 1]
        o = np.clip(o, 1e-4, 1 - 1e-4)
        L.append(-(w * (y * np.log(o) + (1 - y) * np.log(1 - o))).sum())
    return F(P[int(np.argmin(L))], a, y, w).predict_proba(b)[:, 1].astype(float)


def run(g, seed, model="Cox", boot=False):
    """one 5-fold split of cohort g. boot: draw the patients of all cohorts again first"""
    rg = np.random.default_rng([11, GEO.index(g), seed, int(boot)])
    d = D[g]
    n = len(d)
    i = rg.integers(n, size=n) if boot else np.arange(n)
    j = np.concatenate(
        [rg.choice(q, len(q)) if boot else q for q in (np.where(ec == c)[0] for c in np.unique(ec))]
    )
    X, t0, e0, ident = x5(d)[i], d.time.values[i], d.event.values[i].astype(int), d.id.values[i]
    Xe, T0, E0, Ie, S = EX[j], A.time.values[j], A.event.values[j], ei[j], ec[j]
    t, e = cut(t0, e0, H)
    f = folds(ident, e, 5, rg)
    s = np.full(n, g)
    P = {a: np.zeros(n) for a in ("own", "combined")}
    P["external"] = risk(model, Xe, T0, E0, S, Ie, X, rg)
    P["external, shifted"] = np.zeros(n)
    for k in range(5):
        a, v = f != k, f == k
        P["own"][v] = risk(model, X[a], t0[a], e0[a], s[a], ident[a], X[v], rg)
        P["combined"][v] = risk(
            model,
            np.r_[X[a], Xe],
            np.r_[t0[a], T0],
            np.r_[e0[a], E0].astype(int),
            np.r_[s[a], S],
            np.r_[ident[a], Ie],
            X[v],
            rg,
        )
        y, w = ipcw(t0[a], e0[a], H)
        P["external, shifted"][v] = sig(logit(P["external"][v]) + shift(P["external"][a], y, w))
    return dict(g=g, seed=seed, model=model, i=i, f=f, P=P)


def parts(r):
    """correct pairs and usable pairs inside the folds, for each arm; Brier parts"""
    d = D[r["g"]]
    t, e = cut(d.time.values[r["i"]], d.event.values[r["i"]].astype(int), H)
    o = {}
    for a, p in r["P"].items():
        i, K, M = KM(t, e, p)
        m = r["f"][i][:, None] == r["f"][None]
        o[a] = (K * m, M * m)
    return i, o


def cidx(r):
    _, o = parts(r)
    return {a: K.sum() / max(M.sum(), 1) for a, (K, M) in o.items()}


def brier(r):
    d = D[r["g"]]
    y, w = ipcw(d.time.values[r["i"]], d.event.values[r["i"]], H)
    return {a: (w * (y - p) ** 2).sum() / w.sum() for a, p in r["P"].items()}


if __name__ == "__main__":
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 250
    R = Parallel(JOBS)(
        delayed(run)(g, k, m)
        for m, K in (("Cox", 20), ("Ridge", 5), ("XGBoost", 5))
        for g in GEO
        for k in range(K)
    )
    pickle.dump(R, open(W + "/small_points.pkl", "wb"))
    Q = Parallel(JOBS)(
        delayed(lambda g, k: (lambda r: dict(g=g, seed=k, C=cidx(r), B=brier(r)))(run(g, k, "Cox", True)))(
            g, k
        )
        for k in range(B)
        for g in GEO
    )
    pickle.dump(Q, open(W + "/small_boot.pkl", "wb"))
    print("done, no score shown")
