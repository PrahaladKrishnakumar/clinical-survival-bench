"""Stronger comparisons (exploratory): a score without training, a stronger own model, and a better way to combine own and external data.
own0: own patients, Cox without a penalty; own: ridge Cox; external: other cohorts only; pooled: equal weight for each patient (as in the paper);
update: the external Cox model is the start, and the own patients change it (ridge penalty on the change, selected with the own patients only);
points: a fixed score like the Nottingham Prognostic Index, no training"""

from base import *

LU = np.array([1, 3, 10, 30, 100, 300, 1000, 1e6])


def coxo(X, t, e, off, lam, it=40):
    """Cox model with a fixed offset and a ridge penalty lam (one stratum)"""
    o = np.lexsort((1 - e, -t))
    X, t, e, off = X[o], t[o], e[o], off[o]
    b = np.zeros(X.shape[1])
    if e.sum() == 0 or lam >= 1e6:
        return b
    last = np.searchsorted(-t, -t, side="right") - 1
    ev = np.where(e == 1)[0]
    c = np.bincount(last[ev], minlength=len(t)).astype(float)

    def ll(b):
        r = X @ b + off
        m = r.max()
        return r[ev].sum() - (c * (np.log(np.cumsum(np.exp(r - m))) + m)).sum() - 0.5 * lam * (b * b).sum()

    cur = ll(b)
    for _ in range(it):
        r = X @ b + off
        w = np.exp(r - r.max())
        S0 = np.cumsum(w)
        a = np.cumsum((c / S0)[::-1])[::-1]
        u = np.where(c > 0)[0]
        M = np.cumsum(X * w[:, None], 0)[u] / S0[u, None]
        g = X[ev].sum(0) - (X * (w * a)[:, None]).sum(0) - lam * b
        H = (X * (w * a)[:, None]).T @ X - (M * c[u, None]).T @ M + lam * np.eye(len(b))
        d = np.linalg.solve(H, g)
        q = 1.0
        while q > 1e-4:
            new = ll(b + q * d)
            if new >= cur - 1e-10:
                break
            q /= 2
        b = b + q * d
        if abs(new - cur) < 1e-7 * max(1, abs(cur)):
            break
        cur = new
    return b


def lin(X, t, e, s, ident, rg, tune=True):
    """linear predictor of a (ridge) Cox model as a function"""
    pen = select(X, t, e, s, ident, rg)[1] if tune else np.full(X.shape[1], 1e-3)
    m, sd = X.mean(0), X.std(0)
    sd = np.where(sd < 1e-9, 1, sd)
    b = cox((X - m) / sd, t, e, s, pen)
    return (lambda Z: ((Z - m) / sd) @ b), (m, sd)


def update(X, t, e, ident, off, ms, rg, div=5):
    A = (X - ms[0]) / ms[1]
    sc = np.zeros(len(LU))
    g = np.zeros(len(t))
    for _ in range(div):
        f = folds(ident, e, 5, rg)
        for j, l in enumerate(LU):
            r = np.zeros(len(t))
            for k in range(5):
                a = f != k
                r[~a] = off[~a] + A[~a] @ coxo(A[a], t[a], e[a], off[a], l)
            # log partial likelihood of all out-of-fold values: uses each event, also with few events
            o = np.argsort(-t, kind="stable")
            q = r[o]
            m = q.max()
            last = np.searchsorted(-t[o], -t[o], side="right") - 1
            L = (np.log(np.cumsum(np.exp(q - m))) + m)[last]
            sc[j] += ((q - L) * (e[o] == 1)).sum()
    l = LU[len(LU) - 1 - np.argmax(np.round(sc[::-1], 8))]
    b = coxo(A, t, e, off, l)
    return (lambda Z, o: o + ((Z - ms[0]) / ms[1]) @ b), l


def npi(d, nodes=None):
    size = d.sg.map({"<=20": 1.5, "20-50": 3.0, ">50": 6.0}).values.astype(float)
    n = (
        np.where(nodes == 0, 1, np.where(nodes <= 3, 2, 3))
        if nodes is not None
        else np.where(d.node == 1, 2, 1)
    )
    return 0.2 * size + n + np.where(d.grade3 == 1, 3, 2)


def one(D, E, X, XE, P, H, seed, sizes, cid, boot=False, ks=1):
    """D: target cohort, E: external cohorts"""
    rg = np.random.default_rng([21, cid, seed, int(boot)])
    n = len(D)
    i = rg.integers(n, size=n) if boot else np.arange(n)
    c = E.coh.values
    j = np.concatenate(
        [rg.choice(q, len(q)) if boot else q for q in (np.where(c == g)[0] for g in np.unique(c))]
    )
    X, ident, P = X[i], D.id.values[i], P[i]
    t, e = cut(D.time.values[i], D.event.values[i], H)
    Xe, Ie, Se = XE[j], E.id.values[j], c[j].astype(str)
    T, V = cut(E.time.values[j], E.event.values[j], H)
    s = np.full(n, "own")
    f = folds(ident, e, 5, rg)
    fe, ms = lin(Xe, T, V, Se, Ie, rg)
    ext = fe(X)
    o = []
    for k in range(ks):
        v = np.where(f == k)[0]
        tr = rg.permutation(np.where(f != k)[0])
        C = lambda r: cs(t[v], e[v], s[v], r)
        for m in sizes:
            a = tr[:m]
            if len(a) < m * 0.8 or e[a].sum() < 2:
                continue
            r = dict(
                external=C(ext[v]),
                points=C(P[v]),
                own0=C(lin(X[a], t[a], e[a], s[a], ident[a], rg, False)[0](X[v])),
                own=C(lin(X[a], t[a], e[a], s[a], ident[a], rg)[0](X[v])),
                pooled=C(
                    lin(
                        np.r_[X[a], Xe],
                        np.r_[t[a], T],
                        np.r_[e[a], V],
                        np.r_[s[a], Se],
                        np.r_[ident[a], Ie].astype(str),
                        rg,
                    )[0](X[v])
                ),
            )
            u, l = update(X[a], t[a], e[a], ident[a], ext[a], ms, rg)
            r["update"] = C(u(X[v], ext[v]))
            o.append(dict(cid=cid, seed=seed, n=m, ev=int(e[a].sum()), pen=l, **r))
    return o


def boot(D, E, X, XE, P, H, seed, sizes, cid, pe, ks, short=False):
    """one bootstrap repeat with ks splits: the patients of all cohorts are drawn again. pe: penalty of the external model, selected once with the original patients (it has thousands of patients); it is also used for pooled data"""
    rg = np.random.default_rng([23, cid, seed])
    n = len(D)
    i = rg.integers(n, size=n)
    c = E.coh.values
    j = np.concatenate([rg.choice(q, len(q)) for q in (np.where(c == g)[0] for g in np.unique(c))])
    X, ident, P = X[i], D.id.values[i], P[i]
    t, e = cut(D.time.values[i], D.event.values[i], H)
    Xe, Se = XE[j], c[j].astype(str)
    T, V = cut(E.time.values[j], E.event.values[j], H)
    s = np.full(n, "own")

    def fit(X, t, e, s):
        m, sd = X.mean(0), X.std(0)
        sd = np.where(sd < 1e-9, 1, sd)
        b = cox((X - m) / sd, t, e, s, np.full(X.shape[1], pe))
        return (lambda Z: ((Z - m) / sd) @ b), (m, sd)

    fe, ms = fit(Xe, T, V, Se)
    ext = fe(X)
    o = []
    for r in range(-(-ks // 5)):
        f = folds(ident, e, 5, rg)
        for k in range(5):
            v = np.where(f == k)[0]
            tr = rg.permutation(np.where(f != k)[0])
            C = lambda r: cs(t[v], e[v], s[v], r)
            z = dict(external=C(ext[v]), points=C(P[v]))
            for m in sizes:
                a = tr[:m]
                if e[a].sum() < 2 or e[v].sum() < 1:
                    continue
                w = dict(
                    own0=C(lin(X[a], t[a], e[a], s[a], ident[a], rg, False)[0](X[v])),
                    own=C(lin(X[a], t[a], e[a], s[a], ident[a], rg)[0](X[v])),
                    pooled=C(fit(np.r_[X[a], Xe], np.r_[t[a], T], np.r_[e[a], V], np.r_[s[a], Se])[0](X[v])),
                )
                if not short:
                    u, l = update(X[a], t[a], e[a], ident[a], ext[a], ms, rg)
                    w["update"] = C(u(X[v], ext[v]))
                o.append(dict(cid=cid, seed=seed, n=m, split=r * 5 + k, **z, **w))
    return (
        pd.DataFrame(o)
        .groupby(["cid", "seed", "n"], as_index=False)[
            ["own0", "own", "points", "external", "pooled"] + ["update"] * (not short)
        ]
        .mean()
    )


def problems():
    A = three()
    Z = {}
    for q, g in enumerate(["Rotterdam", "GBSG2", "METABRIC"]):
        d, x = A[A.coh == g].reset_index(drop=True), A[A.coh != g].reset_index(drop=True)
        Z[g] = (d, x, x6(d), x6(x), npi(d, d.nodes.values), 3 * YR, (100, 200, 400, 800, 1400), q)
    for q, (g, d) in enumerate(geo().items()):
        Z[g] = (d, A, x5(d), x5(A), npi(d), 3 * YR, (int(len(d) * 0.8),), 10 + q)
    S, _ = scanb()
    E = deaths()
    Z["SCAN-B"] = (S, E, x5(S), x5(E), npi(S), 5 * YR, (100, 200, 400, 800, 1400), 20)
    return Z


def go(g, z, seed):
    D, E, X, XE, P, H, S, cid = z
    S = (min(S[0], int(len(D) * 0.78)),) if cid in range(10, 20) else S
    return [dict(test=g, **r) for r in one(D, E, X, XE, P, H, seed, S, cid)]


def gob(g, z, seed, pe, sizes, ks):
    D, E, X, XE, P, H, S, cid = z
    return boot(
        D, E, X, XE, P, H, seed, (int(len(D) * 0.78),) if cid in range(10, 20) else sizes, cid, pe, ks
    ).assign(test=g)


def penalty(z):
    D, E, X, XE, P, H, S, cid = z
    t, e = cut(E.time.values, E.event.values, H)
    return select(XE, t, e, E.coh.values.astype(str), E.id.values, np.random.default_rng(5))[0]


if __name__ == "__main__":
    B = int(sys.argv[1])
    mode = sys.argv[2]
    Z = problems()
    if mode == "points":
        d = pd.DataFrame(sum(Parallel(JOBS)(delayed(go)(g, Z[g], k) for k in range(B) for g in Z), []))
        d.to_pickle(W + "/baselines_points.pkl")
    elif (
        mode == "s6"
    ):  # Study 6 again, with more splits in each repeat: SCAN-B two times five folds, small cohorts four times five folds
        a, b = map(int, sys.argv[3:5])
        Z = {g: z for g, z in Z.items() if z[7] >= 10}
        pe = dict(zip(Z, Parallel(JOBS)(delayed(penalty)(Z[g]) for g in Z)))

        def job(g, k):
            D, E, X, XE, P, H, S, cid = Z[g]
            return boot(
                D,
                E,
                X,
                XE,
                P,
                H,
                1000 + k,
                S if cid == 20 else (int(len(D) * 0.79),),
                cid,
                pe[g],
                10 if cid == 20 else 20,
                True,
            ).assign(test=g)

        pd.concat(Parallel(JOBS)(delayed(job)(g, k) for k in range(a, b) for g in Z)).to_pickle(
            f"{W}/study6_boot_{a}.pkl"
        )
    else:  # part of the repeats: python baselines.py 200 boot 0 50
        a, b = map(int, sys.argv[3:5])
        pe = dict(zip(Z, Parallel(JOBS)(delayed(penalty)(Z[g]) for g in Z)))
        d = pd.concat(
            Parallel(JOBS)(delayed(gob)(g, Z[g], k, pe[g], (100, 400), 10) for k in range(a, b) for g in Z)
        )
        d.to_pickle(f"{W}/baselines_boot_{a}.pkl")
        print(pe)
