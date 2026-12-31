"""Tests of the framework (exploratory, after all results were known). Modes:
shuffle B: false-gain control. The times and events of the external patients are exchanged at random inside each cohort, so the external data has no information.
scores B: Uno's C-index (censoring weights), Brier score of each method, and a second way to combine the data: the external patients get a smaller weight, selected with the own patients.
noage B: SCAN-B without age as a factor.
coverage B: simulation. New cohorts come from Cox models fitted to the real cohorts, so the true mean gain is known. How often does the Nadeau-Bengio interval of ten splits hold it?"""

from baselines import *

A0 = np.array([0, 0.01, 0.03, 0.1, 0.3, 1.0])


def coxw(X, t, e, s, sw, pen, it=40):
    """ridge Cox with strata; sw: weight of each stratum"""
    G = []
    for g in np.unique(s):
        i = np.where(s == g)[0]
        i = i[np.lexsort((1 - e[i], -t[i]))]
        tt, ee = t[i], e[i]
        if ee.sum() == 0 or sw(g) == 0:
            continue
        last = np.searchsorted(-tt, -tt, side="right") - 1
        ev = np.where(ee == 1)[0]
        G.append((X[i], ev, np.bincount(last[ev], minlength=len(i)).astype(float), sw(g)))
    b = np.zeros(X.shape[1])

    def ll(b):
        return -0.5 * (pen * b * b).sum() + sum(
            q * ((r := Z @ b)[ev].sum() - (c * (np.log(np.cumsum(np.exp(r - r.max()))) + r.max())).sum())
            for Z, ev, c, q in G
        )

    cur = ll(b)
    for _ in range(it):
        g = -pen * b
        H = np.diag(np.full(len(b), pen + 1e-8))
        for Z, ev, c, q in G:
            r = Z @ b
            w = np.exp(r - r.max())
            S = np.cumsum(w)
            a = np.cumsum((c / S)[::-1])[::-1]
            u = np.where(c > 0)[0]
            M = np.cumsum(Z * w[:, None], 0)[u] / S[u, None]
            g = g + q * (Z[ev].sum(0) - (Z * (w * a)[:, None]).sum(0))
            H = H + q * ((Z * (w * a)[:, None]).T @ Z - (M * c[u, None]).T @ M)
        d = np.linalg.solve(H, g)
        k = 1.0
        while k > 1e-4:
            new = ll(b + k * d)
            if new >= cur - 1e-10:
                break
            k /= 2
        b = b + k * d
        if abs(new - cur) < 1e-7 * max(1, abs(cur)):
            break
        cur = new
    return b


def plik(t, e, r):
    o = np.argsort(-t, kind="stable")
    q = r[o]
    m = q.max()
    last = np.searchsorted(-t[o], -t[o], side="right") - 1
    return ((q - (np.log(np.cumsum(np.exp(q - m))) + m)[last]) * (e[o] == 1)).sum()


def weighted(X, t, e, ident, Xe, T, V, Se, ms, rg, pen=10.0):
    """combined data; the external patients have the weight a0 (0: own data only, 1: equal weight), selected in the own patients"""
    A, Q = (X - ms[0]) / ms[1], (Xe - ms[0]) / ms[1]
    fit = lambda i, a0: coxw(
        np.r_[A[i], Q],
        np.r_[t[i], T],
        np.r_[e[i], V],
        np.r_[np.full(len(i), "own"), Se],
        lambda g: 1.0 if g == "own" else a0,
        pen,
    )
    sc = np.zeros(len(A0))
    for _ in range(2):
        f = folds(ident, e, 5, rg)
        for j, a0 in enumerate(A0):
            r = np.zeros(len(t))
            for k in range(5):
                r[f == k] = A[f == k] @ fit(np.where(f != k)[0], a0)
            sc[j] += plik(t, e, r)
    a0 = A0[len(A0) - 1 - np.argmax(np.round(sc[::-1], 8))]
    b = fit(np.arange(len(t)), a0)
    return (lambda Z: ((Z - ms[0]) / ms[1]) @ b), a0


def uno(t, e, r, tt, ee):
    """Uno's C: each pair has the weight 1/G(t)^2 (G: censoring curve of the test cohort)"""
    u = np.unique(tt[ee == 0])
    f = np.cumprod([1 - ((tt == x) & (ee == 0)).sum() / (tt >= x).sum() for x in u])
    i, K, M = KM(t, e, r)
    g = np.maximum(np.r_[1.0, f][np.searchsorted(u, t[i] - 1e-6, side="right")], 0.02)
    w = 1 / g[:, None] ** 2
    return (K * w).sum() / (M * w).sum()


def meth(g, z, seed, sizes, mode):
    D, E, X, XE, P, H, S, cid = z
    if mode == "noage":
        X, XE = X[:, 3:], XE[:, 3:]
    rg = np.random.default_rng([41, cid, seed])
    t, e = cut(D.time.values, D.event.values, H)
    ec = E.coh.values.astype(str)
    t2, e2 = E.time.values.copy(), E.event.values.copy()
    if mode == "shuffle":
        for c in np.unique(ec):
            i = np.where(ec == c)[0]
            q = rg.permutation(i)
            t2[i], e2[i] = t2[q], e2[q]
    T, V = cut(t2, e2, H)
    ident = D.id.values
    s = np.full(len(D), "own")
    f = folds(ident, e, 5, rg)
    fe, ms = lin(XE, T, V, ec, E.id.values, rg)
    ext = fe(X)
    eex = fe(XE)
    v = np.where(f == 0)[0]
    tr = rg.permutation(np.where(f != 0)[0])
    o = []
    y, w = ipcw(D.time.values.astype(float), D.event.values.astype(int), H)
    for m in sizes:
        a = tr[:m]
        own = lin(X[a], t[a], e[a], s[a], ident[a], rg)[0]
        pf = lin(
            np.r_[X[a], XE],
            np.r_[t[a], T],
            np.r_[e[a], V],
            np.r_[s[a], ec],
            np.r_[ident[a], E.id.values].astype(str),
            rg,
        )[0]
        u, l = update(X[a], t[a], e[a], ident[a], ext[a], ms, rg)
        R = dict(
            points=(P[a], P[v]),
            own=(own(X[a]), own(X[v])),
            external=(ext[a], ext[v]),
            pooled=(pf(X[a]), pf(X[v])),
            update=(u(X[a], ext[a]), u(X[v], ext[v])),
        )
        r = dict(test=g, n=m, seed=seed)
        if mode == "scores":
            wf, a0 = weighted(X[a], t[a], e[a], ident[a], XE, T, V, ec, ms, rg)
            R["weighted"] = (wf(X[a]), wf(X[v]))
            r["a0"] = a0
        for k, (ra, rv) in R.items():
            r[k] = cs(t[v], e[v], s[v], rv)
            if mode == "scores":
                r["uno_" + k] = uno(
                    t[v], e[v], rv, t, np.where((t >= H) & (e == 0), 1, e)
                )  # patients who reach the limit are not censored
                if k != "points":
                    B = lambda h, q: (
                        (w[v] * (y[v] - 1 + np.exp(-h * np.exp(np.clip(q, -20, 20)))) ** 2).sum() / w[v].sum()
                    )
                    r["brier_" + k] = B(basehaz(ra, t[a], e[a]), rv)  # basic risk from the own patients
                    if k == "external":
                        xx = 1 - np.mean(
                            [
                                np.exp(
                                    -basehaz(eex[ec == c], T[ec == c], V[ec == c])
                                    * np.exp(np.clip(rv, -20, 20))
                                )
                                for c in np.unique(ec)
                            ],
                            0,
                        )
                        r["brier_external_own_level_not_used"] = (w[v] * (y[v] - xx) ** 2).sum() / w[v].sum()
        o.append(r)
    return o


def simset():
    """for each cohort: factors, coefficients, basic risk curve (steps of Breslow), censoring times"""
    A = three()
    X = x6(A)
    t, e = cut(A.time.values, A.event.values, 3 * YR)
    O = {}
    for g in ("Rotterdam", "GBSG2", "METABRIC"):
        i = A.coh.values == g
        x, tt, ee = X[i], t[i], e[i]
        b = cox(x, tt, ee, np.full(i.sum(), g), np.full(x.shape[1], 1e-3))
        o = np.argsort(tt)
        r = np.exp(x @ b)
        u = np.unique(tt[ee == 1])
        h = np.array([((tt == q) & (ee == 1)).sum() / r[tt >= q].sum() for q in u])
        c = np.where(ee == 1, 3 * YR, tt)
        O[g] = (x, b, u, np.cumsum(h), c)
    return O


def draw(O, g, rg):
    x, b, u, H, c = O[g]
    n = len(x)
    X = x[rg.integers(n, size=n)]
    q = -np.log(rg.random(n)) / np.exp(X @ b)
    k = np.searchsorted(H, q)
    T = np.where(k < len(u), u[np.minimum(k, len(u) - 1)], 1e9)
    C = rg.permutation(c)
    return X, np.minimum(np.minimum(T, C), 3 * YR), ((T <= C) & (T <= 3 * YR)).astype(int)


def sim(O, seed):
    rg = np.random.default_rng([51, seed])
    Z = {g: draw(O, g, rg) for g in O}
    fit = lambda X, t, e, s: cox(X, t, e, s, np.full(X.shape[1], 1.0))
    o = []
    for g in O:
        X, t, e = Z[g]
        q = [h for h in O if h != g]
        XE, T, V = (np.concatenate([Z[h][j] for h in q]) for j in range(3))
        ec = np.concatenate([np.full(len(Z[h][1]), h) for h in q])
        d = []
        for r in range(2):
            f = folds(np.arange(len(t)), e, 5, rg)
            for k in range(5):
                v = f == k
                a = rg.permutation(np.where(~v)[0])[:100]
                s = np.full(v.sum(), "o")
                A = X[a]
                d.append(
                    cs(
                        t[v],
                        e[v],
                        s,
                        X[v]
                        @ fit(np.r_[A, XE], np.r_[t[a], T], np.r_[e[a], V], np.r_[np.full(100, "own"), ec]),
                    )
                    - cs(t[v], e[v], s, X[v] @ fit(A, t[a], e[a], np.full(100, "own")))
                )
        o.append(dict(seed=seed, test=g, diff=np.mean(d), var=np.var(d, ddof=1)))
    return o


if __name__ == "__main__":
    mode, B = sys.argv[1], int(sys.argv[2])
    if mode == "coverage":
        O = simset()
        pd.DataFrame(sum(Parallel(JOBS)(delayed(sim)(O, k) for k in range(B)), [])).to_csv(
            T + "framework_coverage.csv", index=False, float_format="%.6f"
        )
    else:
        Z = {
            g: z
            for g, z in problems().items()
            if (z[7] == 20 if mode == "noage" else z[7] < 10 or z[7] == 20)
        }
        d = pd.DataFrame(
            sum(
                Parallel(JOBS)(
                    delayed(meth)(g, z, k, (100, 400), mode) for g, z in Z.items() for k in range(B)
                ),
                [],
            )
        )
        d.to_csv(T + f"framework_{mode}.csv", index=False, float_format="%.6f")
        print(d.drop(columns="seed").groupby(["test", "n"], sort=False).mean().round(4).T.to_string())
