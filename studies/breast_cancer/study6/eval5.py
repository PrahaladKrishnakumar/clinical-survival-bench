"""Scores of option 5. Differences are paired in the same bootstrap samples of patients"""

from run5 import *


def ci(b, l=95):
    return np.percentile(b, [(100 - l) / 2, 100 - (100 - l) / 2])


NM = {
    "clin+genes": "main: clinical + genes - clinical",
    "genes": "genes only - clinical",
    "clin+one": "clinical + one proliferation number - clinical",
    "clin+pcs": "clinical + all genes (200 components) - clinical",
}


def scores(D, R, seed=7):
    """C-index of every arm in every test cohort, with bootstrap samples"""
    B_ = D[0]
    t0, e0 = B_.time.values, B_.event.values.astype(int)
    O = {}
    for d in sorted({x["test"] for x in R}):
        for h in sorted({x["years"] for x in R}):
            q = [x for x in R if x["test"] == d and x["years"] == h]
            i = q[0]["idx"]
            t, e = cut_(t0[i], e0[i], h * YR)
            W = boots(len(i), seed)
            for x in q:
                O[d, h, x["arm"]] = cboot(t, e, x["r"], W) + (int(e.sum()), len(i), x["lam"])
    return O


def table(O, coh, years=(3, 5), arms=("clin+genes", "genes", "clin+one", "clin+pcs")):
    """difference to the clinical model in each cohort and the mean weighted by the number of events"""
    T = []
    row = lambda **k: T.append(k)
    for h in years:
        for a in arms:
            if (coh[0], h, a) not in O:
                continue
            v = {d: O[d, h, a][0] - O[d, h, "clin"][0] for d in coh}
            b = {d: O[d, h, a][1] - O[d, h, "clin"][1] for d in coh}
            w = np.array([O[d, h, a][2] for d in coh], float)
            w /= w.sum()
            V = [
                (d, v[d], b[d], O[d, h, a][3], O[d, h, a][2], O[d, h, "clin"][0], O[d, h, a][0]) for d in coh
            ]
            tot = lambda n, cs, ww: (
                n,
                sum(x * v[d] for x, d in zip(ww, cs)),
                sum(x * b[d] for x, d in zip(ww, cs)),
                sum(O[d, h, a][3] for d in cs),
                sum(O[d, h, a][2] for d in cs),
                sum(x * O[d, h, "clin"][0] for x, d in zip(ww, cs)),
                sum(x * O[d, h, a][0] for x, d in zip(ww, cs)),
            )
            if len(coh) > 1:
                V.append(tot("Mean, weighted by events", coh, w))
                s = [d for d in coh if d != "METABRIC"]
                ws = np.array([O[d, h, a][2] for d in s], float)
                V.append(tot(f"Mean of the {len(s)} GEO cohorts, weighted by events", s, ws / ws.sum()))
            for n, x, bb, np_, ev, c0, c1 in V:
                l, u = ci(bb)
                l9, u9 = ci(bb, 99)
                row(
                    comparison=NM[a],
                    years=h,
                    where=n,
                    patients=np_,
                    events=ev,
                    C_clinical=c0,
                    C_model=c1,
                    diff=x,
                    lo95=l,
                    hi95=u,
                    lo99=l9,
                    hi99=u9,
                )
    return pd.DataFrame(T)


def met_table(D, R, years=(3,)):
    """METABRIC, mean over the ten splits; one bootstrap weight for each patient, used in all splits"""
    B_ = D[0]
    m = np.where(B_.coh.values == "METABRIC")[0]
    W = boots(len(m))
    T = []
    Q = []
    for h in years:
        t, e = cut_(B_.time.values, B_.event.values.astype(int), h * YR)
        A_ = {}
        for x in R:
            if x["years"] != h:
                continue
            i = x["idx"]
            A_.setdefault(x["arm"], []).append(cboot(t[i], e[i], x["r"], W[:, np.searchsorted(m, i)]))
        g = {a: (np.mean([z[0] for z in v]), np.mean([z[1] for z in v], 0)) for a, v in A_.items()}
        for a, (v, b) in g.items():
            l, u = ci(b)
            Q.append(dict(years=h, model=a, C=v, lo95=l, hi95=u))
        for a, b in (
            ("8+genes own", "8 own"),
            ("8+genes all", "8 all"),
            ("8+genes all", "8 own"),
            ("8+genes all", "8+genes own"),
            ("8 all", "8 own"),
        ):
            v = g[a][0] - g[b][0]
            bb = g[a][1] - g[b][1]
            l, u = ci(bb)
            l9, u9 = ci(bb, 99)
            T.append(dict(comparison=f"{a} - {b}", years=h, diff=v, lo95=l, hi95=u, lo99=l9, hi99=u9))
    return pd.DataFrame(T), pd.DataFrame(Q)


def scanb_test(D, years=(3, 5), arms=ARMS5):
    """train on METABRIC and the seven GEO cohorts (relapse), test on SCAN-B (death from any cause)"""
    B_, cl, G, pro, Z = D[:5]
    s = B_.coh.values
    n = np.arange(len(s))
    tr, te = n[s != "SCANB"], n[s == "SCANB"]
    Pc = pcs(Z, tr)
    R = []
    for h in years:
        t, e = cut_(B_.time.values, B_.event.values.astype(int), h * YR)
        for a in arms:
            r, l = fit(*design(a, cl, G, pro, Pc), t, e, s, tr, te)
            R.append(dict(test="SCANB", years=h, arm=a, lam=l, idx=te, r=r))
    return R
