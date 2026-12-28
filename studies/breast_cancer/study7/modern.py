"""Main tests 2 and 3: SCAN-B (modern treatment), death within 5 years"""

from common import *

H = 5 * YR
S, _ = scanb()
E = deaths()
XS, XE = x5(S), x5(E)
SIZES = (100, 200, 400, 800, 1400)
n = len(S)


def one(seed, boot=False, sizes=SIZES, ks=1):
    rg = np.random.default_rng([12, seed, int(boot)])
    i = rg.integers(n, size=n) if boot else np.arange(n)
    c = E.coh.values
    j = np.concatenate(
        [rg.choice(q, len(q)) if boot else q for q in (np.where(c == g)[0] for g in np.unique(c))]
    )
    X, ident = XS[i], S.id.values[i]
    t, e = cut(S.time.values[i], S.event.values[i], H)
    Xe, Ie, Se = XE[j], E.id.values[j], c[j]
    te_, ee_ = cut(E.time.values[j], E.event.values[j], H)
    s = np.full(n, "SCANB", object)
    o = []
    f = folds(ident, e, 5, rg)
    ext = fitcox(Xe, te_, ee_, Se, Ie, X, rg)
    y, w = ipcw(S.time.values[i], S.event.values[i], H)
    for k in range(ks):
        v = np.where(f == k)[0]
        tr = rg.permutation(np.where(f != k)[0])
        C = lambda p: cs(t[v], e[v], s[v], p)
        Br = lambda p: (w[v] * (y[v] - p) ** 2).sum() / w[v].sum()
        o.append(dict(seed=seed, n=0, arm="external", C=C(ext[v]), brier=Br(ext[v]), events=0))
        for m in sizes:
            a = tr[:m]
            if e[a].sum() < 2:
                continue
            own = fitcox(X[a], t[a], e[a], s[a], ident[a], X[v], rg)
            com = fitcox(
                np.r_[X[a], Xe],
                np.r_[t[a], te_],
                np.r_[e[a], ee_],
                np.r_[s[a], Se].astype(str),
                np.r_[ident[a], Ie].astype(str),
                X[v],
                rg,
            )
            o += [
                dict(seed=seed, n=m, arm=q, C=C(p), brier=Br(p), events=int(e[a].sum()))
                for q, p in (("own", own), ("combined", com))
            ]
    return o


def level(seed, boot, draws, sizes=(25, 50, 100, 200, 400, 800, 1400)):
    """correction of the risk level with small groups of own patients"""
    rg = np.random.default_rng([13, seed, int(boot)])
    c = E.coh.values
    i = rg.integers(n, size=n) if boot else np.arange(n)
    j = np.concatenate(
        [rg.choice(q, len(q)) if boot else q for q in (np.where(c == g)[0] for g in np.unique(c))]
    )
    te_, ee_ = cut(E.time.values[j], E.event.values[j], H)
    p = fitcox(XE[j], te_, ee_, c[j], E.id.values[j], XS[i], rg)
    T0, E0 = S.time.values[i], S.event.values[i]
    y, w = ipcw(T0, E0, H)
    obs = km(T0, E0, H)
    o = []
    for m in sizes:
        for k in range(draws):
            q = rg.permutation(n)
            a, v = q[:m], q[m:]
            ya, wa = ipcw(T0[a], E0[a], H)
            for nm, pr in (("shift", 0.0), ("careful shift", 4.0)):
                z = sig(logit(p) + shift(p[a], ya, wa, pr))
                B0 = (w[v] * (y[v] - p[v]) ** 2).sum() / w[v].sum()
                o.append(
                    (
                        seed,
                        m,
                        nm,
                        (w[v] * (y[v] - z[v]) ** 2).sum() / w[v].sum() - B0,
                        abs(z.mean() - obs),
                        abs(p.mean() - obs),
                        p.mean(),
                        obs,
                    )
                )
    return o


if __name__ == "__main__":
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 250
    R = sum(Parallel(JOBS)(delayed(one)(k) for k in range(50)), [])
    pd.DataFrame(R).to_pickle(W + "/modern_points.pkl")
    R = sum(Parallel(JOBS)(delayed(one)(k, True, SIZES, 2) for k in range(B)), [])
    pd.DataFrame(R).to_pickle(W + "/modern_boot.pkl")
    cl = "seed n method dB err err0 pred obs".split()
    pd.DataFrame(
        sum(
            Parallel(JOBS)(delayed(level)(0, False, 500, (m,)) for m in (25, 50, 100, 200, 400, 800, 1400)),
            [],
        ),
        columns=cl,
    ).to_pickle(W + "/level_points.pkl")
    pd.DataFrame(
        sum(Parallel(JOBS)(delayed(level)(k, True, 40) for k in range(1, B + 1)), []), columns=cl
    ).to_pickle(W + "/level_boot.pkl")
    print("done, no score shown")
