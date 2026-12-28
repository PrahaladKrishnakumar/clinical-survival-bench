"""Calibration and decision curves at 100 own patients (exploratory, made after all other results).
python clinical_value.py part, with part = study3, boot3, scanb, small. Then summary_clinical.py"""

from uncertainty import *  # A, X, TT, EE, CO, ID, DS, IX, MOD, fitcox, folds
import small_cohorts as SC

PT3 = np.arange(10, 41) / 100
PT5 = np.arange(5, 21) / 100
Y = np.zeros(len(A))
WT = np.zeros(len(A))
for d in DS:
    Y[IX[d]], WT[IX[d]] = ipcw(T0[IX[d]], E0[IX[d]], 3 * YR)


def nbc(y, w, p, pt):
    """net benefit at each threshold"""
    n = w.sum()
    hit = p[None] >= pt[:, None]
    return (hit * (w * y)).sum(1) / n - (hit * (w * (1 - y))).sum(1) / n * pt / (1 - pt)


def every(y, w, pt):
    return nbc(y, w, np.ones(len(y)), pt)


def cal(y, w, p):
    """observed/predicted mean risk, and the calibration slope (weighted logistic model on the log-odds)"""
    oe = (w * y).sum() / w.sum() / p.mean()
    L = logit(p)
    if L.std() < 1e-6:
        return oe, np.nan
    b = np.zeros(2)
    Z = np.c_[np.ones(len(L)), L]
    for _ in range(50):
        q = sig(Z @ b)
        g = Z.T @ (w * (y - q))
        h = (Z * (w * q * (1 - q))[:, None]).T @ Z + 1e-9 * np.eye(2)
        s = np.clip(np.linalg.solve(h, g), -2, 2)
        b += s
        if abs(s).max() < 1e-8:
            break
    return oe, b[1]


def study3():
    L = pd.read_csv(C4 + "/tables/predictions.csv.gz")
    L = L[L.group == "n = 100"].copy()
    L["blend"] = L[MOD].mean(axis=1)
    o = []
    k = []
    for (d, s, a), q in L.groupby(["test", "split", "train"]):
        r = q.row.values
        assert (CO[r] == d).all()
        for m in MOD + ["blend"]:
            p = q[m].values
            v = nbc(Y[r], WT[r], p, PT3)
            o += [(d, s, a, m, t, x) for t, x in zip(PT3, v)]
            k.append((d, s, a, m, *cal(Y[r], WT[r], p)))
        o += [(d, s, "all", "all", t, x) for t, x in zip(PT3, every(Y[r], WT[r], PT3))] if a == "own" else []
    pd.DataFrame(o, columns="test split arm model pt nb".split()).to_csv(
        T + "decision_each_split.csv.gz", index=False, float_format="%.6f"
    )
    pd.DataFrame(k, columns="test split arm model oe slope".split()).to_csv(
        T + "calibration_each_split.csv", index=False, float_format="%.5f"
    )
    g = []  # curves: five groups, predictions of the blend
    for (d, a), q in L.groupby(["test", "train"]):
        r, p = q.row.values, q.blend.values
        c = pd.qcut(pd.Series(p), 5, labels=False).values
        g += [
            (
                d,
                a,
                j,
                (c == j).sum(),
                p[c == j].mean(),
                km(TT[r][c == j].astype(float), EE[r][c == j], 3 * YR + 1),
            )
            for j in range(5)
        ]
    pd.DataFrame(g, columns="test arm group rows predicted observed".split()).to_csv(
        T + "calibration_curve.csv", index=False, float_format="%.5f"
    )


def boot3(b):
    """Cox: all cohorts are drawn again, 100 own patients, five folds"""
    rg = np.random.default_rng([31, b])
    J = {d: (rg.choice(i, len(i)) if b >= 0 else i) for d, i in IX.items()}
    o = []
    for d in DS:
        te = J[d]
        both = np.concatenate([J[x] for x in DS if x != d])
        f = folds(ID[te], EE[te], 5, rg)
        y, w = ipcw(T0[te], E0[te], 3 * YR)
        P = {a: np.zeros(len(te)) for a in ("own", "combined", "others only")}
        P["others only"] = fp(both, te)
        for k in range(5):
            v = f == k
            tr = rg.permutation(te[~v])[:100]
            P["own"][v] = fp(tr, te[v])
            P["combined"][v] = fp(np.r_[tr, both], te[v])
        for a, p in P.items():
            o.append((b, d, a, *cal(y, w, p), *nbc(y, w, p, PT3)))
        o.append((b, d, "all", np.nan, np.nan, *every(y, w, PT3)))
    return o


def scanb_run(seed, boot):
    import modern as M

    rg = np.random.default_rng([32, seed, int(boot)])
    n, E, c = M.n, M.E, M.E.coh.values
    i = rg.integers(n, size=n) if boot else np.arange(n)
    j = np.concatenate(
        [rg.choice(q, len(q)) if boot else q for q in (np.where(c == g)[0] for g in np.unique(c))]
    )
    X, ident = M.XS[i], M.S.id.values[i]
    T1, E1 = M.S.time.values[i], M.S.event.values[i]
    t, e = cut(T1, E1, M.H)
    Xe, Ie, Se = M.XE[j], E.id.values[j], c[j]
    te, ee = cut(E.time.values[j], E.event.values[j], M.H)
    f = folds(ident, e, 5, rg)
    y, w = ipcw(T1, E1, M.H)
    P = {a: np.zeros(n) for a in ("own", "combined", "others only", "others only, shifted")}
    P["others only"] = fitcox(Xe, te, ee, Se, Ie, X, rg)
    for k in range(5):
        v = f == k
        tr = rg.permutation(np.where(~v)[0])
        for _ in range(100):
            a = tr[:100]
            if e[a].sum() >= 2:
                break
            tr = rg.permutation(tr)
        s = np.full(100, "SCANB")
        P["own"][v] = fitcox(X[a], t[a], e[a], s, ident[a], X[v], rg)
        P["combined"][v] = fitcox(
            np.r_[X[a], Xe],
            np.r_[t[a], te],
            np.r_[e[a], ee],
            np.r_[s, Se].astype(str),
            np.r_[ident[a], Ie].astype(str),
            X[v],
            rg,
        )
        ya, wa = ipcw(T1[a], E1[a], M.H)
        P["others only, shifted"][v] = sig(logit(P["others only"][v]) + shift(P["others only"][a], ya, wa))
    return [(seed, int(boot), a, *cal(y, w, p), *nbc(y, w, p, PT5)) for a, p in P.items()] + [
        (seed, int(boot), "all", np.nan, np.nan, *every(y, w, PT5))
    ]


def small_res(r, b):
    d = SC.D[r["g"]]
    y, w = ipcw(d.time.values[r["i"]], d.event.values[r["i"]], 3 * YR)
    N = {"external": "others only", "external, shifted": "others only, shifted"}
    return [
        (r["seed"], b, r["g"], N.get(a, a), *cal(y, w, p), *nbc(y, w, p, PT3)) for a, p in r["P"].items()
    ] + [(r["seed"], b, r["g"], "all", np.nan, np.nan, *every(y, w, PT3))]


if __name__ == "__main__":
    w = sys.argv[1]
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    n3, n5 = ["nb%d" % round(100 * x) for x in PT3], ["nb%d" % round(100 * x) for x in PT5]
    if w == "study3":
        study3()
    if w == "boot3":
        pd.DataFrame(
            sum(Parallel(JOBS)(delayed(boot3)(b) for b in range(B)), []),
            columns=["boot", "test", "arm", "oe", "slope"] + n3,
        ).to_pickle(W + "/cv_boot3.pkl")
    if w == "scanb":
        pd.DataFrame(
            sum(
                Parallel(JOBS)(
                    delayed(scanb_run)(k, bo)
                    for k, bo in [(k, False) for k in range(20)] + [(k, True) for k in range(B)]
                ),
                [],
            ),
            columns=["seed", "boot", "arm", "oe", "slope"] + n5,
        ).to_pickle(W + "/cv_scanb.pkl")
    if w == "small":
        R = [r for r in pickle.load(open(W + "/small_points.pkl", "rb")) if r["model"] == "Cox"]
        o = sum((small_res(r, 0) for r in R), [])
        o += sum(
            Parallel(JOBS)(
                delayed(lambda g, k: small_res(SC.run(g, k, "Cox", True), 1))(g, k)
                for k in range(B)
                for g in GEO
            ),
            [],
        )
        pd.DataFrame(o, columns=["seed", "boot", "g", "arm", "oe", "slope"] + n3).to_pickle(
            W + "/cv_small.pkl"
        )
    print(w, "done", flush=True)
