"""Main test 4: gene study with a stable selection of the penalty, and a score for one patient without a group"""

from common import *

H = 3 * YR
LG = np.array([10, 30, 100, 300, 1000, 3000, 10000, 30000.0])
SEEDS = range(100, 110)
AFFY = ["GSE7390", "GSE4922", "GSE21653", "GSE42568", "GSE45255", "GSE19615"]


def load():
    D = pickle.load(open(C6 + "/geo_cohorts.pkl", "rb"))
    A = three()
    m = A[A.dataset == "METABRIC"]
    E = pd.DataFrame(json.load(open(C6 + "/metabric_expr.json"))).reindex(m.id)
    E = E.loc[:, E.isna().mean() < 0.05]
    E = E.fillna(E.median())
    sb = pd.read_pickle(C6 + "/scanb_expr.pkl")
    P = [(m[F5 + ["time", "event", "coh", "id"]], E)] + [
        (
            D[g][0].assign(coh=g, id=D[g][0].index)[F5 + ["time", "event", "coh", "id"]],
            D[g][1].loc[D[g][0].index],
        )
        for g in GEO
    ]
    gs = sorted(set.intersection(*[set(x.columns[x.std() > 0]) for _, x in P], set(sb.columns)))
    O = json.load(open(LISTS + "/o16.json"))
    HM = json.load(open(LISTS + "/hallmark.json"))
    pos = {g: i for i, g in enumerate(gs)}
    sets = [[pos[g] for g in set(v) if g in pos] for v in HM.values()] + [
        [pos[e]] for e in O.values() if e in pos
    ]
    return (
        pd.concat([c for c, _ in P]).reset_index(drop=True),
        {c.coh.iloc[0]: x[gs].values.astype(float) for c, x in P},
        sets,
    )


B_, RAW, SETS = load()
COH = B_.coh.values
CL = x5(B_)
T0, E0 = B_.time.values, B_.event.values.astype(int)
TT, EE = cut(T0, E0, H)
ID = B_.id.values.astype(str)
ALL = list(RAW)
z = lambda x, m=None, s=None: (x - (x.mean(0) if m is None else m)) / (x.std(0, ddof=1) if s is None else s)
feat = lambda Z: np.column_stack([Z[:, q].mean(1) for q in SETS])


def ranks(x):
    from scipy.stats import rankdata
    from scipy.special import ndtri

    return ndtri((rankdata(x, axis=1) - 0.5) / x.shape[1])


RK = {g: ranks(x) for g, x in RAW.items()}


def fit(tr, te, Gtr, Gte, rgs):
    """clinical and clinical + genes risk scores for te; the penalty comes from the mean of the random divisions rgs"""
    a = (TT[tr], EE[tr], COH[tr])
    A, V = st(CL[tr], CL[te])
    c0 = V @ cox(A, *a, np.full(A.shape[1], 1e-3))
    X = np.hstack([CL[tr], Gtr])
    l, p = select(X, *a, ID[tr], rgs, len(rgs), LG, CL.shape[1])
    A, V = st(X, np.hstack([CL[te], Gte]))
    return c0, V @ cox(A, *a, p), l


def run(test, drop, seeds=SEEDS, boot=None, ref="group"):
    co = [c for c in ALL if c != drop]
    rg = np.random.default_rng([14, ALL.index(test), boot or 0])
    ix = {c: np.where(COH == c)[0] for c in co}
    dr = {
        c: (rg.integers(len(ix[c]), size=len(ix[c])) if boot is not None else np.arange(len(ix[c])))
        for c in co
    }
    S = RAW if ref == "group" else RK
    trc = [c for c in co if c != test]
    Gtr = np.vstack([feat(z(S[c][dr[c]])) if boot is not None else feat(z(S[c])) for c in trc])
    tr = np.concatenate([ix[c][dr[c]] for c in trc])
    te = ix[test][dr[test]]
    x = S[test][dr[test]]
    rgs = [np.random.default_rng(s if boot is None else [15, boot, s]) for s in seeds]
    if ref == "group":
        Gte = feat(z(x))
    elif ref in ("all training cohorts", "same type of chip"):
        use = [c for c in trc if ref[0] == "a" or (c in AFFY) == (test in AFFY)]
        Gte = feat(
            z(x, np.mean([S[c].mean(0) for c in use], 0), np.mean([S[c].std(0, ddof=1) for c in use], 0))
        )
    elif ref == "25 own patients":
        q = np.random.default_rng([16, ALL.index(test)]).permutation(len(te))[:25]
        Gte = feat(z(x, x[q].mean(0), x[q].std(0, ddof=1) + 1e-6))
        k = np.setdiff1d(np.arange(len(te)), q)
        te, Gte = te[k], Gte[k]  # the 25 patients are not in the test
    elif ref == "group, ranks":
        Gte = feat(z(x))
    c0, c1, l = fit(tr, te, Gtr, Gte, rgs)
    return dict(
        test=test,
        drop=drop or "none",
        ref=ref,
        boot=-1 if boot is None else boot,
        lam=l,
        events=int(EE[ix[test]].sum()),
        te=te,
        c0=c0,
        c1=c1,
        C0=cs(TT[te], EE[te], COH[te], c0),
        C1=cs(TT[te], EE[te], COH[te], c1),
    )


if __name__ == "__main__":
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    J = [(g, d, "group") for d in ("GSE19615", None) for g in ALL if g != d] + [
        (g, "GSE19615", r)
        for r in ("group, ranks", "all training cohorts", "same type of chip", "25 own patients")
        for g in ALL
        if g != "GSE19615"
    ]
    R = Parallel(JOBS)(delayed(run)(g, d, SEEDS, None, r) for g, d, r in J)
    pickle.dump(R, open(W + "/genes_points.pkl", "wb"))
    print("points kept", flush=True)
    for d in ("GSE19615", None):
        Q = Parallel(JOBS)(delayed(run)(g, d, range(2), b) for b in range(B) for g in ALL if g != d)
        pickle.dump(
            [{k: v for k, v in r.items() if k not in ("te", "c0", "c1")} for r in Q],
            open(f"{W}/genes_boot_{d or 'none'}.pkl", "wb"),
        )
        print("done", d, flush=True)
