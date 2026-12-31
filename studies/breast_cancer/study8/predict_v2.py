"""PREDICT version 2 (Candido dos Reis et al. 2017), a published model, in the same comparison (exploratory). Formula: R package nhs.predict 1.4.0 (CRAN), written again here in Python.
Factors that a cohort does not have get the value that PREDICT uses for 'unknown' (HER2, Ki67, detection by screening). points B; boot a b"""

from framework import *


def predict2(age, mm, grade, nodes, er, her2=None, ki67=None, horm=0, chemo=0, year=5):
    """log of the cumulative hazard of death from any cause at `year`; her2, ki67: 1, 0 or nan (unknown); chemo: second generation"""
    age, mm, grade, nodes, er = [np.asarray(v, float) for v in (age, mm, grade, nodes, er)]
    age = np.clip(age, 25, None)
    mm = np.maximum(mm, 1)
    P = er == 1
    a = age / 10
    q = lambda v: np.full(len(age), np.nan) if v is None else np.asarray(v, float)
    h, k = q(her2), q(ki67)
    g = np.where(P, grade, np.where(grade >= 2, 1, 0))
    pi = np.where(
        P,
        34.53642 * (a**-2 - 0.0287449295) - 34.20342 * (a**-2 * np.log(a) - 0.0510121013),
        0.0089827 * (age - 56.3254902),
    ) + np.where(
        P, 0.7530729 * (np.log(mm / 100) + 1.545233938), 2.093446 * (np.sqrt(mm / 100) - 0.5090456276)
    )
    pi += (
        np.where(
            P,
            0.7060723 * (np.log((nodes + 1) / 10) + 1.387566896),
            0.6260541 * (np.log((nodes + 1) / 10) + 1.086916249),
        )
        + np.where(P, 0.746655, 1.129091) * g
        + np.where(P, -0.22763366 * 0.204, 0)
        + np.where(h == 1, 0.2413, np.where(h == 0, -0.0762, 0))
        + np.where(P & (k == 1), 0.14904, np.where(P & (k == 0), -0.11333, 0))
        + np.where(P & (np.asarray(horm) == 1), -0.3857, 0)
        + np.where(np.asarray(chemo) == 1, -0.248, 0)
    )
    t = float(year)
    br = np.where(
        P,
        np.exp(0.7424402 - 7.527762 / t**0.5 - 1.812513 * np.log(t) / t**0.5),
        np.exp(-1.156036 + 0.4707332 / t**2 - 3.51355 / t),
    )
    ot = np.exp(-6.052919 + 1.079863 * np.log(t) + 0.3255321 * t**0.5) * np.exp(
        0.0698252 * (a**2 - 34.23391957)
    )
    return np.log(br * np.exp(pi) + ot)


def scores():
    A = three()
    s = metabric("SAMPLE")
    gb = gbsg()
    O = {}
    mid = lambda d: d.sg.map({"<=20": 15.0, "20-50": 30.0, ">50": 60.0}).values.astype(float)
    for g in ("Rotterdam", "GBSG2", "METABRIC"):
        d = A[A.coh == g].reset_index(drop=True)
        mm, gr, h2 = mid(d), np.where(d.grade3 == 1, 3, 2), None
        if g == "GBSG2":
            mm, gr = gb["size"].reindex(d.id).values, gb.grade.reindex(d.id).values
        if g == "METABRIC":
            mm, gr = (
                pd.to_numeric(s.TUMOR_SIZE.reindex(d.id)).values,
                pd.to_numeric(s.GRADE.reindex(d.id)).values,
            )
            h2 = s.HER2_STATUS.reindex(d.id).map({"Positive": 1.0, "Negative": 0.0}).values
        O[g] = predict2(
            d.age,
            mm,
            gr,
            d.nodes,
            d.er,
            h2,
            None,
            d.hormon,
            np.nan_to_num(d.chemo.values.astype(float)) if g != "GBSG2" else 1,
        )
    S, _ = scanb()
    x = []
    for q in ("GPL11154", "GPL18573"):
        ti = None
        c = []
        for l in gzip.open(f"{DATA}/geo/GSE96058-{q}_series_matrix.txt.gz", "rt", errors="replace"):
            v = [y.strip('"\n') for y in l.split("\t")]
            if v[0] == "!Sample_title":
                ti = v[1:]
            if v[0] == "!Sample_characteristics_ch1":
                c.append(v[1:])
        for i, t in enumerate(ti):
            x.append(dict(id=t) | {y[i].split(": ", 1)[0]: y[i].split(": ", 1)[1] for y in c if ": " in y[i]})
    x = pd.DataFrame(x).drop_duplicates("id").set_index("id").reindex(S.id)
    n = lambda c: pd.to_numeric(x[c], errors="coerce").values
    ng = x["lymph node group"].map({"NodeNegative": 0, "1to3": 2, "4toX": 6})
    print("node groups", x["lymph node group"].value_counts().to_dict())
    nd = ng.fillna(1).values
    O["SCAN-B"] = predict2(
        S.age,
        n("tumor size"),
        x.nhg.str[1].astype(float).values,
        nd,
        S.er,
        n("her2 status"),
        n("ki67 status"),
        np.nan_to_num(n("endocrine treated")),
        np.nan_to_num(n("chemo treated")),
    )
    return O


ME = ["points", "predict", "own", "external", "pooled", "update", "update_predict"]


def run(g, z, p, seed, sizes, ks, pe=None):
    """pe None: original patients, penalties selected; else one bootstrap repeat (all patients drawn again; penalty of the external and combined models fixed)"""
    D, E, X, XE, P, H, S, cid = z
    b = pe is not None
    rg = np.random.default_rng([81, cid, seed, int(b)])
    n = len(D)
    i = rg.integers(n, size=n) if b else np.arange(n)
    c = E.coh.values.astype(str)
    j = np.concatenate(
        [rg.choice(q, len(q)) if b else q for q in (np.where(c == h)[0] for h in np.unique(c))]
    )
    X, ident, P, p = X[i], D.id.values[i], P[i], p[i]
    t, e = cut(D.time.values[i], D.event.values[i], H)
    Xe, Se, Ie = XE[j], c[j], E.id.values[j]
    T_, V = cut(E.time.values[j], E.event.values[j], H)
    s = np.full(n, "own")

    def fit(X, t, e, s, I):
        if not b:
            return lin(X, t, e, s, I, rg)
        m, sd = X.mean(0), X.std(0)
        sd = np.where(sd < 1e-9, 1, sd)
        w = cox((X - m) / sd, t, e, s, np.full(X.shape[1], pe))
        return (lambda Z: ((Z - m) / sd) @ w), (m, sd)

    fe, ms = fit(Xe, T_, V, Se, Ie)
    ext = fe(X)
    o = []
    for r in range(-(-ks // 5)):
        f = folds(ident, e, 5, rg)
        for k in range(min(5, ks)):
            v = np.where(f == k)[0]
            tr = rg.permutation(np.where(f != k)[0])
            C = lambda q: cs(t[v], e[v], s[v], q)
            for m in sizes:
                a = tr[:m]
                if e[a].sum() < 2:
                    continue
                u, _ = update(X[a], t[a], e[a], ident[a], ext[a], ms, rg)
                u2, _ = update(X[a], t[a], e[a], ident[a], p[a], ms, rg)
                o.append(
                    dict(
                        test=g,
                        seed=seed,
                        n=m,
                        points=C(P[v]),
                        predict=C(p[v]),
                        own=C(lin(X[a], t[a], e[a], s[a], ident[a], rg)[0](X[v])),
                        external=C(ext[v]),
                        pooled=C(
                            fit(
                                np.r_[X[a], Xe],
                                np.r_[t[a], T_],
                                np.r_[e[a], V],
                                np.r_[s[a], Se],
                                np.r_[ident[a], Ie].astype(str),
                            )[0](X[v])
                        ),
                        update=C(u(X[v], ext[v])),
                        update_predict=C(u2(X[v], p[v])),
                    )
                )
    return pd.DataFrame(o).groupby(["test", "seed", "n"], as_index=False)[ME].mean()


if __name__ == "__main__":
    Z = {g: z for g, z in problems().items() if z[7] < 10 or z[7] == 20}
    O = scores()
    assert all(np.isfinite(v).all() for v in O.values())
    if sys.argv[1] == "points":
        d = pd.concat(
            Parallel(JOBS)(
                delayed(run)(g, z, O[g], k, (100, 400), 1)
                for g, z in Z.items()
                for k in range(int(sys.argv[2]))
            )
        )
        d.to_csv(T + "predict_v2.csv", index=False, float_format="%.6f")
        print(d.groupby(["test", "n"], sort=False)[ME].mean().round(3).to_string())
    else:
        a, b = map(int, sys.argv[2:4])
        pe = {g: penalty(z) for g, z in Z.items()}
        pd.concat(
            Parallel(JOBS)(
                delayed(run)(g, z, O[g], k, (100, 400), 10, pe[g]) for g, z in Z.items() for k in range(a, b)
            )
        ).to_pickle(f"{W}/predict_v2_boot_{a}.pkl")
