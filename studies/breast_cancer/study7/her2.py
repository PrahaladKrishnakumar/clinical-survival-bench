"""Patients treated with trastuzumab: GSE58984 and GSE55348 (relapse), and HER2-positive patients of SCAN-B (death). Horizon 5 years. Needs the GEO files of study6/download.py"""

from common import *

H = 5 * YR
TC = ["GSE58984", "GSE55348"]
F4 = ["age", "node", "sg", "er"]


def matrix(g):
    c = []
    for l in gzip.open(f"{DATA}/geo/{g}_series_matrix.txt.gz", "rt", errors="replace"):
        v = [x.strip('"\n') for x in l.split("\t")]
        if v[0] == "!Sample_geo_accession":
            ids = v[1:]
        if v[0] == "!Sample_characteristics_ch1":
            c.append(v[1:])
        if v[0] == "!series_matrix_table_begin":
            break
    return pd.DataFrame(
        [{x[i].split(": ", 1)[0]: x[i].split(": ", 1)[1] for x in c if ": " in x[i]} for i in range(len(ids))]
    ).assign(id=ids)


def trast():
    a = matrix("GSE58984")
    n = lambda x: pd.to_numeric(x, errors="coerce")
    mm = n(a["tumor size"])
    nd = n(a["nodes positive"])
    A1 = pd.DataFrame(
        dict(
            id=a.id,
            age=n(a.age),
            node=(nd > 0).where(nd.notna()).astype(float),
            sg=np.where(
                mm.isna(), None, np.select([mm <= 20, mm <= 50], ["<=20", "20-50"], ">50").astype(object)
            ),
            grade3=0.0,
            er=n(a["er status"]),
            time=n(a["time to ddfs"]),
            event=n(a["distant metastasis"]),
        )
    )
    b = matrix("GSE55348")
    B1 = pd.DataFrame(
        dict(
            id=b.id,
            age=n(b.age),
            node=(b.n == "pos") * 1.0,
            sg=b.t.map({"T1": "<=20", "T2": "20-50", "T3": ">50", "T4": ">50"}),
            grade3=(b.grade == "III") * 1.0,
            er=(b.er == "pos") * 1.0,
            time=n(b["time to relapse"]),
            event=n(b.event),
        )
    )
    return {g: d.dropna().assign(coh=g).reset_index(drop=True) for g, d in zip(TC, (A1, B1))}


D = trast()
A = three()
S, _ = scanb()
S = S[S.her2 == 1].reset_index(drop=True)
DT = deaths()


def mat(d, grade):
    X = x5(d)
    return X if grade else np.delete(X, 6, 1)  # columns: age 3, node, size 2, grade, er


assert (x5(A)[:, 6] == A.grade3).all()


def draw(d, rg):
    return d.iloc[
        np.concatenate([rg.choice(q, len(q)) for q in (np.where(d.coh == c)[0] for c in d.coh.unique())])
    ].reset_index(drop=True)


def fit(tr, te, grade, rg):
    t, e = cut(tr.time.values, tr.event.values, H)
    return fitcox(mat(tr, grade), t, e, tr.coh.values, tr.id.values, mat(te, grade), rg)


def cc(d, p, f=None):
    t, e = cut(d.time.values, d.event.values, H)
    i, K, M = KM(t, e, p)
    if f is not None:
        m = f[i][:, None] == f[None]
        K, M = K * m, M * m
    return K.sum() / max(M.sum(), 1)


def rep(b, boot):
    rg = np.random.default_rng([41, b, int(boot)])
    tr = draw(A, rg) if boot else A
    o = []
    for g in TC:
        d = draw(D[g], rg) if boot else D[g]
        G = g != "GSE58984"
        e5 = cut(d.time.values, d.event.values, H)[1]
        ex = fit(tr, d, G, rg)
        f = folds(d.id.values, e5, 5, rg)
        P = {a: np.zeros(len(d)) for a in ("own", "combined")}
        for k in range(5):
            a, v = d[f != k], d[f == k]
            P["own"][f == k] = fit(a, v, G, rg)
            P["combined"][f == k] = fit(pd.concat([a, tr]), v, G, rg)
        o.append(
            dict(
                rep=b,
                boot=boot,
                g=g,
                events=int(e5.sum()),
                external=cc(d, ex),
                external_in=cc(d, ex, f),
                own=cc(d, P["own"], f),
                combined=cc(d, P["combined"], f),
                risk=ex.mean(),
                obs=km(d.time.values, d.event.values, H),
            )
        )
    d = draw(S, rg) if boot else S
    ex = fit(draw(DT, rg) if boot else DT, d, True, rg)
    for n, k in (
        ("SCAN-B, HER2-positive", np.ones(len(d), bool)),
        ("SCAN-B, HER2-positive, chemotherapy", (d.chemo == 1).values),
    ):
        q = d[k]
        o.append(
            dict(
                rep=b,
                boot=boot,
                g=n,
                events=int(cut(q.time.values, q.event.values, H)[1].sum()),
                external=cc(q, ex[k]),
                risk=ex[k].mean(),
                obs=km(q.time.values, q.event.values, H),
            )
        )
    return o


if __name__ == "__main__":
    B = int(sys.argv[1])
    R = pd.DataFrame(
        sum(
            Parallel(JOBS)(
                [delayed(rep)(k, False) for k in range(20)] + [delayed(rep)(k, True) for k in range(B)]
            ),
            [],
        )
    )
    R.to_csv(T + "her2_repeats.csv.gz", index=False, float_format="%.5f")
    n = {
        **{g: len(D[g]) for g in TC},
        "SCAN-B, HER2-positive": len(S),
        "SCAN-B, HER2-positive, chemotherapy": int((S.chemo == 1).sum()),
    }
    r = []
    p = R[~R.boot].groupby("g").mean(numeric_only=True)
    ev = p.events[TC] / p.events[TC].sum()
    R["above_half"] = R.external - 0.5
    R["combined-own"] = R.combined - R.own
    R["external-own"] = R.external_in - R.own
    p = R[~R.boot].groupby("g").mean(numeric_only=True)
    for w in ("above_half", "combined-own", "external-own"):
        q = R[R.boot].pivot(index="rep", columns="g", values=w)
        for g in p.index:
            if np.isfinite(p.loc[g, w]):
                r.append(
                    dict(
                        what=w, where=g, patients=n[g], events=p.loc[g].events, **out(p.loc[g, w], q[g].std())
                    )
                )
        r.append(
            dict(
                what=w,
                where="mean of the two trastuzumab cohorts",
                patients=sum(n[g] for g in TC),
                events=p.events[TC].sum(),
                **out((p[w][TC] * ev).sum(), (q[TC] * ev).sum(axis=1).std()),
            )
        )
    pd.DataFrame(r).to_csv(T + "her2.csv", index=False, float_format="%.6f")
    p.to_csv(T + "her2_scores.csv", float_format="%.5f")
    pd.set_option("display.width", 220)
    print(pd.DataFrame(r).round(3).to_string())
    print(p.round(3).T.to_string())
