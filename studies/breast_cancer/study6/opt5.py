"""Option 5: gene data from METABRIC and seven GEO cohorts. Cox with one baseline for each cohort, ridge penalty on the gene values"""

from more import *
from download import GEO_FILES
from joblib import Parallel, delayed  # noqa: F401  (used by run5.py)

GEO = ["GSE7390", "GSE4922", "GSE21653", "GSE42568", "GSE45255", "GSE19615", "GSE22219"]
LAM = np.array([10, 30, 100, 300, 1000, 3000, 10000, 30000.0])
NB = 2000
PRO = ["MKI67", "AURKA", "BIRC5", "CCNB1", "MYBL2"]


def cut_(t, e, h):
    return np.minimum(t, h).astype(float), np.where(t > h, 0, e).astype(int)


def cox(X, t, e, s, pen, b=None, it=40):
    """Breslow Cox by Newton steps, strata s, pen = ridge penalty of each column"""
    G = []
    for g in np.unique(s):
        i = np.where(s == g)[0]
        i = i[np.lexsort((1 - e[i], -t[i]))]
        tt, ee = t[i], e[i]
        if ee.sum() == 0:
            continue
        last = np.searchsorted(-tt, -tt, side="right") - 1
        ev = np.where(ee == 1)[0]
        G.append((X[i], ev, np.bincount(last[ev], minlength=len(i)).astype(float)))
    b = np.zeros(X.shape[1]) if b is None else b.copy()

    def ll(b):
        v = -0.5 * (pen * b * b).sum()
        for Z, ev, c in G:
            r = Z @ b
            m = r.max()
            v += r[ev].sum() - (c * (np.log(np.cumsum(np.exp(r - m))) + m)).sum()
        return v

    cur = ll(b)
    for _ in range(it):
        g = -pen * b
        Hs = np.diag(pen + 1e-8)
        for Z, ev, c in G:
            r = Z @ b
            w = np.exp(r - r.max())
            S0 = np.cumsum(w)
            a = np.cumsum((c / S0)[::-1])[::-1]
            u = np.where(c > 0)[0]
            M = np.cumsum(Z * w[:, None], 0)[u] / S0[u, None]
            g = g + Z[ev].sum(0) - (Z * (w * a)[:, None]).sum(0)
            Hs = Hs + (Z * (w * a)[:, None]).T @ Z - (M * c[u, None]).T @ M
        d = np.linalg.solve(Hs, g)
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


def pairs(t, e, r):
    i = np.where(e == 1)[0]
    M = (t[i][:, None] < t[None]) | ((t[i][:, None] == t[None]) & (e[None] == 0))
    return (((r[i][:, None] > r[None]) + 0.5 * (r[i][:, None] == r[None])) * M).sum(), M.sum()


def cs(t, e, s, r):
    a = [pairs(t[s == g], e[s == g], r[s == g]) for g in np.unique(s)]
    return sum(x for x, _ in a) / sum(n for _, n in a)


def fit(Xc, Xp, t, e, s, tr, te, seed=0):
    """clinical columns: no penalty; gene columns: ridge, penalty from 5 inner folds. Returns the risk score of te"""
    q = 0 if Xc is None else Xc.shape[1]
    X = np.hstack([x for x in (Xc, Xp) if x is not None])
    p = X.shape[1] - q
    st = lambda a, v: ((a - a.mean(0)) / (a.std(0) + 1e-9), (v - a.mean(0)) / (a.std(0) + 1e-9))
    pen = lambda l: np.r_[np.full(q, 1e-3), np.full(p, l)]
    lam = 0.0
    if p:
        f = np.empty(len(tr), int)
        rg = np.random.default_rng(seed)
        key = e[tr] * 100 + np.unique(s[tr], return_inverse=True)[1]
        for v in np.unique(key):
            i = rg.permutation(np.where(key == v)[0])
            f[i] = (np.arange(len(i)) + rg.integers(5)) % 5
        sc = np.zeros(len(LAM))
        for k in range(5):
            a, v = tr[f != k], tr[f == k]
            Aa, V = st(X[a], X[v])
            b = None
            for j in range(len(LAM) - 1, -1, -1):
                b = cox(Aa, t[a], e[a], s[a], pen(LAM[j]), b)
                sc[j] += cs(t[v], e[v], s[v], V @ b)
        lam = LAM[sc.argmax()]
    Aa, V = st(X[tr], X[te])
    return V @ cox(Aa, t[tr], e[tr], s[tr], pen(lam)), lam


def data(scanb=False, partial=False, without=()):
    D = pickle.load(open(C + "/geo_cohorts.pkl", "rb"))
    A = load()
    m = A[A.dataset == "METABRIC"].reset_index()
    E = pd.DataFrame(json.load(open(C + "/metabric_expr.json"))).reindex(m.id)
    E = E.loc[:, E.isna().mean() < 0.05]
    E = E.fillna(E.median())
    sb = pd.read_pickle(C + "/scanb_expr.pkl")
    c = m[["age", "grade3", "time", "event"]].assign(
        node=(m.nodes > 0) * 1.0, er=m.er_pos, sg=m["size"], coh="METABRIC", row=m["index"]
    )
    c.index = m.id
    P = [(c, E)]
    for g in [g for g in GEO if g not in without]:
        f, X = D[g]
        P.append(
            (f[["age", "grade3", "time", "event", "node", "er", "sg"]].assign(coh=g, row=-1), X.loc[f.index])
        )
    if scanb:
        P.append(scanb_clin(sb))
    gs = sorted(set.intersection(*[set(x.columns[x.std() > 0]) for _, x in P], set(sb.columns)))
    H_ = json.load(open(LISTS + "/hallmark.json"))
    pos = {g: i for i, g in enumerate(gs)}
    Z = np.vstack([((x[gs] - x[gs].mean()) / x[gs].std()).values for _, x in P])
    B_ = pd.concat([c for c, _ in P])
    HS = np.column_stack([Z[:, [pos[g] for g in set(v) if g in pos]].mean(1) for v in H_.values()])
    g16 = [e for e in O16.values() if e in pos]
    assert len(g16) >= 15 or partial
    G16 = np.column_stack([Z[:, pos[e]] for e in g16])
    pro = Z[:, [pos[O16[x]] for x in PRO]].mean(1)
    cl = np.c_[
        rcs(B_.age.values.astype(float)), B_.node, B_.sg == "20-50", B_.sg == ">50", B_.grade3, B_.er
    ].astype(float)
    return B_, cl, np.c_[HS, G16], pro, Z, len(gs), A


def scanb_clin(sb):
    import gzip

    r = []
    for q in ("GPL11154", "GPL18573"):
        ti = None
        ch = []
        for l in gzip.open(GEO_FILES / f"GSE96058-{q}_series_matrix.txt.gz", "rt", errors="replace"):
            v = [x.strip('"\n') for x in l.split("\t")]
            if v[0] == "!Sample_title":
                ti = v[1:]
            if v[0] == "!Sample_characteristics_ch1":
                ch.append(v[1:])
        for i, t in enumerate(ti):
            r.append(
                {x[i].split(": ", 1)[0]: x[i].split(": ", 1)[1] for x in ch if ": " in x[i]} | dict(title=t)
            )
    d = pd.DataFrame(r)
    n = lambda c: pd.to_numeric(d[c], errors="coerce")
    d = d[~d.title.str.contains("repl")]
    d = d.drop_duplicates("title")
    mm = n("tumor size")
    o = pd.DataFrame(
        dict(
            age=n("age at diagnosis"),
            mm=mm,
            nhg=d["nhg"],
            node=d["lymph node group"],
            er=n("er status"),
            time=n("overall survival days"),
            event=n("overall survival event"),
        )
    ).set_index(d.title)
    o["grade3"] = (o.nhg == "G3").where(o.nhg.isin(["G1", "G2", "G3"])).astype(float)
    o["node"] = (o.node != "NodeNegative").where(~o.node.isin(["NA"]) & o.node.notna()).astype(float)
    o["sg"] = np.where(
        o.mm.isna(), None, np.select([o.mm <= 20, o.mm <= 50], ["<=20", "20-50"], ">50").astype(object)
    )
    o = o.dropna(subset=["age", "grade3", "node", "er", "time", "event", "sg"])
    o = o[(o.time > 0) & o.index.isin(sb.index)]
    return o[["age", "grade3", "time", "event", "node", "er", "sg"]].assign(coh="SCANB", row=-1), sb.loc[
        o.index
    ]


def boots(n, seed=7):
    return np.random.default_rng(seed).multinomial(n, np.ones(n) / n, NB).astype(np.float32)


def cboot(t, e, r, W):
    i = np.where(e == 1)[0]
    M = ((t[i][:, None] < t[None]) | ((t[i][:, None] == t[None]) & (e[None] == 0))).astype(np.float32)
    K = ((r[i][:, None] > r[None]) + 0.5 * (r[i][:, None] == r[None])).astype(np.float32) * M
    return K.sum() / M.sum(), ((W[:, i] @ K) * W).sum(1) / ((W[:, i] @ M) * W).sum(1)
