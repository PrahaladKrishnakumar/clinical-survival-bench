"""Shared parts of the analyses after the review. The files of studies 4 and 6 must be there first."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import gzip, json, pickle, sys, numpy as np, pandas as pd
from pathlib import Path
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from settings import DATA, HERE, JOBS, OUT, folder, table

T, W = (str(x) for x in folder("7_after_review"))
T += "/"  # new tables, stored repeats
C4 = str(OUT / "4_learning_curve")
C6 = str(OUT / "6_more_factors" / "cache")
LISTS = str(HERE / "gene_lists")
PUBLISHED = str(HERE / "results") + "/"
YR = 365.25
LAM = np.array([1, 3, 10, 30, 100, 300.0])
GEO = ["GSE7390", "GSE4922", "GSE21653", "GSE42568", "GSE45255", "GSE19615", "GSE22219"]


def cut(t, e, h):
    return np.minimum(t, h).astype(float), np.where(t > h, 0, e).astype(int)


def rcs(x, k=np.array([36.0, 50.0, 60.0, 75.0])):
    p = lambda u: np.clip(u, 0, None) ** 3
    f = lambda j: (
        (
            p(x - k[j])
            - p(x - k[2]) * (k[3] - k[j]) / (k[3] - k[2])
            + p(x - k[3]) * (k[2] - k[j]) / (k[3] - k[2])
        )
        / (k[3] - k[0]) ** 2
    )
    return np.c_[x / 10, f(0), f(1)]


def cox(X, t, e, s, pen, b=None, it=40):
    """Breslow Cox by Newton steps, strata s, pen = ridge penalty of each column (the same code as in Study 5)"""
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


def KM(t, e, r):
    """matrices of correct pairs and usable pairs (rows: patients with an event)"""
    i = np.where(e == 1)[0]
    M = (t[i][:, None] < t[None]) | ((t[i][:, None] == t[None]) & (e[None] == 0))
    return i, ((r[i][:, None] > r[None]) + 0.5 * (r[i][:, None] == r[None])) * M, M


def pairs(t, e, r):
    _, K, M = KM(t, e, r)
    return K.sum(), M.sum()


def cs(t, e, s, r):
    a = [pairs(t[s == g], e[s == g], r[s == g]) for g in np.unique(s)]
    n = sum(x for _, x in a)
    return sum(x for x, _ in a) / n if n else 0.5


def folds(ident, key, k, rg):
    """k folds; all copies of one patient stay together; balanced over key (cohort and event)"""
    u, first, inv = np.unique(ident, return_index=True, return_inverse=True)
    f = np.empty(len(u), int)
    q = np.asarray(key)[first]
    for v in np.unique(q):
        i = rg.permutation(np.where(q == v)[0])
        f[i] = (np.arange(len(i)) + rg.integers(k)) % k
    return f[inv]


def st(a, v):
    m, sd = a.mean(0), a.std(0)
    sd = np.where(sd < 1e-9, 1, sd)
    return (a - m) / sd, (v - m) / sd


def select(X, t, e, s, ident, rg, div=3, lam=LAM, ncl=None):
    """penalty with the best mean C-index over div random divisions in 5 folds. ncl: the first ncl columns have no penalty (gene study)"""
    pen = (
        (lambda l: np.full(X.shape[1], l))
        if ncl is None
        else (lambda l: np.r_[np.full(ncl, 1e-3), np.full(X.shape[1] - ncl, l)])
    )
    key = np.unique(s, return_inverse=True)[1] * 2 + e
    sc = np.zeros(len(lam))
    for d in range(div):
        f = folds(ident, key, 5, rg[d] if isinstance(rg, list) else rg)
        for k in range(5):
            a, v = f != k, f == k
            if e[a].sum() == 0 or e[v].sum() == 0:
                continue
            A, V = st(X[a], X[v])
            b = None
            for j in range(len(lam) - 1, -1, -1):
                b = cox(A, t[a], e[a], s[a], pen(lam[j]), b)
                sc[j] += cs(t[v], e[v], s[v], V @ b)
    j = len(lam) - 1 - np.argmax(np.round(sc[::-1], 10))
    return lam[j], pen(lam[j])


def basehaz(eta, t, e):
    o = np.argsort(-t, kind="stable")
    tt, ee = t[o], e[o]
    w = np.exp(eta[o])
    S = np.cumsum(w)
    last = np.searchsorted(-tt, -tt, side="right") - 1
    return (ee / S[last]).sum()


def fitcox(X, t, e, s, ident, Xte, rg, tune=True):
    """risk of an event before the horizon (times are already cut): mean over the basic risk curves of the training cohorts"""
    pen = select(X, t, e, s, ident, rg)[1] if tune else np.full(X.shape[1], 1e-3)
    A, V = st(X, Xte)
    b = cox(A, t, e, s, pen)
    eta = A @ b
    H = [basehaz(eta[s == g], t[s == g], e[s == g]) for g in np.unique(s)]
    z = np.exp(np.clip(V @ b, -20, 20))
    return 1 - np.mean([np.exp(-h * z) for h in H], 0)


def km(t, e, h):
    o = np.argsort(t, kind="stable")
    t, e = t[o], e[o]
    n = len(t)
    u = np.unique(t[(e == 1) & (t <= h)])
    s = 1.0
    for x in u:
        s *= 1 - ((t == x) & (e == 1)).sum() / (t >= x).sum()
    return 1 - s


def ipcw(t, e, h):
    """label 'event before h' and censoring weight, inside one cohort"""
    u = np.unique(t[e == 0])
    f = np.cumprod([1 - ((t == x) & (e == 0)).sum() / (t >= x).sum() for x in u]) if len(u) else np.array([])
    G = lambda x: np.maximum(np.r_[1.0, f][np.searchsorted(u, x, side="right")], 0.02)
    ev = (t <= h) & (e == 1)
    al = t > h
    w = np.zeros(len(t))
    w[ev] = 1 / G(t[ev] - 1e-6)
    w[al] = 1 / G(np.array([h]))[0]
    return ev.astype(float), w


sig = lambda x: 1 / (1 + np.exp(-np.clip(x, -35, 35)))
logit = lambda p: np.log((q := np.clip(p, 1e-4, 1 - 1e-4)) / (1 - q))


def shift(p, y, w, prior=0.0):
    """one number is added to all log-odds, so that the mean risk agrees with the observed risk (prior: 1/SD^2 of the careful shift)"""
    if prior == 0 and (((w > 0) & (y == 1)).sum() == 0 or ((w > 0) & (y == 0)).sum() == 0):
        return 0.0
    L = logit(p)
    a = 0.0
    for _ in range(60):
        q = sig(L + a)
        d = np.clip(((w * (y - q)).sum() - prior * a) / ((w * q * (1 - q)).sum() + prior), -1, 1)
        a += d
        if abs(d) < 1e-9:
            break
    return a


def out(d, se):
    return dict(diff=d, se=se, lo=d - 1.959964 * se, hi=d + 1.959964 * se, z=d / se)


# ---------- data ----------
F5 = ["age", "node", "sg", "grade3", "er"]


def x5(d):
    return np.c_[
        rcs(d.age.values.astype(float)), d.node, d.sg == "20-50", d.sg == ">50", d.grade3, d.er
    ].astype(float)


def three():
    A = table()
    return A.assign(coh=A.dataset, node=(A.nodes > 0) * 1.0, sg=A["size"], er=A.er_pos)


def x6(A):
    return np.c_[
        rcs(A.age.values.astype(float)),
        np.log2(A.nodes + 1),
        A["size"] == "20-50",
        A["size"] == ">50",
        A.grade3,
        A.er_pos,
        A.hormon,
    ].astype(float)


def geo():
    D = pickle.load(open(C6 + "/geo_cohorts.pkl", "rb"))
    return {
        g: D[g][0].assign(coh=g, id=D[g][0].index)[F5 + ["time", "event", "coh", "id"]].reset_index(drop=True)
        for g in GEO
    }


def scanb():
    r = []
    for q in ("GPL11154", "GPL18573"):
        ti = None
        c = []
        for l in gzip.open(f"{DATA}/geo/GSE96058-{q}_series_matrix.txt.gz", "rt", errors="replace"):
            v = [x.strip('"\n') for x in l.split("\t")]
            if v[0] == "!Sample_title":
                ti = v[1:]
            if v[0] == "!Sample_characteristics_ch1":
                c.append(v[1:])
        for i, t in enumerate(ti):
            r.append(
                {x[i].split(": ", 1)[0]: x[i].split(": ", 1)[1] for x in c if ": " in x[i]} | dict(title=t)
            )
    d = pd.DataFrame(r)
    d = d[~d.title.str.contains("repl")].drop_duplicates("title")
    n = lambda c: pd.to_numeric(d[c], errors="coerce")
    mm = n("tumor size")
    g = d["lymph node group"]
    o = pd.DataFrame(
        dict(
            id=d.title,
            age=n("age at diagnosis"),
            node=(g != "NodeNegative").where((g != "NA") & g.notna()).astype(float),
            sg=np.where(
                mm.isna(), None, np.select([mm <= 20, mm <= 50], ["<=20", "20-50"], ">50").astype(object)
            ),
            grade3=(d.nhg == "G3").where(d.nhg.isin(["G1", "G2", "G3"])).astype(float),
            er=n("er status"),
            time=n("overall survival days"),
            event=n("overall survival event"),
            her2=n("her2 status"),
            chemo=n("chemo treated"),
            endo=n("endocrine treated"),
        )
    )
    al = len(o)
    o = o.dropna(subset=F5 + ["time", "event"])
    return o[o.time > 0].assign(coh="SCANB").reset_index(drop=True), al


def deaths():
    """Rotterdam and METABRIC with death as the outcome"""
    A = three()
    r = pd.read_csv(DATA / "rotterdam.csv")
    r.index = "R" + r.pid.astype(str)
    m = pd.DataFrame(json.loads((DATA / "metabric_PATIENT.json").read_bytes())).pivot(
        index="patientId", columns="clinicalAttributeId", values="value"
    )
    a = A[A.dataset != "GBSG2"].copy()
    R = a.dataset == "Rotterdam"
    a.loc[R, "time"] = r.dtime.reindex(a.id[R]).values.astype(float)
    a.loc[R, "event"] = r.death.reindex(a.id[R]).values
    a.loc[~R, "time"] = pd.to_numeric(m.OS_MONTHS.reindex(a.id[~R])).values * 30.4375
    a.loc[~R, "event"] = m.OS_STATUS.reindex(a.id[~R]).str.startswith("1").astype(float).values
    a = a.dropna(subset=["time", "event"])
    return a[a.time > 0][F5 + ["time", "event", "coh", "id"]].reset_index(drop=True)
