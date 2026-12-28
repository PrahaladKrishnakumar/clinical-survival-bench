"""Study 6: scores with paired bootstrap samples."""

from more import *
from joblib import Parallel, delayed

NB = 2000


def P(tag, k):
    r = pickle.load(open(f"{C}/pred/{tag}_{k}.pkl", "rb"))
    return pd.Series(r["pred"], index=r["idx"])


class Sc:
    """C-index, AUC, Brier score with one bootstrap weight set for each dataset (paired over arms, models and splits)"""

    def __init__(s, A):
        s.A = A
        s.y, s.w = ipcw(A, H)
        s.t, s.e = cut(A, H)
        s.IDX = {d: A.index[A.dataset == d].values for d in DS}
        s.WB = {
            d: np.random.default_rng(7).multinomial(len(i), np.ones(len(i)) / len(i), NB).astype(np.float32)
            for d, i in s.IDX.items()
        }

    def cell(s, d, v, cols):
        """v: test rows of dataset d; cols: name -> prediction"""
        loc = np.searchsorted(s.IDX[d], v)
        t, e = s.t[v], s.e[v]
        i = np.where(e == 1)[0]
        M = ((t[i][:, None] < t[None]) | ((t[i][:, None] == t[None]) & (e[None] == 0))).astype(np.float32)
        W = s.WB[d][:, loc]
        Wi = W[:, i]
        den = ((Wi @ M) * W).sum(1)
        y, w = s.y[v], s.w[v]
        Wb = W * w
        pos = np.where((w > 0) & (y == 1))[0]
        neg = np.where((w > 0) & (y == 0))[0]
        out = {}
        for nm, p in cols.items():
            p = p.reindex(v).values
            assert np.isfinite(p).all(), nm
            K = ((p[i][:, None] > p[None]) + 0.5 * (p[i][:, None] == p[None])).astype(np.float32) * M
            a = (p[pos][:, None] > p[neg][None]) + 0.5 * (p[pos][:, None] == p[neg][None])
            q = (y - p) ** 2
            out[nm] = dict(
                C=K.sum() / M.sum(),
                bC=((Wi @ K) * W).sum(1) / den,
                AUC=w[pos] @ a @ w[neg] / (w[pos].sum() * w[neg].sum()),
                brier=(w * q).sum() / w.sum(),
                bB=(Wb @ q) / Wb.sum(1),
                risk=p.mean(),
            )
        return out


def ci(b, l=95):
    return np.percentile(b, [(100 - l) / 2, 100 - (100 - l) / 2])


ARMS = {"ref6": MODELS, "opt1": MODELS, "opt2": NAOK, "opt2name": NAOK, "opt3a": MODELS, "opt3b": MODELS}


def collect(A, arms, ns=10):
    """scores of every arm in every test part; opt4 = equal mean of three dataset models, own = the model of the same dataset alone"""
    S = Sc(A)
    SP = splits(A)

    def one(d, s):
        v = SP[s][1]
        v = v[A.dataset.values[v] == d]
        c = {}
        for a in arms:
            if a in ("opt4", "own"):
                continue
            for k in ARMS[a]:
                c[a, k] = P(f"{a}_s{s}", k)
        if "opt4" in arms:
            for k in MODELS:
                q = {c_: P(f"opt4_{c_}_to_{d}_s{s}", k) for c_ in DS}
                c["own", k] = q[d]
                c["opt4", k] = sum(q.values()) / 3
                c["opt4half", k] = 0.5 * q[d] + 0.25 * sum(x for n, x in q.items() if n != d)
        return (d, s), S.cell(d, v, c)

    return dict(Parallel(JOBS, backend="threading")(delayed(one)(d, s) for d in DS for s in range(ns)))


def agg(O, d, a, k, m):
    return np.mean([O[d, s][a, k][m] for s in sorted({x[1] for x in O})], 0)


def diff(O, a, b, models, pt="C", bt="bC"):
    """mean over models of arm a minus arm b, for each dataset and the mean of the three"""
    r = {}
    for d in DS:
        r[d] = (
            np.mean([agg(O, d, a, k, pt) - agg(O, d, b, k, pt) for k in models]),
            np.mean([agg(O, d, a, k, bt) - agg(O, d, b, k, bt) for k in models], 0),
        )
    r["Mean of 3"] = (np.mean([r[d][0] for d in DS]), np.mean([r[d][1] for d in DS], 0))
    return r
