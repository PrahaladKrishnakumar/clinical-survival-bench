"""Wide intervals from the repeats of full_boot.py. The value comes from the planned run (repeat 0), the standard error from the repeats"""

import sys

sys.argv = ["x", "0", "0", "fast"]
from full_boot import *
from common import out, ipcw as ipcw1, T as TABLES
from joblib import Parallel, delayed
from scipy.stats import norm
import glob

FAST = [m for m in MODELS if m != "TabICL"]


def cidx(t, e, M):
    """C-index of each column of M"""
    i = np.where(e == 1)[0]
    P = (t[i][:, None] < t[None]) | ((t[i][:, None] == t[None]) & (e[None] == 0))
    a = np.zeros(M.shape[1])
    n = P.sum()
    for k in range(M.shape[1]):
        r = M[:, k]
        a[k] = ((r[i][:, None] > r[None]) * P).sum() + 0.5 * ((r[i][:, None] == r[None]) * P).sum()
    return a / n


def L(b, a, d, k, te):
    f = f"{OUT}/{b}_{a}_{d}_{k}.pkl"
    return pickle.load(open(f, "rb"))["p"][te] if os.path.exists(f) else None


def one(b):
    rg = np.random.default_rng([31, b])
    J = {d: (i if b == 0 else rg.choice(i, len(i))) for d, i in IX.items()}
    o = []
    r4 = np.random.default_rng([32, b])
    for d in DS:
        D = A.iloc[J[d]].reset_index(drop=True)
        t, e = cut(D, H)
        y, w = ipcw(D, H)
        C = {}
        P = {}
        for a, src in [("single", x) for x in DS if x != d] + [(a, d) for a in ARM]:
            M = [m for m in ARM[a if a != "single" else "ref6"][0] if L(b, a, src, m, d) is not None]
            Z = np.column_stack([L(b, a, src, m, d) for m in M])
            n = a if a != "single" else "only " + src
            P[n] = (M, Z)
            C[n] = dict(zip(M, cidx(t, e, Z)))
            C[n]["blend"] = cidx(
                t, e, Z[:, [M.index(m) for m in M if m != "TabICL" or b == 0]].mean(1)[:, None]
            )[0]
        for n in C:
            if n == "ref6":
                continue
            u = ("ref6", n) if n.startswith("only") else (n, "ref6")
            for m in C[n]:
                if m in C["ref6"]:
                    o.append((b, "C", d, n, 0, m, C[u[0]][m] - C[u[1]][m]))
        M, Z = P["ref6"]
        tt, ee = D.time.values.astype(float), D.event.values
        G = logit(Z)
        ids = D.id.values
        q0 = (y[:, None] - Z) ** 2
        un = pd.unique(ids)
        s = {n: [] for n in NS}
        for r in range(500 if b == 0 else DRAWS):
            od = r4.permutation(un)
            loc = pd.Series(np.arange(len(ids)), index=ids)
            loc = loc[~loc.index.duplicated()][od].values
            for n in NS:
                i = loc[:n]
                te = ~np.isin(ids, od[:n])
                yo, wo = ipcw1(tt[i], ee[i], H)
                c = [shift(Z[i, k], yo, wo) for k in range(len(M))]
                q = (y[te, None] - sig(G[te] + c)) ** 2 - q0[te]
                s[n].append((w[te][:, None] * q).sum(0) / w[te].sum())
        for n in NS:
            o += [(b, "Brier", d, "shift", n, m, v) for m, v in zip(M, np.mean(s[n], 0))]
    return o


if __name__ == "__main__":
    B = [
        b
        for b in range(0, int(os.environ.get("MAXB", 1000)))
        if len(glob.glob(f"{OUT}/{b}_*.pkl")) >= len([1 for x in jobs(b) if x[2] != "TabICL"])
    ]
    print("repeats", len(B) - 1)
    R = pd.DataFrame(
        sum(Parallel(JOBS)(delayed(one)(b) for b in B), []),
        columns="boot score test what n model diff".split(),
    )
    R.to_csv(TABLES + "full_boot_repeats.csv.gz", index=False, float_format="%.6f")
    rows = []
    PB = pd.read_csv(PUBLISHED + "5_risk_level/brier_change.csv")
    PB = PB[PB.method == "shift"].set_index(["cohort", "n", "model"]).difference
    PN = {"mean": "Mean of models", "Cox": "Cox", "blend": "Blend of all models"}
    for (sc, wh, n), q in R.groupby(["score", "what", "n"]):
        for nm, ms in (("mean", None), ("Cox", ["Cox"]), ("blend", ["blend"])):
            pt = q[q.boot == 0]
            bt = q[q.boot > 0]
            x = lambda z, ex: (
                z[(z.model.isin(ms) if ms else (z.model != "blend") & (~z.model.isin(ex)))]
                .groupby(["boot", "test"])["diff"]
                .mean()
                .unstack()
            )
            if ms and not q.model.isin(ms).any():
                continue
            p, s = x(pt, []), x(bt, ["TabICL"])
            for c in list(p) + ["Mean"]:
                if c == "Mean" and wh.startswith("only"):
                    continue
                v = (p.mean(axis=1) if c == "Mean" else p[c]).iloc[0]
                se = (s.mean(axis=1) if c == "Mean" else s[c]).std()
                v = (
                    PB[("Mean of cohorts" if c == "Mean" else c), n, PN[nm]]
                    if sc == "Brier" and nm != "blend"
                    else v
                )
                g = out(v, se)
                rows.append(
                    dict(
                        score=sc,
                        what=wh,
                        own=n,
                        models=nm,
                        test=c,
                        diff=v,
                        se=se,
                        lo=g["lo"],
                        hi=g["hi"],
                        p=2 * norm.sf(abs(g["z"])),
                    )
                )
    D = pd.DataFrame(rows)
    D.to_csv(TABLES + "full_boot.csv", index=False, float_format="%.6f")
    pd.set_option("display.width", 200)
    print(D.round(4).to_string())
    # is the mean of 11 models (without TabICL) sufficient for the standard error?
    k = R[(R.boot > 0) & (R.model != "blend")]
    bb = k[k.model == "TabICL"].boot.unique()
    k = k[k.boot.isin(bb)]
    k = k[k.what.isin(k[k.model == "TabICL"].what.unique())]
    if len(bb):
        u = k.groupby(["score", "what", "n", "test", "boot"])["diff"].mean()
        v = k[k.model != "TabICL"].groupby(["score", "what", "n", "test", "boot"])["diff"].mean()
        g = pd.DataFrame(dict(all12=u, without=v))
        print("repeats with TabICL", len(bb))
        print(
            g.groupby(["score", "what", "n", "test"])
            .std()
            .groupby(["score", "what", "n"])
            .mean()
            .assign(ratio=lambda x: x.all12 / x.without)
            .round(5)
        )
