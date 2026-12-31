"""Table of the stronger comparison methods: mean of 40 splits, interval from the full bootstrap (each repeat: mean of 10 splits)"""

from base import *
import glob

P = pd.read_pickle(W + "/baselines_points.pkl")
B = pd.concat(map(pd.read_pickle, glob.glob(W + "/baselines_boot_*.pkl")))
A = ["own0", "own", "points", "external", "pooled", "update"]
OLD = ["Rotterdam", "GBSG2", "METABRIC"]
S = [g for g in P.test.unique() if g.startswith("GSE")]
ev = P[P.test.isin(S)].groupby("test").ev.mean()
w = ev / ev.sum()
o = []


def rows(d, n, by):
    z = d[(d.n == n) | d.test.isin(S)].groupby([by, "test"])[A].mean()
    u = lambda c, wt=None: (
        z.loc[(slice(None), c), :].groupby(level=0).mean()
        if wt is None
        else z.loc[(slice(None), c), :]
        .mul(z.loc[(slice(None), c), :].index.get_level_values(1).map(wt), axis=0)
        .groupby(level=0)
        .sum()
    )
    r = {}
    if n != 0:
        r["older"] = u(OLD)
        for g in OLD + ["SCAN-B"]:
            r[g] = u([g])
    else:
        r["small"] = u(S, w)
        for g in S:
            r[g] = u([g])
    return r


for n in (100, 400, 0):
    p, b = rows(P, n, "seed"), rows(B, n, "seed")
    for g in p:
        m = p[g].mean()
        o.append(dict(where=g, n=n, what="C-index", **m, pairs=len(b[g])))
        for x, y in (
            ("own", "own0"),
            ("points", "own"),
            ("external", "own"),
            ("external", "points"),
            ("pooled", "own"),
            ("update", "own"),
            ("update", "pooled"),
            ("update", "external"),
        ):
            d = m[x] - m[y]
            q = (b[g][x] - b[g][y]).dropna()
            se = q.std()
            o.append(
                dict(
                    where=g,
                    n=n,
                    what=f"{x} - {y}",
                    diff=d,
                    lo=d - 1.959964 * se,
                    hi=d + 1.959964 * se,
                    repeats=len(q),
                )
            )
for g, q in P[~P.test.isin(S)].groupby("test"):
    for n, z in q.groupby("n"):
        o.append(dict(where=g, n=n, what="C-index, all sizes", **z[A].mean(), pairs=len(z)))
r = pd.DataFrame(o)
r.to_csv(T + "baselines.csv", index=False, float_format="%.6f")
if __name__ == "__main__":
    q = r[r["diff"].notna()].copy()
    q["s"] = q.apply(lambda x: f"{x['diff']:+.3f} ({x.lo:.3f} to {x.hi:.3f})", axis=1)
    print(
        q.pivot_table(
            index=["n", "where"], columns="what", values="s", aggfunc="first", sort=False
        ).to_string()
    )
