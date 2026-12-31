"""Study 6: intervals of 'combined minus own data' from a bootstrap with more splits in each repeat (baselines.py s6). The first bootstrap used only 2 of 5 folds (SCAN-B) or one division (small cohorts) in each repeat,
but the result is a mean of 50 or 20 divisions. The first intervals thus include too much chance of the splits. The estimate itself does not change."""

from base import *
import glob
from scipy.stats import norm

N = pd.read_csv(NEW7 + "new_tests.csv")
B = pd.concat(map(pd.read_pickle, glob.glob(W + "/study6_boot_*.pkl")))
B["d"] = B.pooled - B.own
o = []


def add(test, where, q, u):
    d = q["diff"]
    s = u.std()
    o.append(
        dict(
            test=test,
            where=where,
            diff=d,
            lo_old=q.lo,
            hi_old=q.hi,
            se=s,
            lo=d - 1.959964 * s,
            hi=d + 1.959964 * s,
            p=2 * norm.sf(abs(d) / s),
            repeats=len(u),
        )
    )


s = N[(N.test == "small cohorts") & (N.what == "C-index: combined minus own")].set_index("where")
g = [x for x in s.index if x.startswith("GSE")]
U = B[B.test != "SCAN-B"].pivot(index="seed", columns="test", values="d")[g]
for x in g:
    add("small cohorts", x, s.loc[x], U[x].dropna())
w = s.events[g] / s.events[g].sum()
add(
    "small cohorts",
    "Mean, weighted by events",
    s.loc["Mean, weighted by events"],
    (U.dropna() * w).sum(axis=1),
)
m = N[(N.test == "modern cohort") & (N.what == "C: combined minus own")].copy()
m["n"] = m["where"].astype(int)
m = m.set_index("n")
for n in m.index:
    add("SCAN-B", n, m.loc[n], B[(B.test == "SCAN-B") & (B.n == n)].d)
r = pd.DataFrame(o)
r.to_csv(T + "study6_intervals.csv", index=False, float_format="%.6f")
print(r.round(4).to_string())
