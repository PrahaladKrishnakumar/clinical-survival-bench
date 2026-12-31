"""C-index of the exact Nottingham Prognostic Index (tumor size in mm, grade 1 to 3) and of the simplified form in baselines.py, at 3 years, in the two cohorts with these values"""

from base import *
from baselines import npi

A = three()
H = 3 * YR
s = metabric("SAMPLE")
gb = gbsg()
for g in ("GBSG2", "METABRIC"):
    d = A[A.coh == g]
    t, e = cut(d.time.values, d.event.values, H)
    if g == "GBSG2":
        mm, gr = gb["size"].reindex(d.id).values, gb.grade.reindex(d.id).values
    else:
        mm, gr = pd.to_numeric(s.TUMOR_SIZE.reindex(d.id)).values, pd.to_numeric(s.GRADE.reindex(d.id)).values
    n = d.nodes.values
    x = 0.2 * mm / 10 + np.where(n == 0, 1, np.where(n <= 3, 2, 3)) + gr
    u, v = pairs(t, e, x)
    a, b = pairs(t, e, npi(d, n))
    print(g, "exact NPI", round(u / v, 3), "our form", round(a / b, 3))
