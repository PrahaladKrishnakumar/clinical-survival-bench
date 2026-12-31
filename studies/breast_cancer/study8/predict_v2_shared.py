"""PREDICT and the external model on whole cohorts, five shared factors: 1,000 bootstrap samples of the test patients (the external model stays fixed)"""

from predict_v2 import *

Z = problems()
mid = lambda d: d.sg.map({"<=20": 15.0, "20-50": 30.0, ">50": 60.0}).values.astype(float)
rg = np.random.default_rng(5)
Q = {}
for g, z in Z.items():
    if g in ("Rotterdam", "GBSG2", "METABRIC"):
        continue
    D, E, X, XE, P, H, S, cid = z
    t, e = cut(D.time.values, D.event.values, H)
    sh = predict2(D.age, mid(D), np.where(D.grade3 == 1, 3, 2), D.node.values * 2, D.er)
    T0, V = cut(E.time.values, E.event.values, H)
    ex = lin(XE, T0, V, E.coh.values.astype(str), E.id.values, np.random.default_rng(3))[0](X)
    c = lambda i, v: cs(t[i], e[i], np.zeros(len(i)), v[i])
    a = np.arange(len(t))
    B = [rg.integers(0, len(t), len(t)) for _ in range(1000 if len(t) < 500 else 200)]
    Q[g] = (e.sum(), [c(a, v) for v in (P, ex, sh)], np.array([[c(i, v) for v in (P, ex, sh)] for i in B]))
o = []
for nm, G in (("small", [g for g in Q if g != "SCAN-B"]), ("SCAN-B", ["SCAN-B"])):
    w = [Q[g][0] for g in G]
    p = np.average([Q[g][1] for g in G], axis=0, weights=w)
    b = np.average([Q[g][2] for g in G], axis=0, weights=w)
    for l, i, j in (("predict - points", 2, 0), ("external - predict", 1, 2)):
        v = p[i] - p[j]
        s = 1.96 * np.nanstd(b[:, i] - b[:, j])
        o.append(
            dict(
                where=nm, what=l, points=p[0], external=p[1], predict_shared=p[2], diff=v, lo=v - s, hi=v + s
            )
        )
o = pd.DataFrame(o)
o.to_csv(T + "predict_v2_shared.csv", index=False, float_format="%.6f")
print(o.round(3).to_string())
