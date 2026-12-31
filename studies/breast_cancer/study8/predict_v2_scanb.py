"""SCAN-B: own models with the same factors as PREDICT (size, node groups, grade 1-3, HER2, Ki67, treatment), 100 to 1,400 own patients, 20 splits"""

from predict_v2 import *
import predict_v2 as M

K = {}
_q = M.predict2


def keep(*a):
    K["a"] = a
    return _q(*a)


M.predict2 = keep
O = M.scores()
a = K["a"]
z = [z for g, z in problems().items() if g == "SCAN-B"][0]
D, E, X, XE, P, H, S, cid = z
F = pd.DataFrame(
    dict(
        age=np.asarray(a[0], float),
        size=np.log(np.maximum(a[1], 1)),
        grade=a[2],
        node1=np.asarray(a[3]) > 0,
        node4=np.asarray(a[3]) >= 4,
        er=a[4],
        her2=a[5],
        ki67=a[6],
        horm=a[7],
        chemo=a[8],
    )
).astype(float)
print("missing", F.isna().sum().to_dict())
F["her2u"] = F.her2.isna() * 1.0
F["ki67u"] = F.ki67.isna() * 1.0
F = F.fillna(0)
F = F.loc[:, F.std() > 0].values
mm = D.sg.map({"<=20": 15.0, "20-50": 30.0, ">50": 60.0}).values.astype(float)
sh = _q(D.age, mm, np.where(D.grade3 == 1, 3, 2), D.node.values * 2, D.er)
full = O["SCAN-B"]
t, e = cut(D.time.values, D.event.values, H)
s = np.full(len(D), "o")
I = D.id.values


def one(k):
    rg = np.random.default_rng([91, k])
    p = rg.permutation(len(D))
    v = p[: len(D) // 5]
    tr = p[len(D) // 5 :]
    C = lambda q: cs(t[v], e[v], s[v], q)
    o = []
    for n in (100, 400, 1400):
        i = tr[:n]
        o.append(
            dict(
                seed=k,
                n=n,
                own_five=C(lin(X[i], t[i], e[i], s[i], I[i], rg)[0](X[v])),
                own_all=C(lin(F[i], t[i], e[i], s[i], I[i], rg)[0](F[v])),
                predict_five=C(sh[v]),
                predict=C(full[v]),
            )
        )
    return o


d = pd.DataFrame(sum(Parallel(JOBS)(delayed(one)(k) for k in range(20)), []))
d.to_csv(T + "predict_v2_scanb.csv", index=False, float_format="%.6f")
g = d.groupby("n")
print(g.mean().round(3).to_string())
for n, q in g:
    w = q.predict - q.own_all
    u = q.predict_five - q.own_five
    print(
        n,
        "predict-own_all",
        round(w.mean(), 3),
        "sd",
        round(w.std(), 3),
        "better in",
        (w > 0).sum(),
        "| five",
        round(u.mean(), 3),
        (u > 0).sum(),
    )
