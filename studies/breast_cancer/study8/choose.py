"""Does the advice work: test own and external data on the own patients, then use the better one? Own model: C-index of the 5 left-out folds (3 random divisions); external model: C-index on the same own patients."""

from baselines import *


def one2(g, z, seed, sizes):
    D, E, X, XE, P, H, _, cid = z
    rg = np.random.default_rng([31, cid, seed])
    t, e = cut(D.time.values, D.event.values, H)
    T0, V = cut(E.time.values, E.event.values, H)
    id_ = D.id.values
    s = np.full(len(D), "own")
    f = folds(id_, e, 5, rg)
    fe, ms = lin(XE, T0, V, E.coh.values.astype(str), E.id.values, rg)
    ext = fe(X)
    v = np.where(f == 0)[0]
    tr = rg.permutation(np.where(f != 0)[0])
    o = []
    for m in sizes:
        a = tr[:m]
        Q = []
        for _ in range(3):
            h = folds(id_[a], e[a], 5, rg)
            K = np.zeros(2)
            L = np.zeros(2)
            for k in range(5):
                q = h != k
                if e[a][q].sum() < 2:
                    continue
                r = lin(X[a][q], t[a][q], e[a][q], s[a][q], id_[a][q], rg)[0](X[a][~q])
                K += pairs(t[a][~q], e[a][~q], r)
                L += pairs(t[a][~q], e[a][~q], ext[a][~q])
            Q.append((K[0] / K[1] if K[1] else 0.5, L[0] / L[1] if L[1] else 0.5))
        co, ce = np.mean(Q, 0)
        own = cs(t[v], e[v], s[v], lin(X[a], t[a], e[a], s[a], id_[a], rg)[0](X[v]))
        ex = cs(t[v], e[v], s[v], ext[v])
        o.append(
            dict(
                test=g,
                n=m,
                seed=seed,
                cv_own=co,
                cv_ext=ce,
                own=own,
                external=ex,
                chosen=ex if ce >= co else own,
                ext_chosen=ce >= co,
            )
        )
    return o


if __name__ == "__main__":
    B = int(sys.argv[1])
    Z = {g: z for g, z in problems().items() if z[7] < 10 or z[7] == 20}
    d = pd.DataFrame(
        sum(Parallel(JOBS)(delayed(one2)(g, Z[g], k, (100, 200, 400)) for g in Z for k in range(B)), [])
    )
    q = d.groupby(["test", "n"], sort=False).agg(
        repeats=("seed", "size"),
        own=("own", "mean"),
        external=("external", "mean"),
        chosen=("chosen", "mean"),
        ext_chosen=("ext_chosen", "mean"),
        cv_own=("cv_own", "mean"),
        cv_ext=("cv_ext", "mean"),
    )
    q.to_csv(T + "choose.csv", float_format="%.6f")
    print(q.round(3).to_string())
