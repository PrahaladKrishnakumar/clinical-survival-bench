"""noage a b: full bootstrap (ten splits in each repeat) for SCAN-B without age. check S B: simulation, is the standard error of the full bootstrap correct? S new data sets, B bootstrap repeats in each"""

from framework import *


def est(Z, O, rg, b):
    """mean gain with 100 own patients over ten splits; b: draw all patients again"""
    o = []
    Q = {}
    for g in O:
        X, t, e = Z[g]
        i = rg.integers(len(t), size=len(t)) if b else np.arange(len(t))
        Q[g] = (X[i], t[i], e[i], i)
    fit = lambda X, t, e, s: cox(X, t, e, s, np.full(X.shape[1], 1.0))
    for g in O:
        X, t, e, i = Q[g]
        q = [h for h in O if h != g]
        XE, T, V = (np.concatenate([Q[h][j] for h in q]) for j in range(3))
        ec = np.concatenate([np.full(len(Q[h][1]), h) for h in q])
        d = []
        for r in range(2):
            f = folds(i, e, 5, rg)
            for k in range(5):
                v = f == k
                a = rg.permutation(np.where(~v)[0])[:100]
                s = np.full(v.sum(), "o")
                A = X[a]
                d.append(
                    cs(
                        t[v],
                        e[v],
                        s,
                        X[v]
                        @ fit(np.r_[A, XE], np.r_[t[a], T], np.r_[e[a], V], np.r_[np.full(100, "own"), ec]),
                    )
                    - cs(t[v], e[v], s, X[v] @ fit(A, t[a], e[a], np.full(100, "own")))
                )
        o.append(np.mean(d))
    return np.mean(o)


def chk(O, s, B):
    rg = np.random.default_rng([61, s])
    Z = {g: draw(O, g, rg) for g in O}
    x = est(Z, O, rg, False)
    return dict(seed=s, diff=x, se=np.std([est(Z, O, rg, True) for _ in range(B)], ddof=1))


if __name__ == "__main__":
    m, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    if m == "check":
        O = simset()
        d = pd.DataFrame(Parallel(JOBS)(delayed(chk)(O, s, b) for s in range(a)))
        d.to_csv(T + "framework_boot_check.csv", index=False, float_format="%.6f")
        print(
            "SD",
            d["diff"].std(),
            "SE",
            d.se.mean(),
            "cover",
            ((d["diff"] - d["diff"].mean()).abs() < 1.96 * d.se).mean(),
        )
    else:
        D, E, X, XE, P, H, S, cid = problems()["SCAN-B"]
        X, XE = X[:, 3:], XE[:, 3:]
        pe = penalty((D, E, X, XE, P, H, S, cid))
        d = pd.concat(
            Parallel(JOBS)(
                delayed(boot)(D, E, X, XE, P, H, 2000 + k, (100, 400), cid, pe, 10) for k in range(a, b)
            )
        )
        d.to_csv(T + "framework_noage_boot.csv", index=False, float_format="%.6f")
        p = pd.read_csv(T + "framework_noage.csv").groupby("n").mean(numeric_only=True)
        for n, q in d.groupby("n"):
            for x, y in (("pooled", "own"), ("external", "own"), ("update", "own"), ("external", "points")):
                z = p.loc[n, x] - p.loc[n, y]
                s = (q[x] - q[y]).std()
                print(n, x, "-", y, f"{z:+.3f} ({z - 1.96 * s:.3f} to {z + 1.96 * s:.3f})", len(q))
