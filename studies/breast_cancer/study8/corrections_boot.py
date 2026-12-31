"""Balance of the external patients (corrections.py) with all patients drawn again (own, external): SCAN-B, the three older cohorts, the seven small cohorts. Also: which factor makes the change in SCAN-B."""

from corrections import *


def bt(g, z, k, pe, n=100):
    D, E, X, XE, P, H, S, cid = z
    b = k > 0
    rg = np.random.default_rng([121, cid, k])
    N = len(D)
    i = rg.integers(N, size=N) if b else np.arange(N)
    c = E.coh.values.astype(str)
    j = np.concatenate(
        [rg.choice(q, len(q)) if b else q for q in (np.where(c == h)[0] for h in np.unique(c))]
    )
    x, I = X[i], D.id.values[i]
    t, e = cut(D.time.values[i], D.event.values[i], H)
    T_, V = cut(E.time.values[j], E.event.values[j], H)
    Q = XE[j]
    ec = c[j]
    m, sd = Q.mean(0), Q.std(0)
    sd = np.where(sd < 1e-9, 1, sd)
    A, Q = (x - m) / sd, (Q - m) / sd
    pv = np.full(A.shape[1], float(pe))
    r1 = A @ cox(Q, T_, V, ec, pv)
    d = []
    for _ in range(3 if b else 40):
        a = rg.choice(N, min(n, N // 2), replace=False)
        v = ~np.isin(I, I[a])
        s = np.full(v.sum(), "o")
        d.append(
            (cs(t[v], e[v], s, r1[v]), cs(t[v], e[v], s, A[v] @ wcox(Q, T_, V, ec, density(A[a], Q), pv)))
        )
    u = np.mean(d, 0)
    return dict(test=g, k=k, external=u[0], balanced=u[1])


if __name__ == "__main__":
    B = int(sys.argv[1])
    Z = problems()
    par = Parallel(JOBS)
    pe = dict(zip(Z, par(delayed(penalty)(z) for z in Z.values())))
    d = pd.DataFrame(par(delayed(bt)(g, z, k, pe[g]) for g, z in Z.items() for k in range(B + 1)))
    d["diff"] = d.balanced - d.external
    p = d[d.k == 0].set_index("test")
    q = d[d.k > 0]
    p["se"] = q.groupby("test")["diff"].std()
    p["lo"], p["hi"] = p["diff"] - 1.96 * p.se, p["diff"] + 1.96 * p.se
    sm = [g for g in Z if g.startswith("GSE")]
    w = q[q.test.isin(sm)].groupby("k")["diff"].mean().std()
    y = p.loc[sm].mean(numeric_only=True)
    p.loc["seven small cohorts, mean"] = y
    p.loc["seven small cohorts, mean", ["se", "lo", "hi"]] = [w, y["diff"] - 1.96 * w, y["diff"] + 1.96 * w]
    p.drop(columns="k").to_csv(T + "corrections_boot.csv", float_format="%.6f")
    print(p.drop(columns="k").round(3).to_string())
    D, E, X, XE, P, H, S, cid = Z["SCAN-B"]
    t, e = cut(D.time.values, D.event.values, H)
    T_, V = cut(E.time.values, E.event.values, H)
    ec = E.coh.values.astype(str)
    m, sd = XE.mean(0), XE.std(0)
    A, Q = (X - m) / sd, (XE - m) / sd
    pv = np.full(8, 30.0)
    w = density(A, Q)
    b0, b1, b2 = cox(Q, T_, V, ec, pv), wcox(Q, T_, V, ec, w, pv), cox(A, t, e, np.full(len(t), "o"), pv)
    print("age, median", D.age.median(), E.age.median())
    c = lambda b: cs(t, e, np.full(len(t), "o"), A @ b)
    for n, ix in dict(age=[0, 1, 2], node=[3], size=[4, 5], grade=[6], er=[7]).items():
        y = b0.copy()
        y[ix] = b1[ix]
        print(
            n,
            "effect balanced, others as before:",
            round(c(y) - c(b0), 4),
            "SD of the score part: external, balanced, SCAN-B",
            *(round((A[:, ix] @ b[ix]).std(), 3) for b in (b0, b1, b2)),
        )
