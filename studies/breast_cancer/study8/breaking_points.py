"""Where do the mathematics and the models stop working? (exploratory, after all results were known)
small B: own data from 15 patients, against methods without own patients.   shift B: simulated external cohorts whose effects differ by a known amount.
theory: agreement of the real cohorts, break-even number of events, highest possible C-index, size of the risk-level correction.   time: effects of the factors by period after the diagnosis."""

from predict_v2 import *


def safe(f):
    try:
        v = f()
        return v if np.isfinite(v) else 0.5
    except Exception:
        return np.nan


def small(g, z, p, k):
    D, E, X, XE, P, H, S, cid = z
    rg = np.random.default_rng([101, cid, k])
    t, e = cut(D.time.values, D.event.values, H)
    s = np.full(len(D), "o")
    I = D.id.values
    f = folds(I, e, 5, rg)
    v = np.where(f == 0)[0]
    tr = rg.permutation(np.where(f != 0)[0])
    C = lambda q: cs(t[v], e[v], s[v], q)
    o = []
    for n in (15, 25, 50, 75, 100, 200, 400):
        a = tr[:n]
        d = int(e[a].sum())
        r = dict(test=g, seed=k, n=n, events=d, points=C(P[v]), predict=C(p[v]))
        if d < 2:
            r |= dict(own0=0.5, own=0.5, big=np.nan)
        else:
            m, sd = X[a].mean(0), X[a].std(0)
            sd = np.where(sd < 1e-9, 1, sd)
            b = cox((X[a] - m) / sd, t[a], e[a], s[a], np.full(X.shape[1], 1e-3))
            r["big"] = float(np.abs(b).max() > 3)
            r["own0"] = C(((X[v] - m) / sd) @ b)
            r["own"] = safe(lambda: C(lin(X[a], t[a], e[a], s[a], I[a], rg)[0](X[v])))
        o.append(r)
    return o


def ceiling(X, b, t, e, H, rg, m=20000):
    """C-index of the true risk order if a Cox model with these effects is correct: simulated outcomes, same follow-up limit, no other censoring"""
    u = np.unique(t[e == 1])
    r = np.exp(X @ b)
    h = np.cumsum([((t == q) & (e == 1)).sum() / r[t >= q].sum() for q in u])
    i = rg.integers(len(X), size=m)
    q = X[i] @ b
    y = -np.log(rg.random(m)) / np.exp(q)
    j = np.searchsorted(h, y)
    T = np.where(j < len(u), u[np.minimum(j, len(u) - 1)], H).astype(float)
    return np.mean(
        [cs(T[k::10], (T[k::10] < H).astype(int), np.full(m // 10, "o"), q[k::10]) for k in range(10)]
    )


RHO = (1.0, 0.95, 0.9, 0.8, 0.7, 0.5, 0.0)


def shift(O, g, rho, k):
    x, b, u, Hz, c = O[g]
    rg = np.random.default_rng([102, k, int(100 * rho), len(x)])
    keep = x.std(0) > 1e-9
    S = np.cov(x[:, keep].T)
    w, Q = np.linalg.eigh(S + 1e-9 * np.eye(keep.sum()))
    R = Q * np.sqrt(w) @ Q.T
    g0 = R @ b[keep]
    L = np.linalg.norm(g0)
    q = rg.standard_normal(len(g0))
    q -= q @ g0 * g0 / L**2
    q /= np.linalg.norm(q)
    be = np.zeros(len(b))
    be[keep] = np.linalg.solve(R, rho * g0 + np.sqrt(1 - rho**2) * L * q)

    def dr(bb, n):
        X = x[rg.integers(len(x), size=n)]
        y = -np.log(rg.random(n)) / np.exp(X @ bb - (x @ bb).mean() + (x @ b).mean())
        j = np.searchsorted(Hz, y)
        T = np.where(j < len(u), u[np.minimum(j, len(u) - 1)], 1e9)
        C = rg.choice(c, n)
        return X, np.minimum(np.minimum(T, C), 3 * YR), ((T <= C) & (T <= 3 * YR)).astype(int)

    X, t, e = dr(b, 1400)
    XE, T, V = dr(be, 2500)
    XV, tv, ev = dr(b, 2500)
    sv = np.full(2500, "o")
    C = lambda r: cs(tv, ev, sv, r)
    I = np.arange(1400).astype(str)
    IE = np.array([f"e{i}" for i in range(2500)])
    fe, ms = lin(XE, T, V, np.full(2500, "x"), IE, rg)
    o = []
    for n in (100, 400, 1400):
        a = np.arange(n)
        s = np.full(n, "o")
        uf, _ = update(X[a], t[a], e[a], I[a], fe(X[a]), ms, rg, 2)
        o.append(
            dict(
                design=g,
                rho=rho,
                seed=k,
                n=n,
                events=int(e[a].sum()),
                truth=C(XV @ b),
                own=C(lin(X[a], t[a], e[a], s, I[a], rg)[0](XV)),
                external=C(fe(XV)),
                pooled=C(
                    lin(
                        np.r_[X[a], XE],
                        np.r_[t[a], T],
                        np.r_[e[a], V],
                        np.r_[s, np.full(2500, "x")],
                        np.r_[I[a], IE],
                        rg,
                    )[0](XV)
                ),
                update=C(uf(XV, fe(XV))),
            )
        )
    return o


if __name__ == "__main__":
    m = sys.argv[1]
    Z = {g: z for g, z in problems().items() if z[7] < 10 or z[7] == 20}
    if m == "small":
        O = scores()
        d = pd.DataFrame(
            sum(
                Parallel(JOBS)(
                    delayed(small)(g, z, O[g], k) for g, z in Z.items() for k in range(int(sys.argv[2]))
                ),
                [],
            )
        )
        d.to_csv(T + "breaking_small.csv", index=False, float_format="%.6f")
        d["worse_than_points"] = d.own < d.points
        d["chance"] = d.own < 0.55
        d["q10"] = d.own
        print(
            d.groupby(["test", "n"], sort=False)
            .agg(
                {
                    **{
                        c: "mean"
                        for c in (
                            "events",
                            "points",
                            "predict",
                            "own0",
                            "own",
                            "big",
                            "worse_than_points",
                            "chance",
                        )
                    },
                    "q10": lambda x: x.quantile(0.1),
                }
            )
            .round(3)
            .to_string()
        )
    if m == "shift":
        O = simset()
        d = pd.DataFrame(
            sum(
                Parallel(JOBS)(
                    delayed(shift)(O, g, r, k)
                    for g in ("Rotterdam", "METABRIC")
                    for r in RHO
                    for k in range(int(sys.argv[2]))
                ),
                [],
            )
        )
        d.to_csv(T + "breaking_shift.csv", index=False, float_format="%.6f")
        print(d.groupby(["n", "rho"]).mean(numeric_only=True).drop(columns="seed").round(3).to_string())
    if m == "theory":
        rg = np.random.default_rng(1)
        o = []
        for g, (D, E, X, XE, P, H, S, cid) in Z.items():
            t, e = cut(D.time.values, D.event.values, H)
            Te, Ve = cut(E.time.values, E.event.values, H)
            s = np.full(len(D), "o")
            se = E.coh.values.astype(str)
            k = X.std(0) > 1e-9
            X, XE = X[:, k], XE[:, k]
            p = k.sum()
            full = lambda x, t, e, s: cox(x, t, e, s, np.full(p, 1e-3))
            fb = full(X, t, e, s)
            eb = full(XE, Te, Ve, se)
            d = int(e.sum())
            v = np.var(X @ fb)
            B = []
            for _ in range(100):
                i = rg.integers(len(D), size=len(D))
                q = full(X[i], t[i], e[i], s[i])
                B.append(((X @ (q - fb)).var(), np.corrcoef(X @ q, X @ eb)[0, 1]))
            noise = np.mean([x[0] for x in B])
            V = max(v - noise, 1e-6)
            a = np.corrcoef(X @ fb, X @ eb)[0, 1]
            rel = np.sqrt(V / v)
            rho = min(a / rel, 0.999)
            r2 = rho**2
            pe = noise * d
            cm = ceiling(X, fb * rel, t, e, H, rg)
            ds = (r2 * pe - 1) / (V * (1 - r2))
            pi = km(t, e, H - 1)
            o.append(
                dict(
                    test=g,
                    p=p,
                    events=d,
                    V=V,
                    noise_per_event=pe,
                    agreement=rho,
                    agree_raw=a,
                    agree_lo=np.quantile([x[1] for x in B], 0.025),
                    agree_hi=np.quantile([x[1] for x in B], 0.975),
                    risk=pi,
                    breakeven_events=ds,
                    breakeven_patients=ds / (d / len(D)),
                    C_max=cm,
                    C_full=cs(t, e, s, X @ fb),
                    C_ext=cs(t, e, s, X @ eb),
                )
            )
        o = pd.DataFrame(o)
        o.to_csv(T + "breaking_theory.csv", index=False, float_format="%.6f")
        print(o.round(3).T.to_string())
    if m == "time":
        o = []
        for g, (D, E, X, XE, P, H, S, cid) in Z.items():
            t, e = D.time.values.astype(float), D.event.values.astype(int)
            F = (
                pd.DataFrame(
                    dict(
                        age10=D.age / 10,
                        node=D.node if "node" in D else (D.nodes > 0) * 1,
                        big=(D.sg != "<=20") * 1,
                        grade3=D.grade3,
                        er=D.er,
                    )
                )
                .astype(float)
                .values
            )
            fe = lin(
                XE,
                *cut(E.time.values, E.event.values, H),
                E.coh.values.astype(str),
                E.id.values,
                np.random.default_rng(3),
            )[0](X)
            for a, b in ((0, 2), (2, 5), (5, 10)):
                i = t > a * YR
                tt, ee = cut(t[i], e[i], b * YR)
                if ee.sum() < 30:
                    continue
                q = cox(F[i], tt, ee, np.full(i.sum(), "o"), np.full(5, 1e-3))
                o.append(
                    dict(
                        test=g,
                        period=f"{a}-{b}",
                        at_risk=int(i.sum()),
                        events=int(ee.sum()),
                        external=cs(tt, ee, np.full(i.sum(), "o"), fe[i]),
                        **dict(zip(("age10", "node", "size", "grade3", "er"), np.exp(q))),
                    )
                )
        o = pd.DataFrame(o)
        o.to_csv(T + "breaking_time.csv", index=False, float_format="%.6f")
        print(o.round(3).to_string())
    if (
        m == "level"
    ):  # 36 models of Study 4 (12 types, 3 cohorts): number of own patients at which the shift makes the mean risk more exact. predicted: 2/pi x risk x (1 - risk) / error^2
        e = pd.read_csv(PUBLISHED + "5_risk_level/risk_level_error.csv")
        e = e[(e.method == "shift") & ~e.model.str.startswith("Blend")]
        q = pd.read_csv(PUBLISHED + "5_risk_level/true_correction.csv").groupby("cohort")["observed"].first()
        o = []
        for (c, mo), g in e.groupby(["cohort", "model"], sort=False):
            g = g.sort_values("n")
            b = abs(g.bias_before.mean())
            h = g[g.error_after < g.error_before].n
            p = 2 / np.pi * q[c] * (1 - q[c]) / b**2
            N = sorted(g.n.unique())
            f = [x for x in N if x >= p]
            o.append(
                dict(
                    cohort=c,
                    model=mo,
                    error=b,
                    predicted=p,
                    predicted_size=f[0] if f else 0,
                    observed_size=h.min() if len(h) else 0,
                    steps=(N + [0]).index(h.min() if len(h) else 0) - (N + [0]).index(f[0] if f else 0),
                )
            )
        o = pd.DataFrame(o)
        o.to_csv(T + "breaking_level.csv", index=False, float_format="%.6f")
        print(o.steps.value_counts(), o.groupby("cohort").steps.value_counts())
