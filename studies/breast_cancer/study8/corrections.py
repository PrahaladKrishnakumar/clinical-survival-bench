"""Can a correction by model fitting balance and stabilise the models? (exploratory, after all results were known)
main B: balance (external patients weighted so that their factors look like the own patients), own_effects (one joint Cox model; each factor has a common effect and a penalized own deviation), against own, external, pooled, update.
trees B: XGBoost of the own patients: as in the study, with smaller limits for a leaf, and started from the external model.   time: one effect for all years against separate effects for each period."""

from predict_v2 import *
from sklearn.linear_model import LogisticRegression


def wcox(X, t, e, s, w, pen, it=40):
    """ridge Cox with one weight for each patient"""
    G = []
    for g in np.unique(s):
        i = np.where(s == g)[0]
        i = i[np.lexsort((1 - e[i], -t[i]))]
        tt, ee, q = t[i], e[i], w[i]
        if (ee * q).sum() == 0:
            continue
        last = np.searchsorted(-tt, -tt, side="right") - 1
        ev = np.where(ee == 1)[0]
        G.append((X[i], q * ee, np.bincount(last[ev], weights=q[ev], minlength=len(i)), q))
    b = np.zeros(X.shape[1])

    def ll(b):
        return -0.5 * (pen * b * b).sum() + sum(
            (d * (r := Z @ b)).sum()
            - (c * (np.log(np.cumsum(q * np.exp(r - r.max())) + 1e-300) + r.max())).sum()
            for Z, d, c, q in G
        )

    cur = ll(b)
    for _ in range(it):
        g = -pen * b
        H = np.diag(pen + 1e-8)
        for Z, d, c, q in G:
            r = Z @ b
            v = q * np.exp(r - r.max())
            S = np.cumsum(v) + 1e-300
            a = np.cumsum((c / S)[::-1])[::-1]
            u = np.where(c > 0)[0]
            M = np.cumsum(Z * v[:, None], 0)[u] / S[u, None]
            g = g + Z.T @ (d - v * a)
            H = H + (Z * (v * a)[:, None]).T @ Z - (M * c[u, None]).T @ M
        d = np.linalg.solve(H, g)
        k = 1.0
        while k > 1e-4:
            new = ll(b + k * d)
            if new >= cur - 1e-10:
                break
            k /= 2
        b = b + k * d
        if abs(new - cur) < 1e-7 * max(1, abs(cur)):
            break
        cur = new
    return b


def density(A, Q):
    """weight of external patients: odds to be an own patient, limited at the 99% point, mean 1"""
    m = LogisticRegression(C=1.0, max_iter=2000).fit(
        np.r_[A, Q],
        np.r_[np.ones(len(A)), np.zeros(len(Q))],
        sample_weight=np.r_[np.full(len(A), len(Q) / len(A)), np.ones(len(Q))],
    )
    w = np.exp(m.decision_function(Q))
    w = np.minimum(w, np.quantile(w, 0.99))
    return w / w.mean()


def job(g, z, k, pe, sizes=(100, 400)):
    D, E, X, XE, P, H, S, cid = z
    rg = np.random.default_rng([111, cid, k])
    t, e = cut(D.time.values, D.event.values, H)
    T_, V = cut(E.time.values, E.event.values, H)
    ec = E.coh.values.astype(str)
    I = D.id.values
    f = folds(I, e, 5, rg)
    v = np.where(f == 0)[0]
    tr = rg.permutation(np.where(f != 0)[0])
    C = lambda q: cs(t[v], e[v], np.full(len(v), "o"), q)
    m, sd = XE.mean(0), XE.std(0)
    sd = np.where(sd < 1e-9, 1, sd)
    A, Q = (X - m) / sd, (XE - m) / sd
    p = A.shape[1]
    pv = np.full(p, float(pe))
    be = cox(Q, T_, V, ec, pv)
    ext = A @ be
    o = []
    for n in sizes:
        a = tr[:n]
        if e[a].sum() < 2:
            continue
        w = density(A[a], Q)
        bw = wcox(Q, T_, V, ec, w, pv)
        j = lambda i, wq, pen, Z=None: 0

        def own_eff(i, l):
            B = np.r_[np.c_[A[i], A[i]], np.c_[Q, 0 * Q]]
            b = cox(
                B,
                np.r_[t[i], T_],
                np.r_[e[i], V],
                np.r_[np.full(len(i), "own"), ec],
                np.r_[pv, np.full(p, l)],
            )
            return b[:p] + b[p:]

        sc = np.zeros(len(LU))
        for _ in range(2):
            fo = folds(I[a], e[a], 5, rg)
            for q, l in enumerate(LU):
                r = np.zeros(len(a))
                for h in range(5):
                    r[fo == h] = A[a[fo == h]] @ own_eff(a[fo != h], l)
                sc[q] += plik(t[a], e[a], r)
        l = LU[len(LU) - 1 - np.argmax(np.round(sc[::-1], 8))]
        bo = own_eff(a, l)
        tt, ee, ss = np.r_[t[a], T_], np.r_[e[a], V], np.r_[np.full(n, "own"), ec]
        bp = cox(np.r_[A[a], Q], tt, ee, ss, pv)
        bb = wcox(np.r_[A[a], Q], tt, ee, ss, np.r_[np.ones(n), w], pv)
        u, _ = update(X[a], t[a], e[a], I[a], ext[a], (m, sd), rg, 2)
        uw, _ = update(X[a], t[a], e[a], I[a], (A @ bw)[a], (m, sd), rg, 2)
        o.append(
            dict(
                test=g,
                n=n,
                seed=k,
                events=int(e[a].sum()),
                ess=w.sum() ** 2 / (w * w).sum() / len(w),
                lam=l,
                own=C(lin(X[a], t[a], e[a], np.full(n, "o"), I[a], rg)[0](X[v])),
                external=C(ext[v]),
                pooled=C(A[v] @ bp),
                update=C(u(X[v], ext[v])),
                external_balanced=C(A[v] @ bw),
                pooled_balanced=C(A[v] @ bb),
                own_effects=C(A[v] @ bo),
                update_balanced=C(uw(X[v], (A @ bw)[v])),
            )
        )
    return o


def tree(g, z, k):
    from xgboost import XGBClassifier

    D, E, X, XE, P, H, S, cid = z
    rg = np.random.default_rng([112, cid, k])
    t, e = cut(D.time.values, D.event.values, H)
    f = folds(D.id.values, e, 5, rg)
    v = np.where(f == 0)[0]
    tr = rg.permutation(np.where(f != 0)[0])
    C = lambda q: cs(t[v], e[v], np.full(len(v), "o"), q)
    y, w = ipcw(D.time.values.astype(float), D.event.values.astype(int), H)
    ext = lin(XE, *cut(E.time.values, E.event.values, H), E.coh.values.astype(str), E.id.values, rg, False)[
        0
    ](X)
    o = []
    for n in (100, 400):
        a = tr[:n]
        a = a[w[a] > 0]
        r = dict(test=g, n=n, seed=k, external=C(ext[v]))
        if y[a].sum() < 2:
            continue
        q = logit(sig(ext))
        b0 = ext + shift(sig(ext[a]), y[a], w[a])
        for name, mc, mg in (
            ("as_study", 5, 0),
            ("small_leaf", 0.5, 0),
            ("from_external", 5, 1),
            ("from_external_small", 0.5, 1),
        ):
            M = XGBClassifier(
                max_depth=2,
                n_estimators=60,
                learning_rate=0.05,
                subsample=0.8,
                min_child_weight=mc,
                n_jobs=1,
                random_state=0,
            ).fit(X[a], y[a], sample_weight=w[a], base_margin=b0[a] if mg else None)
            s = M.predict(X[v], output_margin=True, base_margin=b0[v] if mg else None)
            r[name] = C(s)
            r["flat_" + name] = float(np.ptp(s) < 1e-6)
        o.append(r)
    return o


def periods(g, z, B=400):
    """10 years (SCAN-B 5): one Cox model against one Cox model for each period; score: sum of the cumulative hazards of the periods"""
    D, E, X, XE, P, _, S, cid = z
    H = (5 if cid == 20 else 10) * YR
    W_ = [(0, 2), (2, 5), (5, 10)][: 2 if cid == 20 else 3]
    rg = np.random.default_rng([113, cid])
    td, ed = D.time.values.astype(float), D.event.values.astype(int)
    te, ee = E.time.values.astype(float), E.event.values.astype(int)
    so = np.full(len(D), "o")
    ec = E.coh.values.astype(str)
    R = {}

    def model(x, t, e, s, Z):
        m, sd = x.mean(0), x.std(0)
        sd = np.where(sd < 1e-9, 1, sd)
        x, Z = (x - m) / sd, (Z - m) / sd
        one = cox(x, *cut(t, e, H), s, np.full(x.shape[1], 10.0))
        b1 = cox(x, *cut(t, e, 2 * YR), s, np.full(x.shape[1], 10.0))
        L = []
        tot = 0
        for a, b in W_:
            i = t > a * YR
            tt, q = cut(t[i], e[i], b * YR)
            c = cox(x[i], tt, q, s[i], np.full(x.shape[1], 10.0))
            h = np.mean(
                [
                    basehaz(x[i][s[i] == u] @ c, tt[s[i] == u], q[s[i] == u])
                    for u in np.unique(s[i])
                    if q[s[i] == u].sum() > 0
                ]
            )
            L.append(Z @ c)
            tot = tot + h * np.exp(Z @ c)
        return [Z @ one] + L + [tot]

    R["external"] = model(XE, te, ee, ec, X)
    f = folds(D.id.values, ed, 5, rg)
    own = [np.zeros(len(D)) for _ in range(len(W_) + 2)]
    for k in range(5):
        for q, r in zip(own, model(X[f != k], td[f != k], ed[f != k], so[f != k], X[f == k])):
            q[f == k] = r
    R["own"] = own
    o = []
    for src, q in R.items():
        for j, (a, b) in enumerate(W_ + [(0, int(H / YR))]):
            tt, ev = cut(td, ed, b * YR)
            i = np.where(td > a * YR)[0]
            new = q[-1] if j == len(W_) else q[1 + j]
            c = lambda i, r: cs(tt[i], ev[i], so[i], r[i])
            if ev[i].sum() < 30:
                continue
            d = [c(h, new) - c(h, q[0]) for h in (rg.choice(i, len(i)) for _ in range(B))]
            o.append(
                dict(
                    test=g,
                    train=src,
                    period=f"{a}-{b}",
                    events=int(ev[i].sum()),
                    one=c(i, q[0]),
                    separate=c(i, new),
                    diff=c(i, new) - c(i, q[0]),
                    lo=np.quantile(d, 0.025),
                    hi=np.quantile(d, 0.975),
                )
            )
    yy, ww = ipcw(
        td, ed, H
    )  # last period: also the time-dependent AUC and the Brier score at the limit, because the C-index looks at the order of all events, not at the risk at one time

    def auc(i, r):
        a, b = yy[i] == 1, (yy[i] == 0) & (ww[i] > 0)
        K = (r[i][a][:, None] > r[i][b][None]) + 0.5 * (r[i][a][:, None] == r[i][b][None])
        return (K * ww[i][a][:, None] * ww[i][b][None]).sum() / (ww[i][a].sum() * ww[i][b].sum())

    for src, q in R.items():
        d = [auc(h, q[-1]) - auc(h, q[0]) for h in (rg.choice(len(D), len(D)) for _ in range(200))]
        i = np.arange(len(D))
        o.append(
            dict(
                test=g,
                train=src,
                period=f"AUC at {int(H / YR)}",
                events=int(yy.sum()),
                one=auc(i, q[0]),
                separate=auc(i, q[-1]),
                diff=auc(i, q[-1]) - auc(i, q[0]),
                lo=np.quantile(d, 0.025),
                hi=np.quantile(d, 0.975),
            )
        )
    return o


if __name__ == "__main__":
    m = sys.argv[1]
    Z = {g: z for g, z in problems().items() if z[7] < 10 or z[7] == 20}
    par = Parallel(JOBS)
    sm = lambda d, c: d.groupby(["test", "n"], sort=False)[c].mean().round(3).to_string()
    if m == "main":
        pe = dict(zip(Z, par(delayed(penalty)(z) for z in Z.values())))
        d = pd.DataFrame(
            sum(par(delayed(job)(g, z, k, pe[g]) for g, z in Z.items() for k in range(int(sys.argv[2]))), [])
        )
        d.to_csv(T + "corrections_main.csv", index=False, float_format="%.6f")
        print(pe)
        print(sm(d, list(d.columns[3:])))
    if m == "trees":
        d = pd.DataFrame(
            sum(par(delayed(tree)(g, z, k) for g, z in Z.items() for k in range(int(sys.argv[2]))), [])
        )
        d.to_csv(T + "corrections_trees.csv", index=False, float_format="%.6f")
        print(sm(d, list(d.columns[3:])))
    if m == "time":
        d = pd.DataFrame(sum(par(delayed(periods)(g, z) for g, z in Z.items()), []))
        d.to_csv(T + "corrections_time.csv", index=False, float_format="%.6f")
        print(d.round(3).to_string())
