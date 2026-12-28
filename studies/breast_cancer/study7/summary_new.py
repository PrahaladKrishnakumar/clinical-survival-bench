"""Tables of the four new main tests. Main estimate: all patients; interval: full bootstrap (standard error of the repeats)"""

from common import *
from scipy.stats import norm
import small_cohorts as S

rows = []


def add(test, what, where, v, b, **k):
    o = out(v, np.std(b, ddof=1))
    rows.append(
        dict(
            test=test,
            what=what,
            where=where,
            **o,
            p=2 * norm.sf(abs(o["z"])),
            repeats=len(b),
            boot_mean=np.mean(b),
            **k,
        )
    )


def done(f):
    return os.path.exists(W + "/" + f)


PAIRS = (("combined", "own"), ("external", "own"), ("combined", "external"))
BP = PAIRS + (("external, shifted", "external"), ("external, shifted", "own"))
if done("small_boot.pkl"):
    R = pickle.load(open(W + "/small_points.pkl", "rb"))
    Q = pickle.load(open(W + "/small_boot.pkl", "rb"))
    w = pd.Series({g: int(((d.time <= S.H) & (d.event == 1)).sum()) for g, d in S.D.items()})
    wm = lambda s: (s * w / w.sum()).sum()

    def point(m):
        C, B = {}, {}
        for g in GEO:
            q = [r for r in R if r["g"] == g and r["model"] == m]
            K = {a: 0.0 for a in q[0]["P"]}
            M = 0.0
            for r in q:
                _, o = S.parts(r)
                M += o["own"][1].sum()
                for a in K:
                    K[a] += o[a][0].sum()
            C[g] = {a: K[a] / M for a in K}
            B[g] = pd.DataFrame([S.brier(r) for r in q]).mean().to_dict()
        return pd.DataFrame(C).T, pd.DataFrame(B).T

    pt = {m: point(m) for m in ("Cox", "Ridge", "XGBoost")}
    bC = pd.DataFrame([dict(g=q["g"], seed=q["seed"], **q["C"]) for q in Q]).set_index(["g", "seed"])
    bB = pd.DataFrame([dict(g=q["g"], seed=q["seed"], **q["B"]) for q in Q]).set_index(["g", "seed"])
    for sc, k, bb, pp in (("C-index", 0, bC, PAIRS), ("Brier", 1, bB, BP)):
        X = pt["Cox"][k]
        for a, b in pp:
            u = (bb[a] - bb[b]).unstack(0)[GEO]
            for g in GEO:
                add(
                    "small cohorts",
                    f"{sc}: {a} minus {b}",
                    g,
                    X.loc[g, a] - X.loc[g, b],
                    u[g],
                    events=w[g],
                    patients=len(S.D[g]),
                )
            add(
                "small cohorts",
                f"{sc}: {a} minus {b}",
                "Mean, weighted by events",
                wm(X[a] - X[b]),
                (u * w / w.sum()).sum(axis=1),
                events=w.sum(),
                patients=sum(map(len, S.D.values())),
            )
            for m in ("Ridge", "XGBoost"):
                Y = pt[m][k]
                rows.append(
                    dict(
                        test="small cohorts",
                        what=f"{sc}: {a} minus {b}",
                        where=f"Mean, {m}",
                        diff=wm(Y[a] - Y[b]),
                    )
                )
    X = pt["Cox"][0].assign(events=w, patients={g: len(d) for g, d in S.D.items()})
    X["observed"] = {g: km(d.time.values, d.event.values, S.H) for g, d in S.D.items()}
    for a in ("own", "external", "combined", "external, shifted"):
        X["risk " + a] = {
            g: np.mean([r["P"][a].mean() for r in R if r["g"] == g and r["model"] == "Cox"]) for g in GEO
        }
        X["brier " + a] = pt["Cox"][1][a]
    X.to_csv(T + "small_cohorts_scores.csv", float_format="%.5f")
if done("modern_boot.pkl"):
    P, Bm = pd.read_pickle(W + "/modern_points.pkl"), pd.read_pickle(W + "/modern_boot.pkl")
    P.groupby(["n", "arm"]).agg(
        C=("C", "mean"),
        brier=("brier", "mean"),
        events=("events", "median"),
        lo=("events", "min"),
        hi=("events", "max"),
        draws=("C", "size"),
    ).to_csv(T + "modern_cohort_scores.csv", float_format="%.5f")
    f = lambda D, sc: D.pivot_table(index=["seed", "n"], columns="arm", values=sc)
    for sc in ("C", "brier"):
        p, b = f(P, sc), f(Bm, sc)
        for n in (100, 200, 400, 800, 1400):
            pe, be = p.xs(0, level="n").external, b.xs(0, level="n").external
            pn, bn = (
                p.xs(n, level="n").dropna(how="all", axis=1),
                b.xs(n, level="n").dropna(how="all", axis=1),
            )
            for l, v, q in (
                ("combined minus own", pn.combined - pn.own, bn.combined - bn.own),
                ("external minus own", pe - pn.own, be - bn.own),
                ("combined minus external", pn.combined - pe, bn.combined - be),
            ):
                add(
                    "modern cohort",
                    f"{sc}: {l}",
                    str(n),
                    v.mean(),
                    q.dropna(),
                    share=(v > 0).mean() if sc == "C" else (v < 0).mean(),
                    sd_draw=v.std(),
                )
if done("level_boot.pkl"):
    P, Bm = pd.read_pickle(W + "/level_points.pkl"), pd.read_pickle(W + "/level_boot.pkl")
    print(P.groupby("n")[["pred", "obs"]].first())
    for (n, m), q in P.groupby(["n", "method"]):
        b = Bm[(Bm.n == n) & (Bm.method == m)].groupby("seed")[["dB", "err", "err0"]].mean()
        add(
            "risk level, modern cohort",
            f"Brier: {m}",
            str(n),
            q.dB.mean(),
            b.dB,
            share=(q.dB < 0).mean(),
            err0=q.err0.mean(),
            err=q.err.mean(),
            pred=q.pred.iloc[0],
            obs=q.obs.iloc[0],
        )
if done("genes_points.pkl"):
    P = pd.DataFrame(pickle.load(open(W + "/genes_points.pkl", "rb")))
    P["diff"] = P.C1 - P.C0
    P.drop(columns=["te", "c0", "c1", "boot"]).to_csv(
        T + "genes_stable_points.csv", index=False, float_format="%.5f"
    )
    for d in ("GSE19615", "none"):
        fn = f"genes_boot_{d}.pkl"
        if not done(fn):
            continue
        Q = pd.DataFrame(pickle.load(open(W + "/" + fn, "rb")))
        Q["diff"] = Q.C1 - Q.C0
        p = P[(P["drop"] == d) & (P.ref == "group")].set_index("test")
        b = Q.pivot(index="boot", columns="test", values="diff")[p.index]
        for g in p.index:
            add(
                "genes",
                f"removed: {d}",
                g,
                p.loc[g, "diff"],
                b[g],
                events=p.loc[g, "events"],
                lam=p.loc[g, "lam"],
            )
        add(
            "genes",
            f"removed: {d}",
            "Mean, weighted by events",
            np.average(p["diff"], weights=p.events),
            b.values @ (p.events / p.events.sum()).values,
            events=p.events.sum(),
        )
        print(d, "penalties in the repeats", Q.lam.value_counts(normalize=True).round(2).to_dict())
    for r, q in P[P["drop"] == "GSE19615"].groupby("ref"):
        rows.append(
            dict(
                test="genes, one patient",
                what=r,
                where="Mean, weighted by events",
                diff=np.average(q["diff"], weights=q.events),
                C0=np.average(q.C0, weights=q.events),
                C1=np.average(q.C1, weights=q.events),
                lo=q["diff"].min(),
                hi=q["diff"].max(),
            )
        )
R_ = pd.DataFrame(rows)
R_.to_csv(T + "new_tests.csv", index=False, float_format="%.6f")
if __name__ == "__main__":
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    print(R_.drop(columns=["z"], errors="ignore").round(4).to_string())
