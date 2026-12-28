"""Study 5 options 1 to 4 over the ten splits; Holm correction; number of own patients at which the gain falls below 0.01"""

from summary_studies import *

A = three()
TT, EE = cut(A.time.values, A.event.values, 3 * YR)
CO = A.dataset.values
PR = C6 + "/pred/"
PD = lambda tag, k: pickle.load(open(f"{PR}{tag}_{k}.pkl", "rb"))


def split_gain(o):
    M = MOD if o != 2 else [m for m in MOD if os.path.exists(f"{PR}opt2_s0_{m}.pkl")]
    a = {1: "opt1", 2: "opt2", 3: "opt3a"}.get(o)
    r = []
    for s in range(10):
        g = []
        for k in M:
            b = PD(f"ref6_s{s}", k)
            ref = pd.Series(b["pred"], index=b["idx"])
            for d in DS:
                v = ref.index[CO[ref.index] == d].values
                if o == 4:
                    p = (
                        sum(
                            pd.Series(q["pred"], index=q["idx"]).reindex(v).values
                            for q in (PD(f"opt4_{c}_to_{d}_s{s}", k) for c in DS)
                        )
                        / 3
                    )
                else:
                    q = PD(f"{a}_s{s}", k)
                    p = pd.Series(q["pred"], index=q["idx"]).reindex(v).values
                assert np.isfinite(p).all()
                g.append(cs(TT[v], EE[v], CO[v], p) - cs(TT[v], EE[v], CO[v], ref[v].values))
        r.append(np.mean(g))
    return r


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    a = np.empty(len(p))
    m = 0
    for i, j in enumerate(o):
        m = max(m, (len(p) - i) * p[j])
        a[j] = min(m, 1)
    return a


pv = lambda d, l, h, z=3.919928: 2 * norm.sf(abs(d) / ((h - l) / z))
opt = [nb(x) for x in Parallel(JOBS)(delayed(split_gain)(o) for o in (1, 2, 3, 4))]
q99 = tdist.ppf(0.995, 9)
OT = pd.DataFrame(
    [
        dict(option=i + 1, **r, lo99=r["diff"] - q99 * r["se"], hi99=r["diff"] + q99 * r["se"])
        for i, r in enumerate(opt)
    ]
)
OT.to_csv(T + "options_ten_splits.csv", index=False, float_format="%.6f")
F = []  # family, comparison, difference, p
Zi = Z.set_index(["study", "n", "test", "models", "method"])
b1 = bd[(bd.h == 3) & (bd.what == "MEAN OF 12 MODELS")]
b1p = [(r.test, r.minus, r.dC, pv(r.dC, r.lo, r.hi)) for r in b1.itertuples()]
p1 = 1 - 0
p1 = max(p for *_, p in [x for x in b1p])
br = R("5_risk_level/brier_change.csv")
br = br[(br.cohort == "Mean of cohorts") & (br.model == "Mean of models")]
r4 = br[(br.n == 100) & (br.method == "shift")].iloc[0]
loo = R("6_more_factors/option5_leave_one_cohort_out.csv")
g = loo[
    (loo.years == 3) & (loo["where"] == "Mean, weighted by events") & loo.comparison.str.startswith("main")
].iloc[0]
nw = pd.read_csv(T + "new_tests.csv")
gw = nw[(nw.test == "genes") & (nw.what == "removed: none") & nw["where"].str.startswith("Mean")].iloc[
    0
]  # p with the chance in the training (stable method, all cohorts)
fbt = pd.read_csv(T + "full_boot.csv").set_index(
    ["score", "what", "own", "models", "test"]
)  # wide intervals of full_boot.py
b1w = [(t_, m, d, fbt.loc[("C", "only " + m, 0, "mean", t_), "p"]) for t_, m, d, p in b1p]
s1 = min(max(p if d > 0 else 1 for t_, m, d, p in b1w if t_ == T_) for T_ in DS)
s1 = min(1, 3 * s1)  # three experiments
F += [
    (
        "Main tests",
        "Study 1: better than both single cohorts (smallest of the three experiments)",
        np.nan,
        s1,
    ),
    (
        "Main tests",
        "Study 2",
        Zi.loc[("2", "80%", "Mean of 3", "mean of 12", "ten splits"), "diff"],
        Zi.loc[("2", "80%", "Mean of 3", "mean of 12", "ten splits"), "p"],
    ),
    (
        "Main tests",
        "Study 3, 100 own patients",
        Zi.loc[("3", 100, "Mean of 3", "mean of 12", "ten splits"), "diff"],
        Zi.loc[("3", 100, "Mean of 3", "mean of 12", "ten splits"), "p"],
    ),
    (
        "Main tests",
        "Study 4, Brier score, 100 own patients",
        r4.difference,
        fbt.loc[("Brier", "shift", 100, "mean", "Mean"), "p"],
    ),
]
F += [("Main tests", f"Study 5, option {i + 1}", r["diff"], r["p"]) for i, r in enumerate(opt)] + [
    ("Main tests", "Study 5, option 5 (genes)", g["diff"], gw.p)
]
F += [("Study 1, C-index at 3 years, mean of 12", f"{a} minus {b}", d, p) for a, b, d, p in b1p]
for h, w, l in ((5, "MEAN OF 12 MODELS", "mean of 12"), (5, "Cox", "Cox"), (3, "Cox", "Cox")):
    F += [
        (f"Study 1, C-index at {h} years, {l}", f"{r.test} minus {r.minus}", r.dC, pv(r.dC, r.lo, r.hi))
        for r in bd[(bd.h == h) & (bd.what == w)].itertuples()
    ]
bb = R("2_benchmark/benchmark_brier_differences.csv")
F += [
    ("Study 1, Brier score at 3 years", f"{r.test} minus {r.minus}", r.dBrier, pv(r.dBrier, r.lo, r.hi))
    for r in bb[bb.h == 3].itertuples()
]
F += [
    (
        "Study 2, each cohort",
        f"{d}",
        Zi.loc[("2", "80%", d, "mean of 12", "ten splits"), "diff"],
        Zi.loc[("2", "80%", d, "mean of 12", "ten splits"), "p"],
    )
    for d in DS
]
q = Z[
    (Z.study == "3")
    & (Z.models == "mean of 12")
    & (Z.method == "ten splits")
    & ~((Z.n == 100) & (Z.test == "Mean of 3"))
]
F += [("Study 3, each cohort and size", f"{r.test}, {r.n}", r.diff, r.p) for r in q.itertuples()]
F += [
    (
        "Study 4, other sizes and corrections",
        f"{r.method}, {r.n}",
        r.difference,
        pv(r.difference, r.low, r.high),
    )
    for r in br.itertuples()
    if not (r.n == 100 and r.method == "shift") and r.n <= 400
]
ge = loo[(loo.years == 3) & loo.comparison.str.startswith("main") & ~loo["where"].str.startswith("Mean")]
F += [
    ("Study 5, genes, each cohort", r["where"], r["diff"], pv(r["diff"], r.lo95, r.hi95))
    for _, r in ge.iterrows()
]
F = pd.DataFrame(F, columns=["group", "comparison", "diff", "p"])
F["p_holm"] = F.groupby("group", sort=False).p.transform(holm)
F.to_csv(T + "holm.csv", index=False, float_format="%.6g")
# crossing of 0.01: each cohort, mean of 12; straight line between sizes on the log scale; uncertainty: 4,000 draws from the ten splits (corrected for overlap)
rg = np.random.default_rng(5)
C = []
for d in DS:
    n = [k for k in (100, 200, 400, 800, 1400) if (k, d) in G.index.droplevel(2)]
    Y = np.column_stack([G.loc[(k, d)]["mean of 12"].sort_index().values for k in n])
    m = Y.mean(0)
    S = np.cov(Y.T) * (1 / 10 + 0.25)

    def cross(y):
        for i in range(len(n)):
            if y[i] < 0.01:
                return (
                    n[0] if i == 0 else np.exp(np.interp(-0.01, [-y[i - 1], -y[i]], np.log([n[i - 1], n[i]])))
                )
        return np.inf

    v = np.array([cross(y) for y in rg.multivariate_normal(m, S, 4000)])
    C.append(
        dict(
            test=d,
            n_at_001=cross(m),
            lo=np.quantile(v, 0.025),
            hi=np.quantile(v, 0.975),
            share_above_largest=np.isinf(v).mean(),
            largest=n[-1],
        )
    )
C = pd.DataFrame(C)
C.to_csv(T + "patients_until_small_gain.csv", index=False, float_format="%.3f")
if __name__ == "__main__":
    print(OT.round(4))
    print(F.round(4).to_string())
    print(C)
