"""Exploratory, after all results: do different measurements explain the gain? (1) Study 3, 100 own patients, Cox model, with and without tumor grade
(full bootstrap, the same patients in both versions). (2) Seven small cohorts without the two cohorts that recorded only distant relapse. Needs small_boot.pkl"""

import sys
from uncertainty import *

DISTANT = ["GSE19615", "GSE22219"]
XG = np.delete(X, 6, 1)
assert (X[:, 6] == A.grade3.values).all()


def fg(Z, tr, te):
    return fitcox(Z[tr], TT[tr], EE[tr], CO[tr], None, Z[te], None, tune=False)


def rep100(b):
    rg = np.random.default_rng([21, b]) if b >= 0 else np.random.default_rng([21, 10**6 - b])
    J = {d: (rg.choice(i, len(i)) if b >= 0 else i) for d, i in IX.items()}
    o = []
    for d in DS:
        te = J[d]
        both = np.concatenate([J[x] for x in DS if x != d])
        f = folds(ID[te], EE[te], 5, rg)
        for k in range(5):
            v = te[f == k]
            tr = rg.permutation(te[f != k])[:100]
            mix = np.r_[tr, both]
            o += [
                (b, d, g, c(v, fg(Z, mix, v)) - c(v, fg(Z, tr, v)), c(v, fg(Z, mix, v)))
                for g, Z in (("with grade", X), ("without grade", XG))
            ]
    return (
        pd.DataFrame(o, columns="boot test version diff combined".split())
        .groupby(["boot", "test", "version"], as_index=False)
        .mean()
    )


if __name__ == "__main__":
    R = pd.concat(Parallel(JOBS)(delayed(rep100)(b) for b in range(-40, 400)))
    M = R.groupby(["boot", "version"])[["diff", "combined"]].mean().unstack()
    M[("diff", "change")] = M["diff"]["without grade"] - M["diff"]["with grade"]
    r = []
    for v in ("with grade", "without grade", "change"):
        s = M[("diff", v)]
        e = s[s.index < 0].mean()
        se = s[s.index >= 0].std()
        r.append(("Study 3, 100 own patients, Cox", v, e, e - 1.96 * se, e + 1.96 * se))
    for d in DS:
        for v in ("with grade", "without grade"):
            s = R[(R.test == d) & (R.version == v)].set_index("boot")["diff"]
            e = s[s.index < 0].mean()
            se = s[s.index >= 0].std()
            r.append((d, v, e, e - 1.96 * se, e + 1.96 * se))
    N = pd.read_csv(T + "new_tests.csv")
    s = N[
        (N.test == "small cohorts")
        & (N.what == "C-index: combined minus own")
        & N["where"].str.startswith("GSE")
    ].set_index("where")
    U = pd.DataFrame(
        [
            dict(g=q["g"], k=q["seed"], d=q["C"]["combined"] - q["C"]["own"])
            for q in pickle.load(open(W + "/small_boot.pkl", "rb"))
        ]
    ).pivot(index="k", columns="g", values="d")[s.index]
    for n, g in (
        ("all seven", list(s.index)),
        ("without the two cohorts with distant relapse only", [x for x in s.index if x not in DISTANT]),
    ):
        w = s.events[g] / s.events[g].sum()
        e = (s["diff"][g] * w).sum()
        se = (U[g] * w).sum(axis=1).std()
        r.append(("Small cohorts", n, e, e - 1.96 * se, e + 1.96 * se))
    D = pd.DataFrame(r, columns="what version diff lo hi".split())
    D.to_csv(T + "measurement_checks.csv", index=False, float_format="%.6f")
    print(D.round(4).to_string())
    print(M["combined"][M.index < 0].mean())
