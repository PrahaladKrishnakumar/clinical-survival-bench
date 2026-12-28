"""Exploratory, after the result of main test 2: is the outcome (death) or the cohort the reason? Same design, death within 5 years, other test cohorts; and the effects of the factors"""

from common import *

H = 5 * YR
S, _ = scanb()
D = pd.concat([deaths(), S[F5 + ["time", "event", "coh", "id"]]]).reset_index(drop=True)
X = x5(D)
T0, E0 = cut(D.time.values.astype(float), D.event.values, H)
CO = D.coh.values.astype(str)
ID = D.id.values.astype(str)
CS = ["Rotterdam", "METABRIC", "SCANB"]


def one(d, src, k, sizes=(100, 400)):
    rg = np.random.default_rng([31, CS.index(d), k])
    te = np.where(CO == d)[0]
    ex = np.where(np.isin(CO, src))[0]
    f = folds(ID[te], E0[te], 5, rg)
    v = te[f == 0]
    tr = rg.permutation(te[f != 0])
    C = lambda p: cs(T0[v], E0[v], CO[v], p)
    F = lambda a: C(fitcox(X[a], T0[a], E0[a], CO[a], ID[a], X[v], rg))
    x = F(ex)
    return [
        dict(
            test=d,
            external="+".join(src),
            seed=k,
            n=m,
            own=F(tr[:m]),
            combined=F(np.r_[tr[:m], ex]),
            external_only=x,
        )
        for m in sizes
    ]


if __name__ == "__main__":
    J = [(d, [c for c in CS if c != d]) for d in CS] + [
        ("Rotterdam", ["METABRIC"]),
        ("METABRIC", ["Rotterdam"]),
        ("SCANB", ["METABRIC"]),
        ("SCANB", ["Rotterdam"]),
    ]
    R = pd.DataFrame(sum(Parallel(JOBS)(delayed(one)(d, s, k) for d, s in J for k in range(30)), []))
    R["gain"] = R.combined - R.own
    R.to_csv(T + "why_scanb_draws.csv", index=False, float_format="%.5f")
    g = R.groupby(["test", "external", "n"])
    print(g[["own", "external_only", "combined", "gain"]].mean().join(g.gain.std().rename("sd")).round(3))
    nm = ["age/10", "age s1", "age s2", "node", "20-50", ">50", "grade3", "ER"]
    o = {}
    for c in CS:
        a = CO == c
        Z = np.c_[D.age.values[a].astype(float) / 10, X[a][:, 3:]]
        b = cox(Z - Z.mean(0), T0[a], E0[a], CO[a], np.full(6, 1e-3))
        o[c] = np.exp(b)
        print(
            c,
            a.sum(),
            int(E0[a].sum()),
            "C of age alone",
            round(cs(T0[a], E0[a], CO[a], Z[:, 0]), 3),
            "under 60 years: share of the deaths",
            round((D.age.values[a][E0[a] == 1] < 60).mean(), 2),
        )
    q = pd.DataFrame(o, index=["age, 10 years", "node", "size 20-50", "size >50", "grade 3", "ER"])
    q.to_csv(T + "death_hazard_ratios.csv", float_format="%.4f")
    print(q.round(2))
