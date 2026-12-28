"""Studies 1 to 3 again: uncertainty of the training. Part 1: full bootstrap, Cox model. Part 2: ten splits, 12 models (stored predictions). Part 3: 200 draws of 100 own patients"""

from common import *

A = three()
H = 3 * YR
X = x6(A)
T0, E0 = A.time.values, A.event.values
TT, EE = cut(T0, E0, H)
CO = A.dataset.values
ID = A.id.values
DS = ["Rotterdam", "GBSG2", "METABRIC"]
IX = {d: np.where(CO == d)[0] for d in DS}
MOD = "L1 ElasticNet Ridge ExtraTrees XGBoost CatBoost LightGBM SVM NeuralNet TabICL Cox Forest".split()


def fp(tr, te):
    return fitcox(X[tr], TT[tr], EE[tr], CO[tr], None, X[te], None, tune=False)


def c(te, p):
    return cs(TT[te], EE[te], CO[te], p)


def rep(b, sizes=(100, 200, 400, 800, 1400)):
    """all cohorts are drawn again; then Studies 1, 2 and 3 with the Cox model (five folds)"""
    rg = np.random.default_rng([21, b])
    J = {d: (rg.choice(i, len(i)) if b >= 0 else i) for d, i in IX.items()}
    o = []
    for d in DS:
        te = J[d]
        ot = [x for x in DS if x != d]
        both = np.concatenate([J[x] for x in ot])
        cb = c(te, fp(both, te))
        o += [(b, "1", d, x, cb - c(te, fp(J[x], te))) for x in ot]
        f = folds(ID[te], EE[te], 5, rg)
        r = {}
        for k in range(5):
            v = te[f == k]
            tr = rg.permutation(te[f != k])
            o80 = np.concatenate([rg.permutation(J[x])[: int(0.8 * len(J[x]))] for x in ot])
            r.setdefault("2", []).append(c(v, fp(np.r_[tr, o80], v)) - c(v, fp(tr, v)))
            for m in sizes:
                if m <= len(tr):
                    r.setdefault(m, []).append(c(v, fp(np.r_[tr[:m], both], v)) - c(v, fp(tr[:m], v)))
        o += [(b, "2" if k == "2" else "3", d, k, np.mean(v)) for k, v in r.items()]
    return o


def draws(d, k):
    rg = np.random.default_rng([22, DS.index(d), k])
    f = folds(ID[IX[d]], EE[IX[d]], 5, rg)
    v = IX[d][f == 0]
    tr = rg.permutation(IX[d][f != 0])[:100]
    both = np.concatenate([IX[x] for x in DS if x != d])
    return d, k, int(EE[tr].sum()), c(v, fp(tr, v)), c(v, fp(np.r_[tr, both], v))


def split12():
    L = pd.read_csv(C4 + "/tables/predictions.csv.gz")
    L["blend"] = L[MOD].mean(axis=1)
    o = []
    for (g, d, s), q in L.groupby(["group", "test", "split"]):
        C = {a: {m: c(z.row.values, z[m].values) for m in MOD + ["blend"]} for a, z in q.groupby("train")}
        for a in C:
            o += [(int(g.split("=")[1].replace(",", "")), d, s, a, m, v) for m, v in C[a].items()]
    return pd.DataFrame(o, columns="n test split arm model C".split())


if __name__ == "__main__":
    pd.DataFrame(
        Parallel(JOBS)(delayed(draws)(d, k) for d in DS for k in range(200)),
        columns="test draw events own combined".split(),
    ).to_csv(T + "draws_of_100_own_patients.csv", index=False, float_format="%.5f")
    split12().to_csv(T + "learning_curve_each_split.csv.gz", index=False, float_format="%.6f")
    print("parts 2 and 3", flush=True)
    cl = "boot study test compared diff".split()
    pd.DataFrame(sum(Parallel(JOBS)(delayed(rep)(b) for b in range(400)), []), columns=cl).to_pickle(
        W + "/unc_boot.pkl"
    )
    print("done")
