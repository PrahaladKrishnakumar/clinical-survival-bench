"""Study 3, 100 own patients: Brier score (12 models and blend) and the gain in groups of patients. Uses the stored predictions of the learning curve."""

from base import *

P = pd.read_csv(C4 + "/tables/predictions.csv.gz")
A = three()
H = 3 * YR
P = P[P.group == "n = 100"]
C3 = ["Rotterdam", "GBSG2", "METABRIC"]
M = [c for c in P if c not in ("group", "test", "train", "split", "row")]
Y = np.zeros((len(A), 2))
te, ee = cut(A.time.values, A.event.values, H)
for g in C3:
    i = np.where(A.coh == g)[0]
    Y[i] = np.c_[ipcw(A.time.values[i], A.event.values[i], H)]
G = {
    "All patients": np.ones(len(A), bool),
    "Younger than 50 years": A.age < 50,
    "50 to 69 years": (A.age >= 50) & (A.age < 70),
    "70 years or older": A.age >= 70,
    "ER-positive": A.er == 1,
    "ER-negative": A.er == 0,
    "Negative nodes": A.node == 0,
    "Positive nodes": A.node == 1,
}
o = []
for (g, tr, sp), q in P.groupby(["test", "train", "split"]):
    r = q.row.values
    assert (A.coh.values[r] == g).all()
    Z = q[M].values
    Z = np.c_[Z, Z.mean(1)]
    for k, mk in G.items():
        s = np.asarray(mk)[r]
        if s.sum() < 30:
            continue
        c = np.zeros((Z.shape[1], 2))
        for m in range(Z.shape[1]):
            c[m] = pairs(te[r][s], ee[r][s], Z[s, m])
        w = Y[r][s][:, 1]
        b = (w[:, None] * (Y[r][s][:, :1] - Z[s]) ** 2).sum(0) / w.sum()
        o += [
            dict(
                test=g,
                train=tr,
                split=sp,
                group=k,
                what=n,
                C=c[ix, 0].mean() / c[0, 1],
                B=b[ix].mean(),
                ev=int((ee[r][s]).sum()),
            )
            for n, ix in (("mean of 12", slice(0, 12)), ("blend", slice(12, 13)))
        ]
o = pd.DataFrame(o)
U = o.pivot_table(index=["what", "group", "test", "split"], columns="train", values=["C", "B"])
rows = []
for w in ("mean of 12", "blend"):
    for k in G:
        for sc in "CB":
            for minus in ("own", "others only"):
                d = (U[sc]["combined"] - U[sc][minus]).loc[w, k].unstack("test")
                m = d.mean(1)
                se = np.sqrt((0.1 + 0.25) * m.var(ddof=1))
                x = U[sc].loc[w, k].groupby("test").mean().mean()
                rows.append(
                    dict(
                        what=w,
                        group=k,
                        score=sc,
                        minus=minus,
                        cohorts=d.shape[1],
                        own=x["own"],
                        others=x["others only"],
                        combined=x["combined"],
                        diff=m.mean(),
                        lo=m.mean() - 2.262157 * se,
                        hi=m.mean() + 2.262157 * se,
                        **{c: d[c].mean() if c in d else np.nan for c in C3},
                    )
                )
r = pd.DataFrame(rows)
r.to_csv(T + "subgroups.csv", index=False, float_format="%.6f")
if __name__ == "__main__":
    print(r[r.minus == "own"].drop(columns="minus").round(4).to_string())
