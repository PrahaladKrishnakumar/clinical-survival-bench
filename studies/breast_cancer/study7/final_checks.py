"""Checks after the last review (made after all results were known): one cohort removed each time, interval from the three cohorts only,
one Holm correction for all 13 main tests, own and combined data for each model at 100 own patients. Uses the stored repeats of small_cohorts.py"""

from common import *
from scipy.stats import t, norm

N = pd.read_csv(T + "new_tests.csv")
rows = []


def add(check, what, d, lo, hi):
    rows.append(dict(check=check, what=what, diff=d, lo=lo, hi=hi, p=np.nan, p_holm=np.nan))


# seven small cohorts, one removed each time
s = N[
    (N.test == "small cohorts") & (N.what == "C-index: combined minus own") & N["where"].str.startswith("GSE")
].set_index("where")
Q = pickle.load(open(W + "/small_boot.pkl", "rb"))
U = pd.DataFrame([dict(g=q["g"], k=q["seed"], d=q["C"]["combined"] - q["C"]["own"]) for q in Q]).pivot(
    index="k", columns="g", values="d"
)[s.index]
for x in s.index:
    g = [i for i in s.index if i != x]
    w = s.events[g] / s.events[g].sum()
    d = (s["diff"][g] * w).sum()
    se = (U[g] * w).sum(axis=1).std()
    add("small cohorts, one removed", x, d, d - 1.96 * se, d + 1.96 * se)
# 100 own patients: the three cohorts as three observations, t distribution with 2 degrees of freedom
u = pd.read_csv(T + "training_uncertainty.csv")
u = u[
    (u.study.astype(str) == "3")
    & (u.n.astype(str) == "100")
    & u.test.isin(["Rotterdam", "GBSG2", "METABRIC"])
]
for m, me in (("mean of 12", "ten splits"), ("Cox", "full bootstrap")):
    v = u[(u.models == m) & (u.method == me)]["diff"]
    assert len(v) == 3
    h = t.ppf(0.975, 2) * v.std() / 3**0.5
    add("three cohorts as three observations", m, v.mean(), v.mean() - h, v.mean() + h)
# one Holm correction for the 13 main tests
h = pd.read_csv(T + "holm.csv")
h = h[h.group == "Main tests"]
P = dict(zip(h.comparison, h.p))
for k, a, b, c in (
    ("small", "small cohorts", "C-index: combined minus own", "Mean, weighted by events"),
    ("modern", "modern cohort", "C: combined minus own", "100"),
    ("level", "risk level, modern cohort", "Brier: shift", "100"),
    ("genes", "genes", "removed: GSE19615", "Mean, weighted by events"),
):
    P[k] = N[(N.test == a) & (N.what == b) & (N["where"].astype(str) == c)].p.item()
assert len(P) == 13
m = 0
for i, k in enumerate(sorted(P, key=P.get)):
    m = max(m, (13 - i) * P[k])
    rows.append(dict(check="one Holm correction", what=k, p=P[k], p_holm=min(m, 1)))
pd.DataFrame(rows).to_csv(T + "final_checks.csv", index=False, float_format="%.6f")
# each model at 100 own patients
L = pd.read_csv(PUBLISHED + "4_learning_curve/scores.csv")
L = L[(L.group == "n = 100") & L.test.isin(["Rotterdam", "GBSG2", "METABRIC"])]
assert (L.groupby(["model", "train"]).size() == 3).all()
L.pivot_table(index="model", columns="train", values="c_index", aggfunc="mean").sort_values(
    "own", ascending=False
).to_csv(T + "models_at_100.csv", float_format="%.5f")
