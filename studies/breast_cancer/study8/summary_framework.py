"""Results of framework.py: coverage of the interval of ten splits, false-gain control, Uno's C-index, Brier score, second way to combine"""

from base import *
from scipy.stats import t as T9

OLD = ["Rotterdam", "GBSG2", "METABRIC"]
d = pd.read_csv(T + "framework_coverage.csv")
d["se"] = np.sqrt(d["var"] * (1 / 10 + 1 / 4))
d["naive"] = np.sqrt(d["var"] / 10)
tr = d.groupby("test")["diff"].mean()
o = []


def add(n, x, se, tru, q):
    o.append(
        dict(
            where=n,
            true_gain=tru,
            sd_of_estimate=x.std(),
            mean_se=se.mean(),
            coverage=((x - tru).abs() <= q * se).mean(),
            above_zero=(x - q * se > 0).mean(),
            runs=len(x),
        )
    )


for g in OLD:
    z = d[d.test == g]
    add(g, z["diff"], z.se, tr[g], T9.ppf(0.975, 9))
m = d.pivot(index="seed", columns="test")
x = m["diff"].mean(axis=1)
se = np.sqrt((m["se"] ** 2).sum(axis=1)) / 3
add("mean of three, normal", x, se, x.mean(), 1.96)
add("mean of three, 9 df", x, se, x.mean(), T9.ppf(0.975, 9))
add("mean, no correction", x, np.sqrt((m["naive"] ** 2).sum(axis=1)) / 3, x.mean(), 1.96)
c = pd.DataFrame(o)
c.to_csv(T + "framework_coverage_summary.csv", index=False, float_format="%.5f")
print(c.round(4).to_string())
