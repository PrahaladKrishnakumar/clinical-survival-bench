"""Summary of corrections.py: differences with the interval of Nadeau and Bengio for each cohort, and the stability over the splits."""

from base import *
from scipy.stats import t as td

d = pd.read_csv(T + "corrections_main.csv")
o = []


def nb(x):
    x = np.asarray(x)
    s = x.std(ddof=1) * np.sqrt(1 / len(x) + 0.25) * td.ppf(0.975, len(x) - 1)
    return x.mean(), x.mean() - s, x.mean() + s


for a, b in (
    ("external_balanced", "external"),
    ("pooled_balanced", "pooled"),
    ("own_effects", "pooled"),
    ("own_effects", "update"),
    ("own_effects", "own"),
    ("pooled_balanced", "own"),
    ("update_balanced", "update"),
):
    for (g, n), q in d.groupby(["test", "n"], sort=False):
        m, l, h = nb(q[a] - q[b])
        o.append(dict(method=a, against=b, test=g, n=n, diff=m, lo=l, hi=h))
o = pd.DataFrame(o)
o.to_csv(T + "corrections_diff.csv", index=False, float_format="%.6f")
print(o.round(3).to_string())
M = ["own", "external", "pooled", "update", "external_balanced", "pooled_balanced", "own_effects"]
r = []
for (g, n), q in d.groupby(["test", "n"], sort=False):
    for m in M:
        r.append(
            dict(
                test=g,
                n=n,
                method=m,
                mean=q[m].mean(),
                worst10=q[m].quantile(0.1),
                below_060=(q[m] < 0.6).mean(),
            )
        )
r = pd.DataFrame(r)
r.to_csv(T + "corrections_spread.csv", index=False, float_format="%.6f")
print(r.pivot(index=["test", "n"], columns="method", values="worst10")[M].round(3).to_string())
print(r.pivot(index=["test", "n"], columns="method", values="below_060")[M].round(2).to_string())
