"""Minimum number of patients for a new local model: the three criteria of Riley et al. (BMJ 2020) for a yes/no outcome, 8 parameters (six factors), risk and C-index of each cohort"""

from base import *
from scipy.stats import norm


def r2_from_c(c, phi, n=2000000, seed=0):
    rg = np.random.default_rng(seed)
    mu = np.sqrt(2) * norm.ppf(c)
    y = rg.random(n) < phi
    lp = rg.normal(0, 1, n) + mu * y
    # calibrated risk
    a = np.log(phi / (1 - phi)) - mu**2 / 2
    p = 1 / (1 + np.exp(-(a + mu * lp)))
    L1 = np.where(y, np.log(p), np.log(1 - p)).mean()
    L0 = phi * np.log(phi) + (1 - phi) * np.log(1 - phi)
    return 1 - np.exp(2 * (L0 - L1)), 1 - np.exp(2 * L0)


o = []
for lab, phi, c in (("Rotterdam", 0.31, 0.71), ("GBSG2", 0.357, 0.69), ("METABRIC", 0.203, 0.69)):
    r, mx = r2_from_c(c, phi)
    for P in (8,):
        n1 = P / ((0.9 - 1) * np.log(1 - r / 0.9))
        S = r / (r + 0.05 * mx)
        n2 = P / ((S - 1) * np.log(1 - r / S))
        n3 = (1.96 / 0.05) ** 2 * phi * (1 - phi)
        o.append(
            dict(
                cohort=lab,
                risk=phi,
                c_index=c,
                r2=r,
                shrinkage=n1,
                optimism=n2,
                mean_risk=n3,
                minimum=max(n1, n2, n3),
            )
        )
pd.DataFrame(o).round(3).to_csv(T + "sample_size.csv", index=False)
print(pd.DataFrame(o).round(3))
