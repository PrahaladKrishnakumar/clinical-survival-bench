"""Study 3 design with other choices, 100 own patients, ridge Cox model: limit of 2, 5 and 10 years, no hormone therapy. 40 splits."""

from baselines import *


def job(v, g, z, k):
    D, E, X, XE, P, H, S, cid = z
    if v.endswith("years"):
        H = float(v.split()[0]) * YR
    if v == "without hormone therapy":
        X, XE = X[:, :-1], XE[:, :-1]
    return [dict(version=v, test=g, **r) for r in one(D, E, X, XE, P, H, k, (100,), cid)]


if __name__ == "__main__":
    B = int(sys.argv[1])
    Z = {g: z for g, z in problems().items() if z[7] < 10}
    V = ("3 years", "2 years", "5 years", "10 years", "without hormone therapy")
    d = pd.DataFrame(
        sum(
            Parallel(JOBS)(
                delayed(job)(v, g, Z[g], k)
                for v in V
                for g in Z
                if not (v == "10 years" and g == "GBSG2")
                for k in range(B)
            ),
            [],
        )
    )
    d["gain"] = d.pooled - d.own
    d["external minus points"] = d.external - d.points
    q = d.groupby(["version", "test"], sort=False)[
        ["points", "own", "external", "pooled", "update", "gain", "external minus points"]
    ].mean()
    q.to_csv(T + "robust.csv", float_format="%.6f")
    print(q.round(3).to_string())
    print(q.groupby(level=0, sort=False).mean().round(3).to_string())
