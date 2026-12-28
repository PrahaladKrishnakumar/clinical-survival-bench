"""Figure 2 and Supplementary Figure S2 of the paper: PCA of the patients, black and white. Needs the stored points of pca.py. Usage: python figure_pca.py"""

from common import T, W
import pickle, numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = T
plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
N = 300
d = pickle.load(open(W + "/pca_clin.pkl", "rb"))
P, c, l, V = d["P"], d["c"], d["l"], d["V"]
rg = np.random.default_rng(1)
J = P + rg.normal(0, 0.06, P.shape)
f, ax = plt.subplots(
    3, 4, figsize=(7.2, 5.9), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.07, hspace=0.24)
)
A = ax.ravel()
lim = np.quantile(np.abs(P), 0.9995) + 0.45
bg = np.concatenate([rg.choice(np.where(c == t)[0], min(N, (c == t).sum()), replace=False) for t in d["C"]])
for a, t in zip(A, d["C"]):
    i = np.where(c == t)[0]
    i = rg.choice(i, min(N, len(i)), replace=False)
    a.scatter(*J[bg].T, s=3, color="#d0d0d0", lw=0, rasterized=True)
    a.scatter(*J[i].T, s=4, color="black", lw=0, rasterized=True)
    a.plot(*P[c == t].mean(0), marker="o", ms=8, mfc="white", mec="black", mew=1.6)
    a.set_title(f"{t} ({(c == t).sum():,})", fontsize=8.5)
a = A[11]
a.set_title("Direction of each factor", fontsize=8.5)
a.axhline(0, color="gray", lw=0.5)
a.axvline(0, color="gray", lw=0.5)
s = lim * 0.88
for (n, ha, va, dx, dy), v in zip(
    (
        ("Age", "center", "bottom", 0.1, 0.12),
        ("Nodes", "left", "bottom", -0.35, 0.12),
        ("Size", "left", "center", 0.12, 0.0),
        ("Grade 3", "center", "top", 0, -0.2),
        ("ER", "right", "center", -0.12, 0.05),
    ),
    V[:, :2],
):
    a.annotate(
        "", v * s, (0, 0), arrowprops=dict(arrowstyle="-|>", color="black", lw=1.1, shrinkA=0, shrinkB=0)
    )
    a.text(v[0] * s + dx, v[1] * s + dy, n, ha=ha, va=va, fontsize=8)
for a in A:
    a.set_xlim(-lim, lim)
    a.set_ylim(-lim, lim)
    a.spines[["top", "right"]].set_visible(False)
f.supxlabel(f"PC1 ({100 * l[0]:.0f}% of the variation)", fontsize=9, y=0.035)
f.supylabel(f"PC2 ({100 * l[1]:.0f}% of the variation)", fontsize=9, x=0.055)
for e in ("png", "pdf"):
    f.savefig(R + f"fig2_pca.{e}", dpi=300, bbox_inches="tight", facecolor="white")
o = pickle.load(open(W + "/pca_genes.pkl", "rb"))
c = o["c"]
C = list(dict.fromkeys(c))
M = dict(
    zip(
        C,
        [
            ("o", "black"),
            ("s", "white"),
            ("^", "white"),
            ("D", "white"),
            ("v", "white"),
            ("P", "white"),
            ("X", "white"),
            ("*", "white"),
            ("o", "#b0b0b0"),
        ],
    )
)
f, ax = plt.subplots(1, 2, figsize=(7.2, 3.7), gridspec_kw=dict(wspace=0.2))
for a, k, t in zip(ax, ("before", "after"), ("a  Values as downloaded", "b  Standardized in each cohort")):
    P = o[k]["P"]
    q = np.concatenate([rg.choice(np.where(c == g)[0], 90, replace=False) for g in C])
    q = rg.permutation(q)
    for i in q:
        a.scatter(
            *P[i], marker=M[c[i]][0], s=13, facecolor=M[c[i]][1], edgecolor="black", lw=0.5, rasterized=True
        )
    a.set_title(t, loc="left", fontsize=9, fontweight="bold")
    a.set_xlabel(f"PC1 ({100 * o[k]['l'][0]:.0f}%)")
    a.set_ylabel(f"PC2 ({100 * o[k]['l'][1]:.0f}%)")
    a.spines[["top", "right"]].set_visible(False)
f.legend(
    [plt.Line2D([], [], ls="", marker=m, mfc=x, mec="black", ms=5) for m, x in M.values()],
    C,
    loc="lower center",
    ncol=5,
    frameon=False,
    bbox_to_anchor=(0.5, -0.13),
)
for e in ("png", "pdf"):
    f.savefig(R + f"figureS2.{e}", dpi=300, bbox_inches="tight", facecolor="white")
