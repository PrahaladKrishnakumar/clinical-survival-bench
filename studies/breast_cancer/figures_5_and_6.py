"""Draw the figures of studies 5 and 6 from the result tables. Trains no model.

python figures_5_and_6.py            # from the published tables in results/
python figures_5_and_6.py output     # from your own tables in output/
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from settings import OUT
from style import apply_figure_style, panel_letter

HERE = Path(__file__).resolve().parent
TABLES = OUT if "output" in sys.argv[1:] else HERE / "results"
OUT.mkdir(exist_ok=True)
apply_figure_style(sizes=(9, 8, 7))


def risk_level(T):
    l = pd.read_csv(T / "risk_level_error.csv")
    b = pd.read_csv(T / "brier_change.csv")
    l = (
        l[~l.model.str.startswith("Blend")]
        .groupby(["cohort", "n", "method"])[["error_before", "error_after"]]
        .mean()
        .mul(100)
        .reset_index()
    )
    b = b[b.model == "Mean of models"]
    co = ["METABRIC", "GBSG2", "Rotterdam"]
    st = {
        "shift": ("#0072B2", "o", "-", "Shift", 0.95),
        "careful shift": ("#D55E00", "s", "--", "Careful shift", 1.05),
    }
    fig, ax = plt.subplots(2, 3, figsize=(7.0, 4.7), sharex=True, sharey="row", layout="constrained")
    for j, c in enumerate(co):
        q = l[(l.cohort == c) & (l.method == "shift")]
        ax[0, j].plot(q.n, q.error_before, color="#555555", lw=1.6, ls=":", label="No correction")
        ax[1, j].axhline(0, color="#555555", lw=1.6, ls=":")
        for m, (col, mk, ls, lab, k) in st.items():
            q = l[(l.cohort == c) & (l.method == m)]
            ax[0, j].plot(q.n, q.error_after, color=col, marker=mk, ls=ls, ms=4, lw=1.4, label=lab)
            z = b[(b.cohort == c) & (b.method == m)]
            y = z.difference * 1e3
            ax[1, j].errorbar(
                z.n * k,
                y,
                [y - z.low * 1e3, z.high * 1e3 - y],
                color=col,
                marker=mk,
                ls=ls,
                ms=4,
                lw=1.2,
                elinewidth=1,
                capsize=2,
            )
        ax[0, j].set_title(c)
        ax[1, j].set_xscale("log")
        ax[1, j].set_xticks([25, 50, 100, 200, 400, 1400], ["25", "50", "100", "200", "400", "1,400"])
        ax[1, j].minorticks_off()
        for a in ax[:, j]:
            a.grid(axis="y", color="#E6E6E6", lw=0.6)
            a.set_axisbelow(True)
    ax[0, 0].set_ylim(0, 9)
    ax[0, 0].set_yticks(range(0, 10, 2))
    ax[1, 0].set_xlim(20, 1800)
    ax[0, 0].set_ylabel("Error of the mean risk\n(percentage points)")
    ax[1, 0].set_ylabel("Change of Brier score × 1,000\n(below 0 = better)")
    ax[1, 1].set_xlabel("Own patients used for the correction")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    fig.savefig(OUT / "risk_level.png")
    plt.close(fig)


def more_factors(T):
    def g(o):
        r = pd.read_csv(T / f"option{o}_differences.csv")
        return r[
            r.comparison.str.startswith("main") & (r.score == "C-index") & (r["where"] == "Mean of 3")
        ].iloc[0]

    u = pd.read_csv(T / "unseen_dataset_differences.csv")
    n = lambda a: u[(u.arm == a) & (u.score == "C-index") & (u["where"] == "Mean of 3")].iloc[0]
    l = pd.read_csv(T / "option5_leave_one_cohort_out.csv")
    l = l[
        l.comparison.str.startswith("main") & (l.years == 3) & (l["where"] == "Mean, weighted by events")
    ].iloc[0]
    m = pd.read_csv(T / "option5_metabric_ten_splits.csv")
    m = m[(m.years == 3) & (m.comparison == "8+genes own - 8 own")].iloc[0]
    A = [
        ("1. Eight shared factors", g(1), 1),
        ("2. All factors, empty cells stay empty", g(2), 1),
        ("3. Empty cells filled with estimates", g(3), 1),
        ("4. One model per dataset, then blend", g(4), 1),
        ("5. Genes added (METABRIC only)", m, 0),
    ]
    B = [
        ("1. Eight shared factors", n("opt1"), 0),
        ("2. All factors, empty cells stay empty", n("opt2"), 0),
        ("3. Filled, chemotherapy estimated", n("opt3a"), 0),
        ("3. Filled, chemotherapy true value", n("opt3b"), 0),
        ("5. Genes added (8 cohorts)", l, 1),
    ]
    fig, ax = plt.subplots(2, 1, figsize=(6.6, 4.9), sharex=True)
    fig.subplots_adjust(left=0.36, right=0.92, top=0.94, bottom=0.17, hspace=0.32)
    c = "#1F5FA8"
    for a, S, t in (
        (ax[0], A, "Test patients from the training datasets"),
        (ax[1], B, "Test patients from a new dataset"),
    ):
        for y, (nm, r, main) in enumerate(S):
            a.plot([r.lo99, r.hi99], [y, y], color=c, lw=1, zorder=2)
            a.plot([r.lo95, r.hi95], [y, y], color=c, lw=3, solid_capstyle="butt", zorder=3)
            a.plot(r["diff"], y, "o", ms=6, mfc=c if main else "white", mec=c, mew=1.2, zorder=4)
            a.text(0.0585, y, f"{r['diff']:+.3f}".replace("-", "\u2212"), va="center", ha="left", fontsize=8)
        a.axvline(0, color="#6B6B6B", lw=0.8, zorder=1)
        a.set_yticks(range(len(S)), [s[0] for s in S], fontsize=8)
        a.set_ylim(len(S) - 0.5, -0.5)
        a.set_xlim(-0.03, 0.056)
        a.set_xticks([-0.02, 0, 0.02, 0.04])
        a.set_title(t)
        a.grid(axis="x", color="#E4E4E4", lw=0.6)
        a.set_axisbelow(True)
        a.tick_params(axis="y", length=0)
    panel_letter(ax[0], "a", dx=-0.6)
    panel_letter(ax[1], "b", dx=-0.6)
    ax[1].set_xlabel("Change of the C-index when factors are added (higher = better)")
    fig.legend(
        handles=[
            Line2D([], [], marker="o", color=c, ls="", ms=6, label="main test"),
            Line2D([], [], marker="o", color=c, mfc="white", ls="", ms=6, label="second analysis"),
            Line2D([], [], color=c, lw=3, label="95% interval"),
            Line2D([], [], color=c, lw=1, label="99% interval"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0),
        ncols=4,
    )
    fig.savefig(OUT / "more_factors.png")
    plt.close(fig)


risk_level(TABLES / "5_risk_level")
more_factors(TABLES / "6_more_factors")
print("Figures written to", OUT)
