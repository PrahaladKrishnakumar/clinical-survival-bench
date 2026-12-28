"""Simple figure style, so that the study figures need only matplotlib."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def apply_figure_style(sizes=(9, 8, 7)):
    base, small, tick = sizes
    plt.rcParams.update(
        {
            "font.size": base,
            "axes.titlesize": base,
            "axes.labelsize": base,
            "legend.fontsize": small,
            "xtick.labelsize": tick,
            "ytick.labelsize": tick,
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


def goodness_arrow(ax, text):
    ax.text(0.02, 0.98, "\u2191 " + text, transform=ax.transAxes, va="top", fontsize=8, color="#6B6B6B")
