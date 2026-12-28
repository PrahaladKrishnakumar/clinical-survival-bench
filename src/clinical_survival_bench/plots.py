"""Figures of a report. Each function returns a matplotlib figure."""

from __future__ import annotations

import numpy as np

from .benchmark import ALL_COHORTS, SUMMARIES
from .designs import COMBINED, OTHERS, SAME_SIZE

INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "v", "P", "X", "<", ">"]
LABELS = {"c_index": "C-index", "auc": "AUC", "brier": "Brier score"}


def _figure(rows, columns, width, height, **options):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(width, height), dpi=200, layout="constrained")
    axes = fig.subplots(rows, columns, squeeze=False, **options)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(SOFT)
        ax.tick_params(colors=SOFT, labelsize=8)
        ax.set_axisbelow(True)
    return fig, axes


def _style(results):
    """One color and marker for each training set. Combined is always a black diamond."""
    styles, free = {COMBINED: (INK, "D"), SAME_SIZE: (SOFT, "d")}, 0
    for _, _, arm in results.arms:
        if arm not in styles:
            styles[arm] = (COLORS[free % len(COLORS)], MARKERS[free % len(MARKERS)])
            free += 1
    return styles


def _panels(results):
    return list(dict.fromkeys((group, test) for group, test, _ in results.arms))


def _title(group, test):
    return f"Test: {test}" + (f"\n{group}" if group else "")


def _grid_shape(n, most=3):
    columns = min(n, most)
    return -(-n // columns), columns


def scores_figure(results, metric="c_index"):
    """Score of each model. One panel for each test cohort."""
    table = results.scores()
    table = table[table[metric].notna()]
    names = [n for n in results.model_names if n in set(table.model)]
    panels, styles = _panels(results), _style(results)
    rows, columns = _grid_shape(len(panels))
    height = (0.26 * len(names) + 0.9) * rows + 0.5
    fig, axes = _figure(rows, columns, 2.6 * columns + 1.4, height, sharey=True, sharex=True)
    for ax in axes.flat[len(panels) :]:
        ax.set_visible(False)
    shown = {}
    for ax, (group, test) in zip(axes.flat, panels, strict=False):
        part = table[(table.group == group) & (table.test == test)]
        arms = list(dict.fromkeys(part.train))
        offsets = np.linspace(-0.24, 0.24, len(arms)) if len(arms) > 1 else [0]
        for arm, offset in zip(arms, offsets, strict=True):
            color, marker = styles[arm]
            values = part[part.train == arm].set_index("model")[metric].reindex(names)
            shown[arm] = ax.plot(values, np.arange(len(names)) + offset, marker, color=color, ms=4.5, mew=0)[
                0
            ]
        for y in range(1, len(names), 2):
            ax.axhspan(y - 0.5, y + 0.5, color="#f6f6f6", zorder=0, lw=0)
        ax.set_yticks(range(len(names)), names, color=INK)
        ax.set_ylim(len(names) - 0.4, -0.6)
        ax.xaxis.grid(True, color=GRID, lw=0.6)
        ax.set_title(_title(group, test), fontsize=9, color=INK)
    better = "lower" if metric == "brier" else "higher"
    fig.supxlabel(f"{LABELS[metric]} ({better} = better)", fontsize=9, color=SOFT)
    if len(shown) > 1:
        fig.legend(
            shown.values(),
            [a if a in (COMBINED, "own", SAME_SIZE, OTHERS) else f"{a} only" for a in shown],
            loc="outside upper center",
            ncols=min(len(shown), 5),
            fontsize=8,
            frameon=False,
            title="Training data",
            title_fontsize=8,
        )
    return fig


def differences_figure(results, metric="c_index"):
    """Differences between training sets, with 95% intervals. One panel for each comparison."""
    table = results.differences()
    table = table[(table.metric == metric) & (table.test != ALL_COHORTS)]
    panels = list(dict.fromkeys(zip(table.group, table.test, table.train, table.minus, strict=True)))
    if not panels:
        return None
    names = [n for n in results.model_names if n in set(table.model)]
    rows, columns = _grid_shape(len(panels))
    height = (0.21 * len(names) + 0.9) * rows + 0.3
    fig, axes = _figure(rows, columns, 2.6 * columns + 1.4, height, sharey=True, sharex=True)
    for ax in axes.flat[len(panels) :]:
        ax.set_visible(False)
    for ax, (group, test, arm, minus) in zip(axes.flat, panels, strict=False):
        part = table[
            (table.group == group) & (table.test == test) & (table.train == arm) & (table.minus == minus)
        ].set_index("model")
        ax.axvline(0, color=SOFT, lw=1, zorder=1)
        for y, name in enumerate(names):
            if name not in part.index:
                continue
            row = part.loc[name]
            summary = name in SUMMARIES
            color, marker = (INK, "D") if summary else (COLORS[0], "o")
            ax.plot([row.low, row.high], [y, y], color=color, lw=2 if summary else 1.3)
            ax.plot(row.difference, y, marker, color=color, ms=5 if summary else 4, mew=0)
        ax.set_yticks(range(len(names)), names, color=INK)
        ax.set_ylim(len(names) - 0.4, -0.6)
        ax.xaxis.grid(True, color=GRID, lw=0.6)
        ax.set_title(f"{_title(group, test)}\n{arm} minus {minus}", fontsize=8.5, color=INK)
    side = "left" if metric == "brier" else "right"
    label = f"Difference in {LABELS[metric]} ({side} of 0 = the first training set is better)"
    fig.supxlabel(label, fontsize=9, color=SOFT)
    return fig


def sets_figure(results):
    """C-index of all sets of models. No figure if there are fewer than 30 sets."""
    if not results.set_scores or len(results.benchmark.sets) < 30:
        return None
    panels, styles = _panels(results), _style(results)
    rows, columns = _grid_shape(len(panels))
    fig, axes = _figure(rows, columns, 2.6 * columns + 1.0, 2.2 * rows + 0.6, sharey=True)
    for ax in axes.flat[len(panels) :]:
        ax.set_visible(False)
    shown = {}
    for ax, (group, test) in zip(axes.flat, panels, strict=False):
        sets = {a[2]: c for a, c in results.set_scores.items() if a[:2] == (group, test)}
        together = np.concatenate(list(sets.values()))
        low, high = np.quantile(together, [0.005, 1])
        pad = max((high - low) * 0.03, 1e-4)
        bins = np.linspace(low - pad, high + pad, 45)
        for arm, c in sets.items():
            share = np.full(len(c), 100 / len(c))
            heights, _ = np.histogram(np.clip(c, bins[0], bins[-1]), bins, weights=share)
            color, _ = styles[arm]
            style = "--" if arm == SAME_SIZE else "-"
            shown[arm] = ax.stairs(heights, bins, color=color, lw=1.6, ls=style)
        ax.set_title(_title(group, test), fontsize=9, color=INK)
        ax.locator_params(axis="x", nbins=5)
    axes[0, 0].set_ylabel("Share of the model sets (%)", fontsize=8.5, color=SOFT)
    fig.supxlabel("C-index (higher = better)", fontsize=9, color=SOFT)
    fig.legend(
        shown.values(),
        [a if a in (COMBINED, "own", SAME_SIZE, OTHERS) else f"{a} only" for a in shown],
        loc="outside upper center",
        ncols=min(len(shown), 5),
        fontsize=8,
        frameon=False,
    )
    return fig


def learning_curve_figure(results, metric="c_index"):
    """Top: score of the main model against the number of own patients. Bottom: combined minus own,
    with 95% intervals."""
    if results.benchmark.design.name != "learning_curve":
        return None
    name = results.main_model
    scores, gains = results.scores(), results.differences()
    scores = scores[scores.model == name]
    pick = (gains.model == name) & (gains.metric == metric) & (gains.minus == "own")
    gains = gains[pick & (gains.test != ALL_COHORTS)]
    scores = scores.assign(size=scores.group.str.removeprefix("n = ").astype(int))
    gains = gains.assign(size=gains.group.str.removeprefix("n = ").astype(int))
    tests = list(dict.fromkeys(scores.test))
    fig, axes = _figure(2, len(tests), 2.2 * len(tests) + 0.6, 4.6, sharex=True, sharey="row")
    curves = [
        ("own", "Own patients only", COLORS[0], "o"),
        (OTHERS, "Other cohorts only", COLORS[1], "s"),
        (COMBINED, "Own patients + other cohorts", INK, "D"),
    ]
    ticks = sorted(set(scores["size"]))
    lines = {}
    for column, test in enumerate(tests):
        top, bottom = axes[:, column]
        for arm, label, color, marker in curves:
            part = scores[(scores.test == test) & (scores.train == arm)]
            if len(part):
                lines[label] = top.plot(
                    part["size"], part[metric], marker=marker, color=color, lw=2, ms=5, mew=0
                )[0]
        part = gains[gains.test == test]
        error = [part.difference - part.low, part.high - part.difference]
        bottom.errorbar(part["size"], part.difference, error, fmt="D", color=INK, lw=1.5, ms=5, mew=0)
        bottom.axhline(0, color=SOFT, lw=1, zorder=1)
        top.set_title(f"Test: {test}", fontsize=9, color=INK)
        bottom.set_xscale("log")
        bottom.set_xticks(ticks, [f"{t:,}" for t in ticks])
        bottom.minorticks_off()
        bottom.set_xlim(ticks[0] / 1.35, ticks[-1] * 1.35)
        for ax in (top, bottom):
            ax.yaxis.grid(True, color=GRID, lw=0.6)
    axes[0, 0].set_ylabel(LABELS[metric], fontsize=9, color=SOFT)
    axes[1, 0].set_ylabel("Combined minus own\n(95% interval)", fontsize=9, color=SOFT)
    fig.supxlabel("Number of own patients in the training data", fontsize=9, color=SOFT)
    fig.legend(lines.values(), lines, loc="outside upper center", ncols=len(lines), fontsize=8, frameon=False)
    return fig
