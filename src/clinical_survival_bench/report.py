"""The plan and the report, as Markdown files."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .benchmark import _versions, now
from .metrics import METRICS

NAMES = {"c_index": "C-index", "auc": "AUC", "brier": "Brier score"}


def _table(headers, rows) -> str:
    def line(cells):  # a "|" in a name must not start a new column
        return "| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |"

    lines = [line(headers), "|" + "---|" * len(headers), *map(line, rows)]
    return "\n".join(lines)


def _cohort_table(benchmark) -> str:
    s = benchmark.data.summary(benchmark.horizon)
    rows = [
        (r.cohort, r.patients, r.events, f"{r.risk_at_horizon:.1%}", f"{r.unknown_label:.1%}")
        for r in s.itertuples()
    ]
    h = f"{benchmark.horizon:g}"
    headers = ["Cohort", "Patients", "Events", f"Risk by {h}", f"Label unknown at {h}"]
    return _table(headers, rows)


def _rule(benchmark) -> str:
    who = "the mean of all models" if len(benchmark.models) > 1 else benchmark.models[0].name
    return (
        f"Main score: C-index at the horizon, for {who}. The answer is **better** if the 95% interval "
        "of the difference is above 0 against **all** training sets in the rule. It is **worse** if "
        "the interval is below 0 against one or more of them. If not, it is **not proved**."
    )


def plan_text(benchmark) -> str:
    """All choices of the benchmark, before the scores."""
    b, d = benchmark, benchmark.design
    seen = dict.fromkeys((c.group, c.test_cohort, c.arm, c.minus, c.in_rule) for c in d.comparisons)
    comparisons = [(g or "-", t, f"{a} minus {m}", "yes" if rule else "no") for g, t, a, m, rule in seen]
    features = [
        (f.name, f.kind, f.transform or "-", "yes" if f.spline is not False else "-") for f in b.data.features
    ]
    models = [(m.name, len(m.grid)) for m in b.models]
    versions = ", ".join(f"{k} {v}" for k, v in _versions().items())
    n_sets = len(b.sets) if b.sets is not None else 0
    text = [
        "# Benchmark plan",
        f"Written {now()}, before the scores.",
        "## Question",
        d.question,
        "## Data",
        _cohort_table(b),
        "## Features",
        _table(["Name", "Kind", "Transform", "Spline (linear models)"], features),
        "Missing values: "
        + (
            "filled from the training data."
            if b.data.missing == "impute"
            else "none (the package stops if there are any)."
        ),
        "## Comparisons",
        _table(["Group", "Test cohort", "Comparison", "Part of the rule"], comparisons)
        if comparisons
        else "This design compares models, not training sets.",
        "## Rule",
        _rule(b) if comparisons else "No rule. Use `compare_models` with a reference model.",
        "## Models",
        _table(["Model", "Settings to try"], models),
        f"Settings: {b.folds} folds in the training data only, lowest weighted log loss.",
        f"Model sets: {n_sets}. Each set is the equal-weight mean of the predicted risks.",
        "## Statistics",
        f"- Horizon: {b.horizon:g} (unit of the data).\n"
        f"- 95% intervals: {b.bootstrap} paired bootstrap samples of the test patients. They do not "
        "include the chance in the training patients.\n"
        "- Patients with an unknown label at the horizon have weight 0. The others have a larger "
        "weight, calculated in each cohort.\n"
        f"- Seed: {b.seed}. Libraries: {versions}.",
    ]
    return "\n\n".join(text) + "\n"


def _with_interval(row) -> str:
    value, low, high = (round(x, 3) + 0.0 for x in (row.difference, row.low, row.high))  # no "-0.000"
    text = f"{value:+.3f} ({low:.3f} to {high:.3f})"
    return text if row.verdict == "unclear" else f"**{text}**"


def _answer_section(results) -> list[str]:
    answers = results.answer()
    if answers.empty:
        return []
    better, n = int((answers.answer == "better").sum()), len(answers)
    d = results.differences()
    d = d[(d.model == results.main_model) & d.in_rule]
    grouped = answers.group.astype(bool).any()
    rows = []
    for a in answers.itertuples():
        part = d[(d.group == a.group) & (d.test == a.test)]
        for arm, minus in dict.fromkeys(zip(part.train, part.minus, strict=True)):
            by_metric = part[(part.train == arm) & (part.minus == minus)].set_index("metric")
            row = [
                a.test,
                f"{arm} minus {minus}",
                *(_with_interval(by_metric.loc[m]) for m in METRICS),
                a.answer,
            ]
            rows.append([a.group, *row] if grouped else row)
    headers = ["Test cohort", "Training data", *(NAMES[m] for m in METRICS), "Answer"]
    arms = list(dict.fromkeys(d.train))
    name = f'Training data "{arms[0]}"' if len(arms) == 1 else "The first training set"
    return [
        "## Answer",
        f"{name} is proved better in **{better} of {n}** tests.",
        _rule(results.benchmark),
        _table(["Group", *headers] if grouped else headers, rows),
        "Bold: the 95% interval does not include 0. For the Brier score, below 0 is better.",
    ]


def _model_section(results, reference: str = "Cox") -> list[str]:
    """For a design that compares models: each model minus the reference."""
    names = [m.name for m in results.benchmark.models]
    if reference not in names or len(names) < 2:
        return []
    d = results.compare_models(reference)
    rows = []
    for (group, test, train, model), part in d.groupby(["group", "test", "train", "model"], sort=False):
        part = part.set_index("metric")
        if len(part) < len(METRICS):  # the mean of all sets has a C-index only
            continue
        where = " / ".join(x for x in (group, test, train) if x)
        rows.append([where, model, *(_with_interval(part.loc[m]) for m in METRICS)])
    return [
        f"## Each model minus {reference}",
        _table(["Test cohort / training data", "Model", *(NAMES[m] for m in METRICS)], rows),
        "Bold: the 95% interval does not include 0. For the Brier score, below 0 is better. "
        "The intervals have no correction for the number of models.",
    ]


def write_report(results, folder: Path) -> Path:
    from . import plots

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "tables").mkdir(exist_ok=True)
    b = results.benchmark
    scores, differences = results.scores(), results.differences()
    scores.to_csv(folder / "tables/scores.csv", index=False)
    results.settings.to_csv(folder / "tables/settings.csv", index=False)
    results.predictions().to_csv(folder / "tables/predictions.csv.gz", index=False)
    if len(differences):
        differences.to_csv(folder / "tables/differences.csv", index=False)
    if results.set_scores:
        results.sets().to_csv(folder / "tables/model_sets.csv.gz", index=False)

    figures = {}
    for name, figure in {
        "differences": plots.differences_figure(results),
        "scores": plots.scores_figure(results),
        "learning_curve": plots.learning_curve_figure(results),
        "model_sets": plots.sets_figure(results),
    }.items():
        if figure is not None:
            figure.savefig(folder / f"{name}.png")
            figures[name] = f"![{name.replace('_', ' ')}]({name}.png)"

    text = ["# Benchmark report", f"{now()}. Question: {b.design.question}", *_answer_section(results)]
    for name in ("learning_curve", "differences"):
        if name in figures:
            text.append(figures[name])

    columns = scores[["group", "test", "train"]].drop_duplicates()
    wide = scores.pivot_table(index="model", columns=["group", "test", "train"], values="c_index", sort=False)
    headers = ["Model", *(" / ".join(x for x in c if x) for c in columns.itertuples(index=False))]
    rows = [
        [m, *(f"{wide.loc[m, tuple(c)]:.3f}" for c in columns.itertuples(index=False))]
        for m in results.model_names
        if m in wide.index
    ]
    text += _model_section(results) if differences.empty else []
    text += [
        "## C-index of each model",
        "Column names: test cohort / training data. 0.5 is a guess and 1.0 is perfect.",
        _table(headers, rows),
        figures["scores"],
    ]

    main = scores[scores.model.isin([m.name for m in b.models])]
    level = main.groupby(["group", "test", "train"], sort=False)[["predicted_risk", "observed_risk"]]
    rows = [
        [" / ".join(x for x in key if x), f"{r.predicted_risk:.1%}", f"{r.observed_risk:.1%}"]
        for key, r in level.mean().iterrows()
    ]
    text += [
        "## Level of the predicted risk",
        "Mean of the models. The observed risk is the Kaplan-Meier estimate of the test cohort.",
        _table(["Test cohort / training data", "Predicted", "Observed"], rows),
    ]

    if results.set_scores:
        rows = [
            [" / ".join(x for x in arm if x), f"{np.median(c):.3f}", f"{c.min():.3f}", f"{c.max():.3f}"]
            for arm, c in results.set_scores.items()
        ]
        text += [
            f"## All {len(b.sets):,} sets of models",
            _table(["Test cohort / training data", "Median C-index", "Lowest", "Highest"], rows),
            *([figures["model_sets"]] if "model_sets" in figures else []),
            "**Caution:** the sets use the same patients and the same models. They show if the answer "
            "depends on the choice of models. They are not independent tests. The highest score is "
            "not a fair result, because the test data selects it.",
        ]
    text += [
        "## Data",
        _cohort_table(b),
        "## Limits",
        "- The intervals include the chance in the test patients, but not in the training patients.\n"
        "- The results of different test cohorts are not independent, because they share training data.\n"
        "- The intervals have no correction for the number of tests. Only the rule is the main test.\n"
        "- These models are for research. Do not use them for the care of patients.",
        "Tables: folder `tables`. Plan: `plan.md`, if you saved it before the run.",
    ]
    path = folder / "report.md"
    path.write_text("\n\n".join(text) + "\n", encoding="utf-8")
    return path
