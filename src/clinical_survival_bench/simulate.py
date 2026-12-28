"""Made-up cohorts for tests and examples."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from .data import SurvivalData
from .features import Feature


def simulate_cohorts(
    sizes: Mapping[str, int] | None = None, shift: float = 0.0, seed: int = 0
) -> SurvivalData:
    """Make cohorts with four features. Times are in years. No real patient is in this data.

    shift
        How much the effect of the features differs between the cohorts. 0 = the same effects.
    """
    sizes = sizes or {"A": 600, "B": 300, "C": 450}
    rng = np.random.default_rng(seed)
    parts = []
    for i, (name, n) in enumerate(sizes.items()):
        age = rng.normal(55 + 3 * i, 11, n).clip(25, 90)
        nodes = rng.negative_binomial(0.6, 0.15, n)
        stage = rng.choice(["I", "II", "III"], n, p=[0.4, 0.4, 0.2])
        marker = rng.binomial(1, 0.7, n)
        effects = np.array([0.15, 0.35, 0.4, -0.4]) + shift * rng.normal(0, 0.4, 4)
        stage_code = pd.Series(stage).map({"I": 0, "II": 1, "III": 2}).to_numpy()
        columns = [(age - 55) / 10, np.log2(nodes + 1), stage_code, marker]
        risk = np.column_stack(columns) @ effects
        event_time = rng.exponential(1 / (0.05 * (1 + 0.2 * i) * np.exp(risk)))
        end = rng.uniform(2, 12, n)
        parts.append(
            pd.DataFrame(
                {
                    "cohort": name,
                    "age": age.round(1),
                    "nodes": nodes,
                    "stage": stage,
                    "marker": marker,
                    "time": np.minimum(event_time, end),
                    "event": (event_time <= end).astype(int),
                }
            )
        )
    features = [
        Feature("age", spline=True),
        Feature("nodes", transform="log2p1"),
        Feature("stage", kind="ordinal", levels=["I", "II", "III"]),
        Feature("marker", kind="binary"),
    ]
    return SurvivalData(pd.concat(parts, ignore_index=True), features)
