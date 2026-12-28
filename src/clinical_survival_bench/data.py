"""The data container."""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd

from .censoring import horizon_labels
from .features import Feature


class SurvivalData:
    """Patients from one or more cohorts, with the same columns.

    frame
        One row for each patient.
    features
        A list of Feature objects.
    cohort, time, event
        Column names. The event column is 1 (event) or 0 (censored). The time can have any unit,
        but the horizon of the benchmark must have the same unit.
    missing
        "error" stops if a feature has a missing value. "impute" fills it with the median
        (numeric, ordinal) or the most frequent value (binary, nominal) of the training data.
    """

    def __init__(
        self,
        frame: pd.DataFrame,
        features: Sequence[Feature],
        cohort: str = "cohort",
        time: str = "time",
        event: str = "event",
        missing: str = "error",
    ):
        if missing not in ("error", "impute"):
            raise ValueError('missing must be "error" or "impute"')
        features = list(features)
        names = [f.name for f in features]
        if not features or len(set(names)) != len(names):
            raise ValueError("Give one or more features, each with a different name")
        reserved = {cohort, time, event} & set(names)
        if reserved:
            raise ValueError(f"These columns cannot be features: {sorted(reserved)}")
        absent = [c for c in [cohort, time, event, *names] if c not in frame.columns]
        if absent:
            raise ValueError(f"Columns not found: {absent}")
        for c in (cohort, time, event):
            if frame[c].isna().any():
                raise ValueError(f"Column {c!r} has missing values")

        self.features = features
        self.missing = missing
        self.X = frame[names].reset_index(drop=True)
        self.cohort = frame[cohort].astype(str).to_numpy(dtype=object)
        self.time = frame[time].to_numpy(float)
        self.event = frame[event].to_numpy(float)
        if not np.isfinite(self.time).all() or (self.time < 0).any():
            raise ValueError("Times must be finite and not negative")
        if not np.isin(self.event, [0, 1]).all():
            raise ValueError("The event column can hold only 0 and 1")
        self.event = self.event.astype(int)
        for f in features:
            f.check(self.X[f.name])
        gaps = self.X.isna().sum()
        if missing == "error" and gaps.any():
            raise ValueError(
                f'Missing values: {gaps[gaps > 0].to_dict()}. Remove these patients, or use missing="impute".'
            )
        self.cohorts = list(dict.fromkeys(self.cohort))
        for f in features:
            empty = [c for c in self.cohorts if self.X.loc[self.cohort == c, f.name].isna().all()]
            if empty:
                raise ValueError(
                    f"{f.name}: no known value in {empty}. A model cannot learn from this cohort. "
                    "Remove the feature or the cohort."
                )

    def __len__(self) -> int:
        return len(self.time)

    def rows(self, cohort: str) -> np.ndarray:
        """Row numbers of one cohort."""
        return np.flatnonzero(self.cohort == cohort)

    def labels(self, horizon: float, rows: np.ndarray | None = None):
        """Label (event by the horizon) and weight. The weights are calculated in each cohort."""
        rows = np.arange(len(self)) if rows is None else np.asarray(rows)
        return horizon_labels(self.time[rows], self.event[rows], self.cohort[rows], horizon)

    def check_horizon(self, horizon: float) -> None:
        """Stop if a cohort cannot be used at this time point. Warn if many labels are unknown."""
        if not horizon > 0:
            raise ValueError("The horizon must be above 0")
        y, w = self.labels(horizon)
        for c in self.cohorts:
            r = self.rows(c)
            if not (self.time[r] > horizon).any():
                raise ValueError(f"{c}: no patient has follow-up after the horizon {horizon:g}")
            if not y[r].any():
                raise ValueError(f"{c}: no event before the horizon {horizon:g}")
            unknown = (w[r] == 0).mean()
            if unknown > 0.3:
                warnings.warn(
                    f"{c}: the label at {horizon:g} is unknown for {unknown:.0%} of the patients. "
                    "Use a shorter horizon if you can.",
                    stacklevel=3,
                )

    def summary(self, horizon: float) -> pd.DataFrame:
        """Number of patients, events and unknown labels in each cohort."""
        from .censoring import kaplan_meier

        _, w = self.labels(horizon)
        table = []
        for c in self.cohorts:
            r = self.rows(c)
            table.append(
                {
                    "cohort": c,
                    "patients": len(r),
                    "events": int(self.event[r].sum()),
                    "risk_at_horizon": 1 - kaplan_meier(self.time[r], self.event[r])(horizon),
                    "unknown_label": (w[r] == 0).mean(),
                }
            )
        return pd.DataFrame(table)
