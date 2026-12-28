"""Feature descriptions, and the matrices that the models use."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

KINDS = ("numeric", "binary", "ordinal", "nominal")
TRANSFORMS = {
    None: lambda x: x,
    "log2p1": lambda x: np.log2(x + 1),
    "log": np.log,
    "sqrt": np.sqrt,
}


@dataclass(frozen=True)
class Feature:
    """One column of the data.

    kind
        "numeric", "binary" (0 or 1), "ordinal" (ordered groups) or "nominal" (groups with no order).
    transform
        For numeric columns: None, "log2p1", "log" or "sqrt".
    spline
        For numeric columns. True, or a list of 3 or more knots, gives linear models a restricted
        cubic spline. True puts 4 knots at the 5%, 35%, 65% and 95% points of the training data.
        Tree models always get the plain column.
    levels
        The groups. Necessary for ordinal columns, lowest first. Optional for nominal columns.
    """

    name: str
    kind: str = "numeric"
    transform: str | None = None
    spline: bool | Sequence[float] = False
    levels: Sequence | None = None

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"{self.name}: kind must be one of {KINDS}, not {self.kind!r}")
        if self.transform not in TRANSFORMS:
            raise ValueError(f"{self.name}: transform must be one of {tuple(TRANSFORMS)}")
        if self.kind != "numeric" and (self.transform or self.spline):
            raise ValueError(f"{self.name}: only numeric features can have a transform or a spline")
        if self.kind == "ordinal" and not self.levels:
            raise ValueError(f"{self.name}: an ordinal feature needs levels, lowest first")
        if not isinstance(self.spline, bool):
            if len(self.spline) < 3 or list(self.spline) != sorted(set(self.spline)):
                raise ValueError(f"{self.name}: give 3 or more different knots in rising order")

    def check(self, column: pd.Series) -> None:
        """Stop if the column does not agree with this description."""
        known = column.dropna()
        if self.kind in ("numeric", "binary") and not pd.api.types.is_numeric_dtype(column):
            raise ValueError(f"{self.name}: a {self.kind} feature must hold numbers")
        if self.kind == "binary" and not known.isin([0, 1]).all():
            raise ValueError(f"{self.name}: a binary feature can hold only 0 and 1")
        if self.levels is not None and not known.isin(list(self.levels)).all():
            extra = sorted(set(known) - set(self.levels), key=str)
            raise ValueError(f"{self.name}: values not in levels: {extra}")
        if self.kind == "numeric":
            with np.errstate(all="ignore"):
                values = TRANSFORMS[self.transform](known.to_numpy(float))
            if not np.isfinite(values).all():
                raise ValueError(f"{self.name}: some values are not finite after the transform")


def restricted_cubic_spline(x: np.ndarray, knots: Sequence[float]) -> np.ndarray:
    """Columns of a restricted cubic spline: x, then one column for each knot except the last two."""
    k = np.asarray(knots, float)
    cube = lambda u: np.clip(u, 0, None) ** 3  # noqa: E731
    last, before = k[-1], k[-2]
    columns = [x]
    for knot in k[:-2]:
        term = (
            cube(x - knot)
            - cube(x - before) * (last - knot) / (last - before)
            + cube(x - last) * (before - knot) / (last - before)
        )
        columns.append(term / (last - k[0]) ** 2)
    return np.column_stack(columns)


class Encoder:
    """Turn a table into matrices. Knots, fill values and groups come from the training data only."""

    def __init__(self, features: Sequence[Feature]):
        self.features = list(features)

    def fit(self, frame: pd.DataFrame) -> Encoder:
        self._fill, self._knots, self._levels = {}, {}, {}
        for f in self.features:
            column = frame[f.name].dropna()
            if column.empty:
                raise ValueError(f"{f.name}: no known value in the training data")
            if f.kind == "numeric":
                self._fill[f.name] = column.median()
            elif f.kind == "ordinal":
                codes = np.sort(column.map(list(f.levels).index).to_numpy())
                self._fill[f.name] = f.levels[codes[(len(codes) - 1) // 2]]
            else:
                self._fill[f.name] = column.mode().iloc[0]
            if f.kind == "nominal":
                present = set(column)
                order = f.levels if f.levels is not None else sorted(present)
                self._levels[f.name] = [level for level in order if level in present]
            if f.spline is True:
                values = TRANSFORMS[f.transform](column.to_numpy(float))
                knots = np.unique(np.quantile(values, [0.05, 0.35, 0.65, 0.95]))
                self._knots[f.name] = knots if len(knots) >= 3 else None
            elif f.spline:
                self._knots[f.name] = f.spline
        return self

    def _columns(self, frame: pd.DataFrame, linear: bool):
        for f in self.features:
            column = frame[f.name]
            if column.isna().any():
                column = column.fillna(self._fill[f.name])
            if f.kind == "numeric":
                x = TRANSFORMS[f.transform](column.to_numpy(float))
                knots = self._knots.get(f.name) if linear else None
                yield x[:, None] if knots is None else restricted_cubic_spline(x, knots)
            elif f.kind == "binary":
                yield column.to_numpy(float)[:, None]
            elif f.kind == "ordinal":
                codes = column.map({level: i for i, level in enumerate(f.levels)}).to_numpy(float)
                if linear:
                    yield np.column_stack([codes == i for i in range(1, len(f.levels))])
                else:
                    yield codes[:, None]
            else:
                levels = self._levels[f.name]
                new = set(column) - set(levels)
                if new:
                    warnings.warn(
                        f"{f.name}: groups {sorted(new, key=str)} are not in the training data. "
                        "They get 0 in all group columns.",
                        stacklevel=2,
                    )
                used = levels[1:] if linear else levels
                yield np.column_stack([column == level for level in used] or [np.zeros(len(column))])

    def linear(self, frame: pd.DataFrame) -> np.ndarray:
        """Matrix for linear models: splines, and one 0/1 column for each group except the first."""
        return np.column_stack(list(self._columns(frame, linear=True))).astype(float)

    def plain(self, frame: pd.DataFrame) -> np.ndarray:
        """Matrix for tree models and networks: no splines, ordered groups as 0, 1, 2, ..."""
        return np.column_stack(list(self._columns(frame, linear=False))).astype(float)
