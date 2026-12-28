"""Kaplan-Meier estimate, labels at a time point, and weights for censored patients."""

from __future__ import annotations

import numpy as np

MIN_PROBABILITY = 0.02  # largest possible weight is 1 / 0.02 = 50


def kaplan_meier(time: np.ndarray, event: np.ndarray):
    """Return a function S(t, before=False). With before=True it gives the value just before t."""
    times, position = np.unique(time, return_inverse=True)
    events = np.bincount(position, weights=event)
    at_risk = len(time) - np.r_[0, np.cumsum(np.bincount(position))[:-1]]
    survival = np.r_[1.0, np.cumprod(1 - events / at_risk)]

    def estimate(t, before: bool = False):
        value = survival[np.searchsorted(times, t, side="left" if before else "right")]
        return float(value) if np.isscalar(t) else value

    return estimate


def cut_at(time: np.ndarray, event: np.ndarray, horizon: float):
    """Stop the follow-up at the horizon."""
    return np.minimum(time, horizon), np.where(time > horizon, 0, event)


def horizon_labels(time, event, cohort, horizon):
    """Label 1 = event by the horizon. Weight 0 = label unknown, because follow-up ended before.

    The other patients get a larger weight: 1 / (probability to be still in follow-up). This is
    "inverse probability of censoring weighting". It is calculated in each cohort.
    """
    y, w = np.zeros(len(time)), np.zeros(len(time))
    for c in dict.fromkeys(cohort):
        r = np.flatnonzero(cohort == c)
        in_follow_up = kaplan_meier(time[r], 1 - event[r])
        had_event = (time[r] <= horizon) & (event[r] == 1)
        after = time[r] > horizon
        y[r] = had_event
        early = in_follow_up(time[r][had_event], before=True)
        w[r[had_event]] = 1 / np.maximum(early, MIN_PROBABILITY)
        w[r[after]] = 1 / max(in_follow_up(horizon), MIN_PROBABILITY)
    return y, w
