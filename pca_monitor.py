"""Shared PCA scoring, alarm calibration and within-run detection metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

EARLY_SAMPLES = 20  # One hour at the benchmark's three-minute interval.


def observations(run: np.ndarray, window: int) -> np.ndarray:
    """Return windows ending at each valid endpoint, with the current sample first."""
    if len(run) < window:
        raise ValueError(f"A run has only {len(run)} samples for a {window}-sample window")
    return np.hstack([run[window - lag - 1 : len(run) - lag] for lag in range(window)])


@dataclass
class PCAMonitor:
    """PCA and its preprocessing state fitted on normal training runs only."""

    window: int
    mean: np.ndarray
    scale: np.ndarray
    center: np.ndarray
    loadings: np.ndarray
    eigenvalues: np.ndarray
    retained_variance: float

    @classmethod
    def fit(cls, normal_runs: list[np.ndarray], window: int) -> PCAMonitor:
        """Fit with an in-memory SVD for small runs used in the teaching check."""
        normal = np.vstack(normal_runs)
        mean = normal.mean(axis=0)
        scale = normal.std(axis=0)
        scale[scale == 0] = 1.0
        joined = np.vstack([observations((run - mean) / scale, window) for run in normal_runs])
        center = joined.mean(axis=0)
        _, singular, directions = np.linalg.svd(joined - center, full_matrices=False)
        variance = singular**2 / (len(joined) - 1)
        if variance.sum() <= 0:
            raise ValueError("Normal training observations have zero variance")
        cumulative = np.cumsum(variance) / variance.sum()
        n_components = int(np.searchsorted(cumulative, 0.95)) + 1
        return cls(window, mean, scale, center, directions[:n_components].T,
                   variance[:n_components], float(cumulative[n_components - 1]))

    def projections(self, run: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return whitened retained scores and residuals for one complete run."""
        centered = observations((run - self.mean) / self.scale, self.window) - self.center
        latent = centered @ self.loadings
        residual = centered - latent @ self.loadings.T
        return latent / np.sqrt(self.eigenvalues), residual

    def scores(self, run: np.ndarray) -> np.ndarray:
        """Return Hotelling T-squared and squared prediction error at each endpoint."""
        whitened, residual = self.projections(run)
        return np.column_stack((np.sum(whitened**2, axis=1), np.sum(residual**2, axis=1)))

    def variable_contributions(self, run: np.ndarray, index: int) -> np.ndarray:
        """Decompose T² or Q into nonnegative terms and sum over lag copies."""
        whitened, residual = self.projections(run)
        terms = whitened @ self.loadings.T if index == 0 else residual
        return (terms**2).reshape(len(terms), self.window, len(self.mean)).sum(axis=1)


def ewma(values: np.ndarray, span: int) -> np.ndarray:
    """Apply the forward-only EWMA with state initialized within each run."""
    if span == 0:
        return values
    alpha = 2.0 / (span + 1)
    smoothed = values.copy()
    for index in range(1, len(values)):
        smoothed[index] = alpha * values[index] + (1.0 - alpha) * smoothed[index - 1]
    return smoothed


def joint_scores(scores: np.ndarray, p99: np.ndarray) -> np.ndarray:
    """The joint score exceeds one exactly when at least one P99 is exceeded."""
    return (scores / p99).max(axis=1)


def calibration_cutoff(scores: np.ndarray, budget: float) -> float:
    """Choose a strict-exceedance cutoff with at most floor(n × budget) alarms."""
    k = len(scores) - math.floor(len(scores) * budget) - 1
    return float(np.partition(scores, k)[k])


def alarm_episodes(alarms: np.ndarray) -> int:
    """Count consecutive stretches of alarms as episodes within one segment."""
    return int(np.count_nonzero(alarms & ~np.r_[False, alarms[:-1]]))


def detection_summary(alarms: np.ndarray, onset: int) -> dict:
    """Separate sample-level detection from first-alarm delay and normal episodes."""
    normal, faulty = alarms[:onset], alarms[onset:]
    first = np.flatnonzero(faulty)
    early, late = faulty[:EARLY_SAMPLES], faulty[EARLY_SAMPLES:]
    return {
        "normal_alarms": int(normal.sum()),
        "normal_samples": int(len(normal)),
        "normal_episodes": alarm_episodes(normal),
        "fault_alarms": int(faulty.sum()),
        "fault_samples": int(len(faulty)),
        "fault_detection_rate": float(faulty.mean()),
        "early_detection_rate": float(early.mean()),
        "late_detection_rate": float(late.mean()),
        "delay_course_count": int(first[0]) + 1 if first.size else None,
        "delay_elapsed_intervals": int(first[0]) if first.size else None,
    }
