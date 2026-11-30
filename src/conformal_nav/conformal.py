"""Conformal calibration of trajectory predictions: split conformal and Adaptive Conformal Inference."""

from collections import deque

import numpy as np


def tube_scores(errors: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Nonconformity score: how far the true trajectory leaves a tube around the forecast.

    errors: (N, ...) absolute errors, e.g. (N, F, 2) along/cross-track per horizon;
    scale: matching typical error. A sample with score <= q stays inside the tube q * scale
    at every horizon and along every axis.
    """
    return (errors / scale).reshape(len(errors), -1).max(axis=1)


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample split conformal quantile; guarantees >= 1 - alpha coverage if exchangeable."""
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


class AdaptiveConformal:
    """Adaptive Conformal Inference (Gibbs & Candes, 2021).

    Tracks a working miscoverage level alpha_t: every miss lowers it (bigger radius), every hit
    raises it slightly (smaller radius), so long-run coverage approaches 1 - alpha even when the
    data drifts away from the calibration set.
    """

    def __init__(self, calib_scores: np.ndarray, alpha: float, gamma: float):
        self.scores = np.sort(calib_scores)
        self.alpha, self.gamma = alpha, gamma
        self.alpha_t = alpha

    def quantile(self) -> float:
        # alpha_t <= 0 would mean an infinite radius; cap at the largest calibration score.
        level = float(np.clip(1.0 - self.alpha_t, 0.0, 1.0))
        return float(np.quantile(self.scores, level, method="higher"))

    def update(self, covered: bool) -> None:
        self.alpha_t += self.gamma * (self.alpha - (0.0 if covered else 1.0))


def run_online(
    aci: AdaptiveConformal, scores: np.ndarray, episode: np.ndarray, frame: np.ndarray, delay: int
) -> np.ndarray:
    """Replay test samples in time order and return the ACI quantile used for each one.

    A prediction made at frame f is only scored once frame f + delay has been observed, so
    the update never uses information that would not yet be available online.
    """
    quantiles = np.empty(len(scores))
    pending: deque = deque()  # (episode, frame when outcome is known, covered)
    for i in np.lexsort((frame, episode)):
        while pending and (pending[0][0] < episode[i] or pending[0][1] <= frame[i]):
            aci.update(pending.popleft()[2])
        quantiles[i] = aci.quantile()
        pending.append((episode[i], frame[i] + delay, scores[i] <= quantiles[i]))
    return quantiles
