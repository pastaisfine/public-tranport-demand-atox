"""Forecast error metrics required by PRD 4.2: MAE, RMSE and WAPE."""

from __future__ import annotations

import numpy as np


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(y - p))) if len(y) else float("nan")


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2))) if len(y) else float("nan")


def wape(y: np.ndarray, p: np.ndarray) -> float:
    """Weighted absolute percentage error: sum|y-p| / sum|y|. Undefined (nan) when all actuals are 0."""
    d = float(np.sum(np.abs(y)))
    return float(np.sum(np.abs(y - p)) / d) if d > 0 else float("nan")


def summary(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    return dict(n=int(len(y)), mae=round(mae(y, p), 3), rmse=round(rmse(y, p), 3), wape=round(wape(y, p), 4),
                actual_total=int(y.sum()), predicted_total=int(round(p.sum())))
