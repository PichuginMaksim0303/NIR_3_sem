"""Evaluation metrics for surface models.

This module defines common regression metrics used in the project: RMSE,
MAE, R2, and MaxAbs.  It also provides a utility to measure fit and
prediction times, which is useful during hyperparameter tuning and
benchmarking.
"""

from __future__ import annotations

import time
from typing import Dict, Tuple, Callable, Any

import numpy as np
from numpy.typing import NDArray


def compute_metrics(z_true: NDArray[np.float64], z_pred: NDArray[np.float64]) -> Dict[str, float]:
    """Compute error metrics between true and predicted values."""
    resid = z_pred - z_true
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    mae = float(np.mean(np.abs(resid)))
    var = np.var(z_true)
    r2 = float(1.0 - np.mean(resid ** 2) / var) if var > 0 else float("nan")
    maxabs = float(np.max(np.abs(resid)))
    return {"RMSE": rmse, "MAE": mae, "R2": r2, "MaxAbs": maxabs}


def timed_fit_and_predict(
    model: Any,
    XY_train: NDArray[np.float64],
    z_train: NDArray[np.float64],
    XY_test: NDArray[np.float64],
    z_test: NDArray[np.float64],
) -> Tuple[Dict[str, float], float, float]:
    """Fit a model and compute metrics with timing information.

    Parameters
    ----------
    model:
        An object with ``fit`` and ``predict`` methods.
    XY_train, z_train:
        Training data and targets.
    XY_test, z_test:
        Testing data and targets.

    Returns
    -------
    metrics: dict
        Computed error metrics on the test set.
    fit_time: float
        Wall‑clock time spent fitting the model (seconds).
    pred_time: float
        Wall‑clock time spent predicting the test set (seconds).
    """
    t0 = time.perf_counter()
    model.fit(XY_train, z_train)
    fit_time = time.perf_counter() - t0
    t1 = time.perf_counter()
    z_pred = model.predict(XY_test)
    pred_time = time.perf_counter() - t1
    metrics = compute_metrics(z_test, z_pred)
    return metrics, fit_time, pred_time