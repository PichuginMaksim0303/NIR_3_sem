"""Validation utilities for surface models.

This module provides functions to perform hold‑out and k‑fold cross
validation on arbitrary surface models adhering to a simple interface
(``fit``, ``predict``, ``get_name``).  Results are collected into a
pandas DataFrame with columns for error metrics, timing information
and fold identifiers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Type, Iterable, Any

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from sklearn.model_selection import train_test_split, KFold

from .metrics import compute_metrics, timed_fit_and_predict


def run_holdout_validation(
    model_cls: Type[Any],
    XY: NDArray[np.float64],
    z: NDArray[np.float64],
    config: Dict[str, Any],
    test_size: float = 0.2,
    random_state: int = 42,
) -> pd.DataFrame:
    """Perform a single hold‑out split and train the given model configuration.

    Parameters
    ----------
    model_cls:
        Class of the model to instantiate.
    XY, z:
        Dataset of coordinates and targets.
    config:
        Keyword arguments passed to the model constructor.
    test_size:
        Fraction of data to use for the test set.
    random_state:
        Random seed for reproducibility.

    Returns
    -------
    A DataFrame with a single row containing metrics and timings.
    """
    XY_train, XY_test, z_train, z_test = train_test_split(
        XY, z, test_size=test_size, random_state=random_state
    )
    model = model_cls(**config)
    metrics, fit_time, pred_time = timed_fit_and_predict(model, XY_train, z_train, XY_test, z_test)
    row = {
        "method": model.get_name(),
        **{f"param_{k}": v for k, v in config.items()},
        **metrics,
        "fit_time": fit_time,
        "pred_time": pred_time,
    }
    return pd.DataFrame([row])


def run_kfold_validation(
    model_cls: Type[Any],
    XY: NDArray[np.float64],
    z: NDArray[np.float64],
    config: Dict[str, Any],
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Perform k‑fold cross validation for a given model configuration.

    Parameters
    ----------
    model_cls:
        Model class to instantiate per fold.
    XY, z:
        Dataset of coordinates and targets.
    config:
        Hyperparameters passed to the model constructor.
    n_splits:
        Number of folds for KFold.
    random_state:
        Random seed for reproducibility.

    Returns
    -------
    DataFrame with one row per fold containing metrics and timings.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rows: List[Dict[str, Any]] = []
    for fold, (train_idx, test_idx) in enumerate(kf.split(XY), 1):
        XY_train, XY_test = XY[train_idx], XY[test_idx]
        z_train, z_test = z[train_idx], z[test_idx]
        model = model_cls(**config)
        metrics, fit_time, pred_time = timed_fit_and_predict(model, XY_train, z_train, XY_test, z_test)
        row = {
            "fold": fold,
            "method": model.get_name(),
            **{f"param_{k}": v for k, v in config.items()},
            **metrics,
            "fit_time": fit_time,
            "pred_time": pred_time,
        }
        rows.append(row)
    return pd.DataFrame(rows)