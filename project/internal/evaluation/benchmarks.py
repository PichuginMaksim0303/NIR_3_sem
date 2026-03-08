"""Benchmark multiple surface methods on the same dataset.

This module provides helpers to run a suite of models on a given
train/test split or via cross validation.  It can be used to produce
tables comparing accuracy and runtime across different algorithms.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Tuple, Type

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from sklearn.model_selection import train_test_split

from .metrics import timed_fit_and_predict


def run_benchmarks(
    models: Iterable[Tuple[Type[Any], Dict[str, Any]]],
    XY: NDArray[np.float64],
    z: NDArray[np.float64],
    test_size: float = 0.2,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare multiple models on a single random train/test split.

    Parameters
    ----------
    models:
        Iterable of tuples ``(model_cls, config)`` specifying which models
        and hyperparameters to evaluate.
    XY, z:
        Dataset of coordinates and target values.
    test_size:
        Fraction of data to allocate to the test set.
    random_state:
        Seed for the train/test split.

    Returns
    -------
    DataFrame summarising metrics and timing for each model.
    """
    XY_train, XY_test, z_train, z_test = train_test_split(
        XY, z, test_size=test_size, random_state=random_state
    )
    rows: List[Dict[str, Any]] = []
    for model_cls, config in models:
        model = model_cls(**config)
        metrics, fit_time, pred_time = timed_fit_and_predict(model, XY_train, z_train, XY_test, z_test)
        rows.append(
            {
                "method": model.get_name(),
                **{f"param_{k}": v for k, v in config.items()},
                **metrics,
                "fit_time": fit_time,
                "pred_time": pred_time,
            }
        )
    return pd.DataFrame(rows)