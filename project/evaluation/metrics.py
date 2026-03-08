"""Метрики оценки качества для моделей поверхности.

Этот модуль предоставляет функции для вычисления стандартных
регрессионных метрик (RMSE, MAE, R2, MaxAbs) и измерения
времени обучения и предсказания. Реальная реализация расположена
во внутреннем пакете :mod:`project.internal.evaluation.metrics`.
Переэкспорт через текущий модуль позволяет использовать эти
функции без прямого обращения к внутренним модулям.
"""

from __future__ import annotations

from typing import Dict, Tuple, Any

from numpy.typing import NDArray

# Подключаем реализацию из внутреннего пакета project.internal
from project.internal.evaluation.metrics import compute_metrics as _compute_metrics
from project.internal.evaluation.metrics import timed_fit_and_predict as _timed_fit_and_predict

__all__ = ["compute_metrics", "timed_fit_and_predict"]


def compute_metrics(z_true: NDArray, z_pred: NDArray) -> Dict[str, float]:
    """Вычислить ошибки между истинными и предсказанными значениями.

    Параметры
    ----------
    z_true:
        Массив истинных значений.
    z_pred:
        Массив предсказанных значений.

    Возвращает
    -----------
    dict
        Словарь с ключами ``RMSE``, ``MAE``, ``R2``, ``MaxAbs``.
    """
    return _compute_metrics(z_true, z_pred)


def timed_fit_and_predict(
    model: Any,
    XY_train: NDArray,
    z_train: NDArray,
    XY_test: NDArray,
    z_test: NDArray,
) -> Tuple[Dict[str, float], float, float]:
    """Обучить модель и вычислить метрики с измерением времени.

    Параметры
    ----------
    model:
        Объект, реализующий методы ``fit`` и ``predict``.
    XY_train, z_train:
        Обучающие координаты и значения.
    XY_test, z_test:
        Тестовые координаты и значения.

    Возвращает
    -----------
    (metrics, fit_time, pred_time): tuple
        Словарь метрик и времена обучения и предсказания.
    """
    return _timed_fit_and_predict(model, XY_train, z_train, XY_test, z_test)