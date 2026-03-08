"""Модули оценки качества моделей.

В этом пакете содержатся функции для вычисления метрик,
валидации (hold‑out и k‑fold), исследования устойчивости к шуму
и сравнительных бенчмарков. Функции импортируются из
внутреннего пакета :mod:`project.internal.evaluation` или
реализованы здесь для поддержки командной строки.
Используйте абсолютные импорты, например
``from project.evaluation.validation import run_holdout_validation``.
"""

from .metrics import compute_metrics, timed_fit_and_predict  # noqa: F401
from .validation import run_holdout_validation, run_kfold_validation  # noqa: F401
from .noise_study import run_noise_study  # noqa: F401
from .benchmarks import run_benchmarks  # noqa: F401