"""Простые средства профилирования.

Этот модуль предоставляет контекстный менеджер ``timing`` для
измерения времени выполнения блоков кода. Реальная реализация
находится во внутреннем пакете :mod:`project.internal.utils.profiling`,
но доступна через импорт
``from project.utils.profiling import timing``. Это позволяет
измерять время без прямого доступа к внутренним модулям.
"""

from __future__ import annotations

from typing import Dict, Generator

# Подключаем реальную реализацию из внутреннего пакета project.internal
from project.internal.utils.profiling import timing as _timing

__all__ = ["timing"]


def timing(section: str, timings: Dict[str, float]) -> Generator[None, None, None]:
    """Контекстный менеджер для измерения времени кода.

    Параметры
    ----------
    section:
        Имя секции, которое будет использовано как ключ в словаре ``timings``.
    timings:
        Словарь, куда будет добавлено накопленное время выполнения секции.

    Возвращает
    -----------
    Контекстный менеджер без возвращаемого значения.
    """
    return _timing(section, timings)