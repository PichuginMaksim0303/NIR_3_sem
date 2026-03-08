"""Функции ввода‑вывода для проекта.

Этот модуль предоставляет функции для загрузки облаков точек
из формата PLY. Реальная реализация находится во внутреннем
пакете :mod:`project.internal.utils.io`, но доступна под
именем ``project.utils.io``, что позволяет использовать
абсолютные импорты
``from project.utils.io import load_ply_vertices``
независимо от внутренней структуры проекта.
"""

from __future__ import annotations

from typing import Any

# Подключаем реальную реализацию из внутреннего пакета project.internal
from project.internal.utils.io import load_ply_vertices as _load_ply_vertices

__all__ = ["load_ply_vertices"]


def load_ply_vertices(path: str) -> Any:
    """Загрузить PLY‑файл и вернуть массив координат.

    Параметры
    ----------
    path:
        Путь к файлу ``.ply`` с полями ``x``, ``y``, ``z``.

    Возвращает
    -----------
    np.ndarray
        Массив формы ``(N, 3)`` с координатами вершин.
    """
    return _load_ply_vertices(path)