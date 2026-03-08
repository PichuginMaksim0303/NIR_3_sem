"""Построение треугольной сетки и вычисление нормалей.

Этот модуль переэкспортирует функции из внутреннего пакета
:mod:`project.internal.export.mesh_export` для использования в коде
проекта. Он предоставляет функции:

* :func:`grid_to_mesh` — преобразование регулярной сетки в список вершин и
  треугольных граней;
* :func:`compute_normals_from_grid` — вычисление нормалей на регулярной сетке.

Используйте абсолютные импорты ``from project.export.mesh_export import grid_to_mesh``
и ``from project.export.mesh_export import compute_normals_from_grid``.
"""

from __future__ import annotations

# Подключаем реализацию из внутреннего пакета project.internal
from project.internal.export.mesh_export import (
    grid_to_mesh as _grid_to_mesh,
    compute_normals_from_grid as _compute_normals_from_grid,
)

__all__ = ["grid_to_mesh", "compute_normals_from_grid"]


def grid_to_mesh(X, Y, Z):
    """Преобразовать регулярную сетку в вершины и грани.

    Параметры
    ----------
    X, Y, Z:
        Двумерные массивы одинаковой формы с координатами сетки.

    Возвращает
    ---------
    vertices:
        Массив формы (N, 3) с координатами вершин.
    faces:
        Массив формы (M, 3) с индексами вершин для каждой грани.
    """
    return _grid_to_mesh(X, Y, Z)


def compute_normals_from_grid(X, Y, Z):
    """Вычислить нормали для регулярной сетки.

    Параметры
    ----------
    X, Y, Z:
        Двумерные массивы одинаковой формы с координатами сетки.

    Возвращает
    ---------
    normals:
        Массив формы (N, 3) с нормалями в каждой вершине.
    """
    return _compute_normals_from_grid(X, Y, Z)