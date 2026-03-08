"""Функции для сохранения данных в формате PLY.

Этот модуль использует реализацию экспортёров из внутреннего
пакета :mod:`project.internal.export.ply_export` и переэкспортирует
их под простыми именами. Используйте функции этого модуля для
записи регулярных сеток точек и треугольных сеток в PLY. Это
позволяет использовать абсолютные импорты
``from project.export.ply_export import save_point_cloud_ply``.
"""

from __future__ import annotations

# Подключаем реализацию из внутреннего пакета project.internal
from project.internal.export.ply_export import (
    save_point_cloud_ply as _save_point_cloud_ply,
    save_mesh_ply as _save_mesh_ply,
)

__all__ = ["save_point_cloud_ply", "save_mesh_ply"]


def save_point_cloud_ply(path: str, X, Y, Z) -> None:
    """Сохранить регулярную сетку точек в PLY.

    Параметры
    ----------
    path:
        Путь до файла вывода.
    X, Y, Z:
        Массивы формы (m, n), содержащие координаты сетки.
    """
    _save_point_cloud_ply(path, X, Y, Z)


def save_mesh_ply(path: str, vertices, faces, normals=None) -> None:
    """Сохранить треугольную сетку в PLY.

    Параметры
    ----------
    path:
        Путь до файла вывода.
    vertices:
        Массив формы (N, 3) с координатами вершин.
    faces:
        Массив формы (M, 3) с индексами вершин.
    normals:
        Необязательный массив формы (N, 3) с нормалями.
    """
    _save_mesh_ply(path, vertices, faces, normals)