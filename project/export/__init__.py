"""Экспортные функции для форматов PLY и OBJ.

Этот пакет предоставляет вспомогательные функции для сохранения
поверхностей в различных форматах. Функции переэкспортируют
реализации из внутреннего пакета :mod:`project.internal.export`,
чтобы код проекта мог использовать абсолютные импорты
``from project.export ...``.

Содержит:

* :func:`save_point_cloud_ply` — сохранение регулярной сетки точек в PLY;
* :func:`save_mesh_ply` — сохранение треугольной сетки в PLY;
* :func:`grid_to_mesh` — построение треугольной сетки из регулярной сетки;
* :func:`compute_normals_from_grid` — вычисление нормалей по сетке;
* :func:`save_mesh_obj` — экспорт треугольной сетки в OBJ (с опциональными нормалями).
"""

from __future__ import annotations

# Переэкспортируем функции PLY‑экспорта
from .ply_export import save_point_cloud_ply, save_mesh_ply  # noqa: F401

# Переэкспортируем функции генерации сетки и нормалей
from .mesh_export import grid_to_mesh, compute_normals_from_grid  # noqa: F401

# Экспорт OBJ
from .obj_export import save_mesh_obj  # noqa: F401

__all__ = [
    "save_point_cloud_ply",
    "save_mesh_ply",
    "grid_to_mesh",
    "compute_normals_from_grid",
    "save_mesh_obj",
]