"""Экспорт треугольной сетки в формат OBJ.

Формат OBJ является простым текстовым форматом для описания треугольных
моделей. Этот модуль предоставляет функцию ``save_mesh_obj`` для
сохранения вершин, нормалей и граней в OBJ. Нормали опциональны.

Пример использования::

    from project.export.obj_export import save_mesh_obj
    save_mesh_obj("model.obj", vertices, faces, normals)
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.typing import NDArray

__all__ = ["save_mesh_obj"]


def save_mesh_obj(
    path: str,
    vertices: NDArray[np.floating],
    faces: NDArray[np.integer],
    normals: Optional[NDArray[np.floating]] = None,
) -> None:
    """Сохранить треугольную сетку в формате OBJ.

    Параметры
    ----------
    path:
        Путь до выходного файла.
    vertices:
        Массив формы (N, 3) с координатами вершин (float).
    faces:
        Массив формы (M, 3) с индексами вершин (int, 0‑индексация).
    normals:
        Необязательный массив формы (N, 3) с нормалями. Если указан,
        то normals будут добавлены в файл и использованы в описании граней.
    """
    # Перепишем индексы в OBJ‑формат (1‑индексация)
    faces_1 = faces.astype(np.int64) + 1

    with open(path, "w", encoding="utf-8") as f:
        # Пишем заголовок
        f.write("# OBJ файл, созданный project.export.obj_export\n")
        # Записываем вершины
        for v in vertices:
            f.write(f"v {v[0]} {v[1]} {v[2]}\n")
        # Записываем нормали, если они есть
        if normals is not None:
            for n in normals:
                f.write(f"vn {n[0]} {n[1]} {n[2]}\n")
        # Записываем грани. Если есть нормали, используем формат v//vn
        for face in faces_1:
            if normals is not None:
                f.write(
                    f"f {face[0]}//{face[0]} {face[1]}//{face[1]} {face[2]}//{face[2]}\n"
                )
            else:
                f.write(f"f {face[0]} {face[1]} {face[2]}\n")