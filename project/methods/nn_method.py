"""Нейронная сеть (MLP) для аппроксимации поверхности.

Модуль предоставляет класс :class:`MLPSurfaceModel`, основанный на
многослойном персептроне (MLP) для аппроксимации поверхности.

Реальная реализация хранится в :mod:`project.internal.methods.nn_method`.
Благодаря переэкспорту вы можете импортировать модель так::

    from project.methods.nn_method import MLPSurfaceModel

и полностью работать внутри пакета ``project``.
"""

from __future__ import annotations

# Подключаем реализацию из внутреннего пакета project.internal
from project.internal.methods.nn_method import MLPSurfaceModel  # noqa: F401