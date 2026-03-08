"""Полиномиальная регрессия для аппроксимации поверхности.

Модуль содержит класс :class:`PolynomialSurfaceModel`, реализующий
поверхностную аппроксимацию на основе полиномиальной регрессии.

Реальная реализация располагается в модуле
:mod:`project.internal.methods.poly_method`. Благодаря этому
переэкспорту вы можете импортировать модель следующим образом::

    from project.methods.poly_method import PolynomialSurfaceModel

и не зависеть от внешних пакетов.
"""

from __future__ import annotations

# Подключаем реализацию из внутреннего пакета project.internal
from project.internal.methods.poly_method import PolynomialSurfaceModel  # noqa: F401