"""RBF‑метод аппроксимации поверхности.

В данном модуле доступен класс :class:`RBFSurfaceModel`, который
реализует аппроксимацию поверхности с использованием радиальных
базисных функций (RBF).

Реальная реализация находится в пакете :mod:`project.internal.methods.rbf_method`.
Благодаря переэкспорту можно импортировать модель так::

    from project.methods.rbf_method import RBFSurfaceModel

и при этом не зависит от каких‑либо внешних пакетов.
"""

from __future__ import annotations

# Подключаем реализацию из внутреннего пакета project.internal
from project.internal.methods.rbf_method import RBFSurfaceModel  # noqa: F401