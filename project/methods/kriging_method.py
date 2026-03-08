"""Гауссовский процесс (кригинговая модель) для аппроксимации поверхности.

Модуль содержит класс :class:`KrigingSurfaceModel`, основанный на
гауссовском процессе (кригинге) для реконструкции поверхности.

Код модели находится в :mod:`project.internal.methods.kriging_method`.
Переэкспорт позволяет импортировать модель следующим образом::

    from project.methods.kriging_method import KrigingSurfaceModel

и работать только с пакетами внутри ``project``.
"""

from __future__ import annotations

# Подключаем реализацию из внутреннего пакета project.internal
from project.internal.methods.kriging_method import KrigingSurfaceModel  # noqa: F401