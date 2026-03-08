"""B‑сплайн аппроксимация поверхности.

Этот модуль предоставляет класс :class:`BSplineSurfaceModel`,
который инкапсулирует все необходимые операции по построению
поверхности с помощью тензорных B‑сплайнов.

Класс импортируется из внутреннего пакета :mod:`project.internal.methods.bspline`.
Переэкспорт через текущий модуль позволяет писать::

    from project.methods.bspline import BSplineSurfaceModel

Тем самым весь реальный код остаётся внутри ``project.internal``, а
в публичном API нет ссылок на внешние пакеты.
"""

from __future__ import annotations

# Подключаем реализацию из внутреннего пакета project.internal
from project.internal.methods.bspline import BSplineSurfaceModel  # noqa: F401