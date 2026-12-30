from types import MappingProxyType
from typing import Callable, Concatenate

import numpy as np

# Форма правых частей дифуров.
RHS = Callable[Concatenate[float, float | np.ndarray, ...], float | np.ndarray]
# Отсутствие дополнительных параметров в правых частях.
NO_EXTRAS = MappingProxyType({})


class Solver:
    """Решатель дифуров."""

    def __init__(self, f: RHS, h: float = 0.1, method: str = "rk4") -> None:
        """Решатель дифуров.

        Args:
            f: фунцкия правых частей
            h: шаг интегрирования, с
            method: метод интегрирования
        """
        self._f = f
        self._h = h
        self._solver = self._solver_method(method)

    def step(
        self,
        t: float,
        y: float | np.ndarray,
        h: float | None = None,
        extras: dict[str, float] = NO_EXTRAS,
    ) -> float | np.ndarray:
        """Интегрирование на один шаг `h` вперед.

        Args:
            t: текущее время, с
            y: текущий вектор состояния
            h: шаг интегрирования, с
            extras: дополнительные параметры

        Returns:
            Вектор состояния в момент времени `t + h`
        """
        h = self.h if h is None else h
        y_next = self._solver(t, y, h, extras)
        return y_next

    def _solver_method(self, method: str) -> Callable:
        """Метод интегрирования."""
        if method == "euler":
            return self._euler
        elif method == "rk4":
            return self._rk4
        else:
            raise KeyError(f"solver method {method} not supported.")

    def _euler(
        self,
        t: float,
        y: float | np.ndarray,
        h: float,
        extras: dict[str, float] = NO_EXTRAS,
    ) -> float | np.ndarray:
        """Простой метод Эйлера."""
        y_next = y + h * self._f(t, y, **extras)
        return y_next

    def _rk4(
        self,
        t: float,
        y: float | np.ndarray,
        h: float,
        extras: dict[str, float] = NO_EXTRAS,
    ) -> float | np.ndarray:
        """Метод Рунге-Кутты 4-го порядка."""
        k1 = self._f(t, y, **extras)
        k2 = self._f(t + h / 2, y + k1 * h / 2, **extras)
        k3 = self._f(t + h / 2, y + k2 * h / 2, **extras)
        k4 = self._f(t + h, y + k3 * h, **extras)
        y_next = y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        return y_next

    @property
    def h(self) -> float:
        """Шаг интегрирования, с."""
        return self._h
