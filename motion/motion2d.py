import numpy as np

from config.config2d import Config2D
from solver import Solver
from utils.angles import normalize_angle


class Attitude2D:
    """Динамика плоского вращательного движения."""

    def __init__(
        self,
        inertia: float,
        angle: float = 0.0,
        omega: float = 0.0,
        angle_normalization: bool = True,
        n_substeps: int = 1,
        h: float = 0.1,
        method: str = "rk4",
    ) -> None:
        """Динамика плоского вращательного движения.

        Args:
            inertia: момент инерции, кг*м2
            angle: угол, рад
            omega: угловая скорость, рад/с
            angle_normalization: нормализация угла
            n_substeps: количество шагов
            h: шаг интегрирования диффуров, с
            method: метод интегрирования диффуров
        """
        self.inertia = inertia
        self.angle = angle
        self.omega = omega
        self.angle_normalization = angle_normalization
        self.n_substeps = n_substeps
        self._solver = Solver(f=self._rhs, h=h, method=method)

    @classmethod
    def create(cls, cfg: Config2D) -> "Attitude2D":
        return cls(
            inertia=cfg.spacecraft.inertia,
            angle=cfg.initial_state.angle,
            omega=cfg.initial_state.omega,
            angle_normalization=cfg.simulation.angle_normalization,
            n_substeps=cfg.solver.n_substeps,
            h=cfg.solver.dt,
            method=cfg.solver.method,
        )

    def step(self, torque: float) -> None:
        """Расчет следующего шага угловой ориентации.

        Args:
            torque: суммарный внешний механический момент, Н*м.
        """
        t = 0  # нигде не используется пока, поэтому ноль по умолчанию.
        y = self.state
        for i in range(self.n_substeps):
            y = self._solver.step(t, y, extras={"torque": torque})
        self.angle = y[0]
        self.omega = y[1]
        if self.angle_normalization:
            self.angle = normalize_angle(self.angle)

    def _rhs(self, t: float, y: np.ndarray, torque: float) -> np.ndarray:
        """Правая часть дифуров для плоского движения.

        Система уравнений:

          dfi / dt = w,
          dw / dt  = M / I,

        где fi - угол,
        w - угловая скорость,
        M - механический момент,
        I - момент инерации.
        """
        omega = y[1]
        dydt = np.empty(y.size)
        dydt[0] = omega
        dydt[1] = torque / self.inertia
        return dydt

    @property
    def momentum(self) -> float:
        """Кинетический момент, Н*м*с."""
        return self.inertia * self.omega

    @property
    def kinetic_energy(self) -> float:
        """Кинетическая энергия, Дж."""
        return self.inertia * self.omega**2 / 2

    @property
    def state(self) -> np.ndarray:
        """Вектор-состояния: угол и угловая скорость.

        Все в радианах.
        """
        return np.array([self.angle, self.omega])

    @property
    def timestep(self):
        """Шаг обновления вектора состояния, с."""
        return self._solver.h * self.n_substeps
