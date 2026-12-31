from functools import partial
from typing import Any

import numpy as np

from config import Config2D
from environments import Reward2D
from environments.reward2d import BaseReward
from motion import Attitude2D
from utils.angles import angle_error


class Env2D:
    """Среда 2D."""

    def __init__(
        self,
        *,
        max_initial_omega: float = np.deg2rad(10.0),
        max_omega: float = np.deg2rad(20.0),
        action_range: tuple[float, float] = (-1, 1),
        inertia_range: tuple[float, float] = (1, 1000),
        max_simulation_time: float = 500,
        angle_error_threshold: float = np.deg2rad(0.01),
        omega_error_threshold: float = np.deg2rad(0.001),
        reward: Reward2D | None = None,
        angle_normalization: bool = True,
        n_substeps: int = 1,
        h: float = 0.1,
        method: str = "rk4",
        seed: int = 0,
    ) -> None:
        """Среда 2D.

        Args:
            max_initial_omega: максимальная начальная угловая скорость, рад/с
            max_omega: максимально-допустимая угловая скорость во время моделирования эпизода, рад/с
            action_range: диапазон допустимого значения управляющего момента, Н*м
            inertia_range: диапазон допустимого значения момента инерции спутника, кг*м2
            max_simulation_time: максимальное время моделирования одного эпизода, с
            angle_error_threshold: ошибка по углу для успешного завершения эпизода, рад
            omega_error_threshold: ошибка по угловой скорости для успешного завершения эпизода, рад
            reward: функция награды,
            angle_normalization: нормализация угло при моделировании динамики
            n_substeps: количество шагов интегрирования
            h: шаг интегрирования, с
            method: метод решения ОДУ
            seed: `зерно` генератора
        """

        self.max_initial_omega = max_initial_omega
        self.max_omega = max_omega
        self.action_range = action_range
        self.inertia_range = inertia_range
        self.max_simulation_time = max_simulation_time
        self.angle_error_threshold = angle_error_threshold
        self.omega_error_threshold = omega_error_threshold
        self._reward = reward if reward is not None else BaseReward()
        self._rng = np.random.default_rng(seed=seed)

        # Целевой угол.
        self.angle_target = None
        # Текущее время симуляции, с.
        self.time = None
        # Модуль для моделирования углового движения.
        self._att_factory = partial(
            Attitude2D,
            angle_normalization=angle_normalization,
            n_substeps=n_substeps,
            h=h,
            method=method,
        )
        self.att = None
        # Текущая итерация.
        self._iter = None
        # Конец эпизода.
        self.episode_end = False

    @classmethod
    def create(cls, cfg: Config2D) -> "Env2D":
        return cls(
            max_initial_omega=cfg.environment.max_initial_omega,
            max_omega=cfg.environment.max_omega,
            action_range=(-cfg.actuator.torque_max, cfg.actuator.torque_max),
            inertia_range=tuple(cfg.randomization.inertia_range),
            max_simulation_time=cfg.simulation.time,
            angle_error_threshold=cfg.environment.angle_error_threshold,
            omega_error_threshold=cfg.environment.omega_error_threshold,
            reward=Reward2D.create(cfg),
            angle_normalization=cfg.simulation.angle_normalization,
            n_substeps=cfg.solver.n_substeps,
            h=cfg.solver.dt,
            method=cfg.solver.method,
            seed=cfg.randomization.seed,
        )

    def reset(
        self,
        angle: float | None = None,
        omega: float | None = None,
        angle_target: float | None = None,
        inertia: float | None = None,
    ) -> tuple[np.ndarray, bool, bool, dict[str, Any]]:
        """Сброс эпизода."""
        # Время.
        self.time = 0
        # Параметры спутника.
        angle = angle if angle is not None else self._random_angle()
        omega = omega if omega is not None else self._random_omega()
        inertia = inertia if inertia is not None else self._random_inertia()
        self.att = self._att_factory(inertia=inertia, angle=angle, omega=omega)
        # Целевой угол.
        self.angle_target = (
            angle_target if angle_target is not None else self._random_angle()
        )
        # Функция награды.
        self._reward.reset(*self._abs_attitude_errors())
        # Номер итерации.
        self._iter = 0
        # Конец эпизода.
        self.episode_end = False
        # Ошибки по углу и угловой скорости.
        _abs_angle_err, _abs_omega_err = self._abs_attitude_errors()
        # Терминальное и 'оборванное' состояния.
        terminated, terminated_by_spin, truncated = self._episode_status(
            _abs_angle_err, _abs_omega_err
        )
        # Прочая инфа.
        info = {"terminated_by_spin": terminated_by_spin}
        return self._observation(), terminated, truncated, info

    def step(
        self, action: float
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Один шаг эпизода."""
        if self.episode_end:
            raise RuntimeError("Episode has already finished.")
        self._iter += 1
        # Ограничим управляющий момент.
        action = float(np.clip(action, *self.action_range))
        # Моделируем один шаг.
        self.att.step(action)
        # Время.
        self.time = self._iter * self.att.timestep
        # Ошибки по углу и угловой скорости.
        _abs_angle_err, _abs_omega_err = self._abs_attitude_errors()
        # Терминальное и 'оборванное' состояния.
        terminated, terminated_by_spin, truncated = self._episode_status(
            _abs_angle_err, _abs_omega_err
        )
        # Награда.
        reward = self._reward(
            abs_angle_err=_abs_angle_err,
            abs_omega_err=_abs_omega_err,
            action=action,
            terminated=terminated,
            terminated_by_spin=terminated_by_spin,
        )
        # Прочая инфа.
        info = {"terminated_by_spin": terminated_by_spin}
        return self._observation(), reward, terminated, truncated, info

    def _observation(self) -> np.ndarray:
        """Наблюдения.
        Синус/косинус, чтобы не было скачков в наблюдениях.
        Угловая скорость нормирована, чтобы все было примерно в одном масштабе.
        """
        err = angle_error(self.att.angle, self.angle_target)
        return np.array([np.sin(err), np.cos(err), self.att.omega / self.max_omega])

    def _terminated(
        self, abs_angle_err: float, abs_omega_err: float
    ) -> tuple[bool, bool]:
        terminated_by_goal, terminated_by_spin = False, False
        if (
            abs_angle_err < self.angle_error_threshold
            and abs_omega_err < self.omega_error_threshold
        ):
            terminated_by_goal = True
        elif abs(self.att.omega) >= self.max_omega:
            terminated_by_spin = True
        return terminated_by_goal, terminated_by_spin

    def _truncated(self, terminated: bool) -> bool:
        if terminated:
            return False
        if self.time >= self.max_simulation_time:
            return True
        return False

    def _episode_status(
        self, abs_angle_err: float, abs_omega_err: float
    ) -> tuple[bool, bool, bool]:
        # Терминальное состояние.
        terminated_by_goal, terminated_by_spin = self._terminated(
            abs_angle_err, abs_omega_err
        )
        terminated = terminated_by_goal or terminated_by_spin
        # 'Оборванное' состояние.
        truncated = self._truncated(terminated)
        # Конец эпизода.
        if terminated or truncated:
            self.episode_end = True
        return terminated, terminated_by_spin, truncated

    def _abs_attitude_errors(self) -> tuple[float, float]:
        abs_angle_err = abs(angle_error(self.att.angle, self.angle_target))
        abs_omega_err = abs(self.att.omega)
        return abs_angle_err, abs_omega_err

    def _random_angle(self) -> float:
        """Случайный угол в диапазоне [-pi, pi])."""
        return float(self._rng.uniform(-np.pi, np.pi))

    def _random_omega(self) -> float:
        """Случайная угловая скорость."""
        return float(self._rng.uniform(-self.max_initial_omega, self.max_initial_omega))

    def _random_inertia(self) -> float:
        """Случайный момент инерации.
        Чтобы более равномерное покрытие было, семплируем на логарифмическом масштабе.
        """
        return float(np.exp(self._rng.uniform(*np.log(self.inertia_range))))

    @property
    def rng(self):
        return self._rng

    @property
    def iter(self):
        return self._iter
