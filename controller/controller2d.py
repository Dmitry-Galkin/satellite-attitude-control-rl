from abc import ABC, abstractmethod
from dataclasses import dataclass, field, fields

import numpy as np

from config import Config2D
from utils.angles import angle_error


@dataclass
class Controller2D(ABC):
    """Базовый класс законов управления."""

    # Пропорциональный коэффициент.
    kp: float = 1.0
    # Дифференциальный коэффициент.
    kd: float = 10.0

    @classmethod
    def create(cls, cfg: Config2D) -> "Controller2D":
        controller_cls = _CONTROLLER_MAP[cfg.controller.type]
        params = {
            "kp": cfg.controller.pd.kp,
            "kd": cfg.controller.pd.kd,
            "dead_zone": cfg.controller.relay.dead_zone,
            "hysteresis": cfg.controller.relay.hysteresis,
            "inertia": cfg.spacecraft.inertia,
            "u_max": cfg.actuator.torque_max,
            "auto_pd_coeffs": cfg.controller.pd.auto_pd_coeffs,
            "w0": cfg.controller.pd.w0,
            "zeta": cfg.controller.pd.zeta,
        }
        init_names = {f.name for f in fields(controller_cls) if f.init}
        filtered = {k: v for k, v in params.items() if k in init_names}
        return controller_cls(**filtered)

    def __call__(
        self,
        angle: float,
        omega: float,
        angle_target: float,
        use_raw_values: bool = False,
    ) -> float:
        return self.compute(angle, omega, angle_target, use_raw_values)

    @abstractmethod
    def compute(
        self,
        angle: float,
        omega: float,
        angle_target: float,
        use_raw_values: bool = False,
    ) -> float: ...

    def pd_signal(
        self,
        angle: float,
        omega: float,
        angle_target: float,
        use_raw_values: bool = False,
    ) -> float:
        if use_raw_values:
            ang_err = angle
        else:
            ang_err = angle_error(angle, angle_target)
        # Т.к. приводим угловую скорость к нулю, то считаем,
        # что ошибка по угловой скорости равна самой угловой скорости.
        return self.kp * ang_err + self.kd * omega

    def reset(self) -> None: ...

    def on_episode_start(self, *args, **kwargs) -> None:
        self.reset()


@dataclass
class PDController(Controller2D):
    """ПД-регулятор."""

    # Расчет коэффициентов регулятора
    # по желаемым характеристикам переходного процесса.
    auto_pd_coeffs: bool = False
    # Момент инерации.
    inertia: float | None = None
    # Собственная частота замкнутой системы, рад/с;
    # примерно равна 1/T, где T - желаемое время переходного процесса.
    w0: float = 0.2
    # Коэффициент демпфирования.
    zeta: float = 0.707

    def __post_init__(self):
        if self.auto_pd_coeffs:
            if self.inertia is None:
                raise ValueError("inertia should be set")
            self.kp = self.inertia * self.w0**2
            self.kd = 2 * self.zeta * self.w0 * self.inertia

    def compute(
        self,
        angle: float,
        omega: float,
        angle_target: float,
        use_raw_values: bool = False,
    ) -> float:
        return -self.pd_signal(angle, omega, angle_target, use_raw_values)


@dataclass
class BangBangController(Controller2D):
    """Релейное управление."""

    # Зона нечувствительности.
    dead_zone: float = 0.0
    # Гистерезис.
    hysteresis: float = 0.0

    # Предыдущее значение сигнала управления.
    _sig_prev: float = field(default=0.0, init=False)

    def compute(
        self,
        angle: float,
        omega: float,
        angle_target: float,
        use_raw_values: bool = False,
    ) -> float:
        sig = self.pd_signal(angle, omega, angle_target, use_raw_values)
        return self.relay(sig)

    def relay(self, sig: float) -> float:
        """Релейный закон с гистерезисом."""
        if abs(sig) < self.dead_zone - self.hysteresis:
            sig = 0.0
        elif abs(sig) >= self.dead_zone:
            sig = float(np.sign(sig))
        else:
            sig = self._sig_prev
        self._sig_prev = sig
        return float(-sig)

    def reset(self) -> None:
        self._sig_prev = 0.0


@dataclass
class TimeOptimalController(BangBangController):
    """Оптимальное по времени управление."""

    # Максимальный управляющий момент.
    u_max: float | None = None
    # Момент инерации.
    inertia: float | None = None

    def __post_init__(self):
        if self.u_max is None or self.inertia is None:
            raise ValueError("u_max and inertia should be set")

    def on_episode_start(
        self,
        angle: float,
        omega: float,
        angle_target: float,
    ) -> None:
        super().on_episode_start(angle, omega, angle_target)
        self.kp = 1.0
        acc = self.u_max / self.inertia
        ang_err = angle_error(angle, angle_target)
        self.kd = float(np.sqrt(abs(ang_err) / 4 / acc + omega**2 / 8 / acc**2))


_CONTROLLER_MAP = {
    "pd": PDController,
    "bang-bang": BangBangController,
    "time-optimal": TimeOptimalController,
}
