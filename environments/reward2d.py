from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import partial

from config import Config2D


class Reward2D(ABC):
    @classmethod
    def create(cls, cfg: Config2D) -> "Reward2D":
        if cfg.reward.shaped:
            reward_cls = partial(ShapedBaseReward, gamma=cfg.learning.gamma)
        else:
            reward_cls = BaseReward
        return reward_cls(
            w_angle=cfg.reward.w_angle,
            w_omega=cfg.reward.w_omega,
            w_effort=cfg.reward.w_effort,
            w_time=cfg.reward.w_time,
            goal_bonus=cfg.reward.goal_bonus,
            spin_penalty=cfg.reward.spin_penalty,
        )

    @abstractmethod
    def __call__(
        self,
        abs_angle_err: float,
        abs_omega_err: float,
        action: float,
        terminated: bool,
        terminated_by_spin: bool,
    ) -> float: ...

    def reset(self, *args) -> None: ...


@dataclass
class BaseReward(Reward2D):
    """Базовый класс награды."""

    # Удельные веса для штрафов.
    w_angle: float = 1.0
    w_omega: float = 2.0
    w_effort: float = 0.0
    w_time: float = 0.0
    # Поощрение за достижение цели.
    goal_bonus: float = 100.0
    # Штраф за раскручивание.
    # Чтобы агенту не было выгодно
    # побыстрее завершить эпизод, сильно раскрутившись
    spin_penalty: float = 500.0

    def __call__(
        self,
        abs_angle_err: float,
        abs_omega_err: float,
        action: float,
        terminated: bool,
        terminated_by_spin: bool,
    ) -> float:
        r = -(
            self.w_angle * abs_angle_err
            + self.w_omega * abs_omega_err
            + self.w_time
            + self.w_effort * abs(action)
        )
        if terminated_by_spin:
            r -= self.spin_penalty
        elif terminated:
            r += self.goal_bonus
        return float(r)


@dataclass
class ShapedBaseReward(BaseReward):
    """Reward shaping."""

    # Коэффициент дисконтирования.
    gamma: float = 0.99
    # Предыдущие значения ошибок по углу и угловой скорости.
    abs_angle_err_prev: float | None = None
    abs_omega_err_prev: float | None = None

    def __call__(
        self,
        abs_angle_err: float,
        abs_omega_err: float,
        action: float,
        terminated: bool,
        terminated_by_spin: bool,
    ) -> float:
        r = super().__call__(
            abs_angle_err, abs_omega_err, action, terminated, terminated_by_spin
        )
        r += self.shaping(abs_angle_err, abs_omega_err, terminated)
        return float(r)

    def reset(self, *args):
        self.abs_angle_err_prev = args[0]
        self.abs_omega_err_prev = args[1]

    def shaping(
        self,
        abs_angle_err: float,
        abs_omega_err: float,
        terminated: bool,
    ) -> float:
        """Ng's Potential-Based Reward Shaping."""
        if terminated:
            f = self.abs_angle_err_prev
            f += self.abs_omega_err_prev
        else:
            f = self.abs_angle_err_prev - self.gamma * abs_angle_err
            f += self.abs_omega_err_prev - self.gamma * abs_omega_err
        self.abs_angle_err_prev = abs_angle_err
        self.abs_omega_err_prev = abs_omega_err
        return f
