import numpy as np

from config import Config2D


class DummyActuator:
    """Простой исполнительный орган."""

    def __init__(self, torque_max: float) -> None:
        self.torque_max = torque_max

    @classmethod
    def create(cls, cfg: Config2D) -> "DummyActuator":
        return cls(torque_max=cfg.actuator.torque_max)

    def __call__(self, sig: float) -> float:
        """Управляющий момент.

        Момент равен сигналу управления с ограничением
        по максимальному значению.

        Args:
            sig: сигнал управления, у.е.

        Returns:
            Управляющий момент, Н*м
        """
        return np.clip(sig, -self.torque_max, self.torque_max)
