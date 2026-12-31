from collections import deque

import numpy as np


class Metrics:
    """Метрики агента."""

    def __init__(self, rolling: bool = False, deque_maxlen: int = 100) -> None:
        """Метрики агента."""
        self._rolling = rolling
        self._maxlen = deque_maxlen
        # Награда.
        self._reward = []
        # Дисконтированная награда.
        self._discounted_reward = []
        # Успешные эпизоды.
        self._success = []
        # Время переходного процесса.
        self._step_time = []
        # Скользящее окно.
        if self._rolling:
            self._rolling_reward = deque(maxlen=self._maxlen)
            self._rolling_discounted_reward = deque(maxlen=self._maxlen)
            self._rolling_success = deque(maxlen=self._maxlen)
            self._rolling_step_time = deque(maxlen=self._maxlen)

    def update(self, r: float, discounted_r: float, s: bool, t: float) -> None:
        """Обновление метрик."""
        if not self._rolling:
            self._reward.append(r)
            self._discounted_reward.append(discounted_r)
            self._success.append(s)
            if s:
                self._step_time.append(t)
            else:
                self._step_time.append(-1)
        else:
            # reward
            self._rolling_reward.append(r)
            self._reward.append(np.mean(self._rolling_reward))
            # discounted reward
            self._rolling_discounted_reward.append(discounted_r)
            self._discounted_reward.append(np.mean(self._rolling_discounted_reward))
            # success
            self._rolling_success.append(s)
            self._success.append(np.mean(self._rolling_success))
            # step-time
            if s:
                self._rolling_step_time.append(t)
            else:
                self._rolling_step_time.append(-1)
            self._step_time.append(self._mean_step_time(self._rolling_step_time))

    def reset(self):
        """Сброс метрик."""
        self._reward = []
        self._discounted_reward = []
        self._success = []
        self._step_time = []
        if self._rolling:
            self._rolling_reward = deque(maxlen=self._maxlen)
            self._rolling_discounted_reward = deque(maxlen=self._maxlen)
            self._rolling_success = deque(maxlen=self._maxlen)
            self._rolling_step_time = deque(maxlen=self._maxlen)

    def metrics(self):
        return {
            "reward": self.reward,
            "discounted_reward": self.discounted_reward,
            "success": self.success,
            "step_time": self.step_time,
        }

    @property
    def mean_reward(self) -> float | None:
        if not self._reward:
            return None
        if self._rolling:
            return float(self._reward[-1])
        return float(np.mean(self._reward))

    @property
    def mean_discounted_reward(self) -> float | None:
        if not self._discounted_reward:
            return None
        if self._rolling:
            return float(self._discounted_reward[-1])
        return float(np.mean(self._discounted_reward))

    @property
    def mean_n_success(self) -> float | None:
        if not self._success:
            return None
        if self._rolling:
            return float(self._success[-1])
        return float(np.mean(self._success))

    @property
    def mean_step_time(self) -> float | None:
        if not self._step_time:
            return None
        if self._rolling:
            return float(self._step_time[-1])
        return self._mean_step_time(self._step_time)

    @property
    def reward(self) -> list:
        return self._reward

    @property
    def discounted_reward(self) -> list:
        return self._discounted_reward

    @property
    def success(self) -> list:
        return self._success

    @property
    def step_time(self) -> list:
        return self._step_time

    @staticmethod
    def _mean_step_time(step_time: list | deque) -> float:
        positive_step_time = [t for t in step_time if t > 0]
        if not positive_step_time:
            return -1
        return float(np.mean(positive_step_time))
