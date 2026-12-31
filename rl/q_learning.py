from collections import defaultdict
from dataclasses import dataclass
from functools import partial

import numpy as np
from tqdm import tqdm

from config import Config2D
from controller import Controller2D
from environments import Env2D
from rl import Metrics
from rl.saver import ExperimentSaver
from rl.scheduler import Scheduler
from utils.angles import rad2deg


@dataclass
class Expert:
    mode: str = "off"
    eps: float = 0.2
    warmup_episodes: int = 1_000
    controller: Controller2D | None = None


class QLearning:
    """Алгоритм Q-learning."""

    def __init__(
        self,
        env: Env2D,
        action_space: tuple[int | float, ...],
        gamma: float = 0.99,
        alpha_scheduler: Scheduler = Scheduler("power", 0.1),
        expert: Expert = Expert(),
        discretization_type: str = "linear",
        random_inertia: bool = False,
        inertia: float = 100,
    ) -> None:
        """Алгоритм Q-learning."""
        # Среда.
        self.env = env
        # Возможные действия агента.
        self.action_space = action_space
        # Размер пространства действий.
        self.action_dim = len(self.action_space)
        # Коэффициент дисконтирования.
        self.gamma = gamma
        # Планировщик шага обучения.
        self.alpha_scheduler = alpha_scheduler
        # Эксперт.
        self.expert = expert
        # Тип дискретизации состояния.
        if discretization_type == "linear":
            self.discr = self._linear_state_discretization
        else:
            self.discr = self._nonlinear_state_discretization
        # Момент инерации спутника.
        self.random_inertia = random_inertia
        self.inertia = inertia
        # Метрики.
        self.train_metrics = Metrics(rolling=True)
        self.val_metrics = Metrics(rolling=False)
        # Матрица Q(s, a).
        self.Q = defaultdict(partial(np.zeros, self.action_dim))
        # Матрица частоты посещений состояний.
        self.visits = defaultdict(partial(np.zeros, self.action_dim))
        # saver.
        self._saver = None

    @classmethod
    def create(cls, cfg: Config2D) -> "QLearning":
        return cls(
            env=Env2D.create(cfg),
            action_space=(-cfg.actuator.torque_max, 0, cfg.actuator.torque_max),
            gamma=cfg.learning.gamma,
            alpha_scheduler=Scheduler(
                mode=cfg.learning.q_learning.alpha_scheduler_mode,
                initial=cfg.learning.q_learning.alpha,
                minimum=cfg.learning.q_learning.alpha_min,
                decay=cfg.learning.q_learning.alpha_decay,
                period=cfg.learning.q_learning.alpha_decay_period,
            ),
            expert=Expert(
                mode=cfg.learning.expert.mode,
                eps=cfg.learning.expert.eps,
                warmup_episodes=cfg.learning.expert.warmup_episodes,
                controller=Controller2D.create(cfg),
            ),
            discretization_type=cfg.learning.q_learning.discretization_type,
            random_inertia=cfg.randomization.random_inertia,
            inertia=cfg.spacecraft.inertia,
        )

    def get_expert_action(self, obs: np.ndarray) -> int:
        """Действие агента."""
        angle_error = np.atan2(obs[0], obs[1])
        omega_error = obs[2] * self.env.max_omega
        signal = self.expert.controller(
            angle=angle_error,
            omega=omega_error,
            angle_target=0,
            use_raw_values=True,
        )
        action_index = int(np.argmin(np.abs(np.array(self.action_space) - signal)))
        return action_index

    def get_action(
        self,
        sd: tuple[int, int],
        obs: np.ndarray,
        eps: float,
        episode: int,
        train: bool,
    ) -> tuple[int | float, int]:
        """Действие."""
        if not train:
            action_index = int(np.argmax(self.Q.get(sd, 0)))
        elif self.expert.mode == "warmup" and episode <= self.expert.warmup_episodes:
            action_index = self.get_expert_action(obs=obs)
        elif self.env.rng.random() >= eps:
            # Использование get не создает пару key-value в defaultdict.
            action_index = int(np.argmax(self.Q.get(sd, 0)))
        else:
            if (
                self.expert.mode == "random"
                and self.env.rng.random() <= self.expert.eps
            ):
                action_index = self.get_expert_action(obs=obs)
            else:
                action_index = self.env.rng.choice(self.action_dim)
        action = self.action_space[action_index]
        return action, action_index

    def update(
        self,
        sd: tuple[int, int],
        sd_next: tuple[int, int],
        r: float,
        action_index: int,
        terminated: bool,
        episode: int,
    ) -> None:
        """Обновление матрицы Q."""
        if terminated:
            td_target = r
        else:
            td_target = r + self.gamma * np.max(self.Q[sd_next])
        # Обновление матрицы Q.
        alpha = self.alpha_scheduler(
            episode=episode, n_visits=self.visits[sd][action_index]
        )
        self.Q[sd][action_index] += alpha * (td_target - self.Q[sd][action_index])
        # Обновляем матрицу посещений.
        self.visits[sd][action_index] += 1

    def one_episode(
        self, eps: float, episode: int = 0, train: bool = True
    ) -> tuple[float, float, bool]:
        """Один эпизод."""
        if self.random_inertia:
            obs, terminated, truncated, info = self.env.reset()
        else:
            obs, terminated, truncated, info = self.env.reset(inertia=self.inertia)
        if self.expert.controller is not None:
            self.expert.controller.reset()
        total_reward, total_discounted_reward = 0.0, 0.0
        sd = self.discr(obs)
        while not terminated and not truncated:
            action, action_index = self.get_action(
                sd, obs=obs, eps=eps, episode=episode, train=train
            )
            obs_next, reward, terminated, truncated, info = self.env.step(action)
            sd_next = self.discr(obs_next)
            total_reward += reward
            total_discounted_reward += self.gamma ** (self.env.iter - 1) * reward
            if train:
                self.update(sd, sd_next, reward, action_index, terminated, episode)
            sd = sd_next
            obs = obs_next
        # Успешно ли завершился эпизод.
        success = terminated and not info["terminated_by_spin"]
        return total_reward, total_discounted_reward, success

    def train(
        self,
        n_train_episodes: int = 10_000,
        n_val_episodes: int = 1_000,
        val_step: int = 2_000,
        eps_scheduler: Scheduler = Scheduler("step", 0.99),
        *,
        save_results: bool = False,
        experiment_name: str = None,
    ) -> None:
        """Тренировка агента."""

        if save_results:
            self._saver = ExperimentSaver(
                algorithm_name="q_learning",
                experiment_name=experiment_name,
            )
            self._saver.copy_file(source="config2d.toml", filename="config2d.toml")

        pbar = tqdm(range(1, n_train_episodes + 1))

        for episode in pbar:
            if self.expert.mode == "warmup":
                if episode <= self.expert.warmup_episodes:
                    _episode = 0
                else:
                    _episode = episode - self.expert.warmup_episodes
            else:
                _episode = episode

            # Исследование среды.
            eps = eps_scheduler(episode=_episode)

            # Моделирование одного эпизода.
            r, discounted_r, s = self.one_episode(eps, episode)
            self.train_metrics.update(r, discounted_r, s, t=self.env.time)

            if episode % val_step == 0:
                val_result = self.validate(n_val_episodes)
                self.val_metrics.update(*val_result)
                # Промежуточное сохранение результатов.
                if save_results:
                    self._save_results()

            # Отобразим метрики в прогресс-баре.
            self._pbar_set_postfix(pbar)

        # Сохранение результатов.
        if save_results:
            self._save_results()

    def validate(self, n_episodes: int) -> tuple[float, float, float, float]:
        """Валидация политики."""
        m = Metrics(rolling=False)
        for i in range(n_episodes):
            r, discounted_r, s = self.one_episode(eps=0.0, train=False)
            m.update(r, discounted_r, s, self.env.time)
        return (
            m.mean_reward,
            m.mean_discounted_reward,
            m.mean_n_success,
            m.mean_step_time,
        )

    def _linear_state_discretization(
        self,
        state: np.ndarray,
        n_round_angle: int = 0,
        n_round_omega: int = 1,
    ) -> tuple[int, int]:
        """Линейная дискретизация пространства."""
        # Угол.
        i_angle = int(round(rad2deg(np.atan2(state[0], state[1])) * 10**n_round_angle))
        # Угловая скорость.
        i_omega = int(round(rad2deg(state[2] * self.env.max_omega) * 10**n_round_omega))
        return i_angle, i_omega

    def _nonlinear_state_discretization(
        self,
        state: np.ndarray,
        num_bins: int = 40,
        power: float = 0.1,
        n_round_angle: int = 0,
        n_round_omega: int = 1,
    ) -> tuple[int, int]:
        """Нелинейная дискретизация пространства.

        Ближе к нулю - шаг меньше.

        Позволяет сделать сетку меньше из предположения,
        что управление менее чувствительно к небольшому изменению состояния при больших ошибках.
        Но все равно такое огрубление сетки может приводит к ошибкам
        в определении точного момента переключения управления.
        """
        # Угол.
        angle_error = rad2deg(np.atan2(state[0], state[1]))
        norm = angle_error / 180.0
        scaled = np.sign(norm) * (np.abs(norm) ** power)
        i_angle = int(round(np.round(scaled * num_bins * 10**n_round_angle)))
        # Угловая скорость.
        omega_error = state[2]  # она и так уже нормирована
        scaled = np.sign(omega_error) * (np.abs(omega_error) ** power)
        i_omega = int(round(np.round(scaled * num_bins * 10**n_round_omega)))
        return i_angle, i_omega

    def _pbar_set_postfix(self, pbar: tqdm) -> None:
        """Отображение текущих меток в прогресс-баре."""
        pbar.set_postfix(
            {
                "train": {
                    "reward": round(self.train_metrics.mean_reward),
                    "discounted_reward": round(
                        self.train_metrics.mean_discounted_reward
                    ),
                    "n-success": round(self.train_metrics.mean_n_success, 2),
                    "step-time": round(self.train_metrics.mean_step_time),
                },
                "val": {
                    "reward": round(self.val_metrics.reward[-1]),
                    "discounted_reward": round(
                        self.val_metrics.discounted_reward[-1],
                    ),
                    "n-success": round(self.val_metrics.success[-1], 2),
                    "step-time": round(self.val_metrics.step_time[-1]),
                }
                if self.val_metrics.reward
                else "",
            }
        )

    def _save_results(self) -> None:
        """Сохранение результатов."""
        self._saver.save_pickle(data=self.Q, filename="Q.pkl")
        self._saver.save_pickle(
            data=self.train_metrics.metrics(), filename="train_metrics.pkl"
        )
        self._saver.save_pickle(
            data=self.val_metrics.metrics(), filename="val_metrics.pkl"
        )
