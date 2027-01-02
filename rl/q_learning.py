from collections import defaultdict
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


class Expert:
    """Эксперт."""

    def __init__(
        self,
        controller: Controller2D,
        action_space: tuple[int | float, ...],
        max_omega: float,
    ) -> None:
        """Инициализация эксперта.

        Args:
            controller: контроллер (эксперт)
            action_space: пространство возможных действий агента
            max_omega: максимальная угловая скорость среды, рад/с
        """
        self.controller = controller
        self.action_space = np.array(action_space)
        self.max_omega = max_omega

    def reset(self) -> None:
        self.controller.reset()

    def __call__(self, obs: np.ndarray) -> int:
        """Действие эксперта."""
        # Ошибки по углу и угловой скорости.
        angle_error = np.atan2(obs[0], obs[1])
        omega_error = obs[2] * self.max_omega
        # Сигнал управления.
        signal = self.controller(
            angle=angle_error,
            omega=omega_error,
            angle_target=0,  # не играет роли
            use_raw_values=True,
        )
        # Индекс действия.
        action_index = int(np.argmin(np.abs(self.action_space - signal)))
        return action_index


class ExplorationPolicy:
    """Исследование среды."""

    def __init__(
        self,
        eps_scheduler: Scheduler,
        rng: np.random.Generator,
        expert: Expert | None = None,
        expert_mode: str = "off",
        expert_probability: float = 0.0,
        expert_warmup_episodes: int = 0,
    ) -> None:
        """Исследование среды."""
        self.eps_scheduler = eps_scheduler
        self.rng = rng
        self.expert = expert
        self.expert_mode = expert_mode
        self.expert_probability = expert_probability
        self.expert_warmup_episodes = expert_warmup_episodes
        self.eps = None
        self._warm_up = None

    def get_action(
        self,
        obs: np.ndarray,
        q_values: np.ndarray,
    ) -> int:
        """Действие."""
        if self._warm_up:
            action_index = self.expert(obs=obs)
        elif self.rng.random() >= self.eps:
            # Использование get не создает пару key-value в defaultdict.
            action_index = int(np.argmax(q_values))
        else:
            if (
                self.expert_mode == "random"
                and self.rng.random() <= self.expert_probability
            ):
                action_index = self.expert(obs=obs)
            else:
                action_index = self.rng.choice(q_values.size)
        return action_index

    def on_episode_start(self, episode: int) -> None:
        """Дейстивия при старте эпизода."""
        _episode = episode
        if self.expert_mode == "warmup":
            _episode = max(0, episode - self.expert_warmup_episodes)
        # Исследование среды.
        self.eps = self.eps_scheduler(episode=_episode)
        # Продолжается ли 'прогрев'.
        self._warm_up = (
            self.expert_mode == "warmup" and episode <= self.expert_warmup_episodes
        )
        # Перезагрузка эксперта.
        if self.expert is not None:
            self.expert.reset()


class QLearning:
    """Алгоритм Q-learning."""

    def __init__(
        self,
        env: Env2D,
        action_space: tuple[int | float, ...],
        alpha_scheduler: Scheduler,
        exploration_policy: ExplorationPolicy,
        gamma: float = 0.99,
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
        self.exploration_policy = exploration_policy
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
        alpha_scheduler = Scheduler(
            mode=cfg.learning.q_learning.alpha_scheduler_mode,
            initial=cfg.learning.q_learning.alpha,
            minimum=cfg.learning.q_learning.alpha_min,
            decay=cfg.learning.q_learning.alpha_decay,
            period=cfg.learning.q_learning.alpha_decay_period,
        )
        eps_scheduler = Scheduler(
            mode=cfg.learning.exploration.eps_scheduler_mode,
            initial=cfg.learning.exploration.eps,
            minimum=cfg.learning.exploration.eps_min,
            decay=cfg.learning.exploration.eps_decay,
            period=cfg.learning.exploration.eps_decay_period,
        )
        env = Env2D.create(cfg)
        action_space = (-cfg.actuator.torque_max, 0, cfg.actuator.torque_max)
        expert = Expert(
            controller=Controller2D.create(cfg),
            action_space=action_space,
            max_omega=env.max_omega,
        )
        exploration_policy = ExplorationPolicy(
            eps_scheduler=eps_scheduler,
            rng=env.rng,
            expert=expert,
            expert_mode=cfg.learning.expert.mode,
            expert_probability=cfg.learning.expert.eps,
            expert_warmup_episodes=cfg.learning.expert.warmup_episodes,
        )
        return cls(
            env=env,
            action_space=action_space,
            gamma=cfg.learning.gamma,
            alpha_scheduler=alpha_scheduler,
            exploration_policy=exploration_policy,
            discretization_type=cfg.learning.q_learning.discretization_type,
            random_inertia=cfg.randomization.random_inertia,
            inertia=cfg.spacecraft.inertia,
        )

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
        self, episode: int = 0, train: bool = True
    ) -> tuple[float, float, bool]:
        """Один эпизод."""

        if self.random_inertia:
            obs, terminated, truncated, info = self.env.reset()
        else:
            obs, terminated, truncated, info = self.env.reset(inertia=self.inertia)

        total_reward, total_discounted_reward = 0.0, 0.0
        sd = self.discr(obs)

        if train:
            self.exploration_policy.on_episode_start(episode)

        while not terminated and not truncated:
            if train:
                action_index = self.exploration_policy.get_action(
                    obs=obs, q_values=self.Q.get(sd, np.zeros(self.action_dim))
                )
            else:
                action_index = int(np.argmax(self.Q.get(sd, np.zeros(self.action_dim))))
            action = self.action_space[action_index]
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
            # Моделирование одного эпизода.
            r, discounted_r, s = self.one_episode(episode=episode)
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
            r, discounted_r, s = self.one_episode(train=False)
            m.update(r, discounted_r, s, self.env.time)
        return (
            m.mean_reward,
            m.mean_discounted_reward,
            m.mean_n_success,
            m.mean_step_time,
        )

    def get_action(self, obs: np.ndarray) -> float | int:
        sd = self.discr(obs)
        action_index = int(np.argmax(self.Q.get(sd, np.zeros(self.action_dim))))
        return self.action_space[action_index]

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
