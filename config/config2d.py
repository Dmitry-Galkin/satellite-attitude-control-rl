import tomllib
from dataclasses import dataclass
from pathlib import Path

import dacite

from utils.angles import deg2rad


@dataclass
class SpacecraftConfig:
    inertia: float


@dataclass
class ActuatorConfig:
    torque_max: float


@dataclass
class PDConfig:
    kp: float
    kd: float
    auto_pd_coeffs: bool
    w0: float
    zeta: float


@dataclass
class RelayConfig:
    dead_zone_deg: float
    hysteresis_deg: float

    @property
    def dead_zone(self):
        return deg2rad(self.dead_zone_deg)

    @property
    def hysteresis(self):
        return deg2rad(self.hysteresis_deg)


@dataclass
class ControllerConfig:
    type: str
    pd: PDConfig
    relay: RelayConfig


@dataclass
class SolverConfig:
    dt: float
    n_substeps: int
    method: str


@dataclass
class SimulationConfig:
    time: float
    angle_normalization: bool


@dataclass
class InitialStateConfig:
    angle_deg: float
    omega_deg: float

    @property
    def angle(self):
        return deg2rad(self.angle_deg)

    @property
    def omega(self):
        return deg2rad(self.omega_deg)


@dataclass
class TargetStateConfig:
    angle_deg: float

    @property
    def angle(self):
        return deg2rad(self.angle_deg)


@dataclass
class RewardConfig:
    w_angle: float
    w_omega: float
    w_effort: float
    w_time: float
    goal_bonus: float
    spin_penalty: float
    shaped: bool


@dataclass
class EnvironmentConfig:
    max_omega_deg: float
    max_initial_omega_deg: float
    angle_error_threshold_deg: float
    omega_error_threshold_deg: float

    @property
    def max_omega(self):
        return deg2rad(self.max_omega_deg)

    @property
    def max_initial_omega(self):
        return deg2rad(self.max_initial_omega_deg)

    @property
    def angle_error_threshold(self):
        return deg2rad(self.angle_error_threshold_deg)

    @property
    def omega_error_threshold(self):
        return deg2rad(self.omega_error_threshold_deg)


@dataclass
class RandomizationConfig:
    seed: int
    random_inertia: bool
    inertia_range: list[float]


@dataclass
class TrainingConfig:
    n_train_episodes: int
    n_val_episodes: int
    val_step: int


@dataclass
class ExplorationConfig:
    eps: float
    eps_min: float
    eps_decay: float
    eps_decay_period: int
    eps_scheduler_mode: str


@dataclass
class QLearningConfig:
    alpha: float
    alpha_min: float
    alpha_decay: float
    alpha_decay_period: int
    alpha_scheduler_mode: str
    discretization_type: str


@dataclass
class ExpertConfig:
    mode: str
    eps: float
    warmup_episodes: int


@dataclass
class LearningConfig:
    gamma: float
    exploration: ExplorationConfig
    q_learning: QLearningConfig
    expert: ExpertConfig


@dataclass
class Config2D:
    actuator: ActuatorConfig
    controller: ControllerConfig
    environment: EnvironmentConfig
    initial_state: InitialStateConfig
    learning: LearningConfig
    randomization: RandomizationConfig
    reward: RewardConfig
    simulation: SimulationConfig
    solver: SolverConfig
    spacecraft: SpacecraftConfig
    target_state: TargetStateConfig
    training: TrainingConfig


def load_config2d(path: str) -> Config2D:
    """Чтение начальных условий."""

    with Path(path).open("rb") as f:
        data = tomllib.load(f)

    return dacite.from_dict(
        data_class=Config2D, data=data, config=dacite.Config(strict=True)
    )
