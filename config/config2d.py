from dataclasses import dataclass


from utils.angles import deg2rad


@dataclass
class SpacecraftConfig:
    inertia: float


@dataclass
class ActuatorConfig:
    torque_max: float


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
class Config2D:
    actuator: ActuatorConfig
    initial_state: InitialStateConfig
    simulation: SimulationConfig
    solver: SolverConfig
    spacecraft: SpacecraftConfig
