import matplotlib.pyplot as plt

from actuator.dummy2d import DummyActuator
from config import load_config2d
from controller import Controller2D
from motion import Attitude2D
from utils.angles import rad2deg

plt.rcParams["axes.grid"] = True


cfg = load_config2d("../config2d.toml")


# === Модуль угловой динамики ===
att = Attitude2D.create(cfg)

# === Исполнительный орган ===
actuator = DummyActuator.create(cfg)

# === Контроллер ===
controller = Controller2D.create(cfg)
controller.on_episode_start(
    angle=cfg.initial_state.angle,
    omega=cfg.initial_state.omega,
    angle_target=cfg.target_state.angle,
)

telemetry = {
    "time": [],
    "angle_deg": [],
    "omega_deg": [],
    "control_signal": [],
    "control_torque": [],
}

it, t = 0, 0
while t <= cfg.simulation.time:
    # Сигнал управления.
    control_signal = controller(
        angle=att.state[0],
        omega=att.state[1],
        angle_target=cfg.target_state.angle,
    )
    # Управляющий момент.
    control_torque = actuator(control_signal)

    telemetry["time"].append(t)
    telemetry["angle_deg"].append(rad2deg(att.state[0]))
    telemetry["omega_deg"].append(rad2deg(att.state[1]))
    telemetry["control_signal"].append(control_signal)
    telemetry["control_torque"].append(control_torque)

    if t >= cfg.simulation.time:
        break

    # Интегрирование.
    att.step(torque=control_torque)

    it += 1
    t = it * att.timestep


LINE_WIDTH = 3
FONTSIZE = 14

plt.figure()

plt.subplot(311)
plt.plot(
    telemetry["time"],
    telemetry["angle_deg"],
    label="angle, deg",
    linewidth=LINE_WIDTH,
)
plt.legend(fontsize=FONTSIZE)

plt.subplot(312)
plt.plot(
    telemetry["time"],
    telemetry["omega_deg"],
    label="omega, deg/s",
    linewidth=LINE_WIDTH,
)
plt.legend(fontsize=FONTSIZE)

plt.subplot(313)
plt.plot(
    telemetry["time"],
    telemetry["control_signal"],
    label="control_signal, -",
    linewidth=LINE_WIDTH,
)
plt.plot(
    telemetry["time"],
    telemetry["control_torque"],
    label="control_torque, N*m",
    linewidth=LINE_WIDTH,
    linestyle="--",
)
plt.legend(fontsize=FONTSIZE)

plt.show()
