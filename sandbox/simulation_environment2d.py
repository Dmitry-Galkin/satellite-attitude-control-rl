import matplotlib.pyplot as plt

from config import load_config2d
from controller import Controller2D
from environments import Env2D, Reward2D
from utils.angles import rad2deg

plt.rcParams["axes.grid"] = True


cfg = load_config2d("../config2d.toml")


# === Среда ===
env = Env2D.create(cfg)

# === Контроллер ===
controller = Controller2D.create(cfg)
controller.on_episode_start(
    angle=cfg.initial_state.angle,
    omega=cfg.initial_state.omega,
    angle_target=cfg.target_state.angle,
)


_, terminated, truncated, _ = env.reset(
    angle=cfg.initial_state.angle,
    omega=cfg.initial_state.omega,
    angle_target=cfg.target_state.angle,
    inertia=cfg.spacecraft.inertia,
)

reward, discounted_reward = 0, 0

telemetry = {
    "time": [],
    "angle_deg": [],
    "omega_deg": [],
    "control_signal": [],
}

it = 0

action, control_torque = None, None
while not terminated and not truncated:
    action = controller(
        angle=env.att.angle,
        omega=env.att.omega,
        angle_target=env.angle_target,
    )

    telemetry["time"].append(env.time)
    telemetry["angle_deg"].append(rad2deg(env.att.angle))
    telemetry["omega_deg"].append(rad2deg(env.att.omega))
    telemetry["control_signal"].append(action)

    obs, r, terminated, truncated, _ = env.step(action=action)

    reward += r
    discounted_reward += cfg.learning.gamma**it * r

    it += 1


telemetry["time"].append(env.time)
telemetry["angle_deg"].append(rad2deg(env.att.angle))
telemetry["omega_deg"].append(rad2deg(env.att.omega))
telemetry["control_signal"].append(action)


print(f"reward={reward}, total time = {telemetry['time'][-1]}")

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
plt.legend(fontsize=FONTSIZE)

plt.show()
