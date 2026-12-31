import pickle
from pathlib import Path

import matplotlib.pyplot as plt

from config import load_config2d
from rl import QLearning
from utils.angles import deg2rad, rad2deg

plt.rcParams["axes.grid"] = True

path = Path("../experiments/q_learning/simple_agent_linear_discretization")
cfg = load_config2d(str(path / "config2d.toml"))

with open(path / "Q.pkl", "rb") as f:
    Q = pickle.load(f)


agent = QLearning.create(cfg)
agent.Q = Q


obs, terminated, truncated, _ = agent.env.reset(
    angle=deg2rad(0),
    omega=deg2rad(1),
    angle_target=deg2rad(-170),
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
    action, _ = agent.get_action(
        sd=agent.discr(obs), obs=obs, eps=0, episode=0, train=False
    )

    telemetry["time"].append(agent.env.time)
    telemetry["angle_deg"].append(rad2deg(agent.env.att.angle))
    telemetry["omega_deg"].append(rad2deg(agent.env.att.omega))
    telemetry["control_signal"].append(action)

    obs, r, terminated, truncated, _ = agent.env.step(action=action)

    reward += r
    discounted_reward += cfg.learning.gamma**it * r

    it += 1


telemetry["time"].append(agent.env.time)
telemetry["angle_deg"].append(rad2deg(agent.env.att.angle))
telemetry["omega_deg"].append(rad2deg(agent.env.att.omega))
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
