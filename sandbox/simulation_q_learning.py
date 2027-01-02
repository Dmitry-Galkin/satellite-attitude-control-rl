import matplotlib.pyplot as plt

from config import load_config2d
from rl import QLearning
from rl.scheduler import Scheduler

cfg = load_config2d("../config2d.toml")


# === Агент ===
ql = QLearning.create(cfg)

ql.train(
    n_train_episodes=cfg.training.n_train_episodes,
    n_val_episodes=cfg.training.n_val_episodes,
    val_step=cfg.training.val_step,
    save_results=True,
    experiment_name="warmup_expert_power_alpha_w_omega_0.1",
)


# === Графика ===

LINE_WIDTH = 3
FONTSIZE = 14

plt.subplot(421)
plt.plot(ql.train_metrics.reward, label="reward", linewidth=LINE_WIDTH)
plt.title("train", fontsize=FONTSIZE)
plt.grid()
plt.legend(fontsize=FONTSIZE)

plt.subplot(422)
plt.plot(ql.val_metrics.reward, label="reward", linewidth=LINE_WIDTH)
plt.title("val", fontsize=FONTSIZE)
plt.grid()
plt.legend(fontsize=FONTSIZE)


plt.subplot(423)
plt.plot(
    ql.train_metrics.discounted_reward, label="discounted_reward", linewidth=LINE_WIDTH
)
plt.grid()
plt.legend(fontsize=FONTSIZE)

plt.subplot(424)
plt.plot(
    ql.val_metrics.discounted_reward, label="discounted_reward", linewidth=LINE_WIDTH
)
plt.grid()
plt.legend(fontsize=FONTSIZE)


plt.subplot(425)
plt.plot(ql.train_metrics.success, label="n_success", linewidth=LINE_WIDTH)
plt.grid()
plt.legend(fontsize=FONTSIZE)

plt.subplot(426)
plt.plot(ql.val_metrics.success, label="n_success", linewidth=LINE_WIDTH)
plt.grid()
plt.legend(fontsize=FONTSIZE)


plt.subplot(427)
plt.plot(ql.train_metrics.step_time, label="step_time", linewidth=LINE_WIDTH)
plt.grid()
plt.legend(fontsize=FONTSIZE)

plt.subplot(428)
plt.plot(ql.val_metrics.step_time, label="step_time", linewidth=LINE_WIDTH)
plt.grid()
plt.legend(fontsize=FONTSIZE)

plt.show()
