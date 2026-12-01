import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

d = np.load(os.path.join(RESULTS_DIR, "feasibility_results.npz"))
true = d["tau_external_true"]
hat = d["tau_external_hat"]
n_steps = true.shape[0]
t = np.arange(n_steps) / 50.0  # control_freq = 50 Hz

fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)

# Joint 2 (index 1) has the largest ground-truth signal / is a good illustrative joint
j = 1
axes[0].plot(t, true[:, j], label="Ground truth (simulator contact force)", linewidth=1.8)
axes[0].plot(t, hat[:, j], label="Physics-only estimate", linewidth=1.2, alpha=0.85)
axes[0].set_ylabel("External torque (N·m)")
axes[0].set_title("Joint 2: estimated vs. ground-truth external torque")
axes[0].legend(loc="upper right", fontsize=9)
axes[0].grid(alpha=0.25)

rmse_per_joint = d["rmse_per_joint"]
joints = [f"J{i+1}" for i in range(7)]
axes[1].bar(joints, rmse_per_joint, color="#4C78A8")
axes[1].axhline(float(d["rmse_overall"]), color="#E45756", linestyle="--", linewidth=1.2, label="Overall RMSE")
axes[1].set_ylabel("RMSE (N·m)")
axes[1].set_title("Physics-only baseline error by joint")
axes[1].legend(fontsize=9)
axes[1].grid(alpha=0.25, axis="y")

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "feasibility_plot.png"), dpi=150)
print("saved feasibility_plot.png")
