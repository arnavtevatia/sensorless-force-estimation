import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

r = np.load(os.path.join(RESULTS_DIR, "compare_results.npz"))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))

# --- Left: RMSE bar comparison ---
methods = ["Zero\n(no model)", "Physics-only", "Pure learned\n(no physics)", "Hybrid\n(physics + residual)"]
rmses = [float(r["rmse_zero"]), float(r["rmse_physics_only"]), float(r["rmse_pure_learned"]), float(r["rmse_hybrid"])]
colors = ["#B0B0B0", "#4C78A8", "#F58518", "#54A24B"]
bars = axes[0].bar(methods, rmses, color=colors)
axes[0].tick_params(axis="x", labelsize=8.5)
axes[0].set_ylabel("Held-out RMSE (N·m)")
axes[0].set_title(f"External torque estimation error\n({int(r['n_test_episodes'])} held-out test episodes)")
axes[0].grid(alpha=0.25, axis="y")
for b, v in zip(bars, rmses):
    axes[0].text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.2f}", ha="center", fontsize=9)

# --- Right: held-out trajectory, one joint, all three predictions ---
y_test = r["y_test"]
phys = r["phys_test"]
pure = r["pure_pred_test"]
hybrid = r["hybrid_pred_test"]
ep_len = int(r["test_episode_len"])
# first held-out episode, joint index 1 (0-indexed) = Joint 2
j = 1
sl = slice(0, ep_len)
t = np.arange(ep_len) / 50.0

axes[1].plot(t, y_test[sl, j], label="Ground truth", color="black", linewidth=1.8)
axes[1].plot(t, phys[sl, j], label="Physics-only", color="#4C78A8", linewidth=1.0, alpha=0.8)
axes[1].plot(t, hybrid[sl, j], label="Hybrid", color="#54A24B", linewidth=1.2, alpha=0.9)
axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel("External torque (N·m)")
axes[1].set_title("Joint 2, held-out episode\n(unseen during training)")
axes[1].legend(fontsize=8.5, loc="lower right")
axes[1].grid(alpha=0.25)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "compare_plot.png"), dpi=150)
print("saved compare_plot.png")
