"""
Input-signal ablation: remove each
input signal in turn from the hybrid model's residual network, retrain,
and measure how much held-out RMSE increases.

Only the residual network's inputs are ablated. The physics baseline
itself still uses acceleration and motor torque, since it is a fixed
identity rather than something that learns which signals to use.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from train_compare import DATA_DIR, FEATURE_GROUPS, RESULTS_DIR, fit_hybrid, load_episodes, make_xy, rmse, split_episodes

LABELS = {
    "position": "Joint position",
    "velocity": "Joint velocity",
    "acceleration": "Acceleration\n(finite-diff)",
    "motor_torque": "Motor torque",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset.npz", help="filename inside data/")
    args = parser.parse_args()

    episodes = load_episodes(os.path.join(DATA_DIR, args.dataset))
    train_ids, test_ids = split_episodes(len(episodes))

    def hybrid_rmse(drop):
        X_train, y_train, phys_train = make_xy(episodes, train_ids, drop)
        X_test, y_test, phys_test = make_xy(episodes, test_ids, drop)
        return rmse(fit_hybrid(X_train, y_train, phys_train, X_test, phys_test), y_test)

    full = hybrid_rmse(())
    print(f"Hybrid, all inputs: {full:.4f} N*m")
    ablated = {}
    for g in FEATURE_GROUPS:
        ablated[g] = hybrid_rmse((g,))
        print(f"  without {g:13s}: {ablated[g]:.4f} N*m  ({ablated[g] / full:.2f}x)")

    np.savez(
        os.path.join(RESULTS_DIR, "ablation_results.npz"),
        rmse_full=full,
        groups=np.array(list(ablated)),
        rmse_ablated=np.array(list(ablated.values())),
    )

    order = sorted(ablated, key=ablated.get, reverse=True)
    increase = [ablated[g] - full for g in order]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar([LABELS[g] for g in order], increase, color="#4C78A8")
    for b, g in zip(bars, order):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h, f"{ablated[g] / full:.1f}x", ha="center", va="bottom" if h >= 0 else "top", fontsize=9)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Increase in held-out RMSE (N·m)")
    ax.set_title(f"Hybrid model: input removed from residual network\n(baseline {full:.2f} N·m, {len(test_ids)} held-out episodes)")
    ax.grid(alpha=0.25, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "ablation_plot.png"), dpi=150)
    print("Saved ablation_results.npz, ablation_plot.png")


if __name__ == "__main__":
    main()
