"""Ablations, each over config.TRAIN_SEEDS:

1. Learning curve: held-out RMSE vs. number of training episodes, for
   the pure-learned and hybrid models.
2. Input signals: remove one signal at a time from the hybrid model's
   residual network and retrain. (The physics part still uses every
   signal: it is a fixed formula, not a learned model.)

Writes results/learning_curve.csv, results/input_ablation.csv and
media/learning_curve.png, media/input_ablation.png.
"""
import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np

import config
from forcest import data
from forcest.models import FEATURE_GROUPS, Estimator, physics_estimate, rmse


def test_rmse(est, test, y):
    return rmse(np.concatenate([est.predict(ep) for ep in test]), y)


def learning_curve(train, test, y):
    rows = []
    for n in config.TRAIN_SIZES:
        for seed in config.TRAIN_SEEDS:
            # the seed picks both the episode subset and the network init
            subset = [train[i] for i in np.random.default_rng(seed).permutation(len(train))[:n]]
            for kind in ("pure", "hybrid"):
                r = test_rmse(Estimator(kind, seed).fit(subset), test, y)
                rows.append({"train_episodes": n, "seed": seed, "model": kind, "rmse": r})
                print(f"  {n:2d} episodes, seed {seed}, {kind:6s}: {r:.3f}")
    with open(config.RESULTS_DIR / "learning_curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    plot_learning_curve(test, y)


def plot_learning_curve(test, y):
    rows = [dict(r, train_episodes=int(r["train_episodes"]), rmse=float(r["rmse"])) for r in csv.DictReader(open(config.RESULTS_DIR / "learning_curve.csv"))]
    phys = rmse(np.concatenate([physics_estimate(ep) for ep in test]), y)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for kind, color, label in [("pure", "#F58518", "Pure learned"), ("hybrid", "#54A24B", "Hybrid (physics + residual)")]:
        r = np.array([[x["rmse"] for x in rows if x["model"] == kind and x["train_episodes"] == n] for n in config.TRAIN_SIZES])
        ax.errorbar(config.TRAIN_SIZES, r.mean(1), yerr=r.std(1), marker="o", capsize=3, color=color, label=label)
    ax.axhline(phys, color="#4C78A8", ls="--", lw=1.2, label="Physics-only (no training)")
    ax.set_xscale("log")
    ax.set_xticks(config.TRAIN_SIZES, [str(n) for n in config.TRAIN_SIZES])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Training episodes (6 s each)")
    ax.set_ylabel("Held-out RMSE (N·m)")
    ax.set_title(f"Data efficiency: mean ± std over {len(config.TRAIN_SEEDS)} seeds", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(config.MEDIA_DIR / "learning_curve.png", dpi=150)


def input_ablation(train, test, y):
    rows = []
    for drop in [None] + list(FEATURE_GROUPS):
        r = [test_rmse(Estimator("hybrid", s, drop=() if drop is None else (drop,)).fit(train), test, y) for s in config.TRAIN_SEEDS]
        rows.append({"removed": drop or "none", "rmse_mean": float(np.mean(r)), "rmse_std": float(np.std(r))})
        print(f"  without {drop or 'nothing':13s}: {np.mean(r):.3f} +/- {np.std(r):.3f}")
    with open(config.RESULTS_DIR / "input_ablation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    plot_input_ablation()


def plot_input_ablation():
    rows = [dict(r, rmse_mean=float(r["rmse_mean"]), rmse_std=float(r["rmse_std"])) for r in csv.DictReader(open(config.RESULTS_DIR / "input_ablation.csv"))]
    base = rows[0]["rmse_mean"]
    rows = sorted(rows[1:], key=lambda x: -x["rmse_mean"])
    labels = {"position": "Joint position", "velocity": "Joint velocity", "acceleration": "Acceleration\n(finite-diff)", "motor_torque": "Motor torque"}
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.bar([labels[x["removed"]] for x in rows], [x["rmse_mean"] for x in rows], yerr=[x["rmse_std"] for x in rows], capsize=4, color="#4C78A8")
    ax.axhline(base, color="#54A24B", ls="--", lw=1.2, label=f"All inputs ({base:.2f})")
    ax.set_ylabel("Held-out RMSE (N·m)")
    ax.set_title("Hybrid model with one input removed from the residual network", fontsize=10)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25, axis="y")
    plt.tight_layout()
    plt.savefig(config.MEDIA_DIR / "input_ablation.png", dpi=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true", help="redraw plots from the saved CSVs")
    args = parser.parse_args()
    episodes = data.load()
    train = [episodes[i] for i in config.TRAIN_EPISODES]
    test = [episodes[i] for i in config.TEST_EPISODES]
    y = np.concatenate([ep["tau_contact"] for ep in test])
    config.RESULTS_DIR.mkdir(exist_ok=True)
    config.MEDIA_DIR.mkdir(exist_ok=True)
    if args.plot_only:
        plot_learning_curve(test, y)
        plot_input_ablation()
        return
    print("Learning curve:")
    learning_curve(train, test, y)
    print("Input ablation (hybrid):")
    input_ablation(train, test, y)


if __name__ == "__main__":
    main()
