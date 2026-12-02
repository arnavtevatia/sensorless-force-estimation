"""Ablations, each over config.TRAIN_SEEDS:

1. Learning curve: held-out RMSE (in- and out-of-distribution test sets)
   vs. number of training episodes, for every learned model.
2. Input signals: remove one signal at a time from the hybrid model's
   residual network and retrain. (The physics part still uses every
   signal: it is a fixed formula, not a learned model.)

Writes results/learning_curve.csv, results/input_ablation.csv and
media/learning_curve.png, media/input_ablation.png.
"""
import argparse
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np

import config
from forcest import data
from forcest.models import FEATURE_GROUPS, Estimator, observer_estimate, physics_estimate, rmse

MODELS = {
    "pure": ("#F58518", "Pure learned"),
    "hybrid": ("#54A24B", "Physics + residual"),
    "observer_hybrid": ("#B279A2", "Observer + residual"),
}


def observer_gain():
    return json.loads((config.CHECKPOINT_DIR / "observer_gain.json").read_text())["gain"]


def test_rmse(est, test, y):
    return rmse(np.concatenate([est.predict(ep) for ep in test]), y)


def learning_curve(train, splits):
    gain, rows = observer_gain(), []
    for n in config.TRAIN_SIZES:
        for seed in config.TRAIN_SEEDS:
            # the seed picks both the episode subset and the network init
            subset = [train[i] for i in np.random.default_rng(seed).permutation(len(train))[:n]]
            for kind in MODELS:
                est = Estimator(kind, seed, observer_gain=gain).fit(subset)
                r = {split: test_rmse(est, test, y) for split, (test, y) in splits.items()}
                rows.append({"train_episodes": n, "seed": seed, "model": kind, **{f"rmse_{k}": v for k, v in r.items()}})
                print(f"  {n:2d} episodes, seed {seed}, {kind:15s}: " + "  ".join(f"{k} {v:.3f}" for k, v in r.items()), flush=True)
    with open(config.RESULTS_DIR / "learning_curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    plot_learning_curve(splits)


def plot_learning_curve(splits):
    rows = list(csv.DictReader(open(config.RESULTS_DIR / "learning_curve.csv")))
    gain = observer_gain()
    titles = {"in_distribution": "In-distribution test arms", "out_of_distribution": "Out-of-distribution test arms"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (split, (test, y)) in zip(axes, splits.items()):
        for kind, (color, label) in MODELS.items():
            r = np.array([[float(x[f"rmse_{split}"]) for x in rows if x["model"] == kind and int(x["train_episodes"]) == n] for n in config.TRAIN_SIZES])
            ax.errorbar(config.TRAIN_SIZES, r.mean(1), yerr=r.std(1), marker="o", capsize=3, color=color, label=label)
        ax.axhline(rmse(np.concatenate([physics_estimate(ep) for ep in test]), y), color="#4C78A8", ls="--", lw=1.2, label="Physics-only")
        ax.axhline(rmse(np.concatenate([observer_estimate(ep, gain) for ep in test]), y), color="#72B7B2", ls=":", lw=1.5, label="Momentum observer")
        ax.set_xscale("log")
        ax.set_xticks(config.TRAIN_SIZES, [str(n) for n in config.TRAIN_SIZES])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Training episodes (6 s each)")
        ax.set_title(titles[split], fontsize=10)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Held-out RMSE (N·m)")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Data efficiency, mean ± std over {len(config.TRAIN_SEEDS)} seeds", fontsize=10)
    plt.tight_layout()
    plt.savefig(config.MEDIA_DIR / "learning_curve.png", dpi=150)


def input_ablation(train, test, y):
    rows = []
    for drop in [None] + list(FEATURE_GROUPS):
        r = [test_rmse(Estimator("hybrid", s, drop=() if drop is None else (drop,)).fit(train), test, y) for s in config.TRAIN_SEEDS]
        rows.append({"removed": drop or "none", "rmse_mean": float(np.mean(r)), "rmse_std": float(np.std(r))})
        print(f"  without {drop or 'nothing':13s}: {np.mean(r):.3f} +/- {np.std(r):.3f}", flush=True)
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
    ood = data.load(config.OOD_DATA_PATH)
    y = np.concatenate([ep["tau_contact"] for ep in test])
    splits = {"in_distribution": (test, y), "out_of_distribution": (ood, np.concatenate([ep["tau_contact"] for ep in ood]))}
    config.RESULTS_DIR.mkdir(exist_ok=True)
    config.MEDIA_DIR.mkdir(exist_ok=True)
    if args.plot_only:
        plot_learning_curve(splits)
        plot_input_ablation()
        return
    print("Learning curve:")
    learning_curve(train, splits)
    print("Input ablation (hybrid):")
    input_ablation(train, test, y)


if __name__ == "__main__":
    main()
