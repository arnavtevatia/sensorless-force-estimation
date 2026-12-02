"""Evaluate saved checkpoints on the in-distribution and
out-of-distribution held-out episodes.

Writes results/metrics.json, results/per_episode.csv,
results/failure_analysis.json and media/comparison.png.
"""
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from forcest import data
from forcest.models import Estimator, observer_estimate, physics_estimate, rmse

METHODS = ["zero", "physics", "observer"] + config.LEARNED
MODEL_BASED = ["physics", "observer"]
LABELS = {
    "zero": "Zero",
    "physics": "Physics-only",
    "observer": "Momentum observer",
    "pure": "Pure learned",
    "hybrid": "Physics + residual",
    "observer_hybrid": "Observer + residual",
}
COLORS = {
    "zero": "#B0B0B0",
    "physics": "#4C78A8",
    "observer": "#72B7B2",
    "pure": "#F58518",
    "hybrid": "#54A24B",
    "observer_hybrid": "#B279A2",
}


def observer_gain():
    return json.loads((config.CHECKPOINT_DIR / "observer_gain.json").read_text())["gain"]


def predictions(test):
    """{method: [per-seed list of per-episode predictions]}. The zero and
    model-based estimators have no learned part, so they have a single 'seed'."""
    gain = observer_gain()
    preds = {
        "zero": [[np.zeros_like(ep["tau_contact"]) for ep in test]],
        "physics": [[physics_estimate(ep) for ep in test]],
        "observer": [[observer_estimate(ep, gain) for ep in test]],
    }
    for kind in config.LEARNED:
        preds[kind] = []
        for seed in config.TRAIN_SEEDS:
            est = Estimator.load(config.CHECKPOINT_DIR / f"{kind}_seed{seed}.joblib")
            preds[kind].append([est.predict(ep) for ep in test])
    return preds


def step_categories(ep):
    """Label each step: contact transition / sustained contact / free motion."""
    c = ep["in_contact"]
    change = np.flatnonzero(np.diff(c.astype(int))) + 1
    near = np.zeros_like(c)
    for t in change:
        near[max(0, t - config.TRANSITION_WINDOW) : t + config.TRANSITION_WINDOW + 1] = True
    return np.where(near, "contact transition", np.where(c, "sustained contact", "free motion"))


SPLITS = {
    "in_distribution": "Held-out episodes, same mismatch ranges as training",
    "out_of_distribution": "Held-out episodes, every mismatch range outside training",
}


def load_split(name):
    if name == "in_distribution":
        episodes = data.load(config.DATA_PATH)
        return [episodes[i] for i in config.TEST_EPISODES], config.TEST_EPISODES
    return data.load(config.OOD_DATA_PATH), config.OOD_SEEDS


def score(preds, y, mask=None):
    mask = slice(None) if mask is None else mask
    r = [rmse(np.concatenate(p)[mask], y[mask]) for p in preds]
    return float(np.mean(r)), float(np.std(r)), r


def main():
    config.RESULTS_DIR.mkdir(exist_ok=True)
    metrics = {
        "acceleration_difference": config.ACC_DIFF,
        "observer_gain": observer_gain(),
        "seeds": config.TRAIN_SEEDS,
        "mismatch": config.MISMATCH,
        "sensor_noise": config.SENSOR_NOISE,
        "splits": {},
    }
    per_episode_rows, kept = [], {}
    for split, desc in SPLITS.items():
        test, ids = load_split(split)
        y = np.concatenate([ep["tau_contact"] for ep in test])
        contact = np.concatenate([ep["in_contact"] for ep in test])
        preds = predictions(test)
        kept[split] = (test, ids, y, preds)
        res = {"description": desc, "n_episodes": len(test), "n_steps": int(len(y)), "methods": {}}
        for m in METHODS:
            mean, std, per_seed = score(preds[m], y)
            cmean, cstd, _ = score(preds[m], y, contact)
            res["methods"][m] = {"rmse_mean": mean, "rmse_std": std, "rmse_contact_steps_mean": cmean, "rmse_contact_steps_std": cstd, "rmse_per_seed": per_seed}
        for m in config.LEARNED:
            for ref in MODEL_BASED:
                res["methods"][m][f"reduction_vs_{ref}"] = 1 - res["methods"][m]["rmse_mean"] / res["methods"][ref]["rmse_mean"]
        metrics["splits"][split] = res
        print(f"\n{desc} ({len(test)} episodes), RMSE in N*m, mean +/- std over {len(config.TRAIN_SEEDS)} seeds:")
        for m in METHODS:
            r = res["methods"][m]
            print(f"  {LABELS[m]:19s} all steps {r['rmse_mean']:6.3f} +/- {r['rmse_std']:.3f}   contact steps {r['rmse_contact_steps_mean']:6.3f} +/- {r['rmse_contact_steps_std']:.3f}")
        for k, (i, ep) in enumerate(zip(ids, test)):
            row = [np.mean([rmse(p[k], ep["tau_contact"]) for p in preds[m]]) for m in METHODS]
            per_episode_rows.append([split, i, f"{ep['in_contact'].mean():.3f}"] + [f"{v:.4f}" for v in row])
    (config.RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))

    with open(config.RESULTS_DIR / "per_episode.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "seed", "contact_fraction"] + [f"rmse_{m}" for m in METHODS])
        w.writerows(per_episode_rows)

    # --- Failure analysis (in-distribution test set) --------------------
    test, ids, y, preds = kept["in_distribution"]
    cats = np.concatenate([step_categories(ep) for ep in test])
    names = ["contact transition", "sustained contact", "free motion"]
    failures = {"threshold_nm": config.FAIL_THRESHOLD_NM, "steps_per_category": {c: int((cats == c).sum()) for c in names}, "methods": {}}
    for m in METHODS[1:]:
        per_seed = []
        for p in preds[m]:
            bad = np.abs(np.concatenate(p) - y).max(axis=1) > config.FAIL_THRESHOLD_NM
            per_seed.append({c: int((bad & (cats == c)).sum()) for c in names})
        failures["methods"][m] = {c: float(np.mean([s[c] for s in per_seed])) for c in names}
    (config.RESULTS_DIR / "failure_analysis.json").write_text(json.dumps(failures, indent=2))
    print(f"\nIn-distribution steps with error > {config.FAIL_THRESHOLD_NM} N*m on any joint (mean over seeds):")
    print(f"  {'':19s} " + "  ".join(f"{c} (/{failures['steps_per_category'][c]})" for c in names))
    for m in METHODS[1:]:
        print(f"  {LABELS[m]:19s} " + "  ".join(f"{failures['methods'][m][c]:>{len(c) + 7}.1f}" for c in names))

    # --- Plot ----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw={"width_ratios": [1.3, 1.4]})
    ax = axes[0]
    x = np.arange(len(METHODS))
    for off, (split, hatch, label) in zip([-0.2, 0.2], [("in_distribution", None, "In-distribution"), ("out_of_distribution", "//", "Out-of-distribution")]):
        r = metrics["splits"][split]["methods"]
        means = [r[m]["rmse_mean"] for m in METHODS]
        bars = ax.bar(x + off, means, 0.4, yerr=[r[m]["rmse_std"] for m in METHODS], capsize=3,
                      color=[COLORS[m] for m in METHODS], hatch=hatch, edgecolor="white", label=label)
        for b, v in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_ylabel("Held-out RMSE (N·m)")
    ax.set_title(f"Mean ± std over {len(config.TRAIN_SEEDS)} seeds (hatched: out-of-distribution arms)", fontsize=10)
    ax.set_xticks(x, [LABELS[m].replace(" + ", "\n+ ").replace("Momentum ", "Momentum\n") for m in METHODS])
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(alpha=0.25, axis="y")

    ax = axes[1]
    k = 0
    ep = test[k]
    j = int(np.abs(ep["tau_contact"]).max(axis=0).argmax())
    t = np.arange(config.EPISODE_STEPS) / config.ENV["control_freq"]
    ax.plot(t, ep["tau_contact"][:, j], color="black", lw=1.8, label="Ground truth")
    for m in ("physics", "observer", "hybrid"):
        ax.plot(t, preds[m][0][k][:, j], color=COLORS[m], lw=1.0, alpha=0.85, label=LABELS[m])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(f"Joint {j + 1} contact torque (N·m)")
    ax.set_title(f"Held-out episode {ids[k]}, joint {j + 1}", fontsize=10)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    config.MEDIA_DIR.mkdir(exist_ok=True)
    plt.savefig(config.MEDIA_DIR / "comparison.png", dpi=150)
    print("\nWrote results/metrics.json, results/per_episode.csv, results/failure_analysis.json, media/comparison.png")


if __name__ == "__main__":
    main()
