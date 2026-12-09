"""Closed-loop insertion experiment.

  1. Tune the two baselines that have a free parameter (the position-only
     overtravel and the force-threshold level) on training trials.
  2. Run every method on held-out test trials.
  3. Sweep insertion speed, on in-distribution and out-of-distribution
     arms, for the seat-check policy with each force signal.

    python insertion_eval.py              # everything (about 1.5 h)
    python insertion_eval.py --plot-only  # redraw from results/insertion_trials.csv

Writes results/insertion.json, results/insertion_trials.csv and
media/insertion_outcomes.png.
"""
import argparse
import csv
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed

import config
from forcest.insertion import run_trial
from forcest.insertion_env import make_insertion_env
from forcest.models import Estimator

E = config.INSERTION_EVAL
JOBS = config.JOBS
# Force signals as named here -> (signal in the trial, learned checkpoint).
SIGNAL_MAP = {
    "perfect": ("perfect", None), "physics": ("physics", None), "physics_id": ("physics_id", None),
    "physics_seq": ("physics_seq", None),
    "learned_table": ("learned", config.CHECKPOINT_DIR / "hybrid_seed0.joblib"),
    "learned_ins": ("learned", config.CHECKPOINT_DIR / "insertion_hybrid_seed0.joblib"),
}
SEQCAL_PATH = config.CHECKPOINT_DIR / "seqcal.pt"
LABELS = {
    "none": "No force feedback",
    "perfect": "Perfect force sensor",
    "physics": "Rigid-body estimate",
    "physics_id": "+ free-motion calibration (least squares)",
    "physics_seq": "+ free-motion calibration (GRU)",
    "learned_table": "+ residual trained on table data",
    "learned_ins": "+ residual trained on insertion data",
}
COLORS = {"none": "#B0B0B0", "perfect": "#222222", "physics": "#4C78A8", "physics_id": "#72B7B2",
          "physics_seq": "#B279A2", "learned_table": "#9D755D", "learned_ins": "#E8A33D"}
# a physics run also computes physics_id and physics_seq at every step, so
# their estimate errors come from the same trials
SWEEP_SIGNALS = ["perfect", "physics", "physics_id", "physics_seq", "learned_ins"]
ERROR_SOURCES = {"physics": ["physics", "physics_id", "physics_seq"], "learned_table": ["learned"], "learned_ins": ["learned"]}
CSV_PATH = config.RESULTS_DIR / "insertion_trials.csv"
FIELDS = ["experiment", "method", "policy", "signal", "level", "speed", "seed", "declared", "seated", "success",
          "false_pass", "false_fail", "over_limit", "peak_force", "peak_force_20ms", "final_depth_mm", "retries", "cycle_s"]


def push_error(tr):
    """Fz error of every estimate while pushing, per step."""
    ph = np.array(tr.log["phase"])
    mask = ph == "push"
    F = np.array(tr.log["f_true"])[mask, 2]
    # an estimate that starts after calibration (physics_seq) has fewer, end-aligned steps
    return {s: np.array(v)[mask[-len(v):], 2] - F for s, v in tr.f_hat.items() if v and s != "perfect"}


_ENV = None


def _trial(seed, policy, signal, level, params, learned_path, want_errors):
    """One trial in a worker process (each worker keeps its own env).
    signal is a SIGNAL_MAP name (or None)."""
    global _ENV
    if _ENV is None:
        _ENV = make_insertion_env()
    trial_signal, ckpt = SIGNAL_MAP[signal] if signal else (None, None)
    learned = _load_learned(ckpt) if ckpt else None
    r, tr = run_trial(_ENV, seed, policy, trial_signal, learned=learned, level=level, params=params, seqcal=_load_seqcal())
    ph = np.array(tr.log["phase"])
    cycle = float(np.isin(ph, ["push", "recover"]).sum() / config.ENV["control_freq"])
    return r, cycle, (push_error(tr) if want_errors else None)


_LEARNED = {}


def _load_seqcal():
    if "seqcal" not in _LEARNED:
        import torch
        torch.set_num_threads(1)
        _LEARNED["seqcal"] = torch.load(SEQCAL_PATH, weights_only=False) if SEQCAL_PATH.exists() else None
    return _LEARNED["seqcal"]


def _load_learned(path):
    if path not in _LEARNED:
        _LEARNED[path] = Estimator.load(path)
    return _LEARNED[path]


def run(env, experiment, method, policy, signal, seeds, level="train", speed=None, params=None, learned=None, errors=None):
    """Run one method on many seeds, in parallel. learned is a checkpoint path."""
    params = dict(params or {})
    if speed is not None:
        params["descend_speed"] = speed
    want = errors is not None and signal in ERROR_SOURCES
    out = Parallel(n_jobs=JOBS)(delayed(_trial)(seed, policy, signal, level, params, learned, want) for seed in seeds)
    rows = []
    for seed, (r, cycle, errs) in zip(seeds, out):
        rows.append(dict(
            experiment=experiment, method=method, policy=policy, signal=signal or "none", level=level,
            speed=params.get("descend_speed", config.INSERTION["policy"]["descend_speed"]), seed=seed,
            declared=r["declared"], seated=r["seated"], success=r["seated"] and not r["over_limit"],
            false_pass=r["declared"] and not r["seated"], false_fail=(not r["declared"]) and r["seated"],
            over_limit=r["over_limit"], peak_force=round(r["peak_force"], 2), peak_force_20ms=round(r["peak_force_20ms"], 2),
            final_depth_mm=round(r["final_depth_mm"], 2), retries=r["retries"], cycle_s=cycle))
        if want:
            # physics runs compute the rigid-body and free-motion estimates;
            # learned runs add the learned residual (on the same seeds).
            for s in ERROR_SOURCES[signal]:
                if s in errs:
                    errors.setdefault((level, rows[-1]["speed"], signal if s == "learned" else s), []).append(errs[s])
    return rows


def summarize(rows):
    def rate(k):
        return float(np.mean([r[k] for r in rows]))
    peaks = [r["peak_force"] for r in rows]
    return dict(n=len(rows), success=rate("success"), seated=rate("seated"), false_pass=rate("false_pass"),
                false_fail=rate("false_fail"), over_limit=rate("over_limit"),
                peak_force_median=float(np.median(peaks)), peak_force_p95=float(np.percentile(peaks, 95)),
                cycle_s_mean=float(np.mean([r["cycle_s"] for r in rows])))


def tune(env):
    """Pick the position-only overtravel and the force threshold that
    maximize success on the training trials."""
    train = E["train_seeds"]
    best = {}
    for name, policy, signal, key, grid in [
        ("position", "position", None, "overtravel", E["overtravel_grid"]),
        ("threshold", "threshold", "perfect", "threshold_force", E["threshold_grid"]),
    ]:
        scores = {}
        for value in grid:
            rows = run(env, "tune", name, policy, signal, train, params={key: value})
            scores[value] = summarize(rows)["success"]
            print(f"  tune {name}: {key}={value} -> success {scores[value]:.2f}")
        best[name] = dict(param=key, value=max(scores, key=scores.get), train_success=scores)
    return best


def methods(tuned):
    retry = dict(retries=E["retries"])
    return [
        ("No force feedback (position only)", "position", None, {"overtravel": tuned["position"]["value"]}),
        ("Force threshold, perfect sensor", "threshold", "perfect", {"threshold_force": tuned["threshold"]["value"]}),
        ("Seat check, perfect sensor", "seat_check", "perfect", {}),
        ("Seat check, rigid-body estimate", "seat_check", "physics", {}),
        ("Seat check + recovery, perfect sensor", "seat_check", "perfect", retry),
        ("Seat check + recovery, rigid-body estimate", "seat_check", "physics", retry),
        ("Seat check + recovery, + free-motion calibration (least squares)", "seat_check", "physics_id", retry),
        ("Seat check + recovery, + free-motion calibration (GRU)", "seat_check", "physics_seq", retry),
        ("Seat check + recovery, + residual trained on table data", "seat_check", "learned_table", retry),
        ("Seat check + recovery, + residual trained on insertion data", "seat_check", "learned_ins", retry),
    ]


def plot(all_rows):
    main = [r for r in all_rows if r["experiment"] == "main"]
    names = list(dict.fromkeys(r["method"] for r in main))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    y = np.arange(len(names))[::-1]
    cats = [("success", "Seated, under force limit", "#54A24B"), ("false_pass", "Reported seated, but not", "#E45756"),
            ("over_limit", "Over force limit", "#F58518")]
    h = 0.26
    for j, (k, lab, c) in enumerate(cats):
        vals = [np.mean([r[k] for r in main if r["method"] == n]) for n in names]
        ax.barh(y + (1 - j) * h, vals, h, color=c, label=lab)
        for yy, v in zip(y + (1 - j) * h, vals):
            if v > 0:  # zero bars are left unlabelled to keep the chart readable
                ax.text(v + 0.01, yy, f"{v:.0%}", va="center", fontsize=7.5)
    ax.set_yticks(y, names, fontsize=8.5)
    ax.set_xlim(0, 1.12)
    ax.set_title(f"Outcomes on {sum(r['method'] == names[0] for r in main)} held-out trials", fontsize=10)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    ax.grid(alpha=0.25, axis="x")

    ax = axes[1]
    sweep = [r for r in all_rows if r["experiment"] == "speed"]
    train_ok = all(r["success"] for r in sweep if r["level"] == "train")
    for i, sig in enumerate(SWEEP_SIGNALS):  # out-of-distribution arms; small offsets keep tied points visible
        rs = [r for r in sweep if r["signal"] == sig and r["level"] == "ood"]
        if not rs:
            continue
        speeds = sorted({r["speed"] for r in rs})
        succ = [np.mean([r["success"] for r in rs if r["speed"] == v]) for v in speeds]
        x = np.array(speeds) * 1e3 * 2 ** (0.05 * (i - (len(SWEEP_SIGNALS) - 1) / 2))
        ax.plot(x, succ, "-", marker="o", lw=1.5, ms=5, color=COLORS[sig], label=LABELS[sig])
    ax.set_xscale("log", base=2)
    ax.set_xticks(np.array(E["speeds"]) * 1e3, [f"{v * 1e3:g}" for v in E["speeds"]])
    ax.set_xlabel("Insertion speed (mm/s)")
    ax.set_ylabel("Success rate")
    title = "Out-of-distribution arms: seat check + recovery\nvs. speed (50 trials per point)"
    if train_ok:
        title += "\nIn-distribution arms: 100% for every signal"
    ax.set_title(title, fontsize=10)
    ax.set_ylim(0.7, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower left", frameon=False)
    plt.tight_layout()
    plt.savefig(config.MEDIA_DIR / "insertion_outcomes.png", dpi=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.plot_only:
        with open(CSV_PATH) as f:
            rows = [{k: (v == "True" if v in ("True", "False") else v) for k, v in r.items()} for r in csv.DictReader(f)]
        for r in rows:
            for k in ["speed", "peak_force", "peak_force_20ms", "cycle_s"]:
                r[k] = float(r[k])
        plot(rows)
        return

    t0 = time.time()
    env = make_insertion_env()
    print("Tuning baselines on training trials")
    tuned = tune(env)
    all_rows, out, errors = [], {"tuned": tuned, "main": {}, "speed_sweep": {}, "estimate_error_push_N": {}}, {}
    print("Held-out trials")
    for name, policy, signal, params in methods(tuned):
        rows = run(env, "main", name, policy, signal, E["test_seeds"], params=params, errors=errors)
        all_rows += rows
        out["main"][name] = summarize(rows)
        s = out["main"][name]
        print(f"  {name:62s} success {s['success']:.2f}  false pass {s['false_pass']:.2f}  over limit {s['over_limit']:.2f}  peak median {s['peak_force_median']:.1f} N")
    print("Speed sweep")
    for level in ["train", "ood"]:
        for speed in E["speeds"]:
            for signal in SWEEP_SIGNALS:
                rows = run(env, "speed", f"{signal}/{level}/{speed}", "seat_check", signal, E["sweep_seeds"], level=level,
                           speed=speed, params=dict(retries=E["retries"]), errors=errors)
                all_rows += rows
                s = summarize(rows)
                out["speed_sweep"][f"{level}/{speed * 1e3:g}mm_s/{signal}"] = s
                print(f"  {level:5s} {speed * 1e3:4.0f} mm/s {signal:13s} success {s['success']:.2f}  false pass {s['false_pass']:.2f}  over limit {s['over_limit']:.2f}")
    for (level, speed, s), errs in sorted(errors.items()):
        e = np.concatenate(errs)
        out["estimate_error_push_N"][f"{level}/{speed * 1e3:g}mm_s/{s}"] = dict(rmse=float(np.sqrt(np.mean(e ** 2))), bias=float(e.mean()))
    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / "insertion.json").write_text(json.dumps(out, indent=2))
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(all_rows)
    plot(all_rows)
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Wrote results/insertion.json, results/insertion_trials.csv, media/insertion_outcomes.png")


if __name__ == "__main__":
    main()
