"""Tune the momentum-observer gain, then train every learned estimator in
config.LEARNED for every seed in config.TRAIN_SEEDS.

    python train.py               # uses data/dataset.npz (generates it if missing)
    python train.py --regenerate  # re-simulate both datasets first
"""
import argparse
import json
import time

import config
from forcest import data
from forcest.models import Estimator, tune_observer_gain


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--regenerate", action="store_true", help="re-simulate data/dataset.npz first")
    args = parser.parse_args()

    if args.regenerate or not (config.DATA_PATH.exists() and config.OOD_DATA_PATH.exists()):
        data.generate_all()
    episodes = data.load()
    train = [episodes[i] for i in config.TRAIN_EPISODES]
    print(f"Training on {len(train)} episodes ({len(train) * config.EPISODE_STEPS} steps)")

    config.CHECKPOINT_DIR.mkdir(exist_ok=True)
    gain, scores = tune_observer_gain(train)
    (config.CHECKPOINT_DIR / "observer_gain.json").write_text(json.dumps({"gain": gain, "train_rmse_by_gain": scores}, indent=2))
    print(f"Momentum-observer gain K = {gain} (train RMSE {scores[gain]:.3f})")

    for seed in config.TRAIN_SEEDS:
        for kind in config.LEARNED:
            t0 = time.time()
            est = Estimator(kind, seed, observer_gain=gain).fit(train)
            path = config.CHECKPOINT_DIR / f"{kind}_seed{seed}.joblib"
            est.save(path)
            print(f"  {kind:15s} seed {seed}: {est.mlp.n_iter_} epochs, {time.time() - t0:.1f}s -> {path.name}")


if __name__ == "__main__":
    main()
