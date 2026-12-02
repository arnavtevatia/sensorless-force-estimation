"""Train the pure-learned and hybrid estimators for every seed in config.TRAIN_SEEDS.

    python train.py               # uses data/dataset.npz (generates it if missing)
    python train.py --regenerate  # re-simulate the dataset first
"""
import argparse
import time

import config
from forcest import data
from forcest.models import Estimator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--regenerate", action="store_true", help="re-simulate data/dataset.npz first")
    args = parser.parse_args()

    if args.regenerate or not config.DATA_PATH.exists():
        data.generate()
    episodes = data.load()
    train = [episodes[i] for i in config.TRAIN_EPISODES]
    print(f"Training on {len(train)} episodes ({len(train) * config.EPISODE_STEPS} steps)")

    config.CHECKPOINT_DIR.mkdir(exist_ok=True)
    for seed in config.TRAIN_SEEDS:
        for kind in ("pure", "hybrid"):
            t0 = time.time()
            est = Estimator(kind, seed).fit(train)
            path = config.CHECKPOINT_DIR / f"{kind}_seed{seed}.joblib"
            est.save(path)
            print(f"  {kind:6s} seed {seed}: {est.mlp.n_iter_} epochs, {time.time() - t0:.1f}s -> {path.name}")


if __name__ == "__main__":
    main()
