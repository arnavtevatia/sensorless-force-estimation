"""Train the learned residual on insertion data.

The residual trained on table pushing (train.py) does not transfer to the
insertion cell. This script records insertion trials on their own seeds
(disjoint from every tuning, test and sweep seed), with in-distribution
arms and speeds drawn from the sweep's speeds, and trains the same
rigid-body + residual MLP on them:

  insertion_hybrid   insertion trials only
  mix_hybrid         insertion trials + the table-pushing training episodes

    python insertion_train.py               # record (if missing) and train
    python insertion_train.py --regenerate  # re-record the trials first

Writes data/insertion_train.npz and checkpoints/{insertion,mix}_hybrid_seed*.joblib.
"""
import argparse
import time

import numpy as np
from joblib import Parallel, delayed

import config
from forcest import data
from forcest.insertion import run_trial
from forcest.insertion_env import make_insertion_env
from forcest.models import Estimator, rmse

E = config.INSERTION_EVAL
PATH = config.DATA_PATH.parent / "insertion_train.npz"
KEYS = ["qpos", "qvel", "tau_actuator", "tau_bias", "mass", "tau_contact"]
_ENV = None


def record(seed):
    global _ENV
    if _ENV is None:
        _ENV = make_insertion_env()
    speed = E["speeds"][seed % len(E["speeds"])]
    _, tr = run_trial(_ENV, seed, "seat_check", "physics", params=dict(retries=E["retries"], descend_speed=speed))
    return {k: np.array(tr.log[k], dtype=np.float32) for k in KEYS}


def load():
    d = np.load(PATH)
    return [{k: d[f"ep{i}_{k}"].astype(np.float64) for k in KEYS} for i in range(int(d["n_episodes"]))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--regenerate", action="store_true")
    args = parser.parse_args()
    seeds = E["learn_seeds"]
    if args.regenerate or not PATH.exists():
        t0 = time.time()
        eps = Parallel(n_jobs=config.JOBS)(delayed(record)(s) for s in seeds)
        arrays = {f"ep{i}_{k}": ep[k] for i, ep in enumerate(eps) for k in KEYS}
        np.savez_compressed(PATH, n_episodes=len(eps), seeds=np.array(seeds), **arrays)
        print(f"Recorded {len(eps)} insertion trials ({sum(len(e['qpos']) for e in eps)} steps) in {time.time() - t0:.0f} s")
    ins = load()
    n_val = len(ins) // 5  # last fifth: a validation check of the fit, not used for training
    train_ins, val_ins = ins[:-n_val], ins[-n_val:]
    table = data.load()
    table_train = [table[i] for i in config.TRAIN_EPISODES]
    y_val = np.concatenate([ep["tau_contact"] for ep in val_ins])
    contact = np.abs(y_val).max(axis=1) > 0.5
    from forcest.models import physics_estimate
    phys = np.concatenate([physics_estimate(ep) for ep in val_ins])
    print(f"validation joint-torque RMSE (N·m), all / contact steps: physics {rmse(phys, y_val):.2f} / {rmse(phys[contact], y_val[contact]):.2f}")
    for name, eps in [("insertion_hybrid", train_ins), ("mix_hybrid", train_ins + table_train)]:
        for seed in config.TRAIN_SEEDS[:1]:
            t0 = time.time()
            est = Estimator("hybrid", seed).fit(eps)
            est.save(config.CHECKPOINT_DIR / f"{name}_seed{seed}.joblib")
            p = np.concatenate([est.predict(ep) for ep in val_ins])
            print(f"  {name} seed {seed}: {time.time() - t0:.0f} s, validation {rmse(p, y_val):.2f} / {rmse(p[contact], y_val[contact]):.2f}")
    old = Estimator.load(config.CHECKPOINT_DIR / "hybrid_seed0.joblib")
    p = np.concatenate([old.predict(ep) for ep in val_ins])
    print(f"  table-trained hybrid: validation {rmse(p, y_val):.2f} / {rmse(p[contact], y_val[contact]):.2f}")


if __name__ == "__main__":
    main()
