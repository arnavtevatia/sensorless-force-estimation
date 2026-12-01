"""
Train and compare three external-torque estimators on the generated
dataset:

  1. Zero baseline        - always predicts zero external torque
  2. Physics-only         - rigid-body dynamics identity (no learning)
  3. Pure learned         - MLP mapping (qpos, qvel, qacc_hat, tau_actuator)
                            directly to external torque, no physics prior
  4. Hybrid (physics + residual learned) - physics-only baseline plus an
                            MLP trained to predict its remaining error

Episodes are split by episode id (not by timestep) so the test set is
a genuine generalization test across different contact trajectories.
Every 4th episode (ids 2, 6, 10, ...) is held out: 4 of 16, 10 of 40.

The helpers here (load_episodes, split_episodes, build_features,
fit_pure, fit_hybrid) are reused by ablation.py.
"""
import argparse
import os

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

N_ARM = 7

# Column ranges of each input signal in build_features' output, used by
# the input-signal ablation to remove one signal at a time.
FEATURE_GROUPS = {
    "position": slice(0, 2 * N_ARM),  # sin(q), cos(q)
    "velocity": slice(2 * N_ARM, 3 * N_ARM),
    "acceleration": slice(3 * N_ARM, 4 * N_ARM),  # finite-differenced
    "motor_torque": slice(4 * N_ARM, 5 * N_ARM),
}


def load_episodes(path):
    d = np.load(path)
    n = int(d["n_episodes"])
    keys = ["qpos", "qvel", "qacc_hat", "tau_actuator", "tau_physics_baseline", "tau_external_true"]
    return {i: {k: d[f"ep{i}_{k}"] for k in keys} for i in range(n)}


def split_episodes(n_episodes):
    test = [i for i in range(n_episodes) if i % 4 == 2]
    train = [i for i in range(n_episodes) if i % 4 != 2]
    return train, test


def build_features(ep, drop=()):
    # sin/cos of joint angle avoids the wraparound discontinuity a raw
    # angle would create for the learned models
    X = np.concatenate(
        [np.sin(ep["qpos"]), np.cos(ep["qpos"]), ep["qvel"], ep["qacc_hat"], ep["tau_actuator"]],
        axis=1,
    )
    keep = np.ones(X.shape[1], dtype=bool)
    for g in drop:
        keep[FEATURE_GROUPS[g]] = False
    return X[:, keep]


def rmse(a, b):
    return float(np.sqrt(((a - b) ** 2).mean()))


def _mlp():
    return MLPRegressor(
        hidden_layer_sizes=(64, 64),
        activation="relu",
        max_iter=2000,
        random_state=0,
        early_stopping=True,
        n_iter_no_change=20,
    )


def stack(episodes, key, idxs):
    return np.concatenate([episodes[i][key] for i in idxs], axis=0)


def make_xy(episodes, idxs, drop=()):
    X = np.concatenate([build_features(episodes[i], drop) for i in idxs], axis=0)
    return X, stack(episodes, "tau_external_true", idxs), stack(episodes, "tau_physics_baseline", idxs)


def fit_pure(X_train, y_train, X_test):
    """Raw state -> external torque, no physics prior. Returns test predictions."""
    x_scaler = StandardScaler().fit(X_train)
    y_scaler = StandardScaler().fit(y_train)
    mlp = _mlp().fit(x_scaler.transform(X_train), y_scaler.transform(y_train))
    return y_scaler.inverse_transform(mlp.predict(x_scaler.transform(X_test)))


def fit_hybrid(X_train, y_train, phys_train, X_test, phys_test):
    """Physics baseline + learned residual correction. Returns test predictions."""
    x_scaler = StandardScaler().fit(X_train)
    residual_train = y_train - phys_train
    res_scaler = StandardScaler().fit(residual_train)
    mlp = _mlp().fit(x_scaler.transform(X_train), res_scaler.transform(residual_train))
    return phys_test + res_scaler.inverse_transform(mlp.predict(x_scaler.transform(X_test)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset.npz", help="filename inside data/")
    parser.add_argument("--out", default="compare_results.npz", help="filename inside results/")
    args = parser.parse_args()

    episodes = load_episodes(os.path.join(DATA_DIR, args.dataset))
    train_ids, test_ids = split_episodes(len(episodes))
    print(f"{len(episodes)} episodes: {len(train_ids)} train, {len(test_ids)} test {test_ids}")

    X_train, y_train, phys_train = make_xy(episodes, train_ids)
    X_test, y_test, phys_test = make_xy(episodes, test_ids)

    zero_pred_test = np.zeros_like(y_test)
    pure_pred_test = fit_pure(X_train, y_train, X_test)
    hybrid_pred_test = fit_hybrid(X_train, y_train, phys_train, X_test, phys_test)

    results = {
        "zero": rmse(zero_pred_test, y_test),
        "physics_only": rmse(phys_test, y_test),
        "pure_learned": rmse(pure_pred_test, y_test),
        "hybrid": rmse(hybrid_pred_test, y_test),
    }

    print(f"=== Held-out RMSE (N*m), {len(test_ids)} test episodes never seen during training ===")
    for k, v in results.items():
        print(f"  {k:15s}: {v:.4f}")

    corr_phys = np.corrcoef(phys_test.flatten(), y_test.flatten())[0, 1]
    corr_pure = np.corrcoef(pure_pred_test.flatten(), y_test.flatten())[0, 1]
    corr_hybrid = np.corrcoef(hybrid_pred_test.flatten(), y_test.flatten())[0, 1]
    print("\n=== Held-out correlation with ground truth ===")
    print(f"  physics_only  : {corr_phys:.4f}")
    print(f"  pure_learned  : {corr_pure:.4f}")
    print(f"  hybrid        : {corr_hybrid:.4f}")

    # Sanity check: the pure and hybrid models are trained separately, so
    # their predictions should differ even if their RMSEs happen to be close.
    print(f"\nmax |pure - hybrid| prediction difference: {np.abs(pure_pred_test - hybrid_pred_test).max():.4f} N*m")

    np.savez(
        os.path.join(RESULTS_DIR, args.out),
        y_test=y_test,
        phys_test=phys_test,
        pure_pred_test=pure_pred_test,
        hybrid_pred_test=hybrid_pred_test,
        rmse_zero=results["zero"],
        rmse_physics_only=results["physics_only"],
        rmse_pure_learned=results["pure_learned"],
        rmse_hybrid=results["hybrid"],
        corr_physics_only=corr_phys,
        corr_pure_learned=corr_pure,
        corr_hybrid=corr_hybrid,
        test_episode_len=300,
        n_test_episodes=len(test_ids),
    )
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
