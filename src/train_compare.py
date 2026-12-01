"""
Train and compare three external-torque estimators on the generated
dataset, per the three-way comparison in the proposal's AI approach
section:

  1. Zero baseline        - always predicts zero external torque
  2. Physics-only         - rigid-body dynamics identity (no learning)
  3. Pure learned         - MLP mapping (qpos, qvel, qacc_hat, tau_actuator)
                            directly to external torque, no physics prior
  4. Hybrid (physics + residual learned) - physics-only baseline plus an
                            MLP trained to predict its remaining error

Episodes are split by episode id (not by timestep) so the test set is
a genuine generalization test across different contact trajectories.
"""
import os

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

N_ARM = 7
N_EPISODES = 16
TEST_EPISODES = [2, 6, 10, 14]  # held out entirely from training
TRAIN_EPISODES = [i for i in range(N_EPISODES) if i not in TEST_EPISODES]


def load_episode(d, i):
    return {
        "qpos": d[f"ep{i}_qpos"],
        "qvel": d[f"ep{i}_qvel"],
        "qacc_hat": d[f"ep{i}_qacc_hat"],
        "tau_actuator": d[f"ep{i}_tau_actuator"],
        "tau_physics_baseline": d[f"ep{i}_tau_physics_baseline"],
        "tau_external_true": d[f"ep{i}_tau_external_true"],
    }


def build_features(ep):
    # sin/cos of joint angle avoids the wraparound discontinuity a raw
    # angle would create for the learned models
    return np.concatenate(
        [np.sin(ep["qpos"]), np.cos(ep["qpos"]), ep["qvel"], ep["qacc_hat"], ep["tau_actuator"]],
        axis=1,
    )


def rmse(a, b):
    return float(np.sqrt(((a - b) ** 2).mean()))


def main():
    d = np.load(os.path.join(DATA_DIR, "dataset.npz"))
    episodes = {i: load_episode(d, i) for i in range(N_EPISODES)}

    def stack(key, idxs):
        return np.concatenate([episodes[i][key] for i in idxs], axis=0)

    X_train = np.concatenate([build_features(episodes[i]) for i in TRAIN_EPISODES], axis=0)
    X_test = np.concatenate([build_features(episodes[i]) for i in TEST_EPISODES], axis=0)
    y_train = stack("tau_external_true", TRAIN_EPISODES)
    y_test = stack("tau_external_true", TEST_EPISODES)
    phys_train = stack("tau_physics_baseline", TRAIN_EPISODES)
    phys_test = stack("tau_physics_baseline", TEST_EPISODES)

    x_scaler = StandardScaler().fit(X_train)
    X_train_s = x_scaler.transform(X_train)
    X_test_s = x_scaler.transform(X_test)

    # --- 1. Zero baseline ---
    zero_pred_test = np.zeros_like(y_test)

    # --- 2. Physics-only (already computed in dataset) ---
    # phys_test

    # --- 3. Pure learned: raw state -> external torque, no physics prior ---
    y_scaler = StandardScaler().fit(y_train)
    pure_mlp = MLPRegressor(
        hidden_layer_sizes=(64, 64),
        activation="relu",
        max_iter=2000,
        random_state=0,
        early_stopping=True,
        n_iter_no_change=20,
    )
    pure_mlp.fit(X_train_s, y_scaler.transform(y_train))
    pure_pred_test = y_scaler.inverse_transform(pure_mlp.predict(X_test_s))

    # --- 4. Hybrid: physics baseline + learned residual correction ---
    residual_train = y_train - phys_train
    res_scaler = StandardScaler().fit(residual_train)
    hybrid_mlp = MLPRegressor(
        hidden_layer_sizes=(64, 64),
        activation="relu",
        max_iter=2000,
        random_state=0,
        early_stopping=True,
        n_iter_no_change=20,
    )
    hybrid_mlp.fit(X_train_s, res_scaler.transform(residual_train))
    residual_pred_test = res_scaler.inverse_transform(hybrid_mlp.predict(X_test_s))
    hybrid_pred_test = phys_test + residual_pred_test

    results = {
        "zero": rmse(zero_pred_test, y_test),
        "physics_only": rmse(phys_test, y_test),
        "pure_learned": rmse(pure_pred_test, y_test),
        "hybrid": rmse(hybrid_pred_test, y_test),
    }

    print("=== Held-out RMSE (N*m), 4 test episodes never seen during training ===")
    for k, v in results.items():
        print(f"  {k:15s}: {v:.4f}")

    corr_phys = np.corrcoef(phys_test.flatten(), y_test.flatten())[0, 1]
    corr_pure = np.corrcoef(pure_pred_test.flatten(), y_test.flatten())[0, 1]
    corr_hybrid = np.corrcoef(hybrid_pred_test.flatten(), y_test.flatten())[0, 1]
    print("\n=== Held-out correlation with ground truth ===")
    print(f"  physics_only  : {corr_phys:.4f}")
    print(f"  pure_learned  : {corr_pure:.4f}")
    print(f"  hybrid        : {corr_hybrid:.4f}")

    np.savez(
        os.path.join(RESULTS_DIR, "compare_results.npz"),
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
        n_test_episodes=len(TEST_EPISODES),
    )
    print("\nSaved compare_results.npz")


if __name__ == "__main__":
    main()
