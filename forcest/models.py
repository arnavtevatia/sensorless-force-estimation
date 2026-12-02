"""Estimators: physics-only, pure learned, and hybrid (physics + learned residual)."""
import joblib
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

import config

N = config.N_ARM
DT = 1.0 / config.ENV["control_freq"]

# Column ranges of each input signal in features(), for the input ablation.
FEATURE_GROUPS = {
    "position": slice(0, 2 * N),  # sin(q), cos(q)
    "velocity": slice(2 * N, 3 * N),
    "acceleration": slice(3 * N, 4 * N),  # finite-differenced
    "motor_torque": slice(4 * N, 5 * N),
}


def finite_diff_acc(qvel):
    """Joint acceleration from velocity, as a real robot without an
    accelerometer would get it (central difference, one-sided at ends)."""
    qacc = np.empty_like(qvel)
    qacc[1:-1] = (qvel[2:] - qvel[:-2]) / (2 * DT)
    qacc[0] = (qvel[1] - qvel[0]) / DT
    qacc[-1] = (qvel[-1] - qvel[-2]) / DT
    return qacc


def physics_estimate(ep):
    """Rigid-body identity: tau_act + tau_ext = M qacc + bias
    =>  tau_ext_hat = M qacc_hat + bias - tau_act."""
    qacc = finite_diff_acc(ep["qvel"])
    return np.einsum("tij,tj->ti", ep["mass"], qacc) + ep["tau_bias"] - ep["tau_actuator"]


def features(ep, drop=()):
    # sin/cos avoids the wraparound discontinuity of a raw joint angle
    X = np.concatenate(
        [np.sin(ep["qpos"]), np.cos(ep["qpos"]), ep["qvel"], finite_diff_acc(ep["qvel"]), ep["tau_actuator"]],
        axis=1,
    )
    keep = np.ones(X.shape[1], dtype=bool)
    for g in drop:
        keep[FEATURE_GROUPS[g]] = False
    return X[:, keep]


class Estimator:
    """kind = "pure": MLP predicts contact torque from features.
    kind = "hybrid": physics estimate + MLP trained on the physics residual."""

    def __init__(self, kind, seed, drop=()):
        assert kind in ("pure", "hybrid")
        self.kind, self.seed, self.drop = kind, seed, tuple(drop)

    def _target(self, ep):
        y = ep["tau_contact"]
        return y - physics_estimate(ep) if self.kind == "hybrid" else y

    def fit(self, episodes):
        X = np.concatenate([features(ep, self.drop) for ep in episodes])
        y = np.concatenate([self._target(ep) for ep in episodes])
        self.x_scaler = StandardScaler().fit(X)
        self.y_scaler = StandardScaler().fit(y)
        self.mlp = MLPRegressor(**config.MLP, random_state=self.seed)
        self.mlp.fit(self.x_scaler.transform(X), self.y_scaler.transform(y))
        return self

    def predict(self, ep):
        out = self.y_scaler.inverse_transform(self.mlp.predict(self.x_scaler.transform(features(ep, self.drop))))
        return physics_estimate(ep) + out if self.kind == "hybrid" else out

    def save(self, path):
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path):
        return joblib.load(path)


def rmse(pred, true):
    return float(np.sqrt(((pred - true) ** 2).mean()))
