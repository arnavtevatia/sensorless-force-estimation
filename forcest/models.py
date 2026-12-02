"""Contact-torque estimators.

Model-based (no training):
  physics   rigid-body identity with finite-differenced acceleration
  observer  generalized-momentum observer (De Luca et al.), no acceleration

Learned (MLP):
  pure             predicts contact torque directly from the signals
  hybrid           physics estimate + MLP trained on its residual
  observer_hybrid  momentum-observer estimate + MLP trained on its residual
"""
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

BASE = {"pure": None, "hybrid": "physics", "observer_hybrid": "observer"}


def finite_diff_acc(qvel, mode=None):
    """Joint acceleration from velocity, as a robot without an accelerometer
    would get it. "backward" uses only past samples (real-time); "central"
    uses the next sample too (20 ms look-ahead)."""
    mode = mode or config.ACC_DIFF
    qacc = np.zeros_like(qvel)
    if mode == "backward":
        qacc[1:] = (qvel[1:] - qvel[:-1]) / DT
    elif mode == "central":
        qacc[1:-1] = (qvel[2:] - qvel[:-2]) / (2 * DT)
        qacc[0] = (qvel[1] - qvel[0]) / DT
        qacc[-1] = (qvel[-1] - qvel[-2]) / DT
    else:
        raise ValueError(mode)
    return qacc


def physics_estimate(ep):
    """Rigid-body identity: tau_motor + tau_ext = M qacc + bias
    =>  tau_ext_hat = M qacc_hat + bias - tau_motor."""
    qacc = finite_diff_acc(ep["qvel"])
    return np.einsum("tij,tj->ti", ep["mass"], qacc) + ep["tau_bias"] - ep["tau_actuator"]


def observer_estimate(ep, gain):
    """Generalized-momentum observer.

    With p = M(q) qdot, the dynamics give
        pdot = tau_motor + tau_ext - beta,   beta = bias - Mdot qdot
    (using Mdot = C + C^T), and the observer
        r = K (p - p0 - integral(tau_motor - beta + r) dt)
    obeys rdot = K (tau_ext - r): a first-order low-pass of the external
    torque, with no acceleration estimate needed. Mdot is a backward
    difference of the mass matrix, so the observer is causal.
    """
    M, qvel = ep["mass"], ep["qvel"]
    p = np.einsum("tij,tj->ti", M, qvel)
    Mdot = np.zeros_like(M)
    Mdot[1:] = (M[1:] - M[:-1]) / DT
    beta = ep["tau_bias"] - np.einsum("tij,tj->ti", Mdot, qvel)
    r = np.zeros_like(qvel)
    integral = np.zeros(N)
    for k in range(1, len(qvel)):
        integral += (ep["tau_actuator"][k] - beta[k] + r[k - 1]) * DT
        r[k] = gain * (p[k] - p[0] - integral)
    return r


def tune_observer_gain(episodes):
    """Pick the observer gain with the lowest RMSE on the given (training) episodes."""
    y = np.concatenate([ep["tau_contact"] for ep in episodes])
    scores = {K: rmse(np.concatenate([observer_estimate(ep, K) for ep in episodes]), y) for K in config.OBSERVER_GAINS}
    return min(scores, key=scores.get), scores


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
    """An MLP on the signals, optionally on top of a model-based base estimate
    (then the MLP is trained on the base estimate's residual)."""

    def __init__(self, kind, seed, drop=(), observer_gain=None):
        assert kind in BASE
        assert BASE[kind] != "observer" or observer_gain is not None
        self.kind, self.seed, self.drop, self.observer_gain = kind, seed, tuple(drop), observer_gain

    def base(self, ep):
        if BASE[self.kind] == "physics":
            return physics_estimate(ep)
        if BASE[self.kind] == "observer":
            return observer_estimate(ep, self.observer_gain)
        return np.zeros_like(ep["tau_contact"])

    def fit(self, episodes):
        X = np.concatenate([features(ep, self.drop) for ep in episodes])
        y = np.concatenate([ep["tau_contact"] - self.base(ep) for ep in episodes])
        self.x_scaler = StandardScaler().fit(X)
        self.y_scaler = StandardScaler().fit(y)
        self.mlp = MLPRegressor(**config.MLP, random_state=self.seed)
        self.mlp.fit(self.x_scaler.transform(X), self.y_scaler.transform(y))
        return self

    def predict(self, ep):
        out = self.y_scaler.inverse_transform(self.mlp.predict(self.x_scaler.transform(features(ep, self.drop))))
        return self.base(ep) + out

    def save(self, path):
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path):
        return joblib.load(path)


def rmse(pred, true):
    return float(np.sqrt(((pred - true) ** 2).mean()))
