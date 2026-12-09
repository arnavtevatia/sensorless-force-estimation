"""Estimator rate: 500 Hz raw signals vs. the 50 Hz step averages.

The simulator steps at 500 Hz (2 ms) and the controller at 50 Hz; the
dataset logs 50 Hz step averages. This script re-simulates the same test
episodes (identical motion: recording does not touch the controller),
keeps every 2 ms sample, and runs the model-based estimators at 500 Hz:

  - same sensors, not averaged: per-sample noise is sqrt(10) x the 50 Hz
    noise, so that averaging 10 samples gives the dataset's noise;
    torque-sensor gain and offset errors as in the dataset
  - rigid-body model: backward-difference acceleration over 2 ms
  - momentum observer: gain tuned on the training episodes at 500 Hz

Everything is scored against the 500 Hz ground truth; the 50 Hz estimates
are held for their 20 ms step. Reported: RMSE on all samples, on contact
transitions, and the error at each impact's peak.

    python rate_study.py                    # per-sample noise sqrt(10) x the 50 Hz noise
    python rate_study.py --noise-scale 1    # sensitivity check: 500 Hz noise equal to the 50 Hz noise

Writes results/rate_study.json (or rate_study_noise<scale>.json).
"""
import argparse
import json
import time

import numpy as np
from joblib import Parallel, delayed

import config
from forcest import sim
from forcest.models import observer_estimate as observer_50, physics_estimate as physics_50

N = config.N_ARM
SUB = 10  # substeps per control step
DT = 1.0 / config.ENV["control_freq"] / SUB
GAINS = [25, 50, 100, 150, 200, 300, 400, 600]
_ENV = None


def record(seed, level, noise_scale=None):
    """Run the dataset episode for seed, also keeping every substep."""
    global _ENV
    if _ENV is None:
        _ENV = sim.make_env()
    fine = []
    orig = sim._record_substeps

    def hook(env, buf, nominal_model):
        orig(env, buf, nominal_model)
        import mujoco
        nd = mujoco.MjData(nominal_model)
        s = env.sim
        for name in ("step", "step2"):
            prev = getattr(s, name)

            def wrapped(*a, _prev=prev, **k):
                _prev(*a, **k)
                d = s.data._data
                nd.qpos[:], nd.qvel[:] = d.qpos, d.qvel
                mujoco.mj_forward(nominal_model, nd)
                M = np.zeros((nominal_model.nv, nominal_model.nv))
                mujoco.mj_fullM(nominal_model, nd, M)
                fine.append((d.qpos[:N].copy(), d.qvel[:N].copy(), d.qfrc_actuator[:N].copy(),
                             sim.contact_joint_torque(s.model._model, d), nd.qfrc_bias[:N].copy(), M[:N, :N].copy()))

            setattr(s, name, wrapped)

    sim._record_substeps = hook
    try:
        ep = sim.run_episode(_ENV, seed=seed, level=level)
    finally:
        sim._record_substeps = orig
    q, qd, ta, tc, tb, M = (np.array(x) for x in zip(*fine))
    assert len(q) == SUB * len(ep["qpos"])
    # same per-episode sensor errors as the dataset; per-sample noise sqrt(10) larger
    rng = np.random.default_rng([seed, 5])
    nz = config.SENSOR_NOISE
    k = np.sqrt(SUB) if noise_scale is None else noise_scale
    fine_ep = dict(
        qpos=q + rng.normal(0, nz["qpos"] * k, q.shape),
        qvel=qd + rng.normal(0, nz["qvel"] * k, qd.shape),
        tau_actuator=ep["param_torque_gain"] * ta + ep["param_torque_offset"] + rng.normal(0, nz["torque"] * k, ta.shape),
        tau_bias=tb, mass=M, tau_contact=tc)
    return ep, fine_ep


def physics_fine(ep):
    qacc = np.zeros_like(ep["qvel"])
    qacc[1:] = (ep["qvel"][1:] - ep["qvel"][:-1]) / DT
    return np.einsum("tij,tj->ti", ep["mass"], qacc) + ep["tau_bias"] - ep["tau_actuator"]


def observer_fine(ep, gain):
    M, qvel = ep["mass"], ep["qvel"]
    p = np.einsum("tij,tj->ti", M, qvel)
    Mdot = np.zeros_like(M)
    Mdot[1:] = (M[1:] - M[:-1]) / DT
    beta = ep["tau_bias"] - np.einsum("tij,tj->ti", Mdot, qvel)
    r = np.zeros_like(qvel)
    integral = np.zeros(N)
    for i in range(1, len(qvel)):
        integral += (ep["tau_actuator"][i] - beta[i] + r[i - 1]) * DT
        r[i] = gain * (p[i] - p[0] - integral)
    return r


def scores(pred, y, transition, impacts):
    e = pred - y
    peak = [np.abs(pred[t, j] - y[t, j]) / np.abs(y[t, j]) for t, j in impacts]
    return dict(rmse=float(np.sqrt(np.mean(e ** 2))), rmse_transition=float(np.sqrt(np.mean(e[transition] ** 2))),
                impact_peak_error_pct=float(100 * np.median(peak)) if peak else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise-scale", type=float, default=None,
                    help="per-sample noise multiplier at 500 Hz (default sqrt(10))")
    args = ap.parse_args()
    t0 = time.time()
    train = [i for i in config.TRAIN_EPISODES][:10]  # gain tuning only
    test = config.TEST_EPISODES
    jobs = [(i, "train") for i in train + test] + [(s, "ood") for s in config.OOD_SEEDS]
    out = Parallel(n_jobs=config.JOBS)(delayed(record)(s, lv, args.noise_scale) for s, lv in jobs)
    print(f"Re-simulated {len(out)} episodes at 500 Hz in {time.time() - t0:.0f} s")
    eps = dict(zip([f"{lv}{s}" for s, lv in jobs], out))
    # the coarse episode must match the committed dataset
    from forcest import data
    ref = data.load()[test[0]]
    same = np.allclose(ref["tau_actuator"], eps[f"train{test[0]}"][0]["tau_actuator"])
    print(f"matches committed dataset: {same}")
    tr_fine = [eps[f"train{i}"][1] for i in train]
    y_tr = np.concatenate([e["tau_contact"] for e in tr_fine])
    g_scores = {g: float(np.sqrt(np.mean((np.concatenate([observer_fine(e, g) for e in tr_fine]) - y_tr) ** 2))) for g in GAINS}
    gain = min(g_scores, key=g_scores.get)
    gain_50 = json.loads((config.CHECKPOINT_DIR / "observer_gain.json").read_text())["gain"]
    print(f"500 Hz observer gain {gain} (train RMSE by gain {g_scores})")
    res = {"noise_scale": args.noise_scale or float(np.sqrt(SUB)), "observer_gain_500hz": gain, "observer_gain_50hz": gain_50, "matches_dataset": bool(same)}
    for name, keys in [("in_distribution", [f"train{i}" for i in test]), ("ood", [f"ood{s}" for s in config.OOD_SEEDS])]:
        preds = {k: [] for k in ["physics 50 Hz", "observer 50 Hz", "physics 500 Hz", "observer 500 Hz"]}
        ys, trans, impacts, off = [], [], [], 0
        for key in keys:
            coarse, fine = eps[key]
            y = fine["tau_contact"]
            preds["physics 50 Hz"].append(np.repeat(physics_50(coarse), SUB, axis=0))
            preds["observer 50 Hz"].append(np.repeat(observer_50(coarse, gain_50), SUB, axis=0))
            preds["physics 500 Hz"].append(physics_fine(fine))
            preds["observer 500 Hz"].append(observer_fine(fine, gain))
            c = np.abs(y).sum(axis=1) > 1e-6
            edge = np.flatnonzero(np.diff(c.astype(int)) != 0)
            tm = np.zeros(len(y), bool)
            for i in edge:
                tm[max(0, i - 3 * SUB):i + 3 * SUB] = True  # +-3 control steps, as in the main failure analysis
            # impacts: contact onsets; the peak within the next 40 ms on the most-loaded joint
            for i in np.flatnonzero(np.diff(c.astype(int)) == 1):
                w = y[i + 1:i + 1 + 20]
                t, j = np.unravel_index(np.abs(w).argmax(), w.shape)
                if np.abs(w[t, j]) > 5:
                    impacts.append((off + i + 1 + t, j))
            ys.append(y)
            trans.append(tm)
            off += len(y)
        y, tm = np.concatenate(ys), np.concatenate(trans)
        res[name] = {k: scores(np.concatenate(v), y, tm, impacts) for k, v in preds.items()}
        res[name]["n_impacts"] = len(impacts)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    out_name = "rate_study.json" if args.noise_scale is None else f"rate_study_noise{args.noise_scale:g}.json"
    (config.RESULTS_DIR / out_name).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(f"Done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
