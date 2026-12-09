"""Train the learned free-motion calibration (forcest/seqcal.py).

Records only the contact-free start of insertion trials (calibration
motion, approach, settle) for many simulated arms, trains the GRU on
training-range arms, and compares it with the per-arm least-squares
calibration on held-out arms:

  - free-motion error on each arm's target segment (in and out of distribution)
  - joint contact-torque error while pushing, on the insertion validation
    trials from insertion_train.py (their contact labels are used only here,
    for evaluation)

    python seqcal_train.py               # record (if missing), train, evaluate
    python seqcal_train.py --regenerate

Writes data/freemotion.npz, checkpoints/seqcal.pt, results/seqcal.json.
"""
import argparse
import json
import time

import numpy as np
import torch
from joblib import Parallel, delayed

import config
from forcest import seqcal
from forcest.insertion import Trial
from forcest.insertion_env import make_insertion_env

P = config.INSERTION["policy"]
PATH = config.DATA_PATH.parent / "freemotion.npz"
TRAIN_SEEDS = list(range(7000, 8000))  # training-range arms; the last 200 are held out
OOD_SEEDS = list(range(8000, 8200))  # out-of-distribution arms, evaluation only
N_HELD = 200
_ENV = None


def record(seed, level):
    global _ENV
    if _ENV is None:
        _ENV = make_insertion_env()
    tr = Trial(_ENV, seed, level)
    tr.calibrate()
    tr.approach_and_tare()
    L = tr.log
    T = len(L["qpos"])
    resid = np.array([tr._tau_physics(k) for k in range(T)])
    return dict(tau_m=np.array(L["tau_actuator"]), qvel=np.array(L["qvel"]), resid=resid,
                contact=np.abs(np.array(L["tau_contact"])).max())


def split(ep):
    k0, n = P["calib_skip"], P["calib_steps"]
    ctx = {k: ep[k][k0:n] for k in ["tau_m", "qvel", "resid"]}
    tgt = {k: ep[k][n:] for k in ["tau_m", "qvel", "resid"]}
    return ctx, tgt


def evaluate(model, eps):
    """RMSE (N·m) on the target segments: raw rigid-body, least squares, GRU."""
    err = {"rigid-body": [], "least squares": [], "GRU": []}
    for ep in eps:
        ctx, tgt = split(ep)
        F = seqcal.id_features(tgt["tau_m"], tgt["qvel"])
        ls = seqcal.fit_ls(seqcal.id_features(ctx["tau_m"], ctx["qvel"]), ctx["resid"], P["id_ridge"])
        gru = seqcal.predict_coefficients(model, ctx["tau_m"], ctx["qvel"], ctx["resid"])
        err["rigid-body"].append(tgt["resid"])
        err["least squares"].append(tgt["resid"] - np.einsum("tnf,nf->tn", F, ls))
        err["GRU"].append(tgt["resid"] - np.einsum("tnf,nf->tn", F, gru))
    return {k: float(np.sqrt(np.mean(np.concatenate(v) ** 2))) for k, v in err.items()}


def evaluate_contact(model):
    """Joint contact-torque RMSE on pushing steps of the insertion validation
    trials, with each correction fitted on that trial's own calibration motion."""
    import insertion_train
    from forcest.models import physics_estimate
    eps = insertion_train.load()
    val = eps[-len(eps) // 5:]
    out = {"rigid-body": [], "least squares": [], "GRU": []}
    k0, n = P["calib_skip"], P["calib_steps"]
    for ep in val:
        phys = physics_estimate(ep)
        resid_ctx = phys[k0:n]
        F = seqcal.id_features(ep["tau_actuator"], ep["qvel"])
        ls = seqcal.fit_ls(F[k0:n], resid_ctx, P["id_ridge"])
        gru = seqcal.predict_coefficients(model, ep["tau_actuator"][k0:n], ep["qvel"][k0:n], resid_ctx)
        push = np.abs(ep["tau_contact"]).max(axis=1) > 0.5
        y = ep["tau_contact"][push]
        out["rigid-body"].append(phys[push] - y)
        out["least squares"].append((phys - np.einsum("tnf,nf->tn", F, ls))[push] - y)
        out["GRU"].append((phys - np.einsum("tnf,nf->tn", F, gru))[push] - y)
    return {k: float(np.sqrt(np.mean(np.concatenate(v) ** 2))) for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--regenerate", action="store_true")
    args = parser.parse_args()
    if args.regenerate or not PATH.exists():
        t0 = time.time()
        jobs = [(s, "train") for s in TRAIN_SEEDS] + [(s, "ood") for s in OOD_SEEDS]
        eps = Parallel(n_jobs=config.JOBS, verbose=5)(delayed(record)(s, lv) for s, lv in jobs)
        arrays = {f"ep{i}_{k}": ep[k].astype(np.float32) for i, ep in enumerate(eps) for k in ["tau_m", "qvel", "resid"]}
        np.savez_compressed(PATH, n=len(eps), **arrays)
        print(f"Recorded free motion for {len(eps)} arms in {time.time() - t0:.0f} s; "
              f"largest contact torque in any of it: {max(e['contact'] for e in eps):.3f} N·m")
    d = np.load(PATH)
    eps = [{k: d[f"ep{i}_{k}"].astype(np.float64) for k in ["tau_m", "qvel", "resid"]} for i in range(int(d["n"]))]
    n_tr = len(TRAIN_SEEDS)
    train_eps, held, ood = eps[:n_tr - N_HELD], eps[n_tr - N_HELD:n_tr], eps[n_tr:]
    ctx, tgt = zip(*[split(e) for e in train_eps])
    t0 = time.time()
    torch.set_num_threads(4)
    model = seqcal.train(list(ctx), list(tgt))
    print(f"Trained in {time.time() - t0:.0f} s")
    torch.save(model, config.CHECKPOINT_DIR / "seqcal.pt")
    res = {"free_motion_target_rmse": {"held_out_arms": evaluate(model, held), "ood_arms": evaluate(model, ood)},
           "contact_rmse_insertion_validation": evaluate_contact(model)}
    (config.RESULTS_DIR / "seqcal.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
