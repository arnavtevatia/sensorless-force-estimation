"""Scripted contact episodes in robosuite's Lift task, with ground-truth
contact torque on the arm joints."""
import numpy as np

from . import robosuite_patch  # noqa: F401  (must be imported before robosuite)
import mujoco
import robosuite

import config

_CONTACT_TYPES = [
    mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS,
    mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL,
    mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC,
]


def make_env():
    return robosuite.make(
        **config.ENV,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
    )


def contact_joint_torque(m, d):
    """Generalized force that contacts alone exert on the arm joints.

    MuJoCo's qfrc_constraint also contains joint friction-loss and
    joint-limit forces, which are not contact. Summing J^T f over the
    contact rows of the constraint system keeps only the contact part.
    """
    if d.nefc == 0:
        return np.zeros(config.N_ARM)
    assert not mujoco.mj_isSparse(m), "expected a dense constraint Jacobian"
    J = d.efc_J.reshape(d.nefc, m.nv)
    rows = np.isin(d.efc_type, _CONTACT_TYPES)
    return (J[rows].T @ d.efc_force[rows])[: config.N_ARM]


def episode_script(seed):
    """Phase lengths and exploration scale for one episode."""
    rng = np.random.default_rng(seed)
    s = config.SCRIPT
    return dict(
        idle=int(rng.integers(*s["idle_steps"])),
        push=int(rng.integers(*s["push_steps"])),
        push_closed=s["push_closed_steps"],
        explore_scale=float(rng.uniform(*s["explore_scale"])),
        rng=rng,
    )


def scripted_action(t, script):
    """7-D OSC_POSE delta action: [dx, dy, dz, dax, day, daz, gripper].
    Gripper: -1 opens, +1 closes."""
    a = np.zeros(7)
    if t < script["idle"]:
        a[6] = -1
    elif t < script["idle"] + script["push"]:
        a[2], a[6] = -1, -1
    elif t < script["idle"] + script["push"] + script["push_closed"]:
        a[2], a[6] = -1, 1
    else:
        a[:6] = script["rng"].uniform(-script["explore_scale"], script["explore_scale"], 6)
        a[6] = 1
    return a


def run_episode(env, seed, on_step=None):
    """Roll out one scripted episode and log what a real robot could
    measure (joint position, velocity, motor torque), the rigid-body
    model terms, and the ground-truth contact torque on each joint.

    on_step(env, t), if given, is called after every control step
    (render.py uses it to grab frames).
    """
    script = episode_script(seed)
    # robosuite draws the cube placement and the arm's initial joint noise
    # from env.rng, which is unseeded by default. Reset it (and numpy's
    # global RNG, for anything that still uses it) from this episode's
    # seed, so each episode is reproducible on its own.
    env.rng = np.random.default_rng(seed)
    env.placement_initializer.rng = env.rng  # holds its own reference
    np.random.seed(seed)
    env.reset()
    assert env.action_dim == 7
    n = config.N_ARM
    log = {k: [] for k in ["qpos", "qvel", "tau_actuator", "tau_bias", "mass", "tau_contact"]}
    cube_xy = np.array(env.sim.data.body_xpos[env.cube_body_id][:2])

    for t in range(config.EPISODE_STEPS):
        env.step(scripted_action(t, script))
        m, d = env.sim.model._model, env.sim.data._data
        M = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, M)
        log["qpos"].append(d.qpos[:n].copy())
        log["qvel"].append(d.qvel[:n].copy())
        log["tau_actuator"].append(d.qfrc_actuator[:n].copy())
        log["tau_bias"].append(d.qfrc_bias[:n].copy())
        log["mass"].append(M[:n, :n])
        log["tau_contact"].append(contact_joint_torque(m, d))
        if on_step is not None:
            on_step(env, t)

    ep = {k: np.array(v) for k, v in log.items()}
    ep["in_contact"] = np.abs(ep["tau_contact"]).sum(axis=1) > 1e-6
    ep["phase_starts"] = np.array(
        [script["idle"], script["idle"] + script["push"], script["idle"] + script["push"] + script["push_closed"]]
    )
    ep["cube_xy"] = cube_xy
    ep["explore_scale"] = np.array(script["explore_scale"])
    return ep
