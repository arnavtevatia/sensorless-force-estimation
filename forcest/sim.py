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


def _record_substeps(env, buf):
    """Hook the simulator so every physics substep (10 per 20 ms control
    step) appends its motor torque, bias force and contact torque to buf.
    robosuite steps with step1/step2 ("lite physics") or with step."""
    sim = env.sim
    for name in ("step", "step2"):
        orig = getattr(sim, name)

        def wrapped(*args, _orig=orig, **kwargs):
            _orig(*args, **kwargs)
            m, d = sim.model._model, sim.data._data
            buf.append((d.qfrc_actuator[: config.N_ARM].copy(), d.qfrc_bias[: config.N_ARM].copy(), contact_joint_torque(m, d)))

        setattr(sim, name, wrapped)


def run_episode(env, seed, on_step=None):
    """Roll out one scripted episode and log what a real robot could
    measure (joint position, velocity, motor torque), the rigid-body
    model terms, and the ground-truth contact torque on each joint.

    The controller recomputes motor torque at every 2 ms physics substep,
    so torque varies a lot within one 20 ms control step. Motor torque,
    bias force and contact torque are therefore averaged over the step's
    substeps, as a fast (500 Hz) sensor averaged down to the 50 Hz
    estimator rate would report them. Joint position and velocity are
    sampled at the end of the step. A single end-of-step snapshot of
    torque does not line up in time with the velocity difference over
    the step, which roughly doubles the physics model's error.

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
    substeps = []
    _record_substeps(env, substeps)  # after reset: robosuite rebuilds the sim on reset
    assert env.action_dim == 7
    n = config.N_ARM
    log = {k: [] for k in ["qpos", "qvel", "tau_actuator", "tau_bias", "mass", "tau_contact"]}
    cube_xy = np.array(env.sim.data.body_xpos[env.cube_body_id][:2])

    for t in range(config.EPISODE_STEPS):
        substeps.clear()
        env.step(scripted_action(t, script))
        assert len(substeps) == round(env.control_timestep / env.model_timestep)
        tau_act, tau_bias, tau_contact = (np.mean(x, axis=0) for x in zip(*substeps))
        m, d = env.sim.model._model, env.sim.data._data
        M = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, M)
        log["qpos"].append(d.qpos[:n].copy())
        log["qvel"].append(d.qvel[:n].copy())
        log["tau_actuator"].append(tau_act)
        log["tau_bias"].append(tau_bias)
        log["mass"].append(M[:n, :n])
        log["tau_contact"].append(tau_contact)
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
