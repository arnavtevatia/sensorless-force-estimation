"""Scripted contact episodes in robosuite's Lift task, with ground-truth
contact torque on the arm joints and a simulated arm that differs from
the nominal model the estimators use."""
import copy

import numpy as np

from . import robosuite_patch  # noqa: F401  (must be imported before robosuite)
import mujoco
import robosuite

import config

N = config.N_ARM
_CONTACT_TYPES = [
    mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS,
    mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL,
    mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC,
]
HAND_BODY = "robot0_right_hand"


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
        return np.zeros(N)
    assert not mujoco.mj_isSparse(m), "expected a dense constraint Jacobian"
    J = d.efc_J.reshape(d.nefc, m.nv)
    rows = np.isin(d.efc_type, _CONTACT_TYPES)
    return (J[rows].T @ d.efc_force[rows])[:N]


def episode_script(seed):
    """Phase lengths, push speed and exploration scale for one episode."""
    rng = np.random.default_rng(seed)
    s = config.SCRIPT
    return dict(
        idle=int(rng.integers(*s["idle_steps"])),
        push=int(rng.integers(*s["push_steps"])),
        push_closed=s["push_closed_steps"],
        push_speed=float(rng.uniform(*s["push_speed"])),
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
        a[2], a[6] = -script["push_speed"], -1
    elif t < script["idle"] + script["push"] + script["push_closed"]:
        a[2], a[6] = -script["push_speed"], 1
    else:
        a[:6] = script["rng"].uniform(-script["explore_scale"], script["explore_scale"], 6)
        a[6] = 1
    return a


def perturb_model(m, level, rng):
    """Turn the nominal arm into this episode's 'real' arm, in place.
    Returns the drawn parameters."""
    lv = config.MISMATCH[level]
    arm_bodies = sorted({int(m.jnt_bodyid[j]) for j in range(N)})
    p = {
        "mass_scale": 1 + rng.uniform(-lv["mass"], lv["mass"], len(arm_bodies)),
        "armature_scale": 1 + rng.uniform(-lv["armature"], lv["armature"], N),
        "payload": float(rng.uniform(*lv["payload"])),
        "friction": rng.uniform(*lv["friction"], N),
        "damping": rng.uniform(*lv["damping"], N),
        "torque_gain": 1 + rng.uniform(-lv["torque_gain"], lv["torque_gain"], N),
        "torque_offset": rng.uniform(-lv["torque_offset"], lv["torque_offset"], N),
    }
    for b, s in zip(arm_bodies, p["mass_scale"]):
        m.body_mass[b] *= s
        m.body_inertia[b] *= s
    m.body_mass[m.body(HAND_BODY).id] += p["payload"]
    m.dof_armature[:N] *= p["armature_scale"]
    m.dof_frictionloss[:N] = p["friction"]
    m.dof_damping[:N] = p["damping"]
    mujoco.mj_setConst(m, mujoco.MjData(m))  # recompute derived constants on a scratch MjData
    return p


def _record_substeps(env, buf, nominal_model):
    """Hook the simulator so every physics substep (10 per 20 ms control
    step) appends: true motor torque, contact torque, and the bias force
    of the *nominal* model at the current state. robosuite steps with
    step1/step2 ("lite physics") or with step."""
    sim = env.sim
    nd = mujoco.MjData(nominal_model)

    def record():
        m, d = sim.model._model, sim.data._data
        nd.qpos[:], nd.qvel[:] = d.qpos, d.qvel
        mujoco.mj_forward(nominal_model, nd)
        buf.append((d.qfrc_actuator[:N].copy(), contact_joint_torque(m, d), nd.qfrc_bias[:N].copy()))

    for name in ("step", "step2"):
        orig = getattr(sim, name)

        def wrapped(*args, _orig=orig, **kwargs):
            _orig(*args, **kwargs)
            record()

        setattr(sim, name, wrapped)


def measure_step(env, substeps, nominal_model, nd, params, noise_rng):
    """What a real robot measures over one control step (see run_episode),
    plus the ground-truth contact torque. Leaves nd holding the nominal
    model's kinematics at the true end-of-step state."""
    assert len(substeps) == round(env.control_timestep / env.model_timestep)
    tau_act, tau_contact, tau_bias = (np.mean(x, axis=0) for x in zip(*substeps))
    d = env.sim.data._data
    nd.qpos[:], nd.qvel[:] = d.qpos, d.qvel
    mujoco.mj_forward(nominal_model, nd)
    M = np.zeros((nominal_model.nv, nominal_model.nv))
    mujoco.mj_fullM(nominal_model, nd, M)
    q, qd = d.qpos[:N].copy(), d.qvel[:N].copy()
    noise = config.SENSOR_NOISE
    return {
        "qpos": q + noise_rng.normal(0, noise["qpos"], N),
        "qvel": qd + noise_rng.normal(0, noise["qvel"], N),
        "tau_actuator": params["torque_gain"] * tau_act + params["torque_offset"] + noise_rng.normal(0, noise["torque"], N),
        "tau_bias": tau_bias,
        "mass": M[:N, :N],
        "tau_contact": tau_contact,
    }


def run_episode(env, seed, level="train", on_step=None):
    """Roll out one scripted episode on a randomly perturbed arm and log
    what a real robot could measure, plus the ground-truth contact torque.

    Logged per 20 ms control step:
      qpos, qvel     measured at the end of the step, with sensor noise
      tau_actuator   measured motor torque: the step's average true motor
                     torque, with gain error, offset and noise
      tau_bias       nominal-model gravity/Coriolis force, step average
      mass           nominal-model mass matrix, end of step
      tau_contact    ground truth: contact torque, step average
    The controller recomputes motor torque at every 2 ms substep, so
    averaging over the step (as a fast sensor averaged down to 50 Hz
    would) keeps torque in sync with the velocity difference over the step.
    The nominal-model terms are computed from the true joint state; the
    sensor noise on that state is small (see config.SENSOR_NOISE).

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
    env.reset()  # robosuite rebuilds the model here, from the nominal XML
    assert env.action_dim == 7

    m = env.sim.model._model
    nominal_model = copy.deepcopy(m)
    params = perturb_model(m, level, np.random.default_rng([seed, 1]))
    noise_rng = np.random.default_rng([seed, 2])
    substeps = []
    _record_substeps(env, substeps, nominal_model)
    nd = mujoco.MjData(nominal_model)
    lo, hi = m.jnt_range[:N].T

    log = {k: [] for k in ["qpos", "qvel", "tau_actuator", "tau_bias", "mass", "tau_contact", "limit_margin"]}
    cube_xy = np.array(env.sim.data.body_xpos[env.cube_body_id][:2])

    for t in range(config.EPISODE_STEPS):
        substeps.clear()
        env.step(scripted_action(t, script))
        row = measure_step(env, substeps, nominal_model, nd, params, noise_rng)
        for k, v in row.items():
            log[k].append(v)
        q = env.sim.data._data.qpos[:N]
        log["limit_margin"].append(np.minimum(q - lo, hi - q).min())
        if on_step is not None:
            on_step(env, t)

    ep = {k: np.array(v) for k, v in log.items()}
    ep["in_contact"] = np.abs(ep["tau_contact"]).sum(axis=1) > 1e-6
    ep["phase_starts"] = np.array(
        [script["idle"], script["idle"] + script["push"], script["idle"] + script["push"] + script["push_closed"]]
    )
    ep["cube_xy"] = cube_xy
    ep["explore_scale"] = np.array(script["explore_scale"])
    for k, v in params.items():
        ep[f"param_{k}"] = np.array(v)
    return ep
