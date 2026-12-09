"""Closed-loop insertion trials.

Each trial:
  1. randomizes the cell (socket pose error, latch stiffness, friction)
     and the arm (the same model mismatch as the estimation dataset);
  2. runs a short free-space calibration motion above the socket;
  3. moves the peg above where the socket is *believed* to be, settles and
     tares every force signal;
  4. pushes down and stops according to the chosen policy and force
     signal;
  5. holds, and records whether the peg is really seated and the peak
     force it put on the socket.

Every force estimate is computed at every step, whichever one drives the
policy, so the same trials also measure each estimator's accuracy.
"""
import copy

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

import config

from .insertion_env import LATCH_JOINT, PEG_GEOMS, SOCKET_BODY
from .models import DT
from .sim import N, _record_substeps, measure_step, perturb_model

C = config.INSERTION
G = C["geometry"]
P = C["policy"]
ROTVEC_DOWN = Rotation.from_matrix([[0, 1, 0], [1, 0, 0], [0, 0, -1]]).as_rotvec()
SIGNALS = ["perfect", "physics", "physics_id", "physics_seq", "learned"]  # force signals; "none" uses no force


def draw_cell(seed):
    rng = np.random.default_rng([seed, 3])
    r = C["randomization"]
    return dict(
        socket_offset=np.r_[rng.uniform(-r["xy"], r["xy"], 2), rng.uniform(-r["z"], r["z"])],
        latch_stiffness=float(rng.uniform(*r["latch_stiffness"])),
        friction=float(rng.uniform(*r["friction"])),
    )


class Trial:
    """One episode in the insertion cell. Call step(goal) repeatedly."""

    def __init__(self, env, seed, level="train", learned=None, seqcal=None):
        self.env, self.seed, self.learned, self.seqcal = env, seed, learned, seqcal
        env.rng = np.random.default_rng(seed)
        np.random.seed(seed)
        env.reset()
        m = self.m = env.sim.model._model
        self.d = env.sim.data._data
        self.nominal = copy.deepcopy(m)
        self.params = perturb_model(m, level, np.random.default_rng([seed, 1]))
        self.cell = draw_cell(seed)
        sid = m.body(SOCKET_BODY).id
        self.socket_nominal = m.body_pos[sid].copy()
        m.body_pos[sid] += self.cell["socket_offset"]
        m.jnt_stiffness[m.joint(LATCH_JOINT).id] = self.cell["latch_stiffness"]
        self.peg_ids = {m.geom(g).id for g in PEG_GEOMS}
        for g in range(m.ngeom):
            if g in self.peg_ids or m.body(m.geom_bodyid[g]).name in (SOCKET_BODY, "latch"):
                m.geom_friction[g, 0] = self.cell["friction"]
        mujoco.mj_forward(m, self.d)
        self.noise_rng = np.random.default_rng([seed, 2])
        self.substeps = []
        _record_substeps(env, self.substeps, self.nominal)
        # Also record the contact force on the peg at every physics substep,
        # so the ideal sensor is averaged over the control step like every
        # other signal, and the peak force is the true peak.
        self.f_sub = []
        for name in ("step", "step2"):
            orig = getattr(env.sim, name)

            def wrapped(*args, _orig=orig, **kwargs):
                _orig(*args, **kwargs)
                self.f_sub.append(self._peg_contact_force())

            setattr(env.sim, name, wrapped)
        self.nd = mujoco.MjData(self.nominal)
        self.tip_site = m.site("peg_tip_site").id
        self.latch_adr = m.jnt_qposadr[m.joint(LATCH_JOINT).id]
        top = self.socket_nominal[2] + G["socket_height"]
        self.believed_top = top  # where the robot thinks the socket's top face is
        self.believed_floor = top - G["hole_depth"]
        self.true_floor = self.believed_floor + self.cell["socket_offset"][2]
        self.log = {k: [] for k in ["qpos", "qvel", "tau_actuator", "tau_bias", "mass", "tau_contact", "jac",
                                    "goal", "tip", "latch", "f_true", "f_peak", "phase"]}
        self.f_hat = {s: [] for s in SIGNALS}
        self.id_fit = None
        self.seq_fit = None  # per-joint error model from the learned free-motion calibration
        self.tare = {s: np.zeros(3) for s in SIGNALS}
        self.on_step = None  # optional callback(trial) after every control step (rendering)

    # --- sensing ----------------------------------------------------------
    def _peg_contact_force(self):
        """Total contact force on the peg (world frame): an ideal wrist
        force sensor, with the tool's own weight already removed."""
        m, d = self.m, self.d
        f, c6 = np.zeros(3), np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 in self.peg_ids or c.geom2 in self.peg_ids:
                mujoco.mj_contactForce(m, d, i, c6)
                fw = c.frame.reshape(3, 3).T @ c6[:3]  # force of geom1 on geom2
                f += fw if c.geom2 in self.peg_ids else -fw
        return f

    def _tau_physics(self, k):
        L = self.log
        qacc = (L["qvel"][k] - L["qvel"][k - 1]) / DT if k > 0 else np.zeros(N)
        return L["mass"][k] @ qacc + L["tau_bias"][k] - L["tau_actuator"][k]

    def _id_features(self, k):
        qd = self.log["qvel"][k]
        return np.stack([self.log["tau_actuator"][k], np.ones(N), qd, np.tanh(qd / P["id_vel_scale"])], axis=1)

    def _tau_estimates(self, k):
        tau = {"physics": self._tau_physics(k)}
        tau["physics_id"] = tau["physics"] - (
            np.einsum("jf,jf->j", self._id_features(k), self.id_fit) if self.id_fit is not None else 0)
        if self.seq_fit is not None:
            tau["physics_seq"] = tau["physics"] - np.einsum("jf,jf->j", self._id_features(k), self.seq_fit)
        if self.learned is not None:
            ep = {key: np.array(self.log[key][max(k - 1, 0):k + 1]) for key in ["qpos", "qvel", "tau_actuator", "tau_bias", "mass"]}
            tau["learned"] = self.learned.predict(ep)[-1]
        return tau

    @staticmethod
    def wrench_from_tau(J, tau):
        """Least-squares force at the peg tip with Jp^T f = tau. Assumes the
        contact is a pure force near the tip: solving for a full wrench
        lets noise on the wrist joints (short lever arms) leak into the force."""
        return np.linalg.lstsq(J[:3].T, tau, rcond=None)[0]

    def step(self, goal, phase, gripper=1.0):
        self.substeps.clear()
        self.f_sub.clear()
        self.env.step(np.r_[goal, ROTVEC_DOWN, gripper])
        row = measure_step(self.env, self.substeps, self.nominal, self.nd, self.params, self.noise_rng)
        for key, v in row.items():
            self.log[key].append(v)
        jacp, jacr = np.zeros((3, self.nominal.nv)), np.zeros((3, self.nominal.nv))
        mujoco.mj_jacSite(self.nominal, self.nd, jacp, jacr, self.tip_site)
        J = np.vstack([jacp, jacr])[:, :N]
        L = self.log
        L["jac"].append(J)
        L["goal"].append(np.array(goal))
        L["tip"].append(self.d.site_xpos[self.tip_site].copy())
        L["latch"].append(float(self.d.qpos[self.latch_adr]))
        L["f_true"].append(np.mean(self.f_sub, axis=0))
        L["f_peak"].append(float(np.linalg.norm(self.f_sub, axis=1).max()))
        L["phase"].append(phase)
        k = len(L["qpos"]) - 1
        self.f_hat["perfect"].append(L["f_true"][-1] - self.tare["perfect"])
        for s, tau in self._tau_estimates(k).items():
            self.f_hat[s].append(self.wrench_from_tau(J, tau) - self.tare[s])
        if self.on_step is not None:
            self.on_step(self)
        return {s: v[-1] for s, v in self.f_hat.items() if v}

    # --- phases -------------------------------------------------------------
    def tip_goal(self, tip):
        """Controller goal (gripper eef position) that puts the peg tip at tip."""
        return np.asarray(tip) + np.array([0, 0, G["peg_length"]])

    def calibrate(self):
        """Free-space motion above the socket; fit the per-joint torque
        error model (gain, offset, viscous and Coulomb friction) that makes
        the rigid-body estimate read zero there. Uses no contact labels."""
        start = self.d.site_xpos[self.tip_site].copy()
        rng = np.random.default_rng([self.seed, 4])
        n = P["calib_steps"]
        freqs = rng.uniform(0.3, 1.2, (3, 3))
        phases = rng.uniform(0, 2 * np.pi, (3, 3))
        amp = np.array(P["calib_amplitude"])
        t = np.arange(n) * DT
        ramp = np.minimum(1, t / 0.5)
        center = np.r_[self.socket_nominal[:2], self.believed_top + P["calib_height"]]
        for i in range(n):
            wave = (amp[:, None] * np.sin(2 * np.pi * freqs * t[i] + phases)).sum(axis=1) / 3
            tip = start + ramp[i] * (center + wave - start)
            self.step(self.tip_goal(tip), "calibrate")
        k0 = P["calib_skip"]
        X = np.array([self._id_features(k) for k in range(k0, n)])  # T x N x 4
        Y = np.array([self._tau_physics(k) for k in range(k0, n)])  # T x N
        lam = P["id_ridge"]
        fit = []
        for j in range(N):
            A = X[:, j, :]
            fit.append(np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Y[:, j]))
        self.id_fit = np.array(fit)
        if self.seqcal is not None:
            from .seqcal import predict_coefficients
            L = self.log
            self.seq_fit = predict_coefficients(self.seqcal, np.array(L["tau_actuator"][k0:n]), np.array(L["qvel"][k0:n]), Y)

    def approach_and_tare(self):
        start = self.d.site_xpos[self.tip_site].copy()
        above = np.r_[self.socket_nominal[:2], self.believed_top + P["approach_height"]]
        n = P["approach_steps"]
        for i in range(n):
            s = (1 - np.cos(np.pi * (i + 1) / n)) / 2
            self.step(self.tip_goal(start + s * (above - start)), "approach")
        for _ in range(P["settle_steps"]):
            self.step(self.tip_goal(above), "settle")
        k = P["tare_steps"]
        for s in SIGNALS:
            if self.f_hat[s]:
                self.tare[s] = self.tare[s] + np.mean(self.f_hat[s][-k:], axis=0)
        return above

    def outcome(self, declared, stop_step):
        L = self.log
        depth = L["tip"][-1][2] - self.true_floor
        seated = bool(depth < P["seated_depth_tol"] and L["latch"][-1] < P["latch_engaged_tol"])
        # Damage is judged on sustained force: the peak of the force averaged
        # over force_window_steps (100 ms). The brief impact when the pin
        # bottoms out depends on approach speed, not on the force signal, and
        # is inflated by rigid contact in simulation; it is reported separately.
        f = np.array(L["f_true"])
        w = P["force_window_steps"]
        c = np.cumsum(np.vstack([np.zeros(3), f]), axis=0)
        sustained = np.linalg.norm((c[w:] - c[:-w]) / w, axis=1)
        peak = float(sustained.max())
        impact = float(np.linalg.norm(f, axis=1).max())
        return dict(seed=self.seed, declared=declared, seated=seated, peak_force=peak, peak_force_20ms=impact,
                    over_limit=peak > P["force_limit"], final_depth_mm=depth * 1e3, stop_step=stop_step,
                    **{f"cell_{k}": (v.tolist() if hasattr(v, "tolist") else v) for k, v in self.cell.items()})


def measured_tip(tr):
    """Peg-tip position from the robot's own joint encoders (noisy qpos,
    nominal kinematics), as a real robot would know it."""
    nd = tr.nd_fk
    nd.qpos[:] = tr.d.qpos
    nd.qpos[:N] = tr.log["qpos"][-1]
    mujoco.mj_kinematics(tr.nominal, nd)
    return nd.site_xpos[tr.tip_site].copy()


def _push(tr, policy, signal, params, start_tip, target_z):
    """Descend from start_tip until the policy decides. Returns
    (declared, stop_step, filtered force vector at the stop)."""
    v = params["descend_speed"] * DT
    tip_goal = np.array(start_tip, float)
    F = np.zeros(3)
    max_steps = int((tip_goal[2] - target_z) / v) + params["hold_steps"]
    for _ in range(max_steps):
        tip_goal[2] = max(tip_goal[2] - v, target_z)
        f = tr.step(tr.tip_goal(tip_goal), "push")
        k = len(tr.log["phase"]) - 1
        if policy == "position":
            if tip_goal[2] <= target_z:
                return True, k, F
            continue
        # The same low-pass filter for every force signal.
        F = params["filter_alpha"] * f[signal] + (1 - params["filter_alpha"]) * F
        if policy == "threshold" and F[2] > params["threshold_force"]:
            return True, k, F
        if policy == "seat_check" and F[2] > params["seat_force"]:
            depth = measured_tip(tr)[2] - tr.believed_floor
            return bool(depth < params["seat_depth_tol"]), k, F
    return False, len(tr.log["phase"]) - 1, F


def _move(tr, tip_from, tip_to, steps, phase):
    for i in range(steps):
        s = (1 - np.cos(np.pi * (i + 1) / steps)) / 2
        tr.step(tr.tip_goal(tip_from + s * (tip_to - tip_from)), phase)


def run_trial(env, seed, policy, signal=None, learned=None, level="train", params=None, on_step=None, seqcal=None):
    """policy:
      "position"   no force: drive the tip to the believed floor minus an
                   overtravel, then report seated.
      "threshold"  push until the force passes threshold_force, then
                   report seated (force alone; can pass a half-seated peg).
      "seat_check" push until the force passes seat_force, then report
                   seated only if the encoders put the tip within
                   seat_depth_tol of the believed floor; otherwise report a
                   failure (jammed, or stuck on the latch). With retries > 0,
                   a failure with a large sideways force (a jam on the
                   chamfer or rim) backs off, shifts along that force (it
                   points toward the hole) and tries again.
    signal: which force estimate drives the policy (SIGNALS)."""
    params = {**P, **(params or {})}
    tr = Trial(env, seed, level, learned, seqcal)
    tr.nd_fk = mujoco.MjData(tr.nominal)
    tr.on_step = on_step
    tr.calibrate()
    above = tr.approach_and_tare()
    floor = tr.believed_floor
    target_z = floor - (params["overtravel"] if policy == "position" else params["max_overtravel"])
    start, retries = above, 0
    while True:
        declared, stop_step, F = _push(tr, policy, signal, params, start, target_z)
        if declared or policy != "seat_check" or retries >= params["retries"]:
            break
        # On the chamfer or rim the sideways force is large and points toward
        # the hole. Stuck on the latch inside the hole it is near zero (the
        # latch and the opposite wall push in opposite directions), so a
        # small sideways force means there is nothing to correct.
        tip = measured_tip(tr)
        lateral = F[:2]
        n = np.linalg.norm(lateral)
        if n < params["retry_min_lateral"]:
            break
        retries += 1
        back = tip + np.array([0, 0, params["retry_backoff"]])
        _move(tr, tip, back, params["retry_steps"], "recover")
        shifts = np.atleast_1d(params["retry_shift"])  # one value, or a schedule per retry
        start = back + np.r_[shifts[min(retries - 1, len(shifts) - 1)] * lateral / n, 0]
        _move(tr, back, start, params["retry_steps"], "recover")
    if declared is None:
        declared = False
    if policy != "position" or not declared:
        # Stop pushing: back the goal off to where the tip is now, so the
        # force settles instead of building.
        hold = tr.tip_goal(measured_tip(tr))
    else:
        hold = tr.log["goal"][-1].copy()
    for _ in range(params["hold_steps"]):
        tr.step(hold, "hold")
    res = tr.outcome(declared, stop_step)
    res.update(policy=policy, signal=signal or "none", retries=retries)
    return res, tr
