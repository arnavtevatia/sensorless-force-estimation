"""
Single-episode feasibility check for the physics-only baseline.

Runs a contact-rich scripted episode in robosuite's Lift task (Franka
Panda arm), and tests whether the physics-only baseline estimator
can recover the simulator's
ground-truth external (contact) force from signals a real robot would
actually have: joint position and velocity (joint acceleration is
estimated by finite-differencing velocity, since real robots don't
have acceleration sensors).

Physics-only baseline, standard rigid-body dynamics identity:
    tau_actuator + tau_external = M(q) @ qacc + C(q, qv) @ qv + g(q)
    =>  tau_external_hat = [ M(q) @ qacc_hat + bias(q, qv) ] - tau_actuator

"bias" (Coriolis + gravity, no qacc term) and M(q) both come from
mujoco's own rigid-body model (mj_fullM / mj_rne), -- the identity
itself is model-agnostic, so Pinocchio or any other rigid-body
dynamics library would work the same way.

Ground truth: mujoco's own constraint force in joint coordinates
(qfrc_constraint), which captures the net generalized force contact
is exerting on the joints at that instant.
"""
import os

import mujoco_robosuite_patch  # noqa: F401  (must be imported before robosuite)
import mujoco
import numpy as np
import robosuite

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_episode(env, n_steps=300, seed=0):
    rng = np.random.default_rng(seed)
    obs = env.reset()

    qpos_log, qvel_log, tau_actuator_log, tau_bias_log = [], [], [], []
    mass_log, tau_external_true_log = [], []

    # Scripted motion: drive the end effector down onto the cube and
    # close the gripper, then wiggle -- guarantees real sustained
    # contact rather than relying on luck from a pure random policy.
    for t in range(n_steps):
        if t < 80:
            action = np.array([0, 0, -1, 0, 0, 0, 0, -1])
        elif t < 160:
            action = np.array([0, 0, -1, 0, 0, 0, 0, 1])
        else:
            action = rng.uniform(-0.4, 0.4, env.action_dim)
            action[-1] = 1  # keep gripper closed
        action = action[: env.action_dim]
        obs, reward, done, info = env.step(action)

        sim = env.sim
        n_arm = 7  # Panda arm DOF (gripper DOFs excluded)
        qpos = np.array(sim.data.qpos[:n_arm])
        qvel = np.array(sim.data.qvel[:n_arm])
        tau_actuator = np.array(sim.data.qfrc_actuator[:n_arm])
        tau_external_true = np.array(sim.data.qfrc_constraint[:n_arm])

        # Bias force (Coriolis + centrifugal + gravity, no qacc term)
        bias_full = np.array(sim.data.qfrc_bias)

        # Full mass matrix, sliced to the arm's DOFs
        nv = sim.model.nv
        mass_full = np.ndarray((nv, nv), dtype=np.float64, order="C")
        mujoco.mj_fullM(sim.model._model, sim.data._data, mass_full)
        mass_full = mass_full.reshape(nv, nv)

        qpos_log.append(qpos)
        qvel_log.append(qvel)
        tau_actuator_log.append(tau_actuator)
        tau_bias_log.append(bias_full[:n_arm])
        mass_log.append(mass_full[:n_arm, :n_arm])
        tau_external_true_log.append(tau_external_true)

    return {
        "qpos": np.array(qpos_log),
        "qvel": np.array(qvel_log),
        "tau_actuator": np.array(tau_actuator_log),
        "tau_bias": np.array(tau_bias_log),
        "mass": np.array(mass_log),
        "tau_external_true": np.array(tau_external_true_log),
    }


def estimate_external_torque(data, dt, use_finite_diff_qacc=True):
    """Physics-only baseline: tau_ext_hat = M @ qacc_hat + bias - tau_actuator."""
    qvel = data["qvel"]
    if use_finite_diff_qacc:
        qacc_hat = np.zeros_like(qvel)
        qacc_hat[1:-1] = (qvel[2:] - qvel[:-2]) / (2 * dt)  # central difference
        qacc_hat[0] = (qvel[1] - qvel[0]) / dt
        qacc_hat[-1] = (qvel[-1] - qvel[-2]) / dt
    else:
        raise NotImplementedError

    n = len(qvel)
    tau_ext_hat = np.zeros_like(qvel)
    for t in range(n):
        tau_ext_hat[t] = data["mass"][t] @ qacc_hat[t] + data["tau_bias"][t] - data["tau_actuator"][t]
    return tau_ext_hat


def main():
    env = robosuite.make(
        env_name="Lift",
        robots="Panda",
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        control_freq=50,
    )
    control_dt = 1.0 / 50

    print("Running scripted contact episode...")
    data = run_episode(env, n_steps=300, seed=0)
    env.close()

    n_contact_steps = int((np.abs(data["tau_external_true"]).sum(axis=1) > 1e-6).sum())
    print(f"Steps with nonzero ground-truth contact force: {n_contact_steps} / {len(data['qvel'])}")

    tau_ext_hat = estimate_external_torque(data, dt=control_dt, use_finite_diff_qacc=True)

    true = data["tau_external_true"]
    err = tau_ext_hat - true
    rmse_per_joint = np.sqrt((err ** 2).mean(axis=0))
    rmse_overall = np.sqrt((err ** 2).mean())

    # Baseline for comparison: "predict zero external force always"
    rmse_zero_baseline = np.sqrt((true ** 2).mean())

    print("\n=== Physics-only baseline, finite-differenced qacc ===")
    print("Per-joint RMSE (N*m):", np.round(rmse_per_joint, 4))
    print("Overall RMSE (N*m):  ", round(rmse_overall, 4))
    print("Zero-prediction RMSE (N*m):", round(rmse_zero_baseline, 4))
    print(f"Error reduction vs. zero baseline: {100 * (1 - rmse_overall / rmse_zero_baseline):.1f}%")

    corr = np.corrcoef(tau_ext_hat.flatten(), true.flatten())[0, 1]
    print(f"Correlation (estimate vs ground truth), all joints pooled: {corr:.4f}")

    np.savez(
        os.path.join(RESULTS_DIR, "feasibility_results.npz"),
        qpos=data["qpos"],
        qvel=data["qvel"],
        tau_actuator=data["tau_actuator"],
        tau_external_true=true,
        tau_external_hat=tau_ext_hat,
        rmse_per_joint=rmse_per_joint,
        rmse_overall=rmse_overall,
        rmse_zero_baseline=rmse_zero_baseline,
        correlation=corr,
    )
    print("\nSaved feasibility_results.npz")


if __name__ == "__main__":
    main()
