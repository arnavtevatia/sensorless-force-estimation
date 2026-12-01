"""
Generate a multi-episode dataset for the sensorless contact-force
estimation project: varied scripted contact episodes in robosuite's
Lift task (Franka Panda), logging joint state, actuator torque,
physics-model quantities (mass matrix, bias force), and the
simulator's ground-truth external (contact) torque.

Episodes are generated with different random seeds and slightly
different scripted motions so that held-out episodes are a genuine
generalization test, not just held-out timesteps from one trajectory.
"""
import argparse
import os

import mujoco_robosuite_patch  # noqa: F401
import mujoco
import numpy as np
import robosuite

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)

N_ARM = 7
CONTROL_FREQ = 50
DT = 1.0 / CONTROL_FREQ


def run_episode(env, seed, n_steps=300):
    rng = np.random.default_rng(seed)
    env.reset()

    # Randomize the scripted motion a bit per episode so episodes differ:
    # when the robot starts pushing down, how long it dwells in contact,
    # and the magnitude/direction of the post-contact exploration.
    push_start = rng.integers(10, 40)
    push_len = rng.integers(50, 100)
    explore_scale = rng.uniform(0.25, 0.5)

    qpos_log, qvel_log, tau_actuator_log = [], [], []
    tau_bias_log, mass_log, tau_external_true_log = [], [], []

    for t in range(n_steps):
        if t < push_start:
            action = np.zeros(env.action_dim)
            action[-1] = -1
        elif t < push_start + push_len:
            action = np.array([0, 0, -1, 0, 0, 0, 0, -1])
        elif t < push_start + push_len + 60:
            action = np.array([0, 0, -1, 0, 0, 0, 0, 1])
        else:
            action = rng.uniform(-explore_scale, explore_scale, env.action_dim)
            action[-1] = 1
        action = action[: env.action_dim]
        env.step(action)

        sim = env.sim
        qpos = np.array(sim.data.qpos[:N_ARM])
        qvel = np.array(sim.data.qvel[:N_ARM])
        tau_actuator = np.array(sim.data.qfrc_actuator[:N_ARM])
        tau_external_true = np.array(sim.data.qfrc_constraint[:N_ARM])
        bias_full = np.array(sim.data.qfrc_bias)

        nv = sim.model.nv
        mass_full = np.ndarray((nv, nv), dtype=np.float64, order="C")
        mujoco.mj_fullM(sim.model._model, sim.data._data, mass_full)
        mass_full = mass_full.reshape(nv, nv)

        qpos_log.append(qpos)
        qvel_log.append(qvel)
        tau_actuator_log.append(tau_actuator)
        tau_bias_log.append(bias_full[:N_ARM])
        mass_log.append(mass_full[:N_ARM, :N_ARM])
        tau_external_true_log.append(tau_external_true)

    return {
        "qpos": np.array(qpos_log),
        "qvel": np.array(qvel_log),
        "tau_actuator": np.array(tau_actuator_log),
        "tau_bias": np.array(tau_bias_log),
        "mass": np.array(mass_log),
        "tau_external_true": np.array(tau_external_true_log),
    }


def qacc_finite_diff(qvel, dt):
    qacc = np.zeros_like(qvel)
    qacc[1:-1] = (qvel[2:] - qvel[:-2]) / (2 * dt)
    qacc[0] = (qvel[1] - qvel[0]) / dt
    qacc[-1] = (qvel[-1] - qvel[-2]) / dt
    return qacc


def physics_baseline(ep):
    qacc_hat = qacc_finite_diff(ep["qvel"], DT)
    n = len(ep["qvel"])
    tau_hat = np.zeros_like(ep["qvel"])
    for t in range(n):
        tau_hat[t] = ep["mass"][t] @ qacc_hat[t] + ep["tau_bias"][t] - ep["tau_actuator"][t]
    return tau_hat, qacc_hat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-episodes", type=int, default=40)
    parser.add_argument("--out", default="dataset.npz", help="filename inside data/")
    args = parser.parse_args()

    env = robosuite.make(
        env_name="Lift",
        robots="Panda",
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        control_freq=CONTROL_FREQ,
    )

    n_episodes = args.n_episodes
    episodes = []
    for ep_idx in range(n_episodes):
        ep = run_episode(env, seed=ep_idx, n_steps=300)
        tau_phys, qacc_hat = physics_baseline(ep)
        ep["tau_physics_baseline"] = tau_phys
        ep["qacc_hat"] = qacc_hat
        ep["episode_id"] = ep_idx
        episodes.append(ep)
        contact_frac = (np.abs(ep["tau_external_true"]).sum(axis=1) > 1e-6).mean()
        print(f"episode {ep_idx}: contact fraction {contact_frac:.2f}")

    env.close()

    np.savez(
        os.path.join(DATA_DIR, args.out),
        **{f"ep{ep['episode_id']}_qpos": ep["qpos"] for ep in episodes},
        **{f"ep{ep['episode_id']}_qvel": ep["qvel"] for ep in episodes},
        **{f"ep{ep['episode_id']}_qacc_hat": ep["qacc_hat"] for ep in episodes},
        **{f"ep{ep['episode_id']}_tau_actuator": ep["tau_actuator"] for ep in episodes},
        **{f"ep{ep['episode_id']}_tau_physics_baseline": ep["tau_physics_baseline"] for ep in episodes},
        **{f"ep{ep['episode_id']}_tau_external_true": ep["tau_external_true"] for ep in episodes},
        n_episodes=n_episodes,
    )
    print(f"\nSaved {args.out} with {n_episodes} episodes x {len(episodes[0]['qvel'])} steps")


if __name__ == "__main__":
    main()
