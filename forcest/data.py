"""Generate and load the episode dataset."""
import numpy as np

import config

KEYS = ["qpos", "qvel", "tau_actuator", "tau_bias", "mass", "tau_contact", "in_contact", "phase_starts", "cube_xy", "explore_scale"]


def generate(path=config.DATA_PATH):
    from .sim import make_env, run_episode

    env = make_env()
    arrays = {}
    for i in range(config.N_EPISODES):
        ep = run_episode(env, seed=i)
        for k in KEYS:
            arrays[f"ep{i}_{k}"] = ep[k]
        print(f"episode {i:2d}: contact on {ep['in_contact'].mean():.0%} of steps, cube at {np.round(ep['cube_xy'], 3)}")
    env.close()
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, n_episodes=config.N_EPISODES, **arrays)
    print(f"Saved {config.N_EPISODES} episodes to {path}")


def load(path=config.DATA_PATH):
    d = np.load(path)
    return [{k: d[f"ep{i}_{k}"] for k in KEYS} for i in range(int(d["n_episodes"]))]
