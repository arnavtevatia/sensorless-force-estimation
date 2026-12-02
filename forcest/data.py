"""Generate and load episode datasets."""
import numpy as np

import config

PARAMS = ["mass_scale", "armature_scale", "payload", "friction", "damping", "torque_gain", "torque_offset"]
KEYS = [
    "qpos", "qvel", "tau_actuator", "tau_bias", "mass", "tau_contact", "limit_margin",
    "in_contact", "phase_starts", "cube_xy", "explore_scale",
] + [f"param_{p}" for p in PARAMS]


def generate(path, seeds, level):
    """Simulate one episode per seed with the given mismatch level."""
    from .sim import make_env, run_episode

    env = make_env()
    arrays = {}
    near_limit = 0
    for k, seed in enumerate(seeds):
        ep = run_episode(env, seed=seed, level=level)
        for key in KEYS:
            arrays[f"ep{k}_{key}"] = ep[key]
        near_limit += int((ep["limit_margin"] < 0.02).sum())
        print(f"[{level}] seed {seed:4d}: contact on {ep['in_contact'].mean():.0%} of steps, payload {ep['param_payload']:.2f} kg")
    env.close()
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, n_episodes=len(seeds), seeds=np.array(seeds), level=level, **arrays)
    print(f"Saved {len(seeds)} episodes to {path.name}; steps with a joint within 0.02 rad of a stop: {near_limit}")


def generate_all():
    generate(config.DATA_PATH, list(range(config.N_EPISODES)), "train")
    generate(config.OOD_DATA_PATH, config.OOD_SEEDS, "ood")


def load(path=config.DATA_PATH):
    d = np.load(path)
    return [{k: d[f"ep{i}_{k}"] for k in KEYS} for i in range(int(d["n_episodes"]))]
