"""Render GIFs of a held-out episode: MuJoCo view + live contact-torque plot.

    python render.py   # writes media/estimate.gif and media/failure.gif

The episode is re-simulated from its seed (deterministic on one machine)
and the replay is checked against the dataset before frames are used.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image

import config
from forcest import data
from forcest.models import Estimator, physics_estimate
from forcest.sim import make_env, run_episode

FPS_SIM = config.ENV["control_freq"]
W, H = config.RENDER["width"], config.RENDER["height"]
PLOT_COLORS = ["#000000", "#4C78A8", "#54A24B", "#E45756", "#FFFFFF", "#EBEBEB"]


def camera():
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    c = config.RENDER["camera"]
    cam.lookat[:] = c["lookat"]
    cam.azimuth, cam.elevation, cam.distance = c["azimuth"], c["elevation"], c["distance"]
    return cam


def replay_frames(seed, steps, ep_ref):
    env = make_env()
    frames, renderer, cam = {}, {}, camera()

    def grab(e, t):
        if t in steps:
            if "r" not in renderer:  # robosuite rebuilds the model on reset
                renderer["r"] = mujoco.Renderer(e.sim.model._model, H, W)
            r = renderer["r"]
            r.update_scene(e.sim.data._data, camera=cam)
            frames[t] = r.render().copy()

    ep = run_episode(env, seed, on_step=grab)
    env.close()
    drift = np.abs(ep["tau_contact"] - ep_ref["tau_contact"]).max()
    assert drift < 1e-6, f"replay differs from dataset by {drift:.2e}; regenerate data on this machine"
    return frames


def make_gif(path, ep, seed, preds, joint, steps, title, playback=1.0, markers=False):
    """steps: control steps to show; playback < 1 = slow motion."""
    frames = replay_frames(seed, set(steps), ep)
    t = np.arange(config.EPISODE_STEPS) / FPS_SIM
    lo, hi = steps[0], steps[-1]

    fig, ax = plt.subplots(figsize=(W / 100, H / 100), dpi=100)
    ax.plot(t[lo : hi + 1], ep["tau_contact"][lo : hi + 1, joint], color="black", lw=2, label="Ground truth")
    mk = dict(marker="o", ms=2.5) if markers else {}
    ax.plot(t[lo : hi + 1], preds["physics"][lo : hi + 1, joint], color="#4C78A8", lw=1.2, label="Physics-only", **mk)
    ax.plot(t[lo : hi + 1], preds["hybrid"][lo : hi + 1, joint], color="#54A24B", lw=1.5, label="Hybrid (ours)", **mk)
    cursor = ax.axvline(t[lo], color="#E45756", lw=1.2)
    ax.set_xlabel("Time (s)", fontsize=8)
    ax.set_ylabel(f"Joint {joint + 1} contact torque (N·m)", fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7, loc="lower left")
    ax.grid(alpha=0.25)
    fig.tight_layout()

    out = []
    for s in steps:
        cursor.set_xdata([t[s], t[s]])
        fig.canvas.draw()
        plot = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        out.append(np.concatenate([frames[s], plot[:H, :W]], axis=1))
    plt.close(fig)
    frame_dt = (steps[1] - steps[0]) / FPS_SIM / playback
    # One shared palette keeps the GIF small and avoids per-frame flicker.
    # The plot colors are added as solid swatches so thin lines keep them.
    sample = np.concatenate(out[:: max(1, len(out) // 8)], axis=0)
    swatches = np.concatenate([np.full((40, sample.shape[1], 3), Image.new("RGB", (1, 1), c).getpixel((0, 0)), np.uint8) for c in PLOT_COLORS])
    palette = Image.fromarray(np.concatenate([sample, swatches])).quantize(config.RENDER["colors"])
    imgs = [Image.fromarray(f).quantize(palette=palette, dither=Image.Dither.NONE) for f in out]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=round(frame_dt * 1000), loop=0, optimize=True)
    print(f"Wrote {path} ({len(out)} frames, {path.stat().st_size / 1e6:.1f} MB)")


def main():
    episodes = data.load()
    hybrid = Estimator.load(config.CHECKPOINT_DIR / "hybrid_seed0.joblib")
    skip = config.RENDER["frame_skip"]
    config.MEDIA_DIR.mkdir(exist_ok=True)

    # Typical case: the held-out episode with median hybrid RMSE.
    test = config.TEST_EPISODES
    preds = {i: {"physics": physics_estimate(episodes[i]), "hybrid": hybrid.predict(episodes[i])} for i in test}
    err = {i: np.sqrt(((preds[i]["hybrid"] - episodes[i]["tau_contact"]) ** 2).mean()) for i in test}
    typical = sorted(test, key=err.get)[len(test) // 2]
    ep = episodes[typical]
    joint = int(np.abs(ep["tau_contact"]).max(axis=0).argmax())
    make_gif(
        config.MEDIA_DIR / "estimate.gif", ep, typical, preds[typical], joint,
        list(range(0, config.EPISODE_STEPS, skip)),
        f"Held-out episode {typical} (median error), real time",
    )

    # Failure: 1 s around the single worst hybrid error in the test set.
    worst_i, worst_t = max(
        ((i, int(np.abs(preds[i]["hybrid"] - episodes[i]["tau_contact"]).max(axis=1).argmax())) for i in test),
        key=lambda it: np.abs(preds[it[0]]["hybrid"] - episodes[it[0]]["tau_contact"]).max(axis=1)[it[1]],
    )
    ep = episodes[worst_i]
    joint = int(np.abs(preds[worst_i]["hybrid"][worst_t] - ep["tau_contact"][worst_t]).argmax())
    lo = max(0, worst_t - 15)
    hi = min(config.EPISODE_STEPS - 1, worst_t + 35)
    make_gif(
        config.MEDIA_DIR / "failure.gif", ep, worst_i, preds[worst_i], joint,
        list(range(lo, hi + 1)),
        f"Largest error, episode {worst_i} at t={worst_t / FPS_SIM:.2f} s (0.25x speed)",
        playback=0.25,
        markers=True,
    )


if __name__ == "__main__":
    main()
