"""GIF of one held-out insertion trial: close-up view (socket drawn
see-through) + live insertion force, true vs. estimated.

    python render_insertion.py            # picks a test trial that needed a recovery
    python render_insertion.py --seed N   # any trial seed

Writes media/insertion.gif. The trial is re-simulated from its seed with
the same policy as in insertion_eval.py (seat check + recovery, driven by
the rigid-body estimate) and checked against results/insertion_trials.csv.
"""
import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image

import config
from forcest.insertion import run_trial
from forcest.insertion_env import make_insertion_env

W, H = config.RENDER["width"], config.RENDER["height"]
FPS = config.ENV["control_freq"]
SKIP = 2
METHOD = "Seat check + recovery, rigid-body estimate"
PLOT_COLORS = ["#000000", "#4C78A8", "#E45756", "#54A24B", "#FFFFFF", "#EBEBEB", "#F2CF5B"]


def pick_seed():
    with open(config.RESULTS_DIR / "insertion_trials.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["experiment"] == "main" and r["method"] == METHOD]
    recovered = [r for r in rows if int(r["retries"]) > 0 and r["success"] == "True"]
    chosen = (recovered or rows)[0]
    return int(chosen["seed"]), chosen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    expected = None
    if args.seed is None:
        args.seed, expected = pick_seed()

    env = make_insertion_env()
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    frames, state = {}, {}

    def grab(tr):
        k = len(tr.log["phase"]) - 1
        if tr.log["phase"][-1] == "calibrate" or k % SKIP:
            return
        if "r" not in state:
            m = tr.m
            for g in range(m.ngeom):  # see-through socket so the pin is visible inside
                if m.geom(g).name.startswith("socket_"):
                    m.geom_rgba[g, 3] = 0.3
            state["r"] = mujoco.Renderer(m, H, W)
            cam.lookat[:] = tr.socket_nominal + [0, 0, 0.035]
            cam.azimuth, cam.elevation, cam.distance = 150, -10, 0.13
        r = state["r"]
        r.update_scene(tr.d, camera=cam)
        frames[k] = r.render().copy()

    res, tr = run_trial(env, args.seed, "seat_check", "physics", params=dict(retries=config.INSERTION_EVAL["retries"]),
                        on_step=grab)
    if expected is not None:
        assert res["seated"] == (expected["seated"] == "True") and res["retries"] == int(expected["retries"]), \
            "replay differs from results/insertion_trials.csv"

    steps = sorted(frames)
    ph = np.array(tr.log["phase"])
    t = np.arange(len(ph)) / FPS
    F = np.array(tr.log["f_true"])[:, 2]
    Fhat = np.array(tr.f_hat["physics"])[:, 2]
    lo, hi = steps[0], steps[-1]

    fig, ax = plt.subplots(figsize=(W / 100, H / 100), dpi=100)
    ax.plot(t[lo:hi + 1], F[lo:hi + 1], color="black", lw=2, label="True force")
    ax.plot(t[lo:hi + 1], Fhat[lo:hi + 1], color="#4C78A8", lw=1.2, label="Estimated (no sensor)")
    ax.axhline(config.INSERTION["policy"]["seat_force"], color="#54A24B", ls="--", lw=1, label="Seat force")
    ax.axhline(config.INSERTION["policy"]["force_limit"], color="#E45756", ls=":", lw=1, label="Force limit")
    rec = ph == "recover"
    starts = np.flatnonzero(rec & ~np.r_[False, rec[:-1]])
    ends = np.flatnonzero(rec & ~np.r_[rec[1:], False])
    for a, b in zip(starts, ends):
        ax.axvspan(t[a], t[b], color="#F2CF5B", alpha=0.6, lw=0, label="Jam: back off + shift" if a == starts[0] else None)
    attempt = np.cumsum(np.r_[0, (rec[1:] & ~rec[:-1]).astype(int)])  # retries started so far
    cursor = ax.axvline(t[lo], color="#000000", lw=1.0)
    status = ax.text(0.02, 0.95, "", transform=ax.transAxes, fontsize=8, va="top", weight="bold")
    ax.set_xlabel("Time (s)", fontsize=8)
    ax.set_ylabel("Insertion force (N)", fontsize=8)
    ax.set_ylim(-8, max(45, F.max() + 5))
    ax.set_title(f"Held-out trial {args.seed}: sensorless insertion", fontsize=9)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6.5, loc="center left")
    ax.grid(alpha=0.25)
    fig.tight_layout()

    labels = {"approach": "approach", "settle": "settle + tare", "push": "pushing", "recover": "jam detected: back off + shift",
              "hold": "seated" if res["seated"] else "stopped (not seated)"}
    out = []
    for s in steps:
        cursor.set_xdata([t[s], t[s]])
        text = labels.get(ph[s], ph[s])
        if ph[s] == "push" and attempt[s]:
            text = f"pushing (retry {attempt[s]})"
        status.set_text(text)
        fig.canvas.draw()
        plot = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        out.append(np.concatenate([frames[s], plot[:H, :W]], axis=1))
    plt.close(fig)
    sample = np.concatenate(out[:: max(1, len(out) // 8)], axis=0)
    swatches = np.concatenate([np.full((40, sample.shape[1], 3), Image.new("RGB", (1, 1), c).getpixel((0, 0)), np.uint8) for c in PLOT_COLORS])
    palette = Image.fromarray(np.concatenate([sample, swatches])).quantize(128)
    imgs = [Image.fromarray(f).quantize(palette=palette, dither=Image.Dither.NONE) for f in out]
    path = config.MEDIA_DIR / "insertion.gif"
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=round(SKIP / FPS * 1000), loop=0, optimize=True)
    print(f"Wrote {path} ({len(out)} frames, {path.stat().st_size / 1e6:.1f} MB); trial outcome: {res}")


if __name__ == "__main__":
    main()
