"""All experiment settings in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "dataset.npz"
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
MEDIA_DIR = ROOT / "media"

# --- Simulation ---------------------------------------------------------
ENV = dict(env_name="Lift", robots="Panda", control_freq=50)
N_ARM = 7  # Panda arm DOF (gripper fingers excluded)
N_EPISODES = 40
EPISODE_STEPS = 300  # 6 s at 50 Hz
# Episode i is simulated with seed i. Every 4th episode (2, 6, 10, ...)
# is held out for testing: 30 train / 10 test.
TEST_EPISODES = [i for i in range(N_EPISODES) if i % 4 == 2]
TRAIN_EPISODES = [i for i in range(N_EPISODES) if i % 4 != 2]

# Scripted contact episode (OSC_POSE delta actions + gripper, 7-D).
# Phase lengths are drawn per episode from these ranges.
SCRIPT = dict(
    idle_steps=(10, 40),  # gripper opens, arm still
    push_steps=(50, 100),  # push down, gripper open
    push_closed_steps=60,  # keep pushing, gripper closed
    explore_scale=(0.25, 0.5),  # then uniform random actions in +/- scale
)

# --- Models -------------------------------------------------------------
TRAIN_SEEDS = [0, 1, 2, 3, 4]
MLP = dict(
    hidden_layer_sizes=(64, 64),
    activation="relu",
    max_iter=2000,
    early_stopping=True,
    n_iter_no_change=20,
)

# --- Evaluation ---------------------------------------------------------
# A step "fails" when the estimate is off by more than this on any joint.
FAIL_THRESHOLD_NM = 5.0
# Steps within this many steps of contact starting or ending count as
# "contact transition" in the failure analysis.
TRANSITION_WINDOW = 3

# --- Ablations ----------------------------------------------------------
TRAIN_SIZES = [2, 4, 8, 15, 30]  # training episodes for the learning curve

# --- Rendering ----------------------------------------------------------
RENDER = dict(
    # fixed free camera looking at the arm and the table
    camera=dict(lookat=[-0.35, -0.02, 1.06], azimuth=120, elevation=-20, distance=1.6),
    width=400,
    height=300,
    frame_skip=3,  # full-episode GIF: every 3rd control step
    colors=64,
)
