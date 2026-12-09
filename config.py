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
    push_speed=(0.4, 0.55),  # downward action; -1.0 drove joint 6 into its stop
    explore_scale=(0.25, 0.5),  # then uniform random actions in +/- scale
)

# --- Model mismatch -----------------------------------------------------
# Each simulated episode's arm differs from the nominal model the
# estimators use, the way a real arm differs from its URDF. Values are
# drawn per episode (per joint/link where it applies):
#   mass, armature   relative error, uniform in +/- value
#   payload          extra mass (kg) on the hand, uniform in range
#   friction         Coulomb joint friction (N*m), uniform in range
#   damping          viscous joint friction (N*m*s/rad), uniform in range
#   torque_gain      motor-torque measurement scale error, +/- value
#   torque_offset    motor-torque measurement offset (N*m), +/- value
# The estimators model none of these: their mass matrix and bias forces
# come from the nominal model, with no friction.
MISMATCH = {
    "train": dict(mass=0.10, armature=0.10, payload=(0.0, 0.5), friction=(0.2, 1.0), damping=(0.05, 0.5), torque_gain=0.05, torque_offset=0.3),
    # Out-of-distribution test: every range lies outside the training range.
    "ood": dict(mass=0.20, armature=0.20, payload=(0.5, 1.0), friction=(1.0, 2.0), damping=(0.5, 1.0), torque_gain=0.10, torque_offset=0.6),
}
# Measurement noise (std), added to what the estimators see.
SENSOR_NOISE = dict(qpos=1e-4, qvel=2e-3, torque=0.3)  # rad, rad/s, N*m
OOD_DATA_PATH = ROOT / "data" / "dataset_ood.npz"
OOD_SEEDS = list(range(1000, 1010))  # 10 out-of-distribution test episodes

# --- Estimators ---------------------------------------------------------
# Joint acceleration is finite-differenced from velocity. "backward" is
# causal (usable in real time); "central" looks one step (20 ms) ahead.
ACC_DIFF = "backward"
# Momentum-observer gain K (1/s) is picked from this grid by RMSE on the
# training episodes. K * dt must stay below 1 at 50 Hz (dt = 0.02 s).
OBSERVER_GAINS = [2.5, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50]

# --- Models -------------------------------------------------------------
TRAIN_SEEDS = [0, 1, 2, 3, 4]
# Learned models: "pure" predicts contact torque directly; "hybrid" and
# "observer_hybrid" predict the residual of the physics-only estimate
# and of the momentum observer, respectively.
LEARNED = ["pure", "hybrid", "observer_hybrid"]
MLP = dict(
    hidden_layer_sizes=(64, 64),
    activation="relu",
    max_iter=2000,
    early_stopping=True,
    n_iter_no_change=20,
)

# --- Evaluation ---------------------------------------------------------
# A step "fails" when the estimate is off by more than this on any joint.
FAIL_THRESHOLD_NM = 2.0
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

# --- Insertion task -------------------------------------------------------
INSERTION = dict(
    socket_xy=[-0.10, 0.0],  # nominal socket position on the table (world frame)
    geometry=dict(
        peg_half=0.005,  # 10 mm round pin (radius)
        peg_length=0.065,  # from the gripper's eef frame to the tip
        peg_mass=0.03,
        clearance=0.0005,  # per side
        hole_depth=0.025,
        chamfer=0.004,  # 45-degree lead-in
        socket_height=0.035,
        socket_half=0.02,
        latch_depth=0.012,  # latch rod height, below the socket's top face
        latch_radius=0.002,
        latch_protrusion=0.0025,  # how far the relaxed latch reaches into the hole
        groove_half_len=0.0045,  # caps of the neighbouring capsules round the groove edges
        groove_depth=0.0025,
        friction=0.3,
    ),
    controller=dict(kp=[100, 100, 100, 200, 200, 200]),  # OSC acceleration gains
    # Per-trial errors between the cell the robot believes in and the real one.
    randomization=dict(xy=0.002, z=0.005, latch_stiffness=(3500, 8000), friction=(0.2, 0.5)),
    policy=dict(
        # free-space calibration (label-free friction/gain identification)
        calib_steps=200, calib_skip=10, calib_height=0.06, calib_amplitude=[0.04, 0.04, 0.02],
        id_vel_scale=0.02, id_ridge=1e-3,
        # approach, settle and tare above the believed socket position
        approach_steps=50, approach_height=0.015, settle_steps=25, tare_steps=10,
        descend_speed=0.008,  # m/s, commanded
        max_overtravel=0.015,  # how far past the believed floor any policy may command
        overtravel=0.004,  # position-only policy: tuned on training trials
        threshold_force=15.0,  # threshold policy: tuned on training trials
        # seat-check policy (fixed by design, not tuned): stop above the latch
        # plateau, then accept only if the tip is within the socket's
        # height tolerance (+-5 mm) of the believed floor
        seat_force=20.0, seat_depth_tol=0.0055,
        # miss recovery (seat-check policy only)
        retries=0, retry_backoff=0.004, retry_shift=0.002, retry_steps=15, retry_min_lateral=4.0,
        filter_alpha=0.3,  # exponential low-pass on the force signal, every policy
        hold_steps=25,
        # outcome
        force_limit=40.0,  # N, sustained (see force_window_steps); above this the part counts as damaged
        force_window_steps=5,  # 100 ms
        seated_depth_tol=0.001, latch_engaged_tol=0.0005,
    ),
)

# Parallel simulation workers. Each needs about 0.8 GB of RAM; 4 fits an 8 GB laptop.
JOBS = 4

INSERTION_EVAL = dict(
    train_seeds=list(range(0, 50)),  # tune the baselines' free parameter here
    # held-out trials. (2000-2099 were the first held-out set; I used its
    # failures to redesign the recovery rule, so it was retired.)
    test_seeds=list(range(4000, 4100)),
    sweep_seeds=list(range(3000, 3050)),  # speed sweep
    learn_seeds=list(range(5000, 5200)),  # insertion training data for the learned residual (insertion_train.py)
    overtravel_grid=[0.002, 0.004, 0.006, 0.008, 0.010, 0.012, 0.014],
    threshold_grid=[10.0, 15.0, 20.0, 25.0, 30.0, 35.0],
    speeds=[0.004, 0.008, 0.016, 0.032],
    retries=6,  # tuned on dev seeds 6000-6299 (recovery_dev.py)
)
