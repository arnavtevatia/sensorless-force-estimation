# Sensorless contact-force estimation

Physics-informed residual learning for estimating external contact
force on a robot arm from joint state alone (no force-torque sensor).
Built in simulation (MuJoCo + robosuite, Franka Panda arm).

## Setup

```bash
pip install -r requirements.txt
```

**Important: a MuJoCo 3.15 / robosuite 1.5.2 compatibility patch is
required.** robosuite 1.5.2 was written against an older MuJoCo API in
two places:

1. A joint-type check (`get_joint_qpos_addr` / `get_joint_qvel_addr`)
   compares a `numpy.int32` against a tuple of MuJoCo enum members
   with `in`, which silently evaluates `False` even when the
   underlying values match, under mujoco 3.15's enum implementation.
2. `Controller.update()` calls the old two-argument `mj_fullM(model,
   dst, qM)` signature and reads `sim.data.qM`, which no longer exists
   on `MjData` in mujoco 3.15 (signature is now `mj_fullM(model, data,
   dst)`).

Both are patched at import time in `src/mujoco_robosuite_patch.py`.
**Every script that uses robosuite imports this module first** (see
the `import mujoco_robosuite_patch` line before `import robosuite` in
each script) — don't remove that import. If you pin an older mujoco
version instead (e.g. by source-building mujoco-py), these patches are
likely unnecessary, but this project was developed and verified
against mujoco 3.15.0.

## Pipeline

```bash
# 1. Generate the episode dataset (16 contact-rich scripted episodes,
#    Franka Panda + Lift task). Deterministic given the seeds in the
#    script; re-run any time to regenerate data/dataset.npz.
python src/generate_dataset.py

# 2. Train and compare the three estimators (zero / physics-only /
#    pure-learned / hybrid) on 4 held-out test episodes.
python src/train_compare.py

# 3. Regenerate the comparison plot from results/compare_results.npz
python src/make_compare_plot.py
```

`src/feasibility_check.py` + `src/make_plot.py` are the original
single-episode feasibility check from week 1 (physics-only baseline
only, no learned component) — kept for reference; the real pipeline is
`generate_dataset.py` → `train_compare.py`.

## Current results (held-out RMSE, 4 test episodes)

| Method | RMSE (N·m) | Correlation |
|---|---|---|
| Zero prediction | 19.05 | — |
| Physics-only | 8.31 | 0.90 |
| Pure learned (no physics) | 4.61 | 0.97 |
| **Hybrid (physics + residual)** | **2.99** | **0.99** |

The hybrid model (physics-informed baseline + learned residual
correction) beats both the physics-only and pure-learned alternatives
on episodes never seen during training — the central empirical
question from the proposal's AI approach section.

## Design notes, to revisit

- **Dynamics library:** Pinocchio was the planned library for
  the rigid-body dynamics computation; the current code uses MuJoCo's own
  `mj_fullM` / bias-force APIs instead, since the project is already
  built on MuJoCo/robosuite for simulation. Functionally equivalent
  for the physics identity being used — switch to Pinocchio only if
  you specifically want to decouple the dynamics model from the
  simulator (e.g. to later test on a different sim backend).
- **Learned model:** the current residual/pure-learned networks use
  scikit-learn's `MLPRegressor`, not PyTorch, because the sandbox this
  was first built in couldn't reach `download.pytorch.org`. Consider
  swapping to PyTorch once you're off that sandbox, for GPU support
  and more architecture control (custom loss functions, batching,
  etc.) as the project scales up.

## Next steps

- Expand the dataset: more contact scenarios (insertion-style contact,
  varied objects), not just pushing/grasping a cube.
- Ablation: which input signals (position / velocity / motor current)
  matter most — described in the proposal's evaluation plan but not
  yet run.
