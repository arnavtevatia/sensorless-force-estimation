# Sensorless contact-force estimation

Estimating the external contact torque on a robot arm's joints from
signals the robot already has (joint position, velocity and motor
torque), with no force-torque sensor. A rigid-body dynamics model gives
a physics-based estimate, and a small neural network learns to correct
what that model misses. Built in simulation with MuJoCo and robosuite
on a Franka Panda arm, where the simulator's own contact forces serve as
ground truth.

![Held-out comparison](results/compare_plot.png)

## Approach

The rigid-body dynamics identity relates motor torque, motion and
external torque:

```
tau_actuator + tau_external = M(q) qacc + C(q, qvel) qvel + g(q)
```

so `tau_external ≈ M(q) qacc_hat + bias(q, qvel) - tau_actuator`.
A real robot has no acceleration sensor, so `qacc_hat` is
finite-differenced from joint velocity, just as it would be on
hardware. That noise, plus anything the rigid-body model leaves out,
is the error the learned part has to fix.

Four estimators are compared on episodes held out entirely from
training (split by episode, never by timestep):

| Estimator | What it does |
|---|---|
| Zero | Always predicts no contact (reference floor) |
| Physics-only | The dynamics identity above, no learning |
| Pure learned | MLP from joint state + motor torque straight to external torque |
| Hybrid | Physics-only estimate + an MLP trained on its residual error |

## Results (held-out RMSE, N·m)

| Method | 16 episodes (4 test) | 40 episodes (10 test) |
|---|---|---|
| Zero prediction | 19.05 | 18.31 |
| Physics-only | 8.31 | 8.64 |
| Pure learned (no physics) | 4.61 | 1.94 |
| Hybrid (physics + residual) | **2.99** | 1.96 |

With 16 training episodes, the hybrid model's error is 35% lower than
the pure-learned model's. With 40 episodes the two are tied: a flexible
enough network learns from data what the physics prior supplied up
front. The physics prior's value is data efficiency, which matters most
on real hardware, where every episode is expensive to collect.

**Input-signal ablation** (hybrid model, 40 episodes): each signal is
removed from the residual network's inputs and the model is retrained.

![Input-signal ablation](results/ablation_plot.png)

Acceleration and motor torque matter most, which matches the physics:
they are the two terms the dynamics identity combines directly. Joint
position barely matters (removing it slightly lowered error on this
run).

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.12 is required: numpy 1.26.4 (pinned for robosuite) has no
wheels for 3.13+.

**MuJoCo 3.15 / robosuite 1.5.2 compatibility patch.** robosuite 1.5.2
was written against an older MuJoCo API in two places:

1. A joint-type check (`get_joint_qpos_addr` / `get_joint_qvel_addr`)
   compares a `numpy.int32` against a tuple of MuJoCo enum members
   with `in`, which silently evaluates `False` under mujoco 3.15's enum
   implementation even when the values match.
2. `Controller.update()` calls the old `mj_fullM(model, dst, qM)`
   signature and reads `sim.data.qM`, which no longer exists in
   mujoco 3.15 (the signature is now `mj_fullM(model, data, dst)`).

Both are patched at import time in `src/mujoco_robosuite_patch.py`, so
every script imports that module before `robosuite`.

## Running it

```bash
# 1. Generate episodes (scripted push/grasp contact in robosuite's Lift
#    task) -> data/dataset.npz. Optional: the committed data is what the
#    results above come from (see Reproducibility).
python src/generate_dataset.py --n-episodes 40

# 2. Train and compare the four estimators (every 4th episode held out)
python src/train_compare.py
python src/make_compare_plot.py

# 3. Input-signal ablation -> results/ablation_plot.png
python src/ablation.py

# 16-episode results
python src/train_compare.py --dataset dataset_16ep_original.npz --out compare_results_16ep.npz
```

`src/feasibility_check.py` and `src/make_plot.py` are an earlier
single-episode check of the physics-only baseline, kept for reference.

## Reproducibility

MuJoCo contact simulation is not bit-identical across machines: the
same seeds give slightly different episodes on a different CPU or OS,
which shifts RMSE by roughly 0.1–0.4 N·m without changing the ranking.
Both datasets are committed in `data/`. To reproduce the numbers above
exactly, run steps 2–3 on the committed data rather than regenerating
it.

## Design notes

- **Dynamics model:** uses MuJoCo's own `mj_fullM` and bias-force
  terms. The identity is library-agnostic; Pinocchio would do the same
  job if the dynamics model needs to be independent of the simulator.
- **Networks:** scikit-learn `MLPRegressor` (two hidden layers of 64).
  PyTorch would allow custom losses and GPU training as the project
  grows.

## Next steps

- RMSE as a function of training-set size, to measure the
  data-efficiency gap between pure-learned and hybrid directly.
- Results averaged over several training seeds, with error bars.
- More contact types (insertion, varied objects), not just pushing and
  grasping a cube.
- Residual-network design aimed at keeping the hybrid's advantage as
  data grows.
