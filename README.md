# Sensorless contact-torque estimation on a Franka Panda

**A rigid-body dynamics model plus a learned residual estimates the contact torque on each of a simulated Franka Panda's 7 joints from proprioception alone (no force sensor): 1.63 ± 0.02 N·m RMSE on 10 held-out episodes (5 training seeds), 82% lower than the dynamics model alone and 28% lower than a pure MLP.**

![Typical held-out episode](media/estimate.gif)

*Held-out episode with median error. Left: MuJoCo. Right: ground-truth contact torque on the most-loaded joint (black) vs. the physics-only estimate (blue) and the hybrid estimate (green). The gripper presses into the table from about 1 s to 3.3 s, then moves freely.*

## Results

Held-out RMSE of per-joint contact torque (N·m), 10 test episodes (3,000 steps at 50 Hz), mean ± std over 5 training seeds. Peak contact torques reach about 330 N·m; a typical steady push is about 70–100 N·m on the most-loaded joint.

| Method | All steps | Contact steps only | Training data |
|---|---|---|---|
| Zero (predict no contact) | 18.72 | 31.80 | none |
| Physics-only (rigid-body model) | 9.26 | 7.93 | none |
| Pure learned (MLP) | 2.26 ± 0.11 | 3.34 ± 0.21 | 30 episodes |
| **Hybrid (physics + learned residual)** | **1.63 ± 0.02** | **2.24 ± 0.06** | 30 episodes |

The hybrid model has lower error than pure-learned on all 10 test episodes ([`results/per_episode.csv`](results/per_episode.csv)), and its spread across seeds is 6× smaller.

### Data efficiency

<img src="media/learning_curve.png" alt="Learning curve" width="560">

Held-out RMSE vs. number of training episodes, mean ± std over 5 seeds. Each seed picks both a different subset of episodes and a different network initialization ([`results/learning_curve.csv`](results/learning_curve.csv)).

| Training episodes | 2 | 4 | 8 | 15 | 30 |
|---|---|---|---|---|---|
| Pure learned | 8.44 ± 2.09 | 5.31 ± 1.41 | 4.38 ± 1.38 | 2.83 ± 0.51 | 2.36 ± 0.16 |
| Hybrid | 7.77 ± 3.26 | 4.95 ± 1.24 | 3.22 ± 0.78 | **1.89 ± 0.10** | **1.59 ± 0.02** |

Trained on 15 episodes, the hybrid model beats pure-learned trained on all 30. With 2–4 episodes, both models are high-variance and only slightly better than physics-only (9.26). (The 30-episode row differs slightly from the main table because the episode order, and so the minibatch order, changes with the seed.)

### Which signals matter

<img src="media/input_ablation.png" alt="Input ablation" width="560">

Each signal is removed from the residual network's inputs in turn and the hybrid model is retrained (5 seeds; [`results/input_ablation.csv`](results/input_ablation.csv)):

- Removing acceleration multiplies the error by 4.1×.
- Removing motor torque multiplies it by 3.6×.
- Removing velocity multiplies it by 1.5×.
- Removing joint position barely matters (1.04×).

That ranking matches the physics: acceleration and motor torque are the two terms the dynamics identity combines directly.

## Method

**Signals used (what a real arm provides):** joint position (as sin/cos), joint velocity, and motor torque for the 7 arm joints. Joint acceleration is not measured: it is finite-differenced from velocity, as it would be on hardware.

**Physics-only estimate:** the rigid-body identity `τ_motor + τ_contact = M(q) q̈ + C(q, q̇) q̇ + g(q)`, solved for `τ_contact` with MuJoCo's mass matrix and bias forces. It is wrong wherever the model is incomplete (joint friction, damping) and wherever the differentiated acceleration is noisy.

**Hybrid estimate:** physics-only estimate + an MLP (2 hidden layers of 64, ReLU, scikit-learn) that takes the same 35 input features and predicts the physics model's residual. The pure-learned baseline is the same MLP predicting contact torque directly.

**Training data:** 30 simulated episodes × 300 steps (6 s at 50 Hz) = 9,000 labeled steps. Each model trains in under 20 s on a laptop CPU.

**Ground-truth label:** the generalized force that contacts alone exert on the arm joints, `Σ Jᵀ f` over the contact rows of MuJoCo's constraint solver. Joint friction-loss and joint-limit forces are excluded, since they are not contact.

**Episodes:** robosuite's Lift scene, Franka Panda, operational-space controller at 50 Hz. A scripted controller opens the gripper and waits, pushes the gripper straight down into the table, closes the gripper while still pushing, then makes random end-effector motions. On the test episodes, the robot touches the table on 34% of steps and the cube on only 1% (34 of 3,000).

## Evaluation

- **Split by episode, never by timestep:** every 4th episode (seeds 2, 6, …, 38) is held out entirely, giving 30 train / 10 test.
- **Per-episode randomization (seeded):**
  - waiting time before the push: 10–40 steps
  - push duration: 50–100 steps
  - random-motion amplitude: 0.25–0.5 of the action range
  - cube position: ±3 cm (robosuite's sampler)
  - initial joint angles: Gaussian noise, σ = 0.02 rad (robosuite default)
- **No sensor noise is added.**
- **Seeds:** each model is trained with 5 seeds (network initialization). Zero and physics-only have no randomness.
- **Determinism:** each episode is fully determined by its seed. `render.py` re-simulates test episodes and checks that they match the dataset exactly.

## Failure analysis

<img src="media/failure.gif" alt="Largest error" width="800">

*The single largest hybrid error in the test set, at 0.25× speed: when the gripper first hits the table, the true torque jumps in one 20 ms step, and the hybrid estimate lags one step behind.*

A step counts as a failure when the estimate is off by more than 5 N·m on any joint. Counts are over the 3,000 test steps, averaged over 5 seeds ([`results/failure_analysis.json`](results/failure_analysis.json)):

| Where | Steps | Physics-only | Pure learned | Hybrid |
|---|---|---|---|---|
| Contact transition (±3 steps of contact starting or ending) | 296 | 250 | 93 | **61** |
| Free motion (no contact) | 1,795 | 1,212 | 111 | **63** |
| Sustained contact | 909 | 743 | 76 | **10** |

1. **Impacts (contact transitions).** 20% of transition steps fail. Contact torque changes within a single 20 ms step, faster than a 50 Hz estimator can follow (see the GIF above).
2. **Phantom torque in free motion.** 4% of free-motion steps fail: during fast random motion the estimate shows contact torque that isn't there. The likely source is noise in the differentiated acceleration, which the input ablation shows the model relies on heavily.
3. **Sustained contact is nearly solved.** 1% of steps fail, compared with 82% for physics-only.

## Reproduce

Python 3.12 (numpy 1.26.4, pinned by robosuite 1.5.2, has no 3.13+ wheels).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python eval.py      # evaluate the committed checkpoints -> results/, media/comparison.png
python render.py    # re-simulate test episodes -> media/estimate.gif, media/failure.gif
python train.py     # retrain all 10 models (about 2 min) -> checkpoints/
python ablate.py    # learning curve + input ablation (about 15 min) -> results/, media/
python ablate.py --plot-only   # redraw the ablation plots from the saved CSVs
python train.py --regenerate   # re-simulate the 40-episode dataset first
```

All settings (episode script, split, seeds, network, thresholds, camera) live in [`config.py`](config.py). The dataset (`data/dataset.npz`, 5.4 MB) and checkpoints (1.6 MB) are committed, so `eval.py` runs without training.

MuJoCo contact simulation is deterministic on one machine but not bit-identical across CPUs and OSes. Regenerating the data on another machine gives slightly different episodes and numbers. Run `eval.py` / `train.py` on the committed data to reproduce the tables exactly.

`forcest/robosuite_patch.py` fixes two incompatibilities between robosuite 1.5.2 and mujoco 3.15: a joint-type check that silently fails under mujoco 3.15's enum types, and a removed `mj_fullM` signature. It is imported before robosuite everywhere.

## Limitations and next steps

- **One contact type, in simulation.** Nearly all contact is the gripper pressing into the table. Next: insertion, sliding and object-specific contact, then a sim-to-real check against a wrist force-torque sensor on a real arm, where unmodeled friction and backlash are much larger.
- **Not strictly real-time.** Acceleration uses a central difference, which needs the *next* velocity sample: 20 ms of look-ahead. A deployable version needs a causal filter (a backward difference or a Kalman filter on joint state). This will cost some accuracy, especially at impacts.
- **Clean signals.** No sensor noise, delay or motor-current-to-torque calibration error is modeled. Adding realistic encoder and current noise is the next ablation.
