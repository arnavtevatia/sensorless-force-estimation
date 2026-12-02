# Sensorless contact-torque estimation on a Franka Panda

**Estimating the contact torque on each of a simulated Franka Panda's 7 joints from proprioception alone (no force sensor), on arms whose friction, masses and torque sensing differ from the model. A rigid-body model plus a learned residual reaches 0.63 ± 0.02 N·m RMSE on 10 held-out episodes (5 seeds), 59% below the model alone. On out-of-distribution arms, where every mismatch range lies outside training, it reaches 0.89 ± 0.02 N·m, 68% below the model alone.**

![Typical held-out episode](media/estimate.gif)

*Held-out episode with median error, real time. The gripper presses into the table from 2.4 s to 3.8 s, then moves freely, clipping the table a few times. During free motion the rigid-body model (blue) reads 1–3 N·m of contact that isn't there: that is unmodeled friction and torque-sensor error. The learned residual (green) removes it.*

## Results

Held-out RMSE of per-joint contact torque (N·m), mean ± std over 5 training seeds. Each test set has 10 episodes (3,000 steps at 50 Hz). When there is contact, the most-loaded joint carries about 40 N·m (median); peaks reach 100–120 N·m.

| Method | In-distribution: all steps | In-distribution: contact steps | **Out-of-distribution: all steps** | **Out-of-distribution: contact steps** |
|---|---|---|---|---|
| Zero (predict no contact) | 7.48 | 15.55 | 7.26 | 16.98 |
| Rigid-body model (physics-only) | 1.52 | 1.37 | 2.78 | 2.28 |
| Momentum observer | 1.46 | 1.44 | 2.66 | 2.28 |
| Pure learned (MLP) | 0.77 ± 0.05 | 1.51 ± 0.06 | 0.97 ± 0.09 | 2.17 ± 0.17 |
| **Rigid-body model + learned residual** | **0.63 ± 0.02** | **1.13 ± 0.03** | **0.89 ± 0.02** | **1.79 ± 0.05** |
| Momentum observer + learned residual | 0.67 ± 0.02 | 1.14 ± 0.06 | 0.96 ± 0.02 | 1.81 ± 0.07 |

- **Most of the gain is removing false contact.** In free motion, the rigid-body model is off by more than 2 N·m on 63% of steps: joint friction and torque-sensor error look like contact. With the residual it's 2%.
- **During contact the gain is smaller but holds out of distribution:** 17% below the rigid-body model in distribution and 22% out of distribution. A pure MLP is *worse* than the rigid-body model on contact steps, so the physics prior is doing real work.
- **The momentum observer and the rigid-body model perform about the same,** and so do their residual versions. This is expected at 50 Hz with step-averaged torque: the backward velocity difference the rigid-body estimate uses is already a momentum difference over the step. The observer would matter more at higher rates, or with raw unaveraged current.

Per-episode numbers: [`results/per_episode.csv`](results/per_episode.csv). All metrics: [`results/metrics.json`](results/metrics.json).

### Data efficiency

<img src="media/learning_curve.png" alt="Learning curve" width="820">

Held-out RMSE vs. number of training episodes, mean ± std over 5 seeds. Each seed picks both a different subset of episodes and a different network initialization ([`results/learning_curve.csv`](results/learning_curve.csv)). Values are in N·m, given as in-distribution / out-of-distribution:

| Training episodes | 2 | 4 | 8 | 15 | 30 |
|---|---|---|---|---|---|
| Pure learned | 3.63 / 3.45 | 3.27 / 3.18 | 1.37 / 1.53 | 0.97 / **1.17** | 0.73 / 0.96 |
| Rigid-body model + residual | 1.80 / 2.43 | 1.82 / 2.32 | 1.38 / 1.98 | 0.97 / 1.31 | **0.62 / 0.89** |
| Observer + residual | 1.76 / 2.35 | 1.67 / 2.29 | 1.38 / 2.05 | 1.06 / 1.58 | 0.66 / 0.93 |

The physics prior is not a uniform win:

- **With 2–4 episodes,** the residual models have half the error of a pure MLP and far less seed-to-seed variance. In distribution, though, they are still worse than the rigid-body model alone (1.52): with that little data the network adds error.
- **With 8–15 episodes,** the pure MLP catches up, and out of distribution it is better.
- **With all 30 episodes,** the rigid-body model + residual is best on both test sets, with the smallest spread across seeds (±0.01).

A residual that cannot do worse than the model it corrects (a smaller or regularized network, or a fallback to the model) is the obvious fix for the low-data regime.

### Which signals matter

<img src="media/input_ablation.png" alt="Input ablation" width="560">

Each signal is removed from the residual network's inputs in turn, and the rigid-body model + residual is retrained (5 seeds, in-distribution test; [`results/input_ablation.csv`](results/input_ablation.csv)):

| Removed | Motor torque | Acceleration | Joint position | Joint velocity |
|---|---|---|---|---|
| RMSE vs. 0.63 with all inputs | 1.38 (2.2×) | 1.32 (2.1×) | 0.72 (1.15×) | **0.58 (0.92×)** |

Motor torque and acceleration matter most, which matches the physics: they are the two terms the dynamics identity combines directly. Removing velocity *lowers* the error, consistently across seeds. I haven't diagnosed why. Noise in the measured velocity is a candidate, but Coulomb friction depends on the direction of motion, so velocity should carry useful information. It needs a proper test before I'd change the model.

## Method

**What the estimators see (what a real arm provides):** for each of the 7 joints, measured position, velocity and motor torque, with sensor noise. Joint acceleration is not measured: it is a backward difference of velocity, so every estimator is causal and runs in real time at 50 Hz.

**Nominal model:** the estimators use the arm's nominal (URDF-like) mass matrix and gravity/Coriolis terms, with no friction model.

**Model mismatch:** each simulated episode's arm differs from that nominal model, the way a real arm differs from its URDF. The values below are drawn per episode, per link or joint where that applies. The out-of-distribution test set draws every value from outside the training range ([`config.py`](config.py)):

| | Training / in-distribution test | Out-of-distribution test |
|---|---|---|
| Link mass and rotor inertia error | ±10% | ±20% |
| Payload on the hand | 0–0.5 kg | 0.5–1.0 kg |
| Coulomb joint friction | 0.2–1.0 N·m | 1.0–2.0 N·m |
| Viscous joint friction | 0.05–0.5 N·m·s/rad | 0.5–1.0 N·m·s/rad |
| Motor-torque gain error | ±5% | ±10% |
| Motor-torque offset | ±0.3 N·m | ±0.6 N·m |

**Sensor noise:** 1e-4 rad on position, 2e-3 rad/s on velocity, 0.3 N·m on motor torque.

**Estimators:**
- **Rigid-body model:** solves `τ_motor + τ_contact = M(q) q̈ + C(q, q̇) q̇ + g(q)` for `τ_contact`.
- **Momentum observer** (generalized-momentum observer; De Luca et al., IROS 2006): needs no acceleration. Its gain (K = 45 s⁻¹) is tuned on training episodes only.
- **Learned residual:** an MLP (2 hidden layers of 64, ReLU, scikit-learn) on the 35 measured features. It is trained to predict what the rigid-body model or observer misses.
- **Pure learned:** the same MLP predicting contact torque directly.

**Training data:** 30 episodes × 300 steps (6 s at 50 Hz) = 9,000 labeled steps. Each model trains in about 10 s on a laptop CPU.

**Ground truth:** the torque that contacts alone exert on the arm joints. This is `Σ Jᵀ f` over the contact rows of MuJoCo's constraint solver, averaged over each 20 ms step. Joint friction and joint-limit forces are excluded.

**Episodes:** robosuite's Lift scene, Franka Panda, operational-space controller at 50 Hz. A scripted controller:
1. opens the gripper and waits;
2. pushes down into the table (at a speed that keeps every joint at least 0.4 rad from its limits);
3. closes the gripper while still pushing;
4. makes random end-effector motions.

On the test episodes, the robot touches the table on 21% of steps and the cube on 1.4%.

## Evaluation

- **Split by episode, never by timestep:** every 4th of 40 episodes (seeds 2, 6, …, 38) is held out, giving 30 train / 10 test. A further 10 out-of-distribution episodes (seeds 1000–1009) use the mismatch ranges above.
- **Randomized per episode (seeded):**
  - the arm's mismatch and sensor errors (above)
  - waiting time: 0.2–0.8 s
  - push duration: 1–2 s
  - push speed
  - random-motion amplitude
  - cube position: ±3 cm
  - initial joint angles: σ = 0.02 rad
- **5 training seeds** per learned model. Model-based estimators have no randomness.
- **Determinism:** each episode is fully determined by its seed. `render.py` re-simulates test episodes and checks that they match the dataset exactly.

## Failure analysis

<img src="media/failure.gif" alt="Largest error" width="800">

*The single largest error in the in-distribution test set, at 0.25× speed: a sharp impact as the gripper clips the cube. The estimates follow it but undershoot the peak by a few N·m.*

A step counts as a failure when the estimate is more than 2 N·m off on any joint. Counts are over the in-distribution test steps, averaged over 5 seeds ([`results/failure_analysis.json`](results/failure_analysis.json)):

| Where | Steps | Rigid-body model | Observer | Pure learned | Model + residual |
|---|---|---|---|---|---|
| Free motion | 2,144 | 1,355 (63%) | 1,266 (59%) | 38 (2%) | 46 (2%) |
| Sustained contact | 531 | 312 (59%) | 303 (57%) | 172 (32%) | 162 (31%) |
| Contact transition (±3 steps of contact starting or ending) | 325 | 239 (74%) | 241 (74%) | 110 (34%) | 86 (26%) |

1. **Sustained contact under calibration error.** 31% of steps fail. The per-joint error correlates with motor-torque gain error × torque (r = 0.49), but not with link-mass error or payload (|r| < 0.1). A gain error is fixed for a whole episode, and a per-step model can't identify it. That points to adding history or online adaptation.
2. **Impacts.** 26% of transition steps fail. Contact torque jumps within a single 20 ms step, so a 50 Hz estimator smooths the peak (see the GIF above).
3. **False contact in free motion is mostly solved.** It drops from 63% of steps to 2%. For contact *detection*, this is the result that matters most.

## What I got wrong first

The first version of this project reported the hybrid model beating the rigid-body model by about 20× (0.16 vs. 3.43 N·m). When I dug into why the rigid-body model was so far off, almost none of it was a real modeling gap:

- **Joint hard stop.** The scripted push drove joint 6 into its range limit. The limit's 6.6 N·m reaction torque was being scored as the physics model's error, and the network simply learned "joint 6 at its stop."
- **The physics model was the simulator's own model.** Apart from that hard stop and joint damping, there was nothing real for the residual to learn.
- **Logging timing.** The controller recomputes motor torque every 2 ms, so torque changes a lot within each 20 ms logging step: in free motion its standard deviation within a step, summed over the 7 joints, is about 16 N·m. Logging one snapshot per step instead of the step average doubled the physics model's error.

Earlier still, the label included joint-friction and joint-limit forces as if they were contact; the gripper command was silently dropped by an 8-dimensional action going into a 7-dimensional controller; and robosuite's random generator was never seeded, so no dataset was reproducible.

I fixed all of these. The push now stays clear of joint limits, the logging now averages over each step, and I added randomized friction, mass, payload and sensor errors. The real advantage is smaller than the first version claimed, but it is now a fair comparison, and it holds up on out-of-distribution arms.

## Reproduce

Python 3.12 (numpy 1.26.4, pinned by robosuite 1.5.2, has no 3.13+ wheels).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python eval.py                 # evaluate committed checkpoints -> results/, media/comparison.png
python render.py               # re-simulate test episodes -> media/estimate.gif, media/failure.gif
python train.py                # tune the observer, retrain all 15 models (about 3 min) -> checkpoints/
python ablate.py               # learning curve + input ablation (about 25 min) -> results/, media/
python ablate.py --plot-only   # redraw ablation plots from the saved CSVs
python train.py --regenerate   # re-simulate both datasets first (about 1 min)
```

All settings (episode script, mismatch ranges, noise, split, seeds, network, thresholds, camera) live in [`config.py`](config.py). The datasets (`data/`) and checkpoints (`checkpoints/`) are committed, so `eval.py` runs without training.

MuJoCo is deterministic on one machine but not bit-identical across CPUs and OSes. Re-simulating on another machine gives slightly different episodes, so use the committed data to reproduce these tables exactly.

`forcest/robosuite_patch.py` fixes two incompatibilities between robosuite 1.5.2 and mujoco 3.15: a joint-type check that silently fails under mujoco 3.15's enum types, and a removed `mj_fullM` signature. It is imported before robosuite everywhere.

## Limitations and next steps

- **Simulation only, one contact type.** Almost all contact is the gripper pressing into a table. Next: peg/connector insertion with seating-force control and seated vs. half-seated detection, then validation on a real arm against a load cell.
- **Calibration error is the main remaining failure.** The model sees one 20 ms step at a time. A short history window or online adaptation should let it identify per-arm torque-gain errors.
- **Smoothed impacts.** A 50 Hz estimator can't resolve 20 ms impacts. Running at the robot's native 1 kHz on raw current, where the momentum observer should earn its keep, is the obvious test.
