# Sensorless force estimation for robot insertion on a Franka Panda

**A simulated Franka Panda inserts a latching pin into a socket with no force sensor. It estimates the insertion force from its own joint torques and encoders. The arm's masses, friction and torque sensing differ from its model; the socket's position, latch stiffness and friction are randomized. On 100 held-out trials it seats 96% of pins with no false "seated" reports and no force-limit violations, trial for trial the same outcome as a perfect force sensor. With no force feedback at all, the best tuned depth seats 67%: pins are left short or pushed past the force limit. A residual network trained on insertion data reaches 98% on familiar arms but overloads more pins than any other signal on out-of-distribution arms; a per-arm calibration fitted from free motion, with no contact labels, holds up best there.**

![Held-out insertion trial](media/insertion.gif)

*Held-out trial 4010, real time. Left: the socket is drawn see-through; the orange rod is the spring latch. Right: the insertion force the simulator measures (black) and the robot's sensorless estimate (blue), which is all the policy sees. The pin lands on the chamfer and jams three times. Each time the policy sees a sideways force, backs off, shifts toward it and pushes again (yellow). On the fourth push the latch clicks into the pin's groove, the force reaches 20 N and the encoders confirm the pin is at the bottom, so it stops and reports "seated".*

## Insertion task

The cell is shaped like a connector-seating station: the failures that matter are pins reported as seated when they are not (half-seated, or jammed at the entry), pins pushed hard enough to damage them, and misses that need recovery.

**Cell ([`forcest/insertion_env.py`](forcest/insertion_env.py)):** a 10 mm pin with a rounded tip, held by the gripper, and a socket with 0.5 mm clearance, a 4 mm 45° chamfer and a 25 mm deep hole. A spring-loaded latch sticks 2.5 mm into the hole 12 mm down; the pin has to push it aside, and it snaps into a groove on the pin when the pin is fully seated.

**Randomized per trial (seeded), unknown to the policy:**
- the arm's model mismatch and sensor noise, as in the estimator experiments below (training ranges, or the out-of-distribution ranges where stated);
- socket position: ±2 mm across, ±5 mm in height;
- latch stiffness: 3,500–8,000 N/m;
- friction on the pin, socket and latch: 0.2–0.5.

**Force signal:** the rigid-body estimate of joint contact torque (below; variants with a learned correction are compared under [Learning the correction for insertion](#learning-the-correction-for-insertion)), mapped to a 3-D force at the pin tip by least squares through the arm's Jacobian. It is zeroed just above the socket before each insertion (a tare) and low-pass filtered. The "perfect sensor" is the simulator's true contact force on the pin, filtered the same way.

**Policies ([`forcest/insertion.py`](forcest/insertion.py)), all descending at 8 mm/s unless stated:**
- **No force feedback:** push a fixed distance past the expected bottom of the hole. The distance (6 mm) is tuned on 50 training trials.
- **Force threshold:** stop when the force reaches a threshold, and report seated. The threshold (15 N) is tuned on the same training trials; 15–35 N all tied at 90%.
- **Seat check:** stop at 20 N, then report seated only if the encoders say the pin tip is within 5.5 mm of the expected bottom.
- **Seat check + recovery:** if the seat check fails and the sideways force is at least 4 N, back off 4 mm, shift 2 mm in the direction of the sideways force and try again, up to 6 times. The retry rule is tuned on 300 separate development trials (seeds 6000–6299, [`recovery_dev.py`](recovery_dev.py)): 6 tries seated 98.3% there against 96.7% with 3; smaller or shrinking shifts (1 mm, or 2 → 1 → 0.5 mm) and an 8 mm back-off all did worse (91–92%).

A trial succeeds if the pin ends fully seated (within 1 mm of the bottom, latch engaged) and the force never exceeds 40 N, averaged over 100 ms. The 20 ms peak is in the per-trial CSV too.

### Results

<img src="media/insertion_outcomes.png" alt="Insertion outcomes" width="900">

100 held-out trials (seeds 4000–4099), in-distribution arms ([`results/insertion.json`](results/insertion.json), per trial: [`results/insertion_trials.csv`](results/insertion_trials.csv)):

| Method | Success | Reported seated but not | Over 40 N | Median peak force |
|---|---|---|---|---|
| No force feedback (position only) | 67% | 15% | 33% | 33.6 N |
| Force threshold, perfect sensor | 80% | 20% | 0% | 17.5 N |
| Seat check, perfect sensor | 82% | 0% | 0% | 22.2 N |
| Seat check, rigid-body estimate | 82% | 0% | 0% | 25.1 N |
| Seat check + recovery, perfect sensor | 96% | 0% | 0% | 22.2 N |
| **Seat check + recovery, rigid-body estimate** | **96%** | **0%** | **0%** | **25.2 N** |
| Seat check + recovery, + free-motion calibration (least squares) | 97% | 0% | 0% | 24.3 N |
| Seat check + recovery, + free-motion calibration (GRU) | 96% | 0% | 0% | 24.4 N |
| Seat check + recovery, + residual trained on table data | 0% | 0% | 100% | 46.8 N |
| Seat check + recovery, + residual trained on insertion data | 98% | 0% | 0% | 21.5 N |

- **The sensorless estimate matches the perfect sensor trial for trial.** With recovery, both succeed on the same 96 trials and fail on the same 4. It stops about 3 N later (median peak 25.2 vs. 22.2 N), still well under the limit.
- **A force threshold alone gives false passes.** All 20 of its failures are pins stuck at the hole entry, about 20 mm short of the bottom, that it reported as seated. Checking depth against the encoders removes every one of them.
- **Recovery turns 14 jams into seated pins.** The 4 trials it cannot save are pins still stuck at the entry, 19–20 mm short, after 6 retries; the policy reports each as not seated, so none slips through. Recovery adds about 1.5 s to the average cycle (6.7 vs. 5.2 s of pushing).
- **No force feedback can't be tuned out of trouble:** a 6 mm overtravel is the best trade-off, and it still overloads a third of the pins (18 of them seated, but above 40 N) and leaves 15% short.
- **The two extra seated pins with the insertion-trained residual (98%) are not better sensing.** Both (seeds 4005 and 4079) seated on the sixth retry, where the perfect sensor's sixth retry did not; the least-squares calibration's extra pin is 4079 too. With 100 trials, 96 vs. 98% is within noise.

### Speed and out-of-distribution arms

Seat check + recovery on 50 more trials (seeds 3000–3049) per point, at 4, 8, 16 and 32 mm/s, on in-distribution arms and on out-of-distribution arms (every mismatch range outside training):

| Out-of-distribution arms | 4 mm/s | 8 mm/s | 16 mm/s | 32 mm/s |
|---|---|---|---|---|
| Perfect sensor | 100% | 90% | 90% | 90% |
| Rigid-body estimate | 100% | 90% | 86% | 86% |
| + free-motion calibration (least squares) | 100% | 92% | 86% | 90% |
| + free-motion calibration (GRU) | 100% | 92% | 86% | 90% |
| + residual trained on insertion data | 96% | 82% | 82% | 90% |

- **In distribution, every signal seats 100% at every speed.**
- **Out of distribution, the perfect sensor drops too** (to 90%): the arm tracks worse, and some pins jam that no force signal can recover.
- **Failures the perfect sensor didn't have,** over each signal's 400 sweep trials (all of them on out-of-distribution arms):

| Signal | Failed where the perfect sensor seated | Seated where the perfect sensor failed |
|---|---|---|
| Rigid-body estimate | 4 (2 over 40 N, 1 reported seated but not, 1 jam not cleared in 6 retries) | 0 |
| + free-motion calibration (least squares) | 3 (all over 40 N) | 2 |
| + free-motion calibration (GRU) | **2** (both over 40 N) | 1 |
| + residual trained on insertion data | 10 (all over 40 N) | 0 |

The one false pass (seed 3013, 32 mm/s) stopped 3.5 mm short of the bottom with the latch not yet engaged. That is inside the seat check's 5.5 mm depth tolerance, which has to absorb the ±5 mm uncertainty in socket height. The estimate reached 20 N there; on the same trial the perfect sensor kept pushing and the pin seated.

Error of the vertical force estimate while pushing (N, RMSE / mean bias; the 8 mm/s in-distribution column pools the held-out and speed-sweep trials):

| | 4 mm/s | 8 mm/s | 16 mm/s | 32 mm/s |
|---|---|---|---|---|
| Rigid-body estimate, in distribution | 2.5 / −0.3 | 2.5 / −0.1 | 2.3 / 0.0 | 2.3 / +0.1 |
| + least-squares calibration, in distribution | 2.5 / −0.7 | 2.7 / −1.3 | 3.0 / −1.9 | 3.1 / −2.1 |
| + GRU calibration, in distribution | 2.5 / −0.7 | 2.7 / −1.3 | 2.9 / −1.8 | 3.0 / −2.0 |
| + insertion residual, in distribution | 2.6 / +0.8 | 2.3 / +0.3 | 1.9 / +0.1 | 1.8 / 0.0 |
| Rigid-body estimate, out of distribution | 4.2 / −1.6 | 4.2 / −1.5 | 3.8 / −1.1 | 3.9 / −0.8 |
| + least-squares calibration, out of distribution | 3.7 / −2.0 | 4.3 / −3.3 | 5.0 / −4.1 | 5.3 / −4.4 |
| + GRU calibration, out of distribution | 3.8 / −1.9 | 4.1 / −2.6 | 4.1 / −3.0 | 4.2 / −3.0 |
| + insertion residual, out of distribution | 5.0 / +1.7 | 4.1 / +0.8 | 3.4 / +0.5 | 3.1 / +0.7 |

### Learning the correction for insertion

The residual network that works on the table experiments (below) fails every insertion: while pushing on the pin it reads 7.2 N low on average (11.9 N RMSE), so it stops late and every trial exceeds 40 N. I tried two ways to get a learned correction that does transfer.

**1. Train the residual on insertion data** ([`insertion_train.py`](insertion_train.py)). 200 more insertion trials (seeds 5000–5199; 118,093 steps at the four speeds, in-distribution arms) recorded with the seat-check policy, then the same network as below trained on 160 of them. On the other 40, the joint contact-torque error during contact drops from 1.09 N·m (rigid-body) to 0.49 N·m; the table-trained residual is at 1.21, *worse* than no correction. Training on table and insertion data together gives 0.46.

In closed loop it is the best signal on familiar arms (98% held-out, lowest median peak 21.5 N, smallest force error at 16–32 mm/s), and the worst on unfamiliar ones: it reads high on out-of-distribution arms, and 10 of 400 sweep trials go over 40 N where the perfect sensor didn't. A learned correction is only as good as the arms it was trained on.

**2. Calibrate each arm from free motion, with no contact labels** ([`forcest/seqcal.py`](forcest/seqcal.py), [`seqcal_train.py`](seqcal_train.py)). Before each insertion the arm makes a 4 s motion in free space. With nothing touching, true contact is zero, so whatever the rigid-body estimate reads there *is* the arm's own model error: free labels. Two ways to turn that into a per-joint correction (motor-torque gain and offset, viscous and Coulomb friction):

- **Least squares:** fit the four coefficients per joint to that arm's free-motion error.
- **GRU:** a recurrent network reads the calibration motion and outputs the coefficients. It is trained across 800 simulated arms (seeds 7000–7799) to predict each arm's error on a *later* stretch of free motion it never saw (the approach and settle above the socket), so it learns a prior over arms rather than fitting one.

Error on that later free-motion stretch (N·m RMSE, [`results/seqcal.json`](results/seqcal.json)):

| | Rigid-body | Least squares | GRU |
|---|---|---|---|
| 200 held-out arms (in distribution) | 1.11 | 0.72 | **0.69** |
| 200 out-of-distribution arms (seeds 8000–8199) | 2.13 | **0.85** | 0.91 |
| Contact steps of the 40 insertion validation trials | 1.09 | 0.75 | **0.71** |

Free-motion calibration removes 30–60% of the model error with no contact labels. The GRU is slightly better than least squares on arms like its training arms and slightly worse outside them, as a learned prior would be. In closed loop both are the safest signals on out-of-distribution arms (2–3 failures the perfect sensor didn't have, none of them false passes), but neither changes held-out success much (96–97%).

**Why the plain estimate is already enough on familiar arms:** an insertion is slow and short, and the tare just above the socket removes most of the arm's friction and torque-sensor offset, which is exactly the error the corrections target. What a tare leaves is the torque-gain error times the *change* in torque since the tare. **An open question:** on in-distribution arms the calibrated estimates read 1–2 N low while pushing, and the bias grows with speed, even though the same calibration lowers the joint-torque error during contact. I haven't found out why.

## The estimator: joint contact torque in generic contact

The force signal above comes from this estimator. It was developed and evaluated first on a broader task: estimating the contact torque on each of the Panda's 7 joints while the gripper pushes into a table and then moves freely, clipping the table and a cube. **A rigid-body model plus a learned residual reaches 0.63 ± 0.02 N·m RMSE on 10 held-out episodes (5 seeds), 59% below the model alone. On out-of-distribution arms, where every mismatch range lies outside training, it reaches 0.89 ± 0.02 N·m, 68% below the model alone.**

![Typical held-out episode](media/estimate.gif)

*Held-out episode with median error, real time. The gripper presses into the table from 2.4 s to 3.8 s, then moves freely, clipping the table a few times. During free motion the rigid-body model (blue) reads 1–3 N·m of contact that isn't there: that is unmodeled friction and torque-sensor error. The learned residual (green) removes it.*

### Results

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
- **The momentum observer and the rigid-body model perform about the same,** and so do their residual versions. This is expected at 50 Hz with step-averaged torque: the backward velocity difference the rigid-body estimate uses is already a momentum difference over the step. Running both at 500 Hz instead does not change that ranking (see [Estimator rate](#estimator-rate)).

Per-episode numbers: [`results/per_episode.csv`](results/per_episode.csv). All metrics: [`results/metrics.json`](results/metrics.json).

#### Data efficiency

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

#### Which signals matter

<img src="media/input_ablation.png" alt="Input ablation" width="560">

Each signal is removed from the residual network's inputs in turn, and the rigid-body model + residual is retrained (5 seeds, in-distribution test; [`results/input_ablation.csv`](results/input_ablation.csv)):

| Removed | Motor torque | Acceleration | Joint position | Joint velocity |
|---|---|---|---|---|
| RMSE vs. 0.63 with all inputs | 1.38 (2.2×) | 1.32 (2.1×) | 0.72 (1.15×) | **0.58 (0.92×)** |

Motor torque and acceleration matter most, which matches the physics: they are the two terms the dynamics identity combines directly. Removing velocity *lowers* the error, consistently across seeds. I haven't diagnosed why. Noise in the measured velocity is a candidate, but Coulomb friction depends on the direction of motion, so velocity should carry useful information. It needs a proper test before I'd change the model.

#### Estimator rate

The simulator steps every 2 ms and the controller every 20 ms; everything above uses 20 ms step averages. [`rate_study.py`](rate_study.py) re-simulates the same test episodes (identical motion; the replay is checked against the dataset), keeps every 2 ms sample, and runs the two model-based estimators at 500 Hz. Everything is scored against the 500 Hz ground truth, with the 50 Hz estimates held for their 20 ms step. Each 500 Hz sample is noisier than a 20 ms average, and how much noisier depends on the sensor, so I ran it two ways ([`results/rate_study.json`](results/rate_study.json), [`results/rate_study_noise1.json`](results/rate_study_noise1.json)):

| In-distribution test, N·m RMSE (error at impact peaks) | 50 Hz | 500 Hz, noise per sample √10× the 50 Hz noise | 500 Hz, same noise per sample as 50 Hz |
|---|---|---|---|
| Rigid-body model | 2.06 (32%) | 18.8 (21%) | 6.1 (**8%**) |
| Momentum observer | **2.01** (39%) | 2.83 (71%) | 2.25 (33%) |

(36 impacts; each observer gain is tuned on training episodes at its own rate. Out-of-distribution arms show the same pattern.)

- **Neither estimator beats 50 Hz overall,** even with clean 500 Hz signals. Differencing velocity over 2 ms amplifies its noise tenfold, so the rigid-body model's overall error explodes. The observer has no acceleration term, but its output carries velocity noise times its gain, unfiltered.
- **Impacts are where the rate pays off.** With clean signals, the 500 Hz rigid-body model gets impact peaks to within 8%, against 32% at 50 Hz, despite its much worse overall error.
- **Velocity noise decides it.** A faster loop only helps with a velocity signal that is cleaner per sample than the averaging assumption gives; a sensible design would run a fast estimator for impact detection alongside the 50 Hz one.

### Method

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

**Episodes:** robosuite's Lift scene, used only as a table with an obstacle on it (the robot never picks up the cube: the point of these episodes is varied contact, not a task), Franka Panda, operational-space controller at 50 Hz. A scripted controller:
1. opens the gripper and waits;
2. pushes down into the table (at a speed that keeps every joint at least 0.4 rad from its limits);
3. closes the gripper while still pushing;
4. makes random end-effector motions.

On the test episodes, the robot touches the table on 21% of steps and the cube on 1.4%.

### Evaluation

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

### Failure analysis

<img src="media/failure.gif" alt="Largest error" width="800">

*The single largest error in the in-distribution test set, at 0.25× speed: a sharp impact as the gripper clips the cube. The estimates follow it but undershoot the peak by a few N·m.*

A step counts as a failure when the estimate is more than 2 N·m off on any joint. Counts are over the in-distribution test steps, averaged over 5 seeds ([`results/failure_analysis.json`](results/failure_analysis.json)):

| Where | Steps | Rigid-body model | Observer | Pure learned | Model + residual |
|---|---|---|---|---|---|
| Free motion | 2,144 | 1,355 (63%) | 1,266 (59%) | 38 (2%) | 46 (2%) |
| Sustained contact | 531 | 312 (59%) | 303 (57%) | 172 (32%) | 162 (31%) |
| Contact transition (±3 steps of contact starting or ending) | 325 | 239 (74%) | 241 (74%) | 110 (34%) | 86 (26%) |

1. **Sustained contact under calibration error.** 31% of steps fail. The per-joint error correlates with motor-torque gain error × torque (r = 0.49), but not with link-mass error or payload (|r| < 0.1). A gain error is fixed for a whole episode, and a per-step model can't identify it. That points to adding history or online adaptation.
2. **Impacts.** 26% of transition steps fail. Contact torque jumps within a single 20 ms step, so a 50 Hz estimator smooths the peak (see the GIF above). A 500 Hz estimator resolves the peaks only if its velocity signal is clean enough (see [Estimator rate](#estimator-rate)).
3. **False contact in free motion is mostly solved.** It drops from 63% of steps to 2%. For contact *detection*, this is the result that matters most.

## What I got wrong first

### In the estimator

The first version of this project reported the hybrid model beating the rigid-body model by about 20× (0.16 vs. 3.43 N·m). When I dug into why the rigid-body model was so far off, almost none of it was a real modeling gap:

- **Joint hard stop.** The scripted push drove joint 6 into its range limit. The limit's 6.6 N·m reaction torque was being scored as the physics model's error, and the network simply learned "joint 6 at its stop."
- **The physics model was the simulator's own model.** Apart from that hard stop and joint damping, there was nothing real for the residual to learn.
- **Logging timing.** The controller recomputes motor torque every 2 ms, so torque changes a lot within each 20 ms logging step: in free motion its standard deviation within a step, summed over the 7 joints, is about 16 N·m. Logging one snapshot per step instead of the step average doubled the physics model's error.

Earlier still, the label included joint-friction and joint-limit forces as if they were contact; the gripper command was silently dropped by an 8-dimensional action going into a 7-dimensional controller; and robosuite's random generator was never seeded, so no dataset was reproducible.

I fixed all of these. The push now stays clear of joint limits, the logging now averages over each step, and I added randomized friction, mass, payload and sensor errors. The real advantage is smaller than the first version claimed, but it is now a fair comparison, and it holds up on out-of-distribution arms.

### In the insertion task

- **I tuned the recovery rule on the test set.** My first recovery rule never fired on pins jammed in a chamfer corner, and I found that by looking at the failures on the first held-out set (seeds 2000–2099), then redesigned the rule around them. That set's numbers no longer mean anything, so I retired it. Every number above comes from fresh seeds that no design decision has touched.
- **The latch was colliding with its own socket.** MuJoCo doesn't filter collisions between a body fixed to the world and its child bodies, so the latch was wedged against the socket wall and never moved. Collision bitmasks fix it.
- **The arm was ten times too stiff.** robosuite's controller gain is an acceleration gain, not a stiffness. My first setting made the arm about 12,000 N/m stiff, and seating forces reached 390 N.
- **Impacts were scored as damage.** At first a 20 ms impact spike counted as exceeding the force limit, which penalized fast approaches for something a pin survives. The limit now applies to the force averaged over 100 ms; the 20 ms peak is still recorded.
- **The true force was a snapshot while the estimates were averages.** The ground-truth force now averages over the 20 ms step like everything else.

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

python rate_study.py                  # 500 Hz vs. 50 Hz estimators (under 1 min) -> results/rate_study.json
python rate_study.py --noise-scale 1  # same, with 50 Hz noise per 500 Hz sample -> results/rate_study_noise1.json

python insertion_train.py             # record 200 insertion trials, train the insertion residual (about 6 min)
python seqcal_train.py                # record 1,200 free-motion arms, train the GRU calibration (about 15 min; needs torch)
python recovery_dev.py                # tune the retry rule on development seeds
python insertion_eval.py              # tune baselines, 100 held-out insertions, speed sweep (about 50 min)
python insertion_eval.py --plot-only  # redraw media/insertion_outcomes.png from the saved CSV
python render_insertion.py            # re-simulate a held-out insertion that needed recovery -> media/insertion.gif
```

All settings (episode script, mismatch ranges, noise, split, seeds, network, thresholds, camera, number of parallel workers) live in [`config.py`](config.py). Simulation runs in parallel, `JOBS = 4` workers by default; each needs about 0.8 GB of RAM. The datasets (`data/`) and checkpoints (`checkpoints/`) are committed, so `eval.py` runs without training.

MuJoCo is deterministic on one machine but not bit-identical across CPUs and OSes. Re-simulating on another machine gives slightly different episodes, so use the committed data to reproduce these tables exactly.

`forcest/robosuite_patch.py` fixes two incompatibilities between robosuite 1.5.2 and mujoco 3.15: a joint-type check that silently fails under mujoco 3.15's enum types, and a removed `mj_fullM` signature. It is imported before robosuite everywhere.

## Limitations and next steps

- **Simulation only.** The obvious next step is a real arm, with a load cell under the socket as ground truth.
- **One insertion geometry,** and a force limit (40 N) I chose rather than took from a connector spec. Other pin sizes, multi-pin connectors and compliant housings are untested.
- **Small differences between signals.** On 100 held-out and 400 sweep trials per signal, the signals differ by 2–10 trials. The patterns are consistent, but they are not firm rankings.
- **Learned corrections don't extrapolate.** The insertion-trained residual is best on familiar arms and worst on unfamiliar ones. Combining it with the free-motion calibration, or falling back to the plain estimate when the calibration says the arm is unlike the training arms, is the next thing to try.
- **Four jams aren't recovered.** All are pins stuck at the hole entry after six retries. Shrinking the shift made things worse on the development set; a tilt or spiral search is untested.
- **Calibration error is the main remaining failure of the joint-torque estimator.** Free-motion calibration addresses it per arm; whether it also helps the table experiments' contact error is untested.
- **Impacts need a cleaner velocity signal, not just a faster loop.** On real hardware the next test is the observer at 1 kHz on raw current with the encoder's actual velocity noise.
