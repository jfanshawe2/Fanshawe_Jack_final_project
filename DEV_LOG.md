# Development log

Every failure is recorded with its evidence before any fix (Symptom / Hypotheses / Root cause / Prevention).

## Stage 1: simulation, course, geometric and LQR controllers (2026-12-07)

Tests were written from SPEC.md by a separate agent that did not see `drone/`. First full run: **1 failed, 29 passed**.

### F1. O3 free fall misses by 6.1 cm (resolved 2026-12-07)

- **Symptom:** `tests/test_physics.py::test_O3_free_fall`:
  `AssertionError: max |z - analytic| = 0.06139 m` (tolerance 0.01 m), worst at t = 0.5 s.
- **Hypotheses:** (1) integration error from the 2 ms step; (2) the state reads the wrong point (body origin
  instead of centre of mass); (3) air drag from the model's fluid settings.
- **Evidence:** same fall with `opt.density = 0`, `opt.viscosity = 0`: error 0.49 cm, matching the predicted
  semi-implicit Euler error ½·g·Δt·t = 0.49 cm. With the stock settings (density 1.225 kg/m³ from x2.xml): 6.14 cm.
  The test-writer measured about 5 cm the same way on the raw x2.xml. That rules out (1) and (2).
- **Root cause:** the SPEC assumed air drag would be negligible ("plus air drag" inside a 1 cm budget). MuJoCo's
  fluid model on this drone gives several centimetres of drag in half a second. The oracle (½gt²) is a vacuum result.
- **Fix (student-approved):** O3 is now checked with the air off (density = viscosity = 0), since ½gt² is a
  vacuum result; the air stays on everywhere else because MuJoCo's wind needs it. The tolerance is unchanged at 1 cm.
- **Prevention:** a second test, `test_O3_air_slows_the_fall`, requires the fall with air on to lag the vacuum
  result by more than 1 cm, so the drag cannot silently disappear (or flip sign).
- **After:** 31 passed.

### D1. LQR gets the reference acceleration (decision, 2026-12-07)

- **Why:** the proposal's rule is "same information for every controller". The geometric controller used the
  path's acceleration; LQR did not, and lagged up to 13.4 cm on the forward flight.
- **Change:** with `feedforward=True` (default) LQR's reference includes the tilt the path needs and m·a_z of thrust.
- **Effect on the course:** LQR max error 13.4 cm → 2.0 cm, RMS 5.7 cm → 0.6 cm. Geometric unchanged (1.1 cm max).

### Stage 1 review (fresh agent, 2026-12-07)

The reviewer checked frames, the mixer, both control laws and the success rule by experiment and found them correct,
with one bug and four accuracy problems.

**B1 (bug). The controller saw the state from one step earlier.**
- **Symptom (reviewer's evidence):** after `mj_step`, a free fall from 2 m read v_z = −0.17656 m/s after 10 steps
  (9·g·dt), against −0.19617 m/s (10·g·dt) after an extra `mj_forward`. The O3 vacuum error was +4.90 mm, not the
  predicted −4.91 mm: F1 matched the size but not the sign.
- **Root cause:** `mj_step` computes kinematics (xipos, xmat, cvel) and *then* integrates, so after it they are one
  step old while `data.time` has moved on. `run` read the state right after `mj_step`.
- **Fix:** `run` now calls `mj_step1` (fresh kinematics and contacts), reads the state, computes the control, then
  `mj_step2`. The tests that step MuJoCo themselves call `mj_forward` before reading.
- **Effect:** none visible on the course (LQR max 2.04 cm either way). It matters for fairness: every controller now
  sees the same, current state.
- **Prevention:** `tests/test_regression.py::test_B1_controller_sees_current_state` (in vacuum with the motors off,
  v_z = −g·t exactly; a one-step lag shows up as 0.0196 m/s).

**R1.** SPEC O10 rationale used a 0.25 m half-span. With the rotor discs it is 0.31 m, so the clearance in the opening
is about 9 cm per side, not 15 cm. The rationale is corrected; the tolerance is unchanged.

**R2.** The tests used their own geometric gains while `run_course.py` reported the defaults. The tests now use the
defaults. **Open (student's call):** the two controllers are not tuned to the same bandwidth (LQR's slowest poles
−1.24 ± 1.1j; geometric position loop ω_n = 2.5 rad/s, ζ = 0.9). That will colour the robustness comparison.

**R3.** `success` counted ground contact from step 0, but the SPEC says "after take-off". Ground contact now counts
from the first contact-free step. Prevention: `test_R3_ground_contact_before_take_off_is_not_a_crash`.

**R4.** The air-on O3 test used `abs()`, so it could not catch drag with the wrong sign. It now compares signed
heights (with air the drone must end more than 1 cm higher).

**Known issues, not fixed yet:**
- **N1:** the mixer clips each rotor with no thrust or attitude priority, which matters once wind or faults
  saturate the motors.
- **N2:** the state after the final step is not contact-checked.
- **N3:** LQR's tilt feedforward assumes yaw ≈ 0, which is fine for the course.

**After the fixes:** 33 passed. Course: geometric max 1.08 cm, LQR max 2.04 cm, both successful, no wall contact.

## Stage 2: MPPI (2026-12-07)

Tests were written from SPEC_MPPI.md (now SPEC section 6) by a separate agent that did not see the MPPI code.

### F2. First MPPI flips the drone over

- **Symptom:** course run with λ = 0.5 and σ = (2.0 N, 1.0, 1.0, 0.5 rad/s): max tilt 179.9°, 29086 ground-contact
  steps, success False. Hover hold: final error 2.08 m.
- **Hypotheses:** (1) rate-loop sign or frame error; (2) wrong rotation update in the internal model; (3) planner
  clock out of step with the mission; (4) weights collapsing onto single noisy samples.
- **Evidence:**
  - (1) ruled out: a fixed hover plan holds hover exactly, and a 0.5 rad/s pitch-rate command pitches the right way
    (4.4° in 0.2 s against 5.7° ideal, lagging through the rate loop).
  - (4) confirmed: planning repeatedly from a perfect hover, one sample took 55–99% of the weight, and the plan
    random-walked (body-rate commands up to 3 rad/s within 5 iterations).
- **Root cause:** λ was far too small for the cost spread (best sample 6, mean 280), and σ was so wide that most
  futures tipped over.
- **Fix:** narrower noise σ = (1.0, 0.3, 0.3, 0.15). λ = 2 then held hover (0.9 cm), but see F3.

### F3. MPPI diverges late in the course (weights collapse as costs grow)

- **Symptom:** after the stale-state fix (B1), λ = 2 drifted during "through" and diverged in "hold": z error 9.8 cm
  at 11 s, 1.75 m at 15 s.
- **Hypotheses:** (1) heading drifts because yaw is not in the cost; (2) planner clock drift; (3) the effective
  sample size collapses once costs rise.
- **Evidence:**
  - (2) ruled out: the controller clock equals sim time at every replan.
  - (1) partly: yaw drifted to −29°.
  - (3) confirmed: effective sample size went 97 at 5 s → 12 at 11 s → 1.0 at 14 s.
- **Root cause:** a fixed λ suits only one cost scale. When the drone falls behind, the cost spread grows, and the
  weights put everything on one noisy sample.
- **Fix:** adaptive temperature: λ is set each update so about 32 samples share the weight (SPEC 6.4); yaw error is
  added to the cost.
- **Result:** course success on 6 of 6 runs tried (ESS 32, 64 and 128, seeds 0 and 1). The default (ESS 32) gives
  max error 5.6 cm.
- **Prevention:** M6 and M7 run the default controller on hover hold and the full course.

### F4. MPPI only passed on lucky seeds

- **Symptom:** asked why MPPI was ~5x worse than the classical controllers, I varied one thing at a time over 3 seeds.
  Every expected improvement made it worse: air off 20.3 cm max error, 4x samples 7.8 cm, 50 Hz replanning 11.4 cm,
  half the noise 25.0 cm, stiffer rate loop 74.2 cm, against 5.9 cm for the baseline. Over 5 seeds the baseline
  itself succeeded only 3/5 times (worst 1.84 m). The "6/6" in F3 was lucky seeds.
- **Hypotheses:** (1) the plan accumulates sampling noise like a random walk, because each update adds a noisy
  weighted average and the plan carries over; (2) step-to-step jitter in the sampled futures; (3) the internal model's
  missing drag and rate lag.
- **Evidence:** (3) ruled out: removing the drag mismatch (air off) made it worse, not better. Over 5 seeds:

  | Variant | Mean max error | Worst max error | Success |
  |---|---|---|---|
  | Baseline | 42.7 cm | 1.84 m | 3/5 |
  | Nominal sample (keep the current plan as one sample) | 40.9 cm | — | 4/5 |
  | Smooth noise 0.8 | 5.1 cm | 6.8 cm | 5/5 |
  | Both | 4.6 cm | 6.5 cm | 5/5 |
  | Both, K = 4096, ESS 256, smooth 0.9 | 3.6 cm | 4.0 cm | 5/5 |

- **Root cause:** uncorrelated noise at every horizon step made sampled futures jittery. Updating from a few of them
  each replan fed that jitter into the plan.
- **Fix:** noise low-passed along the horizon (`smooth=0.8`) and the current plan kept as sample 0
  (`include_nominal=True`), as standard in MPPI practice. The defaults stay at K = 1024 for speed (about 6 s per course).
- **Remaining:** about 2.3 cm steady height offset in the final hover. MPPI has no integral action, which is
  typical of the method, not a bug.
- **Prevention:** `test_F4_mppi_course_on_five_seeds` requires success on seeds 0–4, not one lucky seed.

### D2. Bandwidth matching (student decision: "whatever is realistic for a drone")

The geometric defaults (position ω_n = 2.5 rad/s, ζ = 0.9; attitude 18 rad/s, ζ = 0.8) are realistic for a ~1.3 kg
quadrotor. LQR's slowest poles were −1.24 ± 1.1j, much slower. Its Bryson weights were tuned (Nelder–Mead on the
closed-loop poles) so the position poles are −2.25 ± 1.09j on all three axes (exactly ω_n 2.5, ζ 0.9), with attitude
14–18 rad/s. LQR max course error: 2.04 → 1.17 cm.

### D3. Preview (student decision)

MPPI sees 1 s of the path ahead; the geometric and LQR controllers use the reference at the current time. Kept as is.
The "how far ahead" experiment will vary preview for all controllers.

### Stage 2 review (fresh agent)

- No correctness bugs. Verified: the update rule, ESS formula, batched Rodrigues (error 2e-14 against scipy expm),
  row-major indices, replan timing, rate loop, no hidden information.
- **R1** (preview not equal): see D3, recorded as a decision.
- **R2** (controller single-use): one instance reused for a second run gave max error 3.70 m, because its clock
  started at 17 s. Fixed with `reset()`, called by `sim.run`. Test: `test_stage2_R2_mppi_controller_reusable_across_runs`.
- **R3** (adaptive temperature untested): added `test_stage2_R3_adaptive_temperature_hits_target_ess`. That test
  caught a 0/0 for equal costs in my N1 change; fixed.
- **N1** (absolute lower bound in the temperature search): made relative.
- **N3** (`--controller mppi` overwrote the other results): the metrics are now merged.
- **N5** (stale SPEC_MPPI.md references): fixed.

**Test status:** the first run of `tests/test_mppi.py` (against the F2 version) gave 2 failed, 8 passed (M6, M7).
After F2–F4, D2 and the review fixes: **46 passed** (all stages).

**Course with all three controllers (seed 0):**

| Controller | Max error | RMS error | Final error | Max tilt | Wall contacts |
|---|---|---|---|---|---|
| Geometric | 1.08 cm | 0.38 cm | 0.00 cm | 4.8° | 0 |
| LQR (bandwidth-matched) | 1.17 cm | 0.45 cm | 0.00 cm | 4.8° | 0 |
| MPPI (smooth noise) | 6.45 cm | 2.41 cm | 2.94 cm | 7.7° | 0 |

## Stage 3: PPO, one-drone version (2026-12-07)

The spec (SPEC section 7) was written before any training; the tests were written from it by a separate agent that
did not see `drone/rl_env.py`, `drone/controllers/ppo.py` or `train_ppo.py`.

- **Setup:**
  - Stable-Baselines3 PPO, 8 parallel environments, 4M policy steps, seed 0. About 15 min on the M1 Max
    (about 4,400 steps/s).
  - Random training missions only; the course is held out.
  - Action: collective thrust and body rates at 50 Hz through the same 500 Hz rate loop as MPPI.
- **Reward weights:** the initial values in SPEC 7.1 were used unchanged. No tuning was needed, so they are frozen as
  written.
- **Learning curve** (v1; now `results/archive/ppo_learning_curve_no_yaw.png`): return rises from about −42 (an early crash) to about 400
  (about 1.0 per step, near-perfect tracking) by about 1M steps, then holds. Occasional single-episode dips remain:
  a few random missions still end in a crash late in training.
- **First test run** (before the model existed): 3 failed (P6–P8, model missing, as designed), 10 passed.
- **After training:** **59 passed** (all stages).
- **Course (held out, never seen in training):** success, max error 3.94 cm, RMS 2.86 cm, final 2.66 cm, tilt 4.8°,
  no wall contact.
- **Infrastructure note:** the learning-curve plot first failed with
  `ImportError: pandas is required for loading results`. pandas was added to requirements.txt; the model had already
  been saved, so nothing was lost.
- **SPEC wording:** P5 said "a₀ = −1 (no thrust)", but the action maps to 0.4·m·g at −1. Corrected; the test is
  unaffected (SPEC 7.5).

### Stage 3 review (fresh agent): no bugs

- **Training and deployment match exactly:** the course flown through `DroneTrackEnv` and through
  `sim.run(PPOController)` gave bit-identical positions at all 851 policy steps.
- **Robust:**
  - course from 4 offset starts: 4/4 succeed;
  - course with the full random start perturbation: 5/5;
  - 30 extra random missions: 30/30.
- **Risk 1, steady offset:** PPO holds a fixed offset of about [0.3, 2.4, −1.1] cm wherever it hovers (no integral
  action). Most of its course RMS (2.86 cm) and final error (2.66 cm) is this offset, not tracking lag. Expect it to
  grow under faults; the planned memory version may remove it.
- **Risk 2, fairness:** PPO trained on the true plant, which is fair now since every controller has correct
  information. For the faults stage it is trained only on the nominal drone (SPEC 7.5).
- **Risk 3, P6 is weak:** "success" only means no crash. Added
  `tests/test_regression.py::test_stage3_ppo_tracks_random_missions`: mean RMS error < 0.15 m on the 10 P6 missions
  (reviewer measured 4–11 cm). The bar was set after the review's measurement. It is stricter than P6, but it is not
  a pre-registered tolerance.
- **Nits:**
  - mission-generator details recorded in SPEC 7.5;
  - `PPOController` hard-codes `sim_dt = 0.002`, which matches the model;
  - crash checks run at the end of each policy step, but evaluation uses `sim.metrics`, which checks every step.

**Course, all four controllers (seed 0):**

| Controller | Max error | RMS error | Final error | Max tilt | Wall contacts |
|---|---|---|---|---|---|
| Geometric | 1.08 cm | 0.38 cm | 0.00 cm | 4.8° | 0 |
| LQR | 1.17 cm | 0.45 cm | 0.00 cm | 4.8° | 0 |
| MPPI | 6.45 cm | 2.41 cm | 2.94 cm | 7.7° | 0 |
| PPO | 3.94 cm | 2.86 cm (mostly a fixed offset) | 2.66 cm | 4.8° | 0 |

## Stage 4: faults, robust PPO versions, breaking points (2026-12-07)

Spec written first (SPEC section 8); fault tests written from it by a separate agent.

- **First fault-test run:** 13 passed, 5 failed (X8, X10: `drone.sweep` not written yet; X9: models still training).
- **After the sweep module:** 16 passed, 2 failed (X9, models training).
- **X2** (payload against the analytic proportional-loop offset): measured −0.313920 m, predicted −0.313920 m.

### F5. Motor-lag filter blew up for very short time constants

- **Symptom:** a "many drones" smoke test gave `RuntimeWarning: overflow encountered in multiply` in
  `FaultRuntime.motors`, then MuJoCo reported "Nan, Inf or huge value in CTRL at ACTUATOR 0" at t = 0.714 s.
- **Hypotheses:** (1) the gust process diverging; (2) the forward-Euler lag update T += (T_cmd − T)·dt/τ being
  unstable for τ < dt/2.
- **Root cause:** (2). Training samples τ uniformly from [0, 0.06] s, so τ well below dt/2 = 1 ms occurs, which gives
  dt/τ > 2 and an oscillating, growing filter.
- **Fix:** the exact discretisation T += (T_cmd − T)·(1 − e^(−dt/τ)), stable for any τ. SPEC 8.2 and X4 were updated
  before any fault results (tolerance unchanged), and the test-writer was told.
- **Prevention:** X4 checks τ = 0.0005 s (below dt/2) as well as 0.04 s; 60 random-fault episodes ran with no
  non-finite values.

### F6. OneDrive timed out a training run

- **Symptom:** the memory training crashed after about 10k steps: `TimeoutError: [Errno 60] Operation timed out` in
  Stable-Baselines3's monitor `file_handler.flush()`.
- **Root cause:** the monitor CSV is written every episode inside the OneDrive folder, and OneDrive sometimes blocks
  the write (the same family as the truncated mp4 in stage 1).
- **Fix:** training logs go to `~/.cache/fanshawe_final/` (outside OneDrive); only the finished model and the plot are
  written into the repo. Both trainings were restarted.

### F7. The memory policy fails the nominal course (X9)

- **Symptom:** `test_X9_robust_ppo_flies_course[memory]`: success False, max error 0.633 m, 173 wall-contact steps
  in "through" (at x = 3.62 it was at z = 1.41 against a reference of 1.20). On random missions: 10/10 nominal but
  RMS 15.1 cm (one-drone PPO: 4–11 cm); 7/10 with random faults, RMS 24.1 cm.
- **Hypotheses:** (1) a mismatch between how the training env and `PPOController` stack the history; (2) unstable or
  insufficient training with a 625-value input.
- **Evidence:**
  - (1) ruled out: the course flown through the env and through `sim.run(PPOController)` gave bit-identical positions
    over 850 policy steps.
  - (2) supported: the learning curve peaked at about 360 near 3M steps, then degraded after 4M (to about 320),
    with many crashing episodes. The many-drones policy (same faults, no history) trained fine and passes X9.
- **Change (before any fault results):** retrain the memory policy with learning rate 1e-4 (was 3e-4), batch 4096
  (was 2048), 5 epochs (was 10), 8M steps. History length and task unchanged, so SPEC 8.4 holds; the settings are
  recorded here.

- **F7 result:** the retrained memory policy (lr 1e-4, batch 4096, 5 epochs, 8M steps) reached a return of about 360
  and passes X9 (nominal course). The first try's curve is kept as `results/archive/ppo_memory_first_try_learning_curve.png`.

### Fault sweep, all six controllers

5 faults × 7 levels × 10 seeded runs per controller (`python run_faults.py`). Breaking point = first level with
success < 50%.

Higher is better (more fault tolerated before failing).

| Fault | Geometric | LQR | MPPI | PPO (one drone) | PPO (many drones) | PPO (memory) |
|---|---|---|---|---|---|---|
| Payload | 0.2 | 0.2 | 0.2 | 0.75 | 0.75 | 0.75 |
| Motor loss | 0.5 | 0.5 | 0.3 | never (> 0.6) | 0.2 | 0.5 |
| Motor lag | 0.08 s | 0.08 s | 0.16 s | 0.06 s | 0.16 s | 0.16 s |
| Sensor delay | 0.06 s | 0.04 s | 0.12 s | 0.06 s | 0.06 s | 0.08 s |
| Wind | 6 m/s | 6 m/s | 4 m/s | 3 m/s | 6 m/s | 6 m/s |

The memory version is best or joint-best on payload, lag and wind, second on motor loss and delay, and never the
worst: the most robust overall.

**Checked before trusting** (the motor-loss row looked backwards: PPO trained on one drone never breaks, while the
version trained with up to 30% motor loss breaks at 20%):
- Both PPOs face the same fault code (`sim.run` + `Faults`), so the difference is the policies.
- At 60% loss the geometric controller saturates its motors 29.6% of the time, yaws 126° and drops 80 cm.
- The one-drone PPO lets the drone yaw about 38°, saturates 0.4% of the time, and holds height within 18.5 cm.
- ~~The many-drones PPO at 20% loss yaws +48° and loses 26 cm of height, clipping the opening.~~ **Corrected by the
  stage 4 review:** first contact is at t = 11.654 s, rotor 1 against `wall_right`, at the reference height (z error
  +0.004 m) with yaw 47°. The cause is about 4.8 cm of lateral drift while yawed. The height deviation came *after*
  hitting the wall.

The same fault code runs for every controller, so the difference is genuine, but it hinges on about 1 cm of
clearance. It is fragile, not a robustness difference (see review finding 1 below).

**Notes for the write-up:**
- **Payload:** geometric, LQR and MPPI have no integral action, so they sag (X2: 31 cm at 20% payload) and hit the
  opening's lower edge. PPO's action caps thrust at 1.6·m·g, so it cannot hover at 75% payload (needs 1.75·m·g). Its
  breaking point there is set by the action scaling, not by what it learned.
- **Lag and delay:** MPPI tolerates the most (plans ahead with smooth plans). Many-drones PPO matches it on lag, the
  fault it trained on most directly relative to its range.
- **Wind:** the one-drone PPO is the weakest (3 m/s). Training with wind up to 3 m/s moved the many-drones version's
  breaking point to 6 m/s. But at 4 m/s it succeeds 5/10 against geometric 10/10 and LQR 8/10, which the
  breaking-point rule hides (review nit 6).

### Stage 4 review (fresh agent): no code bugs; two fairness problems for the student

- **Verified:**
  - nominal params everywhere (mixer, PPO action mapping, MPPI model);
  - the caller's model is never changed;
  - env resets restore nominal exactly (mass, inertia, gear, subtreemass, wind);
  - delay buffer, lag filter and gust process are correct;
  - env and `sim.run` are bit-identical **with** faults (delay, lag, wind, payload, motor loss; gusts off because the
    two paths seed them differently).
- **Risk 1, PPO does not hold yaw (open, student decision):** the PPO reward has no heading term. The policies fly
  the opening yawed about ±40–45°, which cuts lateral clearance from about 9 cm to about 4.4 cm (rotor discs). First
  wall contacts: PPO at wind 3 m/s hits at y = +0.049 with yaw −41.9°; geometric at wind 6 m/s hits at y = +0.095 with
  yaw −0.1°. So PPO's wind, motor-loss and motor-lag breaking points partly measure the heading each policy chose.
  The fix would add a yaw term to the PPO reward and retrain all three policies (SPEC change).
- **Risk 2, near-replicate runs (open, student decision):** apart from wind and MPPI, the only per-run randomness is a
  ±5 cm start offset that decays before the wall. Many cells have identical metrics across seeds, and success rates
  are almost all exactly 0 or 1. The Wilson bands overstate the evidence.
- **Corrected:** the motor-loss explanation above.
- **Disclosed:**
  - PPO's 1.6·m·g thrust cap makes its payload breaking point action-limited; it does not matter for wind.
  - The memory policy's hyperparameters were re-chosen after it failed X9 on the held-out course (F7), before any
    fault results.
  - Training turns each fault on with probability 0.5, so single-fault episodes like the sweep's are uncommon.
  - The sweep uses +y wind only (training used ±y; the walls and the yawed footprint are symmetric).
  - Wind takes effect one 2 ms step late (set after `mj_step1`): negligible and identical in both paths.
- **Tests added (review nit 9):**
  - env reset restores the nominal drone after a faulty episode;
  - the mean wind is along +y at the requested speed;
  - a sweep with wind and MPPI is reproducible.
- **Fixed:** `run_faults.py --plot-only` now uses the stored run count for the Wilson band.

### F8. My new mean-wind test failed

- **Symptom:** `test_stage4_mean_wind_direction_and_speed` failed: the 10 s mean wind (seed 4) was
  [0.494, 3.750, −0.189] m/s against 3.0 ± 0.5 along +y (full suite: 1 failed, 80 passed).
- **Hypotheses:** (1) the gust process or `wind_dir` biases the mean; (2) the tolerance was sized wrongly.
- **Evidence:** over 40 seeds the 10 s means averaged 3.075 m/s with sd 0.375. A 200 s run (seed 4) gave a mean of
  [0.223, 3.026, 0.036] and gust std 0.91 per axis (requested 0.9). So there is no bias.
- **Root cause:** (2), my error. The standard error of a 10 s Ornstein–Uhlenbeck mean is σ·√(2τ/T) = 0.40 m/s, not
  the ≈0.28 I assumed, so 0.5 m/s was only 1.25 standard errors and seed 4 was a 1.9σ draw.
- **Fix:** tolerance unchanged (0.5 m/s), averaging window lengthened. The test now averages 200 s of the gust process
  (SE 0.09 m/s, so the bar is about 5.5 SE) and checks the gust std (0.9 ± 0.2). A short `sim.run` checks the wind
  reaches the model. Suite: 81 passed.
- **Prevention:** STAT tolerances on correlated noise use the correlated-sample standard error, written in the test
  docstring.

## Stage 4b: PPO reward v2, hold the heading (2026-12-07)

### D4. Add a heading term and retrain all three policies (student decision)

- **Asked:** stage 4 review risk 1 (PPO flies the opening yawed ~40°). The student replied "Yep iterate on the PPO a
  bit". Risk 2 (near-replicate sweep runs) was not answered and stays open.
- **SPEC change after results:** SPEC 7.6. Reward gains −0.5·(1 − cos ψ_err); new reset option `R`; new oracles P9
  and P10, fixed before training. Iteration is judged on random missions only (`eval_ppo.py`); the course stays held
  out. The v1 models and results are kept in `models/archive/no_yaw/` and `results/archive/*_no_yaw*`.
- **v1 baseline on the 10 evaluation missions** (`eval_ppo.py`, before any retraining):

  | Policy | Missions | Success | Mean abs yaw | Max abs yaw | RMS error |
  |---|---|---|---|---|---|
  | one drone | nominal | 10/10 | 37.1° | 50.7° | 6.8 cm |
  | many drones | nominal | 10/10 | 39.7° | 49.4° | 7.4 cm |
  | many drones | random faults | 8/10 | 42.2° | 91.1° | 14.7 cm |
  | memory | nominal | 10/10 | 93.1° | 180.0° | 9.9 cm |
  | memory | random faults | 9/10 | 92.2° | 179.9° | 16.8 cm |

  The memory policy does not just sit at an angle: it spins freely.

- **Attempt 1 (w_ψ = 0.5, same training settings as v1):**
  - one drone, nominal: 10/10, mean abs yaw 6.5°, max 10.1°, RMS error 6.0 cm. Passes the iteration rule.
    Course: P6, P7, P8 and P10 pass.
  - **One-drone sweep:** wind breaking point 3 → 6 m/s (success at 4 m/s now 10/10); payload 0.75, motor loss never,
    lag 0.06 s and delay 0.06 s unchanged. This confirms the review's reading: v1's wind weakness was its heading,
    not its fault handling.
  - many drones: nominal 10/10, mean abs yaw **16.0°** (max 30.3°), RMS 8.8 cm; random faults 8/10, mean 15.7°
    (max 43.2°), RMS 16.0 cm. **Fails the iteration rule** (mean < 10°). Not flown on the course. Kept in the
    scratchpad as `ppo_many_yaw_attempt1.zip`.
  - memory: nominal 10/10, mean abs yaw 1.8° (max 10.8°), RMS 8.0 cm; random faults 8/10, mean 2.1° (max 12.3°),
    RMS 18.4 cm. Passes.
  - **Memory course and sweep:** X9 and P10 pass. Motor-loss breaking point 0.5 → never (> 0.6); payload 0.75, lag
    0.16 s, delay 0.08 s, wind 6 m/s unchanged (wind at 4 m/s now 9/10).
- **Attempt 2, many drones only:** the memory policy, with the same reward and the gentler settings from F7 (lr 1e-4,
  batch 4096, 5 epochs, 8M steps), held heading to 1.8°, so many drones is retrained with those settings. This keeps
  one reward weight (w_ψ = 0.5) for all three policies. SPEC 7.6's iteration rule allowed changing only w_ψ or the
  training length, so it was widened to "training settings" before attempt 2 (the many-drones model had not flown the
  course).
  - Attempt 2 result: nominal 10/10, mean abs yaw 9.2° (max 13.1°), RMS 10.0 cm; random faults 10/10, mean 6.9°,
    RMS 15.5 cm. Passes the rule. X9 and P10 pass.

### F9. Many-drones attempt 2 got worse in wind (breaking point 6 → 3 m/s)

- **Symptom:** sweep success at wind 2 / 3 / 4 m/s: 8/10, 0/10, 0/10 (v1: 10/10, 9/10, 5/10). Seed 0 at 3 m/s:
  y = 0.058–0.239 m at the wall, then 6015 wall-contact steps and a flip. The one-drone v2 at the same seed passes
  the wall at y = 0.027 m.
- **Hypotheses:** (1) the heading term itself costs wind tolerance; (2) the gentler training settings gave a less
  precise policy.
- **Evidence:**
  - (1) ruled out: the one-drone and memory v2 policies, with the same reward, *improved* in wind.
  - (2) supported: v2 many-drones has a final course error of 7.3 cm even with no wind, against 2.3 cm in v1
    (one drone v2: 1.1 cm; memory v2: 2.8 cm). Its RMS on the random missions was also worse (10.0 cm against v1's
    7.4 cm). The iteration rule checked heading only, so it passed.

  | Wind | v1 many: final error, success | v2 many: final error, success |
  |---|---|---|
  | 0 m/s | 2.3 cm, 10/10 | 7.3 cm, 10/10 |
  | 2 m/s | 3.2 cm, 10/10 | 8.5 cm, 8/10 |
  | 3 m/s | 4.4 cm, 9/10 | 120 cm, 0/10 |

- **Status:** open, student decision. Any further attempt is now informed by a course result, so it must be
  disclosed (as F7 was).
- **Decision:** the student said "okay" to attempt 3. SPEC 7.6 gains a precision condition, fixed before training:
  nominal random-mission RMS ≤ v1 + 1 cm (many drones 8.4 cm). Attempt 3 uses the original settings (lr 3e-4,
  batch 2048, 10 epochs, 256×256, 5 envs), longer: 10M steps. Attempt 2 is kept in the scratchpad as
  `ppo_many_yaw_attempt2.zip`, with its sweep in `faults_with_many_attempt2.json`.

### F10. No many-drones attempt meets both conditions

- **Attempt 3 result:** nominal 10/10, mean abs yaw 13.0° (max 28.1°), RMS 9.2 cm; random faults 9/10, mean 8.5°,
  RMS 14.9 cm. Fails heading (< 10°) and precision (≤ 8.4 cm). Not flown on the course.

  | Many-drones attempt | Settings | Mean abs yaw | Nominal RMS | Heading rule | Precision rule |
  |---|---|---|---|---|---|
  | v1 (no heading term) | lr 3e-4, 6M | 39.7° | 7.4 cm | – | – |
  | 1 | lr 3e-4, 6M | 16.0° | 8.8 cm | fail | fail |
  | 2 | lr 1e-4, batch 4096, 5 epochs, 8M | 9.2° | 10.0 cm | pass | fail |
  | 3 | lr 3e-4, 10M | 13.0° | 9.2 cm | fail | fail |

- **Hypothesis (not tested):** without history the policy cannot tell which fault it is in. Motor loss makes holding
  heading cost differential thrust, so it trades heading against path accuracy. The memory policy, with the same
  reward and faults, gets both (1.8°, 8.0 cm).
- **Status:** student decision (keep attempt 2 with disclosure, or try a heavier heading weight for this policy).
- **Decision:** "One more try." Attempt 4: w_ψ = 1.0 for many drones only (new `yaw_weight` option; default 0.5
  unchanged, P1–P5 and P9 pass), lr 3e-4, batch 2048, 10 epochs, 8M steps. It is saved as
  `models/ppo_many_drones_a4.zip` until judged, with attempt 2 kept in place meanwhile.
- **Attempt 4 result:** nominal 10/10, mean abs yaw 7.6° (max 14.7°), RMS 7.7 cm. **Passes both conditions.** With
  random faults: 8/10, mean 10.1°, RMS 16.3 cm. Installed as `models/ppo_many_drones.zip`; X9 and P10 pass.
  Sweep: payload 0.75, motor loss 0.4, lag 0.12 s, delay 0.06 s, wind 4 m/s. Kept because the rule chose it; there
  was no further selection on course results. But the precision condition itself was written after seeing
  attempt 2's course wind sweep, so attempt 4's selection is course-informed (as SPEC 7.6 says). Attempts 1–3 are in
  the scratchpad (not in the repo).

### Stage 4b result: breaking points, v1 → v2 (higher is better)

| Fault | PPO one drone | PPO many drones | PPO memory |
|---|---|---|---|
| Payload | 0.75 → 0.75 | 0.75 → 0.75 | 0.75 → 0.75 |
| Motor loss | never → never | 0.2 → 0.4 | 0.5 → never |
| Motor lag | 0.06 → 0.06 s | 0.16 → 0.12 s | 0.16 → 0.16 s |
| Sensor delay | 0.06 → 0.06 s | 0.06 → 0.06 s | 0.08 → 0.08 s |
| Wind | 3 → 6 m/s | 6 → 4 m/s | 6 → 6 m/s |
| Mean abs yaw (random missions) | 37.1° → 6.5° | 39.7° → 7.6° | 93.1° → 1.8° |

Many drones v2 is attempt 4: w_ψ = 1.0 (the others 0.5) and 8M steps (v1 6M). Geometric, LQR and MPPI are unchanged
(stage 4 table). The memory policy is best or joint-best among the PPOs on every fault (sole best on motor lag and
sensor delay). On motor loss it ties PPO one drone for best of all six. On payload all PPOs tie at 0.75, which is an
action limit (thrust cap), not a learned result.

The precision condition was added after one drone and memory had been accepted; both meet it (6.0 ≤ 7.8 cm,
8.0 ≤ 10.9 cm). The random-fault RMS and yaw figures from `eval_ppo.py` are what the policy *observed* (delayed
under sensor delay) and cut short for crashed episodes; only the nominal figures drive the rules.
Stage 4b review fixes: this paragraph (an earlier version overstated memory as "best of all six on motor loss and
payload"), the F10 note, the SPEC settings bullet, a `yaw_weight` regression test, `W_YAW` as the single default,
and the stale one-drone learning-curve file.

### Notes

- Writing an mp4 straight into the OneDrive folder truncated it to 48 bytes on the second run. `run_course.py` now
  encodes to a local temp file and copies it in.

## Stage 5: how far ahead it can see (preview and weather) (2026-12-08)

SPEC section 9 was approved by the student before any code. The tests (`tests/test_preview.py`) were written by a
separate agent from the SPEC.

### F11. The moved wall was not solid (collisions used the old wall positions)

- **Symptom:** the first smoke test, geometric controller, perfect(0) (blind): 5/5 successes and 0 wall contacts,
  yet the drone crossed x = 3.6 m with miss_y = −0.443 m. That is outside a 0.4 m half-opening, so it flew through
  where the moved right-hand wall now is.
- **Hypotheses:** (1) the wall-contact counter misses renamed or moved geoms; (2) MuJoCo's collision culling still
  uses the walls' compile-time positions.
- **Evidence:** the geom names were unchanged, so (1) is unlikely. The world body's BVH (`bvh_aabb`, 9 nodes) still
  held wall_right at (3.6, −0.9, 1.2) after `place_opening`. MuJoCo builds it at compile time and uses it to choose
  which geom pairs to test.
- **Root cause:** (2). `place_opening` updated `geom_pos`, `geom_size`, `geom_rbound` and `geom_aabb`, but not the
  world body's bounding-volume tree.
- **Fix:** `place_opening` now refits the world body's tree bottom-up (leaf = moved box; internal node = union of
  its children). After the fix, blind runs succeed only when the opening happens to be near the centre (1/6 over seeds
  0–5), with about 10,000 wall-contact steps each.
- **Prevention:** a regression test flies blind into an offset opening and requires wall contact.

### F12. Weather runs fail identically for every controller: the shared re-planner diverges

- **Symptom:** E2 (weather), first run. All six controllers scored exactly the same: smoke 19/20, night_lit 18/20,
  every other level 20/20. The failures were the same seeds for everyone (14 in smoke; 2 and 14 at night). Most
  had zero wall contacts and never reached the wall; one memory-PPO run ended 2.4 m to the side.
- **Hypotheses:** (1) a controller bug common to all six (unlikely: they share no code beyond the mixer); (2) the
  shared sensor or re-planner sends every controller the same bad reference.
- **Evidence (night_lit, seed 14, geometric):**
  - The first frame measured the opening at relative (6.146, 0.666, −0.144) m against a true (2.974, 0.331, −0.056).
    A 1 px disparity error at about 5.6 px of disparity doubles the depth, which is the heavy tail of x̂ = f·b/d̂.
  - Later frames pulled the estimate back (x̂_w 6.77 → 4.14 m over five frames), so the planner re-planned at every
    frame. Near the wall each re-plan got the 0.15 s minimum and started from the previous plan's large rate and
    acceleration.
  - The reference reached |y_ref| = 15.2 m; the drone tilted 180° and hit the ground.
  - The frame weights also used the *true* relative position (information the sensor does not have), so the outlier
    frame was not down-weighted.
- **Root cause:** (2). Chained minimum-duration quintic re-plans that inherit rate and acceleration are unstable,
  and nothing guards against a wild estimate. E1 (perfect sensor) has a single re-plan per run and is unaffected.
- **Status:** the fix changes SPEC 9.2/9.4 after results, so it needs student approval. E2 results are not reported.
- **Decision:** the student said "make the best senior robotics fix there". SPEC 9.10 (v2) was written and committed
  before the re-run.
  - **Estimator:** a static-target information filter. Frame covariances come from the *measured* pixels (stereo
    Jacobian), with a range gate, a χ² 3σ outlier gate, and re-initialisation after 3 consecutive rejections.
  - **Planner:** feasibility (duration ≥ the minimum-jerk time for a_max = 5 m/s²), re-plans only for changes over
    1 cm and at least 0.1 s apart, commitment in the last 0.3 s, and a target clamp to the wall's extent.
- **Fix check:** the four failing weather runs (smoke and night_lit, seeds 2 and 14, geometric) all succeed, with
  max |y_ref| 0.24–0.33 m against openings at −0.24 and 0.33 m.
- **Tests:** the test-writer added W13–W18 and updated the two v1-specific tests. One interface gap came up: v2's
  `step` no longer called `measure`, so tests could not inject frames. Fixed by routing every frame through `measure`
  and recovering the pixels from the measured frame; SPEC 9.10 clarification. Result: 48 passed (W11, W12, W18
  run separately).
- **v1 E1 results (kept for the record; superseded because the feasibility limit can change perfect-sensor runs):**
  needed preview geometric 1.5 m, LQR 1.5 m, MPPI 2 m, PPO one drone 1.5 m, PPO many drones 2 m, PPO memory 2 m.
  The raw data is in the scratchpad (`preview_v1.json`, `weather_v1.json`) and not reported.

### Stage 5 review (fresh agent): no correctness bugs; claims reworded

- **Verified:**
  - Collisions with the moved walls match a freshly compiled `MjSpec` model: 0 mismatches over 24,000 poses and 4
    openings.
  - The back-projection, stereo Jacobian, quintic, information filter, gates, commit and clamp match SPEC 9.10.
  - No hidden-information leaks: the true opening reaches the planner only through the sensor.
  - W9 holds, and 8 re-run cells are bit-identical to the JSON files.
  - SPEC 9.10 was committed before the code change and the results.
- **Corrected before reporting:**
  - The off-centre table had compared hypot(miss_y, miss_z) with a 9 cm clearance. That clearance applies sideways
    only; vertical clearance is about 35 cm when level. The table now shows |miss_y|.
  - The "needed preview" rule is labelled as chosen after the results, and the "every run succeeds" distance and the
    full success counts are reported. The PPO one-drone figure is a knife edge (exactly 10/20 at 1.5 m).
  - E2 is worded as "consistent with E1", not "explained by it": ppo_many was 15/20 at 2 m, and 2.5 m was not tested.
- **Mechanisms (review evidence, added to RESULTS.md):**
  - At D ≤ 0.75 m the re-planned reference itself misses on 3 of 20 seeds (the a_max limit stretches the swerve past
    the wall). That explains LQR's v1 → v2 change.
  - Geometric loses heading under rotor saturation (up to 107°) where LQR holds about 2°; the mixer has no axis
    priority.
  - MPPI under-tilts (5–8° against 19–28°) because of its stage 2 tuning.
- **Fixed:** `run` restores `controller.mission` after a perception run (regression test). The v1 raw data was moved
  into `results/archive/stage5_v1/`.
- **Disclosed:** perfect self-localisation; the sensor uses the true state; T_a assumes a start from rest (a mid-flight
  re-plan can exceed a_max; W18 bounds it at 3·a_max); `n_rejected` includes the frame the filter re-initialises from.

## Stage 6: course B, a faster, harder course (2026-12-08)

- **Approval:** the student approved SPEC 10 as drafted and chose option B (retrain PPO up to 5 m/s). The fast models
  are new files, so the stage 1–5 results keep their models.
- **Baseline: current (2.5 m/s) policies on the fast evaluation missions** (`eval_ppo.py --max-speed 5`, before any
  retraining):

  | Policy | Success | Mean abs yaw | Max abs yaw | RMS error |
  |---|---|---|---|---|
  | one drone | 8/10 | 6.4° | 46.5° | 11.6 cm |
  | many drones | 9/10 | 7.6° | 21.4° | 13.3 cm |
  | memory | 10/10 | 2.6° | 29.4° | 12.3 cm |

- **SPEC 10.7 ramp correction:** the first draft of 10.7 had 2 s ramps, which would put wall 1 inside the ramp at
  V = 4.5. I fixed it to T_r = min(2, 4/V) before any code or tests. The cost: at 4.5 m/s the start ramp needs a
  peak of 9.5 m/s² forward (about 44° of tilt).
- **Design detail beyond 10.2:** each wall's first real sighting always re-plans, even when the switch to that wall
  had already re-planned towards its nominal centre. Without this, a late first sighting could be blocked by the
  commit rule. SPEC 9.10's first-sighting rule is applied per wall.
- **Smoke test** (perfect(16), 4 seeds): geometric 4/4 at 1.5, 3.5 and 4.5 m/s; LQR 4/4, 2/4 and 3/4 (failures after
  1–2 walls). The course separates the controllers where course A did not.
- **Brittle test:** `test_stage4b_yaw_weight_reaches_reward` read `make_env`'s *last* default, so adding `max_speed`
  broke it (2.5 ≠ 0.5). It now checks `yaw_weight`'s default by name; the check is unchanged.
- **Fast one drone, attempt 1** (w_ψ = 0.5, 4M steps, 8 environments): fast missions 10/10 with mean abs yaw
  **10.8°** (max 28.7°) and RMS 10.2 cm; original missions 10/10 with mean abs yaw **10.3°** and RMS **8.1 cm**.
  It fails acceptance on yaw (< 10°) and on original-mission RMS (≤ 7.0 cm). Kept in the scratchpad.
  **Attempt 2:** w_ψ = 1.0 (the fix that worked for many drones in stage 4b), 6M steps, otherwise unchanged.
- **Fast many drones and memory, attempt 1** (from scratch, shipped settings):
  - many drones: fast missions 10/10, mean abs yaw **11.0°**, RMS 15.4 cm; original missions mean abs yaw 12.3°,
    RMS **12.5 cm** (bar 8.7);
  - memory: fast missions 10/10, mean abs yaw **10.1°**, RMS 16.7 cm; original missions mean abs yaw 11.0°, RMS
    **10.7 cm** (bar 9.0).

  Both fail acceptance. On fast missions both are also worse than the old 2.5 m/s policies (12–13 cm): the wider
  mission range spread the same training budget thinner.
- **Attempt 2 for many drones and memory: fine-tune from the shipped 2.5 m/s policy** (new `train_ppo.py --init`:
  same architecture, weights copied, this run's optimiser). lr 1e-4, 4M steps, the same w_ψ and faults as each
  shipped version. The idea is to keep the precision the shipped policies already have and add speed.
- **Attempt 2 results:**

  | Fast policy | Fast missions | Original missions | Verdict |
  |---|---|---|---|
  | one drone (from scratch, w_ψ 1.0, 6M) | 10/10, yaw 3.2°, RMS 10.3 cm | yaw 3.5°, RMS **7.6 cm** (bar 7.0) | fails precision |
  | many drones (fine-tuned) | 9/10, yaw 2.4°, RMS 13.0 cm | yaw 1.6°, RMS 8.4 cm (bar 8.7) | **passes** |
  | memory (fine-tuned, lr 1e-4) | 10/10, yaw 5.1°, RMS 16.1 cm | yaw 5.8°, RMS **10.2 cm** (bar 9.0) | fails precision |

  Stage 1 course: many-fast success, 0 walls, max error 0.086 m, max yaw 4.8°, so X9 and P10 pass and it is
  **accepted**. One-fast and memory-fast also fly the stage 1 course cleanly (max errors 0.058 and 0.089 m, max yaw
  6.3° and 9.7°), but they fail the precision rule, so they are not accepted.
- **Attempt 3:** one drone fine-tuned from the shipped policy (lr 1e-4, 4M, w_ψ 0.5: the recipe that worked for many
  drones); memory fine-tuned again at lr 3e-5 to keep more of its precision.
- **Attempt 3 results** (bars recomputed exactly as the current model's RMS + 1 cm: one drone 7.040, many drones
  8.654, memory 9.010 cm; SPEC 10.6 quotes them rounded):
  - one drone (fine-tuned, lr 1e-4): fast missions 9/10, yaw 4.3° (max 118.7°); original missions yaw 3.3°, RMS
    **8.381 cm**. Fails; worse than attempt 2 (7.60 cm).
  - memory (fine-tuned, lr 3e-5): fast missions 10/10, yaw 5.6°; original missions yaw 5.9°, RMS **9.012 cm** against
    9.010. Fails by 0.02 mm. The stage 1 course is clean (max error 0.091 m, max yaw 7.0°).
- **Decision:** I offered the student three options: use the closest attempts with disclosure, keep retraining, or
  relax the bar. The student chose **keep retraining**.
- **Attempt 4:** one drone fine-tuned at lr 3e-5; memory fine-tuned at lr 2e-5. Lower fine-tuning rates have kept more
  of the original precision (memory: 10.2 cm at 1e-4, then 9.01 cm at 3e-5).
- **Course B so far** (MPPI and many-fast PPO, all experiments run): speed 1.5/2.5/3.5/4.5 m/s gave MPPI 20, 20, 9, 1
  and many-fast 20, 13, 9, 0 (out of 20). Weather at 3.5 m/s and preview tables are in `results/course_b_*.json`.
- **Attempt 4 results:**
  - one drone (fine-tuned, lr 3e-5): fast missions 8/10, yaw 5.2°, RMS 15.1 cm; original missions yaw 4.3°, RMS
    **11.08 cm**. Fails, and is the worst of the four attempts.
  - memory (fine-tuned, lr 2e-5): fast missions 10/10, yaw 4.1°, RMS 14.2 cm; original missions yaw 3.0°, RMS
    **9.051 cm** against 9.010. Fails by 0.04 cm.
- **Pattern over four attempts:**

  | Attempt | One drone, original-mission RMS | Memory, original-mission RMS |
  |---|---|---|
  | 1 | 8.10 cm | 10.7 cm |
  | 2 | 7.60 cm | 10.2 cm |
  | 3 | 8.38 cm | 9.012 cm |
  | 4 | 11.08 cm | 9.051 cm |

  The bars are 7.04 and 9.01 cm. The spread between attempts with similar settings (one drone: 7.6–11.1 cm) is wider
  than the 1 cm allowance, so the precision bar is now testing training-run luck as much as the method. Attempt
  models are in the scratchpad. Back to the student.
- **Decision:** the student chose "use best attempts, disclose". Shipped fast models:
  - **one drone attempt 2:** 7.60 cm on the original missions against a 7.04 cm bar; fast missions 10/10, yaw 3.2°;
  - **memory attempt 3:** 9.012 cm against 9.010 cm; fast missions 10/10, yaw 5.6°;
  - **many drones attempt 2:** passed.

  Both were chosen only by the pre-set random-mission numbers, never by course B. Both fly the stage 1 course
  cleanly. Their acceptance misses are disclosed in RESULTS.md. Every rejected attempt is kept in
  `models/archive/fast_attempts/`.

### Stage 6 review (fresh agent): no code bugs; descriptions corrected

- **Verified:**
  - 172 passed.
  - 7 re-run cells match the JSON field for field.
  - The CourseB reference is continuous, with every wall inside the cruise section.
  - All 12 boxes refit, with collisions live at the moved positions.
  - The per-wall sensor streams are independent.
  - Switching and per-wall first sighting work.
  - No hidden-information leaks.
  - The stage 5 path is unchanged.
  - C8 holds.
  - The fast PPO picks equal the lowest pre-set original-mission RMS; course B could not have changed them.
- **Corrected:**
  - **RESULTS.md stage 6 section:** written. It was missing, although this log already said the acceptance misses
    were disclosed there.
  - **walls_passed:** it counts a wall clipped just after the centre crossed it (53 failed runs report 3). Kept as
    SPEC'd, now caveated in the plot, `course_b.md` and RESULTS.md, with a regression test on a synthetic log.
  - **Preview saturation:** E5 saturates at D = 4 m (wall 1 in range at k = 0; the next wall always within 4 m;
    perfect-sensor runs bit-identical for D = 4, 6, 8 for geometric, LQR and memory). Disclosed.
  - **Memory at 4.5 m/s:** I first said it "falls 0.5 m behind". Measured: thrust at the 1.6 g cap, x lag 0.30 m,
    and a decisive +0.13 m sideways drift into wall 1's side box; one-drone fast flies the same ramp cleanly. Fixed.
  - **Non-monotone speed (LQR, PPO one drone):** paired seeds, not significant (LQR McNemar p ≈ 0.6), with common hard
    layouts. LQR sag at 4.5 (mean miss_z_1 −0.32 m) comes from its small-angle feedforward. Logged and disclosed.
  - **Geometric's dominance:** scoped to the nominal drone with its true state.
  - **Extra forced re-plan after a switch to a known estimate:** disclosed, not changed (changing it would need a
    re-run).

### Stage 6b: baseline sweeps at 1.5 m/s (student request, 2026-12-10)

SPEC 10.9 was committed before the runs. Weather (6 levels) and sight (0.5–8 m) were swept at 1.5 m/s, the speed at
which every controller scored 20/20, so course B gets the same "100% success up to" table as the faults.

| Controller | Weather at 1.5 m/s (clear → smoke) | Sight at 1.5 m/s (0.5, 1, 2, 3+ m) |
|---|---|---|
| geometric | 20, 20, 20, 20, 20, 20 | 0, 3, 20, 20 |
| lqr | 20, 20, 20, 20, 20, 20 | 0, 9, 20, 20 |
| mppi | 20, 20, 20, 20, 20, 20 | 0, 0, 20, 20 |
| ppo (fast) | 20, 20, 20, 20, 20, 20 | 0, 1, 20, 20 |
| ppo_many (fast) | 20, 20, 20, 20, 20, 18 | 0, 0, 12, 20 |
| ppo_memory (fast) | 20, 20, 20, 20, 20, 20 | 0, 0, 17, 20 |

100% success up to:
- speed: geometric 4.5, LQR 2.5, MPPI 2.5, every PPO 1.5 m/s;
- weather at 1.5 m/s: smoke (the worst level) for all except PPO many drones (night);
- sight at 1.5 m/s: 2 m for geometric, LQR, MPPI and PPO one drone; 3 m for PPO many drones and memory.
