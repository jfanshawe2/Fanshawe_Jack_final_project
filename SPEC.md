# SPEC: When the Drone Is Wrong

Stage 1 builds the simulation, the test course and the two classical controllers (geometric and LQR). Stage 2 adds
MPPI (section 6). PPO and the general AI models come later. The tolerances below are fixed before any results
exist and must not be loosened to make a test pass (proposal, "Why this workflow").

## 1. Conventions

- SI units. World frame: x forward (towards the wall), y left, z up; gravity g = 9.81 m/s² along −z.
- Drone: Skydio X2 from MuJoCo Menagerie (`assets/skydio_x2/x2.xml`, Apache-2.0), mass 1.325 kg.
- Attitude: rotation matrix `R` (body → world), body angular velocity `w` (rad/s, body frame).
- Motor commands: four rotor thrusts `T = [T1, T2, T3, T4]` in newtons, each limited to [0, 13] N
  (the model's ctrlrange). Rotor i pushes along body +z at its site and adds a yaw moment `k_i·T_i`,
  where `k_i` comes from the actuator gear (±0.0201 m).
- Simulation timestep 0.002 s; the controller runs every step (500 Hz).

## 2. Interfaces (package `drone`)

- `drone.model.build_model(scene="course", timestep=0.002) -> mujoco.MjModel`.
  `scene="empty"`: floor only. `scene="course"`: floor plus a wall at x = 3.6 m (0.12 m thick,
  spanning y ∈ [−1.4, 1.4], z ∈ [0, 2.4]) with a square opening 0.8 m × 0.8 m centred at (3.6, 0, 1.2).
- `drone.model.params_from_model(model) -> DroneParams` with fields `mass` (kg), `J` (3×3, kg·m²,
  body frame about the centre of mass), `g`, `r` (4×2, rotor x,y positions relative to the centre of mass,
  m), `k` (4, yaw coefficients, m), `t_min`, `t_max` (N).
- `drone.state.get_state(model, data) -> State` with `p` (3), `v` (3, world), `R` (3×3), `w` (3, body).
  `drone.state.set_state(model, data, p, v=0, R=I, w=0)` places the drone (and calls `mj_forward`).
- `drone.mixer.mixer_matrix(params) -> A` (4×4) with `[f, Mx, My, Mz] = A @ T`.
  `drone.mixer.thrusts_from_wrench(params, f, M) -> T` (solves, then clips to [t_min, t_max]).
  `drone.mixer.wrench_from_thrusts(params, T) -> (f, M)`.
- `drone.trajectory.MinJerk(p0, p1, duration)` with `.sample(t) -> (p, v, a)` (quintic, zero velocity and
  acceleration at both ends; holds p1 after `duration`).
  `drone.trajectory.Mission(segments)` where each segment is `(target_xyz, duration)`, starting from the
  first target; `.sample(t) -> Ref(p, v, a, yaw)`, `.total_time`, `.phase(t) -> str`.
  `drone.trajectory.course_mission() -> Mission`: the standard course (section 3).
- Controllers expose `.compute(state, ref) -> (f, M)` (total thrust N, body moment N·m, 3):
  `drone.controllers.geometric.GeometricController(params, kx, kv, kR, kw)` (Lee et al., 2010) and
  `drone.controllers.lqr.LQRController(params, Q=None, R=None)` with attribute `K` (4×12) and
  `drone.controllers.lqr.hover_linearization(params) -> (A, B)` (continuous time, state
  `[p, v, roll-pitch-yaw, w]`, input `[δf, Mx, My, Mz]` with δf = f − m·g).
- `drone.sim.run(controller, mission, model=None, p0=None, duration=None, motors_off=False) -> Log`
  with arrays `t`, `p`, `v`, `rpy`, `p_ref`, `T` (commanded thrusts), `wall_contacts` (per step count of
  contacts between the drone and the wall), and `drone.sim.metrics(log) -> dict` with keys `rms_error`,
  `max_error`, `final_error`, `max_tilt_deg`, `wall_contacts`, `success`.
  `success` = no wall contact, no ground contact after take-off, max tracking error < 1.0 m and max tilt
  < 90° (the proposal's failure rule).

## 3. The course (`course_mission`)

Start hovering at (0, 0, 0.3); hold 1 s → **up** to (0, 0, 1.5) in 3 s; hold 1 s → **down** to
(0, 0, 1.2) in 2 s; hold 1 s → **through** the opening to (5.0, 0, 1.2) in 6 s; hold 3 s. Yaw 0 throughout.
Phases: `start`, `up`, `down`, `through`, `hold`.

## 4. Oracles and tolerances (fixed before results)

| ID | Check | Tolerance | Why that tolerance |
|----|-------|-----------|--------------------|
| O1 | Hover: `thrusts_from_wrench(mg, 0)` gives mg/4 per rotor, equal to the model's hover keyframe (3.2495625 N) | 1e-6 N | exact algebra |
| O2 | Mixer round trip: `wrench_from_thrusts(thrusts_from_wrench(f, M))` returns (f, M) when unclipped | 1e-9 | exact algebra |
| O3 | Motors off from rest at z0 = 2 m, **air off** (density = viscosity = 0): z(t) = z0 − ½gt² for t ≤ 0.5 s; with the air on, the fall must lag that by more than 1 cm (drag is real) | 1 cm | semi-implicit Euler error ½·g·dt·t ≈ 5 mm; ½gt² is a vacuum result (revised 2026-12-07, student-approved, DEV_LOG F1) |
| O4 | Mirror: a thrust sequence and its left–right mirror (swap rotors 1↔2 and 3↔4) give y(t) → −y(t), same x(t), z(t) over 1 s | 1e-6 m | the model is left–right symmetric |
| O5 | Hover linearization: analytic `B` matches MuJoCo finite differences at hover | 2% per non-zero entry | finite-difference error |
| O6 | LQR closed loop A − BK is stable | all eigenvalue real parts < 0 | definition |
| O7 | Geometric at its reference (R = I, w = 0, zero errors, a = 0): f = mg and M = 0 | 1e-9 | exact algebra |
| O8 | Hover hold from (0.2, 0.1, 0.8) to (0, 0, 1): position error after 5 s, both controllers | < 2 cm | well inside steady state |
| O9 | Hover thrust in closed loop: sum of motor thrusts at steady hover | within 1% of mg | small drag only |
| O10 | Course, both controllers: `success`, zero wall contacts, max error < 0.3 m, final error < 5 cm, max tilt < 45° | as stated | opening half-width 0.4 m minus the drone's 0.31 m half-span (rotor discs: radius 0.13 m at y = ±0.18 m) leaves about 0.09 m per side; the zero-contact check is the real guard, and 0.3 m max error is a first, generous bar to tighten later (half-span corrected after review, R1) |
| O11 | MinJerk: p, v, a at t = 0 and t = duration equal p0, 0, 0 and p1, 0, 0 | 1e-12 | exact polynomial |

Tests live in `tests/` and are written from this SPEC alone, by an agent that has not seen the implementation.

## 5. Clarifications (added after the first test run; none changes a tolerance)

Raised by the test-writer as ambiguous; these record what the implementation does.

- `Mission`: the first segment is an initial hold at its target for its duration; each later segment is a
  minimum-jerk move from the previous target (a hold repeats the previous target). After `total_time`, `sample`
  returns the last target at rest.
- Phase names: the hold after a move keeps that move's name (`up`, `up`, `down`, `down`, ...).
- `State.p` and `State.v` are the centre of mass. `rpy` uses the Z-Y-X convention, so near hover with yaw 0,
  x'' = g·pitch and y'' = −g·roll.
- "Steady hover" for O9 means the last 0.5 s of the O8 run. `final_error` is the error at the last logged sample.
- **Bandwidth matching (student: "whatever is realistic for a drone", 2026-12-07):** the geometric controller's defaults
  (position ω_n = 2.5 rad/s, ζ = 0.9; attitude ω_n = 18 rad/s, ζ = 0.8) are realistic for a ~1.3 kg quadrotor, and the
  LQR's default weights are tuned so its closed-loop poles match (position −2.25 ± 1.09j on every axis, attitude
  14–18 rad/s). DEV_LOG D2.
- O3 revised (student-approved, 2026-12-07): the vacuum oracle is checked with the air off; the air stays on in
  every other run (MuJoCo's wind needs it). The tolerance is unchanged. See DEV_LOG F1.
- LQR gets the same reference acceleration as the geometric controller (student: "whatever is best"), to keep the
  proposal's "same information" rule: `LQRController(params, Q=None, R=None, feedforward=True)`. With feedforward
  the reference state includes the tilt the path needs (pitch = a_x/g, roll = −a_y/g) and δf gets m·a_z.

## 6. Stage 2: MPPI, the "Monte Carlo" controller

Tolerances in 6.3 were fixed before any MPPI results.


### 6.1 What it does

Model Predictive Path Integral control (Williams et al., 2017). Every planning step it samples K random perturbations
of its current plan, simulates each with **its own model of the drone** (built from `DroneParams`, so a wrong drone
means a wrong model), scores each against the path ahead, and moves the plan towards a weighted average:

  u_k = u + ε_k,   w_k = exp(−(S_k − S_min)/λ) / Σ_j exp(−(S_j − S_min)/λ),   u ← u + Σ_k w_k ε_k.

Subtracting S_min changes nothing mathematically and avoids overflow.

### 6.2 Structure

- `drone.mppi_core.mppi_update(U, x0, dynamics, cost, noise_sigma, lam, n_samples, rng, terminal=None, u_min=None,
  u_max=None) -> (U_new, info)`: generic, knows nothing about drones.
  - `U` (H, m): the current plan; `x0` (n,): the current state; `noise_sigma` (m,): standard deviation of ε per input;
    `rng`: a `numpy.random.Generator`.
  - For k = 0 … H−1, with X (K, n) the K sampled states (all starting at x0) and V (K, m) the sampled inputs
    `clip(U[k] + ε_k, u_min, u_max)`: the cost adds `cost(X, V, k)` (shape (K,)), then `X = dynamics(X, V)`.
    After the last step it adds `terminal(X)` if given.
  - Returns the updated plan `U + Σ_k w_k (V_k − U)` (clipped noise, so the update stays within the limits) and
    `info = {"costs": (K,), "weights": (K,)}` with the weights summing to 1.
  - `drone.mppi_core.shift(U) -> U`: drops the first step and repeats the last (for receding horizon).
- `drone.controllers.mppi.MPPIController(params, mission, horizon=1.0, plan_dt=0.04, n_samples=1024, lam=None, seed=0,
  target_ess=32)`
  with `.compute(state, ref) -> (f, M)`:
  - The planner works in **collective thrust and body rates** u = [f, ωx, ωy, ωz] with the internal model
    p̈ = (f/m) R e₃ − g e₃, Ṙ = R [ω]×, integrated with step `plan_dt`. It replans every `plan_dt` (25 Hz by default)
    and holds the plan between replans.
  - A body-rate loop at 500 Hz turns the planned rate into a moment: M = J·k_ω·(ω_plan − ω) + ω × Jω.
  - Its cost uses the mission's reference over the 1 s horizon: position
    and velocity error, effort away from hover, change between steps, and tilt. It is not told where the wall is.
- `drone.controllers.mppi.internal_rollout(params, x0, U, dt) -> X`: the internal model, exposed for testing.
  State layout x = [p (3), v (3), R row-major (9)], n = 15, p and v at the centre of mass in world axes, R body → world.
  `x0` (15,), `U` (H, 4) rows [f, ωx, ωy, ωz] (ω in body axes); returns `X` (H + 1, 15) with `X[0] = x0`.
  Integration per step: v ← v + ((f/m) R e₃ − g e₃) dt, then p ← p + v dt (semi-implicit Euler, so M2's free-fall
  error is ½·g·dt·t at the grid points), and R ← R · exp([ω]× dt) (exact for constant ω over the step).

### 6.3 Oracles and tolerances (fixed before results)

| ID | Check | Tolerance | Why |
|----|-------|-----------|-----|
| M1 | Internal model at hover: f = mg, ω = 0 for 1 s from rest keeps p and R fixed | 1e-9 m | exact algebra |
| M2 | Internal model, motors off: z(t) = z0 − ½gt² at the integration grid points | ½·g·dt·t (semi-implicit Euler, 6.2) | known integrator error |
| M3 | Internal model vs MuJoCo with air off: the same command sequence (thrust and a rate profile, applied in MuJoCo through the rate loop) for 0.5 s from hover | position within 5 cm | different integrators and the rate loop's lag; generous because it is a sanity check |
| M4 | LQR answer key: on the discrete linear hover model with quadratic cost, MPPI's closed-loop cost from a 0.3 m offset is at least the LQR cost minus 1%, and its excess over LQR shrinks as K grows (K = 64 → 4096, mean of 5 seeds) | excess(4096) < excess(64) | the proposal's convergence oracle |
| M5 | Seeded: two runs with the same seed give identical logs | exact | determinism |
| M6 | Hover hold from (0.2, 0.1, 0.8) to (0, 0, 1): error after 5 s | < 5 cm | looser than O8's 2 cm because MPPI's sampling noise does not vanish at steady state |
| M7 | Course: `success`, zero wall contacts, max error < 0.3 m, final error < 5 cm, max tilt < 45° | as stated | same bar as O10 |

### 6.4 Clarifications and changes (after the first MPPI tests; no tolerance changed)

- **Adaptive temperature** (DEV_LOG F3): `mppi_update(..., target_ess=None)`. If `target_ess` is given, λ is chosen at
  each update (bisection) so the effective sample size 1/Σw² is about `target_ess`. `MPPIController` uses this by
  default (`lam=None`, `target_ess=32`); passing a number for `lam` gives the fixed-λ form of 6.1. `info["lam"]`
  reports the λ used.
- **Yaw in the cost:** the running cost also penalises heading error against the reference yaw. The geometric and LQR
  controllers already hold the reference yaw, so this adds no information.
- Default sampling noise σ = (1.0 N, 0.3, 0.3, 0.15 rad/s); rate-loop gain k_ω = 20 1/s.
- **Preview (student decision, 2026-12-07):** MPPI sees the reference over its 1 s horizon, while the geometric and
  LQR controllers use only the reference at the current time (position, velocity, acceleration). This is how each
  method naturally works; the planned "how far ahead does it need to see" experiment varies the preview for all of them.
- **Smooth noise and the nominal sample** (DEV_LOG F4): defaults `smooth=0.8` (noise low-passed along the horizon,
  same per-step σ) and `include_nominal=True` (sample 0 is the current plan). A fixed effective sample size still puts
  some weight on worse samples even when one is clearly best; that is the price of not collapsing.
- `MPPIController.reset()` restarts the clock, plan and random stream; `drone.sim.run` calls it, so one instance can fly
  repeated runs.
- M3 is checked with gentle commands (rates up to 0.3 rad/s, ramped from zero); the test-writer measured that larger
  rates widen the gap through the rate loop's lag (about 2.3 cm at 0.5 rad/s).

## 7. Stage 3: PPO, the reinforcement-learning controller

Written before any training; tolerances in 7.4 are fixed now. This stage trains the **one-drone** version. The
randomised-drones and memory versions come with the faults stage.

### 7.1 Environment (`drone.rl_env.DroneTrackEnv`, Gymnasium API)

- `DroneTrackEnv(scene="empty", episode_s=8.0)`. `reset(seed=None, options=None)`, `step(action)`.
- **Training missions** are random, never the course (the course is held out for evaluation, like the other
  controllers, which were not tuned on it). Each reset: start near (0, 0, 1) (±0.3 m in x and y, ±0.2 m in z), then
  two or three minimum-jerk moves to random targets in x ∈ [−1, 5], y ∈ [−1, 1], z ∈ [0.6, 1.8] (each move 1.5–4 s,
  each followed by a 0–1.5 s hold), plus a random initial perturbation (±0.2 m position offset from the reference,
  ±0.2 m/s velocity, tilt up to 10°, body rate up to 0.3 rad/s).
- `options={"mission": Mission, "p0": xyz, "perturb": False}` replaces the random mission (used by tests and evaluation).
  With `perturb=False` the drone starts at rest, level, exactly on the reference.
- **Control rate:** one policy action every 0.02 s (50 Hz), held for 10 simulation steps of 2 ms. Under it, the same
  500 Hz body-rate loop as MPPI: M = J·k_ω·(ω_cmd − ω) + ω × Jω, k_ω = 20 1/s.
- **Observation** (25 values, float32): position error p − p_ref (3), velocity error v − v_ref (3), reference
  acceleration a_ref (3), R row-major (9), body rate ω (3), previous action (4). The same reference information the
  geometric and LQR controllers get (no preview; the "how far ahead" experiment adds it later).
- **Action** a ∈ [−1, 1]⁴: thrust f = m·g·(1 + 0.6·a₀) (then clipped to the motors), body rates
  ω_cmd = (3·a₁, 3·a₂, 1.5·a₃) rad/s. Action 0 is exactly hover thrust with zero rate.
- **Reward per policy step**, the four parts from the deck (stay on path, smooth, speed, crash) plus an alive bonus:
  r = 1.0 − 1.0·‖e_p‖ − 0.1·‖e_v‖ − 0.05·‖a − a_prev‖² + 0.1·v_along − crash, where v_along = v·v̂_ref (speed along the
  path direction, capped at ‖v_ref‖, zero when the reference is still). The weights may be tuned on early runs and
  are then frozen before the comparison (deck slide 5).
- **Termination (crash):** ground contact, tilt > 90°, or ‖e_p‖ > 1 m → crash penalty 50 and `terminated=True`.
  `truncated=True` at `episode_s`.

### 7.2 Controller (`drone.controllers.ppo.PPOController`)

`PPOController(params, model)` with `model` a trained Stable-Baselines3 PPO model or a path to one. `.compute(state,
ref)` builds the observation, queries the policy (deterministic) every 0.02 s and holds the action between queries,
and returns (f, M) through the same rate loop. `.reset()` clears the held action and the previous action (called by
`drone.sim.run`).

### 7.3 Training (`train_ppo.py`)

Stable-Baselines3 PPO (Schulman et al., 2017), 8 parallel environments, MLP policy, seeded. Saves the model to
`models/ppo_one_drone.zip` and the learning curve to `results/<model-stem>_learning_curve.png` (v1 kept as `results/archive/ppo_learning_curve_no_yaw.png`).

### 7.4 Oracles and tolerances (fixed before training)

| ID | Check | Tolerance | Why |
|----|-------|-----------|-----|
| P1 | `gymnasium.utils.env_checker.check_env` passes | no errors | the API is right |
| P2 | Same seed → same initial observation and the same rewards for the same action sequence | exact | determinism |
| P3 | Action 0 maps to f = m·g and ω_cmd = 0 | 1e-9 | exact algebra |
| P4 | Reward on the reference: start with `perturb=False` on a still reference, apply action 0 for one policy step | r = 1.0 within 1e-4 | errors and action change are zero; hover thrust is exact |
| P5 | Crash: start at z = 0.3 m with action a₀ = −1 (lowest thrust, 0.4·m·g, so it sinks at 0.6·g) | `terminated` within 1 s, and that step's reward ≤ −49 | crash penalty 50 |
| P6 | Learning worked: success on 10 random evaluation missions (seeds 1000–1009) with the trained model vs a uniform-random policy | trained ≥ 8/10, random ≤ 2/10 | the policy learned to fly, not chance |
| P7 | Hover hold from (0.2, 0.1, 0.8) to (0, 0, 1) through `drone.sim.run`: error after 5 s | < 5 cm | same bar as MPPI (M6) |
| P8 | Course (held out): `success`, zero wall contacts, max error < 0.3 m, final error < 5 cm, max tilt < 45° | as stated | same bar as O10 and M7 |

P6–P8 need `models/ppo_one_drone.zip`; if it is missing they fail with a clear message (they are never skipped).

### 7.5 Clarifications (from the test-writer; no tolerance changed)

- P5's action a₀ = −1 is the lowest thrust the action allows (0.4·m·g), not zero thrust; the drone still sinks at 0.6·g.
- P3 has no separate public function; it is checked through `PPOController` with a zeroed policy and through one
  environment step.
- P6: a mission "succeeds" if its episode ends by truncation, not termination; the random policy seeds its action
  space with the mission seed.
- P4 and P5 assume the alive bonus stays 1.0 and the crash penalty 50 when the other weights are tuned.
- The mission generator also starts with a random 0–1 s hold, and a move is stretched beyond 4 s when needed to keep
  its peak speed at or below 2.5 m/s (stage 3 review nit 4).
- **For the faults stage:** PPO is trained only on the nominal drone. Training on a faulty drone would let it see the
  fault, which the other controllers never get (stage 3 review risk 2).

### 7.6 Reward v2: hold the heading (student decision after the stage 4 review, 2026-12-07)

The stage 4 review found that the v1 reward has no heading term, so every policy flew the course yawed about 40°,
halving its lateral clearance in the opening (DEV_LOG, stage 4 review risk 1). The student approved adding one and
retraining all three policies ("iterate on the PPO a bit"). This is a SPEC change after results, so it is recorded
here and in DEV_LOG D4; the v1 models and results are kept (`models/archive/no_yaw/`, `results/archive/*_no_yaw*`).

- **Reward:** r_v2 = r_v1 − w_ψ·(1 − cos(ψ − ψ_ref)), with ψ = atan2(R₁₀, R₀₀) the heading of the body x-axis and
  ψ_ref = `ref.yaw` (0 for every training mission and for the course). w_ψ = 0.5 to start: 40° costs about 0.12 per
  step, three times a 4 cm path error. The term is bounded in [0, 2·w_ψ] and zero on the reference, so P4 and P5 hold
  unchanged. The observation is unchanged (R already carries the heading; ψ_ref is always 0 here, which is a
  limitation: a policy trained this way can only hold heading 0).
- **New reset option:** `options={"R": 3×3 rotation}` sets the initial attitude when `perturb=False` (default
  identity), for P9.
- **Iteration rule (the course stays held out):** a candidate is judged only on the 10 random evaluation missions of
  P6 (seeds 1000–1009, `perturb` as in training): P6 must hold and the mean |ψ| over all policy steps must be
  < 10°. If not, w_ψ or the training settings (length, learning rate, batch, epochs) may be changed and the policy
  retrained; every attempt goes in DEV_LOG. (Widened from "w_ψ or the training length" before many-drones attempt 2,
  which had not flown the course; DEV_LOG D4.)
- **Precision condition (added before many-drones attempt 3, student approved; DEV_LOG F9):** the nominal RMS error on
  the same 10 missions must also be no worse than that policy's v1 value + 1 cm (one drone 7.8 cm, many drones 8.4 cm,
  memory 10.9 cm). Many-drones attempt 2 met the heading rule but tracked 2.6 cm worse and broke at 3 m/s wind on the
  course; attempt 3 is therefore informed by a course result, which is disclosed.
- **Many-drones attempt 4 (student: "One more try", DEV_LOG F10):** w_ψ = 1.0 for this policy only
  (`DroneTrackEnv(yaw_weight=...)`, `train_ppo.py --yaw-weight`), original settings (lr 3e-4, batch 2048, 10 epochs),
  8M steps. The same two conditions apply. The other two policies keep w_ψ = 0.5, so the rewards differ; this is
  disclosed with the results. P9 checks the default w_ψ = 0.5.
  The course (P8, X9, P10) is flown only on the final models.
- Retrained models replace `models/ppo_one_drone.zip`, `ppo_many_drones.zip`, `ppo_memory.zip` with the same
  settings as before (except many drones: the shipped model is attempt 4 below) (one drone: 4M steps, 8 envs, 128×128; many drones: 6M steps, 5 envs, 256×256; memory: 8M steps,
  5 envs, 256×256, lr 1e-4, batch 4096, 5 epochs), then the PPO fault sweeps are re-run.

| ID | Check | Tolerance | Why |
|----|-------|-----------|-----|
| P9 | Heading term: `perturb=False` on a still reference at (0, 0, 1) with initial attitude R = R_z(90°) (level, yawed 90°), action 0 for one policy step | r = 1 − w_ψ within 1e-3 | cos 90° = 0; position, velocity, action-change and speed terms are zero; the rate loop holds ω = 0 so ψ barely moves |
| P10 | All three final policies on the held-out nominal course: max |ψ| over the run | < 15° | the v1 policies reached about 40–48°; the geometric controller stays within 1° |

Clarifications from the test-writer (no tolerance changed):
- P9 uses the final frozen w_ψ (currently 0.5); if w_ψ changes, P9's expected r = 1 − w_ψ changes with it.
- The `R` option is ignored when `perturb=True` (the random tilt is used instead).
- P10's max |ψ| is over every 2 ms simulation step of `drone.sim.run` on `course_mission()`.

## 8. Stage 4: making the drone wrong (faults), PPO's other two versions, breaking points

Written before any fault results; the tolerances in 8.5 are fixed now.

### 8.1 Principle

A fault changes the **true** simulated drone only. Every controller keeps the nominal `DroneParams` (and the mixer
uses the nominal params too, because the mixer is part of what the controller believes). The one-drone PPO policy was
trained on the nominal drone only.

### 8.2 Faults (`drone.faults.Faults`, all default 0 = nominal)

| Field | Meaning | How it is applied |
|---|---|---|
| `payload` | extra mass as a fraction of the nominal mass | the drone body's mass and inertia are scaled by (1 + payload) (uniform density), then `mj_setConst` |
| `motor_loss` | fraction of thrust lost by motor 1 (rotor at x = −0.14, y = −0.18) | that actuator's gear (thrust and its yaw torque) is scaled by (1 − motor_loss) |
| `motor_lag` | first-order lag time constant τ [s] on every motor | applied thrust T ← T + (T_cmd − T)·(1 − e^(−dt/τ)) each simulation step, the exact discretisation (instant when τ = 0); the applied thrust starts at the first command |
| `sensor_delay` | delay d [s] on what the controller sees | the controller gets the true state from d earlier (rounded to whole steps; the initial state is repeated until the buffer fills) |
| `wind` | mean crosswind speed [m/s] along +y (towards the wall's side) | MuJoCo `opt.wind` with the model's air, plus gusts: an Ornstein–Uhlenbeck process per axis with standard deviation 0.3·wind and time constant 1 s, seeded |

`drone.faults.FaultRuntime(model, faults, seed)` holds the lag state, the delay buffer and the gust process.
`drone.sim.run(controller, mission, ..., faults=None, seed=0)` applies them: it builds the nominal model, takes the
nominal params for the mixer, applies the static faults to the model, and uses `FaultRuntime` every step. Logs record
the true state.

### 8.3 Sweeps (`run_faults.py`)

- Levels (7 each, the first is nominal):
  - payload 0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0;
  - motor_loss 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6;
  - motor_lag 0, 0.02, 0.04, 0.06, 0.08, 0.12, 0.16 s;
  - sensor_delay 0, 0.01, 0.02, 0.04, 0.06, 0.08, 0.12 s;
  - wind 0, 1, 2, 3, 4, 6, 8 m/s.
- **10 runs per level per controller**, run i with seed i. The seed sets a random start offset (uniform ±5 cm per
  axis), the gust process, and MPPI's sampling.
- **Controllers:** geometric, LQR, MPPI, PPO (one drone), PPO (many drones), PPO (memory).
- **Score per run:** `metrics` as before. `success` = no wall contact, no ground contact after take-off, max tracking
  error < 1 m, tilt < 90°.
- **Breaking point:** the first level where the success rate is below 50% (`None` if it never drops).
- **Interface:**
  - `drone.sweep.run_sweep(make_controller, fault, levels, n_runs, processes=1) -> list[dict]`.
    `make_controller(params, mission, seed)` builds a controller from the **nominal** params. `fault` is a `Faults`
    field name. Each result dict has `level`, `seed` and the `metrics` keys.
  - `drone.sweep.breaking_point(success_rates) -> int | None`.
- **Output:** `results/faults.json` (every run's metrics) and one plot per fault: success rate against level with a
  Wilson 95% interval, plus mean max error ± standard deviation, one line per controller.

### 8.4 PPO's other two versions

- **Many drones (domain randomisation):** `DroneTrackEnv(randomize=True)` samples faults at each reset. Each fault is
  on with probability 0.5, uniform in about half the tested range: payload [0, 0.5], motor_loss [0, 0.3], motor_lag
  [0, 0.06] s, sensor_delay [0, 0.04] s, wind [0, 3] m/s, random sign of wind direction along ±y. Model
  `models/ppo_many_drones.zip`.
- **Memory:** as above, plus `history=25`: the observation is the last 25 single-step observations (0.5 s at 50 Hz),
  oldest first, 625 values, zero-padded at the start. Model `models/ppo_memory.zip`.
- Same PPO settings as the one-drone version, except network 256×256 and 6M steps. `PPOController(params, model,
  history=1)` stacks observations the same way.

### 8.5 Oracles and tolerances (fixed before fault results)

| ID | Check | Tolerance | Why |
|----|-------|-----------|-----|
| X1 | `Faults()` (all zero) gives a log identical to a run with no faults | exact | faults off means nothing changes |
| X2 | Payload: geometric controller holding (0, 0, 1) settles at z_err = −payload·m·g/k_x (k_x its position gain); checked at payload 0.2, error after 8 s | within 5% of the predicted offset | the analytic steady state of a proportional loop (nominal mass in the feedforward) |
| X3 | Motor loss: with constant commands, motor 1's applied force (`data.actuator_force`) is (1 − motor_loss) × the command; the others are unchanged | 1e-9 relative | exact gear scaling |
| X4 | Motor lag: a step in the commanded thrust gives applied thrust following 1 − e^(−n·dt/τ) at step n after the step | 1e-9 relative | exact discrete first-order filter (changed from the forward-Euler form before any results, DEV_LOG F5) |
| X5 | Sensor delay: the state passed to the controller at step n equals the true state at step n − d/dt | exact | definition |
| X6 | Wind: with the drone held fixed at hover (no gusts), the horizontal drag at 4 m/s is 3–5× that at 2 m/s | ratio in [3, 5] | quadratic drag gives 4; MuJoCo's fluid model also has a small linear term |
| X7 | Gusts: same seed gives identical wind; different seeds give different wind | exact / not equal | seeded |
| X8 | Sweep reproducibility: a 2-run, 2-level mini-sweep run twice gives identical results | exact | seeded everywhere |
| X9 | PPO many-drones and memory policies fly the nominal course: `success`, no wall contact, max error < 0.3 m | as stated | same bar as P8, so the robust versions are not worse at the basics |
| X10 | Breaking point helper: success rates [1, 1, 0.6, 0.4, 0.8] give index 3; [1, 1, 1] gives None | exact | definition (first level below 50%) |

### 8.6 Clarifications (from the fault test-writer; no tolerance changed)

- X3: MuJoCo's `data.actuator_force` is gain × ctrl and does not include the gear, so the applied thrust is
  `actuator_force × gear_z` (and the yaw torque `actuator_force × gear[5]`). Gear scaling changes the applied force,
  not `actuator_force`.
- X4: the lag filter updates before the thrust is applied, so the first step with the new command already moves
  (n = 1 is that step).
- X6 checks MuJoCo's air model directly (gusts cannot be switched off through `sim.run`).
- `sim.run`'s `seed` only seeds the gusts; the ±5 cm start offset is added by `run_sweep`, which always flies
  `course_mission()` on the course scene.

## 9. Stage 5: how far ahead it can see (preview and weather)

Written before any code (student decisions of 2026-12-08: random hidden opening, one shared planner, weather changes
range, noise, dropouts and delay, gust preview left for a later stage). Numbers come from
`docs/weather_sensing_research.md`. Tolerances in 9.7 are fixed now.

### 9.1 The hidden opening (`drone.perception.Opening`, `place_opening(model, opening)`)

- Each run draws the opening centre from its seed: y_o ~ U(−0.5, 0.5) m, z_o = 1.2 + U(−0.2, 0.2) m. The wall stays
  at x = 3.6 m and the opening stays 0.8 m square. `place_opening` moves the four wall boxes in place:
  - the left and right boxes shift by y_o and sit at height z_o;
  - the bottom box spans z ∈ [0, z_o − 0.4];
  - the top box spans z ∈ [z_o + 0.4, 2.4];
  - the top and bottom boxes are centred at y_o.
  Each box keeps its x position and thickness. Its bounding radius is updated so collisions stay correct.
- The controllers and the planner do not know (y_o, z_o). Before they see the opening they assume the nominal centre
  (0, 1.2), so the reference is exactly `course_mission()`.

### 9.2 Sensor (`drone.perception.StereoSensor`)

A forward stereo camera modelled on the Intel RealSense D435 used by Loquercio et al. (2021):

- f = 337 px, baseline b = 0.05 m, frames at 30 Hz (one every 17 simulation steps of 2 ms, i.e. 34 ms).
- **Simplification:** the camera looks along world +x and ignores the drone's attitude and field of view (FOV),
  so the opening counts as in view whenever it is ahead. This is disclosed in the results.
- **Geometry:** let the opening centre be at (dx, dy, dz) relative to the drone's centre of mass. The opening is
  *in range* when 0 < dx ≤ D, where D is the preview distance.
- **Measuring one frame:** take pixel coordinates u = f·dy/dx and v = f·dz/dx, and disparity d = f·b/dx. Add
  independent Gaussian noise: σ_d to d, and σ_px = σ_d to u and v (the same sub-pixel matching quality). Then
  back-project: x̂ = f·b/d̂, ŷ = û·x̂/f, ẑ = v̂·x̂/f. Frames with d̂ ≤ 0 are discarded. Depth noise therefore grows as
  z²σ_d/(f·b) and lateral noise as about |dy|·σ_x/dx. This is the real stereo error structure.
- **Dropout:** each in-range frame is lost with probability p_drop.
- **Latency:** a frame captured at time t reaches the planner at t + L, rounded to whole simulation steps.
- **Estimate:** the inverse-variance-weighted mean of all frames received so far, in world coordinates. The variance
  of each frame comes from the linearised σ above. The planner uses the estimated centre (x̂_w, ŷ_w, ẑ_w).
- Noise is seeded from the run seed and is independent of the opening draw.

### 9.3 Weather levels (`drone.perception.WEATHER`)

| Level | D (m) | σ_d (px) | p_drop | L (ms) |
|---|---|---|---|---|
| clear | 8 | 0.1 | 0 | 40 |
| rain | 6 | 0.3 | 0.10 | 50 |
| fog | 6 | 0.3 | 0.05 | 40 |
| dense_fog | 4 | 0.5 | 0.15 | 50 |
| smoke | 2.5 | 1.0 | 0.30 | 60 |
| night_lit | 3 | 1.0 | 0.20 | 70 |

There is also a `perfect(D)` sensor: range D, no noise, no dropout, no latency. "Night, unlit" is perfect(0), i.e.
blind.

### 9.4 Shared re-planner (`drone.perception.ReplannedMission`)

The re-planner keeps the `Mission` interface (`sample(t)`, `phase(t)`, `total_time`), so every controller uses it
unchanged. MPPI samples it over its horizon, so it sees the current plan ahead.

- **Reference:** the reference is `course_mission()` plus a lateral and vertical offset o(t) = (0, o_y(t), o_z(t)).
  The x motion is never changed. Before any estimate exists, o ≡ 0.
- **When a new estimate arrives,** the target offset becomes (ŷ_w, ẑ_w − 1.2). A new quintic for o starts at that
  time, from the current o, ȯ and ö, and ends at the target with zero rate and acceleration at a deadline t_d.
  - t_d is the time at which the nominal reference x reaches x̂_w − 0.35 m (the drone's half-span plus a margin),
    with a minimum duration of 0.15 s.
  - If the estimate moves by less than 1 mm since the last re-plan, no re-plan happens.
  - After t_d the offset is held, so the final hover is at (5, ŷ_w, ẑ_w).
- **Continuity:** every re-plan keeps p, v and a continuous. This is the same planner and timing for every
  controller.

### 9.5 Running it (`drone.sim.run(..., perception=...)`, `run_preview.py`)

- `run` gains `perception=None`. When it is given (sensor, opening, seed), the scene's opening is moved, the
  mission is wrapped in `ReplannedMission`, and the sensor is stepped each simulation step before the controller.
  Without it, behaviour is unchanged.
- **Success** keeps the existing rule (no wall or ground contact after take-off, max error < 1 m against the
  reference the controller was given, tilt < 90°). A new metric records the lateral and vertical miss at the wall:
  the drone's (y, z) relative to the true centre when x crosses 3.6 m.
- **Experiment E1, preview distance:** perfect(D) for D ∈ {0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8} m.
- **Experiment E2, weather:** the six levels in 9.3.
- In both experiments: all six controllers, nominal drone, 20 seeded runs per level (seed i sets the opening and the
  noise). Plots show success rate against D (with a second axis in preview seconds, D divided by the reference
  speed at the wall) and success rate per weather level, with Wilson 95% bands.
- `results/preview.json` and `results/weather.json` hold the data; `results/preview.png` and `results/weather.png`
  are the plots. A summary is added to `RESULTS.md`.

### 9.6 What the opening draw means for the old caveat

The per-run opening position is real variation between runs, so the "near-replicate runs" caveat does not apply to
E1 and E2. The stage 4 fault sweeps are unchanged and keep that caveat.

### 9.7 Oracles and tolerances (fixed before any code)

| ID | Check | Tolerance | Why |
|----|-------|-----------|-----|
| W1 | `place_opening` at (y_o, z_o) = (0.3, 1.35): the faces around the opening are at y_o ± 0.4 and z_o ± 0.4; wall x position and thickness unchanged; bottom box from z = 0 | 1e-12 m | exact geometry |
| W2 | Perfect sensor in range: the first estimate equals the true centre | 1e-12 m | no noise |
| W3 | Out of range (dx > D or dx ≤ 0): no frame, no estimate | exact | definition |
| W4 | Depth noise: 20,000 frames at dx = 2 m, dy = dz = 0, σ_d = 0.3 px: std of x̂ equals z²σ_d/(f·b) = 0.0712 m | within 5% | STAT: the std estimate's standard error is 0.5% at n = 20,000; 5% also absorbs the second-order bias of 1/d̂ |
| W5 | Latency: with L = 40 ms, the first estimate appears exactly 20 simulation steps after the first in-range frame | exact | 40 ms / 2 ms |
| W6 | Dropout: p_drop = 0.3 over 10,000 in-range frames: fraction dropped | 0.3 ± 0.014 | STAT: 3 binomial standard errors (0.0046 each) |
| W7 | Re-planner continuity: at each re-plan time, p, v and a just before and after are equal | 1e-9 | full quintic boundary conditions |
| W8 | Re-planner reaches its target: at t_d, o = target with zero ȯ and ö; afterwards it is held | 1e-9 | definition |
| W9 | Blind (perfect(0)): the reference equals `course_mission()` at every step, and the log equals a stage 1 run when the opening is at (0, 1.2) | exact | nothing seen, nothing changes |
| W10 | Same seed gives an identical run; different seeds move the opening | exact / not equal | seeded |
| W11 | Feasibility: perfect(8), opening drawn per seed, geometric and LQR succeed on 20/20 seeds | 20/20 | with the opening seen from the start the task must be easy, or the experiment measures the planner, not preview |
| W12 | Plain-language sanity: E1 success at D = 8 is at least E1 success at D = 0 for every controller | ≥ | more preview must not hurt on average; a violation is investigated, not hidden |

### 9.8 Interfaces (added before code so tests can be written; no behaviour or tolerance change)

`drone/perception.py`:
- `WALL_X = 3.6`, `HALF = 0.4` (opening half-size), `NOMINAL_Z = 1.2`, `F_PX = 337.0`, `BASELINE = 0.05`,
  `FRAME_STEPS = 17`.
- `Opening(y, z)`: a frozen dataclass; `.centre` → `np.array([3.6, y, z])`. `sample_opening(seed)` →
  `Opening` drawn with `np.random.default_rng(seed)`: first y, then z, as in 9.1.
- `place_opening(model, opening)`: edits the geoms `wall_bottom`, `wall_top`, `wall_left`, `wall_right` of a
  course-scene `MjModel` in place (`geom_pos`, `geom_size`, `geom_rbound`).
- `SensorSpec(D, sigma_d=0.0, p_drop=0.0, latency=0.0)`: a frozen dataclass (m, px, probability, s).
  `perfect(D)` → `SensorSpec(D)`. `WEATHER`: dict from level name to `SensorSpec`, as in 9.3.
- `StereoSensor(spec, opening, seed=0, dt=0.002)`:
  - `.step(k, p)`: call once per simulation step with step index k (0, 1, 2, …) and the true drone position p.
    A frame is captured when k % 17 == 0 and the opening is in range. Returns True if the estimate changed this step.
  - `.estimate`: world-frame estimated centre (3,) or None.
  - `.n_frames`: in-range frames captured. `.n_dropped`: frames lost to dropout.
  - `.measure(rel)`: one noisy relative measurement (x̂, ŷ, ẑ) of a relative position `rel` (3,), or None if
    d̂ ≤ 0. Used by W4 directly.
- `ReplannedMission(base)`: wraps a `Mission` (normally `course_mission()`); it has `sample(t)`, `phase(t)` and
  `total_time` like `Mission`.
  - `.update(t, estimate)` re-plans from time t to the estimated centre (3,) as in 9.4. Returns True if it re-planned.
  - `.replan_times` (list), `.deadline` (t_d of the latest re-plan, or None), `.target` (2,) offset (o_y, o_z).
- `drone.sim.run(..., perception=None)`: `perception=(spec, opening)` turns stage 5 on. The run deep-copies the
  model, places the opening, wraps the mission in `ReplannedMission`, and creates `StereoSensor(spec, opening,
  seed)`, using the run's `seed`. Each step it calls `sensor.step(k, true p)` before the controller, and on a change
  `mission.update(t, sensor.estimate)`. The controller receives that mission's reference. MPPI is built by the caller
  with the base mission, so `run` also sets `controller.mission` to the wrapped mission when the controller has that
  attribute.
- `drone.sim.metrics(log, opening=None)`: with an opening, adds `miss_y` and `miss_z` (m). These are the drone's
  y − y_o and z − z_o at the first step where x ≥ 3.6, or NaN if it never gets there.
- `drone.sweep.run_preview_sweep(make_controller, specs, n_runs, processes=1)`: `specs` is a dict from label to
  `SensorSpec`. Run i uses `sample_opening(i)` and seed i, from the exact course start (no start offset). Returns one
  dict per run: `label`, `seed`, `y_o`, `z_o`, plus the `metrics` keys.
- `run_preview.py`: CLI `--experiment {preview,weather,both} --controllers … --runs 20 --processes 9 --plot-only`.

### 9.9 Clarifications (from the stage 5 test-writer; no tolerance changed)

- `n_frames` counts every in-range frame captured, dropped ones included; W6's fraction is `n_dropped / n_frames`.
- With zero latency, a frame captured at step k is in the estimate at step k, and `step` returns True on that step.
  W5's "first estimate appears" means the first step where `estimate` stops being None.
- The 1 mm rule compares the new 3D estimate with the estimate used by the latest re-plan (Euclidean distance).
- t_d = max(time the nominal x reaches x̂_w − 0.35, t + 0.15 s), found to better than 1e-6 s. It uses the estimated
  x̂_w, not the true wall x. An estimate arriving after t_d still re-plans, with the 0.15 s minimum.
- After `total_time` the offset is still held: `sample` returns (5, ŷ_w, ẑ_w) at rest.
- The stage 5 log keeps every stage 1 field; `p_ref[i]` is the reference at `t[i]`.
- Noise σ_px = σ_d is added to the pixel coordinates u and v. The weights use the linearised per-axis variances:
  σ_x² = (z²σ_d/(f·b))², and σ_y² = (dy/dx·σ_x)² + (dx·σ_d/f)² (the same form for z).
- World estimate = true drone position at capture time + measured relative position.
- `place_opening` keeps every box's half-sizes except the z extents of the top and bottom boxes; rbound = ‖size‖.
  It also refits the world body's collision tree (DEV_LOG F11).
- `results/preview.json` and `weather.json` are {controller name: [run_preview_sweep rows]}. Preview labels are the
  distance as text, e.g. "0.25"; weather labels are the level names.
- `make_controller(params, mission, seed)` as for `run_sweep`; `mission` is the base `course_mission()`.
- With perception, `run`'s `seed` sets the sensor noise; the opening is passed explicitly and never redrawn.
- `StereoSensor.step` is called with consecutive k starting at 0.

### 9.10 Estimator and planner v2 (after DEV_LOG F12; student: "make the best senior robotics fix")

The first E2 run showed that the v1 estimator and re-planner could diverge: a heavy-tailed depth outlier,
weights taken from the true geometry, and chained 0.15 s re-plans inheriting large rates. v2 replaces 9.2's
"Estimate" bullet and parts of 9.4. Everything else in 9.1–9.9 stands. E1 and E2 are both re-run with v2; the v1 E1
numbers are kept in DEV_LOG.

**Estimator** (a static-target information filter, the Kalman filter for a target that does not move):

- **Frame covariance from what the sensor measured.** Back-projection is x = f·b/d, y = u·b/d, z = v·b/d, with
  Jacobian J = ∂(x, y, z)/∂(u, v, d) evaluated at the *measured* (û, v̂, d̂):
  - ∂x/∂d = −f·b/d²;
  - ∂y/∂u = b/d and ∂y/∂d = −u·b/d²;
  - ∂z/∂v = b/d and ∂z/∂d = −v·b/d².

  Then Σ_m = σ_d²·J·Jᵀ. This includes the depth–lateral correlation that stereo really has.
- **Range gate:** a frame whose measured depth x̂ exceeds D is discarded. The sensor cannot have seen beyond its
  range; real stereo pipelines clip depth there.
- **Fusion:** information form, Λ ← Λ + Σ_m⁻¹ and η ← η + Σ_m⁻¹·m_w, with estimate Λ⁻¹·η and covariance P = Λ⁻¹
  (m_w is the frame in world coordinates).
- **Outlier gate:** after the first accepted frame, a frame is rejected if its innovation ν = m_w − estimate gives
  νᵀ(Σ_m + P)⁻¹ν > 14.16 (χ² with 3 degrees of freedom at 99.73%, the 3σ equivalent).
- **Recovery from a bad first frame:** after 3 consecutive gate rejections the filter re-initialises from the latest
  frame.
- `.n_rejected` counts frames removed by either gate. With σ_d = 0 (perfect sensor) there is no covariance and no
  gating; the estimate is the latest frame, as in v1.

**Re-planner:**

- **Feasibility:** a re-plan's duration is T = max(t_d − t, 0.15 s, T_a), where T_a = sqrt(5.7735·|Δo| / a_max)
  with a_max = 5 m/s².
  - 5.7735 = 10/√3 is the peak acceleration factor of a rest-to-rest minimum-jerk move.
  - Δo = target − current offset.
  - 5 m/s² is about a 27° tilt, well inside the drone's thrust (stopping-distance figure in the research note).
  - `.deadline` is t + T.
- **Significant change only:** re-plan only if the estimate moved by more than 1 cm since the last re-plan (was 1 mm)
  and at least 0.1 s have passed since it.
- **Commit:** after the first re-plan, a new one happens only if at least 0.3 s remain before the current plan's
  deadline. Otherwise the drone sticks with its plan. The first sighting always re-plans.
- **Target clamp:** the target offset is clamped to the region where an opening can be: |o_y| ≤ 1.0 m and
  |o_z| ≤ 0.6 m. That is the wall's extent minus the opening half-size; well beyond the draw range of 9.1.

| ID | Check | Tolerance | Why |
|----|-------|-----------|-----|
| W13 | Range gate: with D = 3 m, a frame whose measured x̂ = 6 m is discarded (n_rejected += 1, estimate unchanged) | exact | definition |
| W14 | Outlier gate and recovery: after 10 frames near the truth (σ_d = 0.3, dx = 2 m), a frame displaced 1 m laterally is rejected; 3 consecutive displaced frames re-initialise the estimate to the latest one | exact | definition |
| W15 | Covariance: Σ_m from the formula above equals a finite-difference Jacobian of the back-projection, times σ_d² | 1e-6 relative | exact calculus |
| W16 | Feasibility: a single re-plan from rest whose acceleration bound is binding has max abs(ö) ≤ a_max over its duration (sampled every 1 ms) | ≤ 5 m/s² + 1e-6 | definition of T_a |
| W17 | Commit and rate limit: an update with < 0.3 s to the deadline, or < 0.1 s after the last re-plan, or a change ≤ 1 cm, returns False; the first update always re-plans | exact | definition |
| W18 | Stability: every E2 level, 20 seeds, geometric controller: the reference offset stays within the clamp, and the reference acceleration offset stays within 3·a_max | as stated | v1 reached 15 m; with feasibility, commit and clamp it must stay bounded |

Clarifications for 9.10 (from the test-writer; no tolerance changed):
- `StereoSensor.step` takes each frame from `self.measure(rel)`, so tests may substitute it. The frame covariance is
  computed from the measured frame's pixels, recovered as u = f·ŷ/x̂, v = f·ẑ/x̂, d = f·b/x̂.
  `frame_covariance(u, v, d, sigma_d)` is public. `StereoSensor.P` is the filter covariance (None before the first
  accepted frame).
- Once the current deadline has passed the plan is committed: no further re-plans. This supersedes 9.9's "an estimate
  arriving after t_d still re-plans".
- W14: the 3rd consecutive rejected frame is the one the filter re-initialises from. It is counted in `n_rejected`,
  and the re-initialised estimate equals that frame to 1e-12 m. "Displaced laterally" means along world +y.
- The 1 cm rule compares the raw 3D estimate with the one used by the latest re-plan, before clamping. Δo in T_a is
  the clamped target minus the current offset (2D norm). In W16, abs(ö) means the norm of (ö_y, ö_z).
- The range gate applies to every sensor; with σ_d = 0 it never triggers. The first update re-plans even with zero
  change.
- W18 uses the 2 ms second difference of the logged offset as the reference acceleration, with 1e-12 m round-off on
  the clamp bound.

## 10. Stage 6: a faster, harder course (approved by the student 2026-12-08; PPO option B)

The stage 1 course has one wall, flown at about 1.4 m/s, so a 1–2 m view is enough and weather never decides the
outcome (stage 5). Stage 6 adds a course where speed, preview and weather should matter. It reuses stage 5's
sensor, filter and planner unchanged (SPEC 9.10). Approved as drafted; the oracles in 10.5 are now fixed.

### 10.1 Course B: three hidden openings at speed (`drone.trajectory.course_b_mission(V)`, scene `course_b`)

- **Walls:** three walls, each like the stage 1 wall (0.12 m thick, 2.8 m wide, 2.4 m tall, 0.8 m square opening), at
  x = 4, 8 and 12 m. Geoms are named `wall{i}_bottom`, `wall{i}_top`, `wall{i}_left`, `wall{i}_right` for i = 1, 2, 3.
- **Hidden openings:** each run draws all three opening centres independently from its seed, with the same ranges as
  9.1 (y ±0.5 m, z = 1.2 ± 0.2 m). Consecutive openings can therefore be up to 1 m apart sideways, only 4 m apart along
  x.
- **Base reference:**
  1. Take off and hold at (0, 0, 1.2), as stage 1's first phases, shortened: 1 s hold at 0.3 m, 2 s climb, 1 s hold.
  2. Fly along x from 0 to 15 m at cruise speed V. The speed ramps up over the first 2 s and down over the last 2 s
     with smooth (minimum-jerk) velocity ramps. Between the ramps the speed is exactly V, and every wall lies inside
     the cruise section.
  3. Hold 2 s at (15, 0, 1.2).
- **Cruise speeds:** V ∈ {1.5, 2.5, 3.5, 4.5} m/s. The top end matches Loquercio et al.'s 3–5 m/s narrow-gap
  flights. At 4.5 m/s the walls are 0.9 s apart.
- **Scene:** an `assets/scene_course_b.xml` with the three walls and a side camera for video.

### 10.2 Perception and planning across several walls (`place_openings`, sensor and planner generalised)

- `place_openings(model, openings)` moves each wall's boxes as in 9.1 and refits the world BVH once.
- **Sensor:** the sensor tracks each opening separately (one information filter per wall). A frame is taken of
  every opening in range (0 < dx ≤ D), with the same noise, dropout and latency per frame as 9.2. Dropout is drawn
  per opening per frame.
- **Planner:** the planner aims only at the **next** wall ahead of the nominal reference. When the nominal x passes a
  wall's x + 0.35 m, it switches to the next wall. On a switch it re-plans immediately to that wall's estimate, if
  one exists, otherwise to the nominal centre (0, 1.2). The commit rule restarts for the new wall. All other 9.10
  rules are unchanged (a_max = 5 m/s², 1 cm / 0.1 s thresholds, 0.3 s commit, clamp).
- The miss metrics are reported per wall: `miss_y_i`, `miss_z_i`.

### 10.3 Controllers: unchanged, with one decision for the student

The geometric, LQR and MPPI controllers keep their stage 1–2 gains, with no retuning for speed. MPPI's 1 s horizon
covers 1.5–4.5 m at these speeds. **The PPO policies were trained only on missions up to 2.5 m/s**, so V = 3.5 and
4.5 are outside their training. Option A: no retraining, with the gap disclosed. Option B: retrain all three PPO
policies on random missions up to 5 m/s, with the same reward (v2), iteration rule and settings, which takes about
3 hours. *(Student decision.)*

### 10.4 Experiments (20 seeded runs per level, all six controllers, nominal drone)

- **E3, speed:** clear weather, V ∈ {1.5, 2.5, 3.5, 4.5} m/s.
- **E4, weather at speed:** the six weather levels of 9.3 at V = 3.5 m/s, fixed now, before any results.
- **E5, preview at speed:** a perfect sensor, D ∈ {1, 2, 3, 4, 6, 8} m, at V = 3.5 m/s.
- **Success:** the existing rule over the whole run (no wall or ground contact after take-off, error < 1 m against the
  given reference, tilt < 90°). The plots also show **how many walls were passed** (0–3), so partial progress is
  visible.
- **Outputs:** results go in `results/course_b_{speed,weather,preview}.json`, with plots, a summary
  `results/course_b.md`, and a `RESULTS.md` section. `run_course_b.py` has the same command-line options as
  `run_preview.py`.
- **"Needed preview" in E5** uses the stage 5 rule (≥ 50% at every longer distance), fixed now, before results. The
  "every run succeeds from" distance and the full success counts are reported alongside it.

### 10.5 Oracles and tolerances (to be fixed on approval, before any code)

| ID | Check | Tolerance | Why |
|----|-------|-----------|-----|
| C1 | `place_openings` on course B: every wall's faces at y_i ± 0.4 and z_i ± 0.4, x positions 4, 8, 12, BVH refit (a drone pose overlapping each moved box is in contact) | 1e-12 m / exact | exact geometry; F11 |
| C2 | Base reference: speed equals V at every sample between the ramps; total x distance 15 m; speed and acceleration continuous; peak ramp acceleration as designed | 1e-9 | exact construction |
| C3 | Blind (perfect(0)) with all openings at (0, 1.2): the reference equals `course_b_mission(V)` at every step | exact | nothing seen, nothing changes |
| C4 | Sensor and planner across walls: with a perfect sensor and D = 6, the first target is wall 1's centre; after the nominal x passes 4.35 m the target is wall 2's centre; a frame of wall 3 taken while wall 2 is targeted does not change the plan | 1e-12 / exact | definition (10.2) |
| C5 | Feasibility at low speed: perfect(16), V = 1.5, geometric and LQR succeed on 20/20 seeds | 20/20 | the task must be easy when slow and fully seen, or the course measures the planner, not the controllers |
| C6 | Same seed gives an identical run; different seeds give different openings | exact / not equal | seeded |
| C7 | Stability: E4, geometric, every level, 20 seeds: the reference offset stays within the clamp, and the second-difference acceleration offset stays within 3·a_max | as stated | as W18 |
| C8 | Sanity: for each controller, E3 success at V = 1.5 ≥ success at V = 4.5 | ≥ | faster must not be easier on average; a violation is investigated, not hidden |

### 10.6 Fast PPO policies (student decision: option B, retrain up to 5 m/s)

- **New models, old ones kept:** `models/ppo_one_drone_fast.zip`, `ppo_many_drones_fast.zip` and
  `ppo_memory_fast.zip`. Course B uses these for the three PPO entries. Stages 1–5 keep their models, so their results
  stand.
- **Training missions:** `DroneTrackEnv(max_speed=5.0)` (default 2.5, so nothing changes for the old policies).
  - Targets are drawn from x ∈ [−1, 8] (default [−1, 5]).
  - Each move lasts U(1.0, 4.0) s (default U(1.5, 4.0)).
  - A move is stretched only if its minimum-jerk peak speed would exceed max_speed.
  - Everything else is as SPEC 7.1, 7.6 and 8.4: the same reward (heading term included) and the same faults for
    many drones and memory.
- **Settings:** the same as each shipped version.
  - one drone: 4M steps, 8 environments, 128×128;
  - many drones: attempt-4 settings (w_ψ = 1.0, lr 3e-4, 8M steps, 5 environments, 256×256);
  - memory: lr 1e-4, batch 4096, 5 epochs, 8M steps, 5 environments, 256×256.
- **Acceptance (fixed now; course B stays held out):** all four must hold.
  1. On 10 fast evaluation missions (`max_speed=5`, seeds 1000–1009, nominal): at least 8/10 succeed, mean abs yaw
     under 10°.
  2. On the original 10 evaluation missions (max_speed 2.5): RMS no worse than the current model's + 1 cm (one drone
     7.0, many drones 8.7, memory 9.0 cm), mean abs yaw under 10°.
  3. The stage 1 course: P8 (one drone) or X9 (many, memory), plus P10, pass.
  4. If a policy fails, training length or settings may change and it is retrained. Every attempt goes in DEV_LOG.

### 10.7 Interfaces (before code, for the test-writer; no behaviour or tolerance change)

- `drone.trajectory.course_b_mission(V)`: a `Mission`-like object with `sample(t)`, `phase(t)`, `total_time`,
  `wall_x = (4.0, 8.0, 12.0)` and `V`. Phases: `start`, `up`, `settle`, `ramp_up`, `cruise`, `ramp_down`, `hold`.
  - The ramp-up starts at x = 0 at t = 4 s. Its velocity is V·s(τ) with τ = (t − 4)/T_r, where s is the
    minimum-jerk blend 10τ³ − 15τ⁴ + 6τ⁵, so it covers V·T_r/2.
  - The cruise length is 15 − V·T_r. The ramp-down mirrors the ramp-up.
  - Ramp duration T_r = min(2, 4/V) s. A ramp therefore covers V·T_r/2 ≤ 2 m, and every wall lies in the cruise
    section. 10.1's "over the first 2 s" means at most 2 s.
- `build_model("course_b")` loads `assets/scene_course_b.xml`.
- `drone.perception.Opening(y, z, x=3.6)`: x is added with a default, so stage 5 code is unchanged.
  `sample_openings(seed, walls=(4.0, 8.0, 12.0))` → a tuple of `Opening`, drawn with `np.random.default_rng(seed)` as
  y₁, z₁, y₂, z₂, y₃, z₃ (same ranges as 9.1).
- `place_openings(model, openings)` edits the geoms `wall{i}_*` (i = 1, 2, 3) and refits the BVH.
- `MultiStereoSensor(spec, openings, seed=0, dt=0.002)` holds one `StereoSensor` per opening, seeded with
  `np.random.default_rng([seed, i])`.
  - `.step(k, p)` returns the list of wall indices (0-based) whose estimate changed this step.
  - `.estimates` is a list of (3,) arrays or None; `.sensors` is the per-wall `StereoSensor` list.
- `MultiWallReplanner(base)`: it has `sample(t)`, `phase(t)` and `total_time`.
  - `.active_wall(t)` is the index of the first wall with nominal x(t) < wall_x + 0.35, or None after the last wall.
  - `.tick(t, estimates)` is called every step. On a change of active wall it re-plans immediately (as a first
    sighting) to that wall's estimate, or to (wall_x, 0, 1.2) if there is none.
  - `.update(t, i, estimate)` re-plans only if i is the active wall (9.10 rules) and returns True if it re-planned.
  - `.replan_times`, `.deadline` and `.target` are as in 9.8.
- `drone.sim.run(..., perception=(spec, openings))` with a tuple of openings (course B) uses `place_openings`,
  `MultiStereoSensor` and `MultiWallReplanner`. Each step it calls `tick`, then `update` for each changed wall. A
  single `Opening` keeps the stage 5 path.
- `drone.sim.metrics(log, openings)` with a tuple adds:
  - `miss_y_i` and `miss_z_i` (i = 1, 2, 3), as in 9.8;
  - `walls_passed`: the number of walls whose x the drone crossed before its first wall contact (all crossed walls
    if there is no contact).
- `drone.sweep.run_course_b_sweep(make_controller, cases, n_runs, processes=1)`. `cases` is a dict from label to
  (V, SensorSpec). Run i uses `sample_openings(i)` and seed i. Rows have `label`, `V`, `seed`, `openings`
  (a list of (y, z)) and the metrics.
- `run_course_b.py`: `--experiment {speed,weather,preview,all} --controllers … --runs 20 --processes 9
  --plot-only`. The PPO entries use the `_fast` models (10.6).

### 10.8 Clarifications (from the course B test-writer; no tolerance changed)

- The replanner starts with wall 0 active. The first `tick` is not a change of wall and does not re-plan. Each wall's
  first real sighting always re-plans, even after a switch already re-planned towards that wall's nominal centre.
- `place_openings`, `MultiStereoSensor`, `MultiWallReplanner` and `sample_openings` live in `drone.perception`.
  `openings[i]` belongs to wall i+1, and its `x` is that wall's x (`sample_openings` returns x = 4, 8, 12).
- `set_state(p)` places the centre of mass. The 2 s climb is a `MinJerk` from 0.3 to 1.2 m. "Speed" means |v|, with
  v = (V, 0, 0) in the cruise.
- `results/course_b_speed.json` holds all six controllers with 20 rows per speed.
- `MultiStereoSensor.step` returns 0-based wall indices in ascending order.

### 10.9 Baseline sweeps at 1.5 m/s (student request, 2026-12-10: "sweep the rest, so that we can make the tables the same")

E4 and E5 ran at 3.5 m/s, where five of the six controllers already lose runs in clear weather, so they cannot give a
"100% success up to" level for those controllers. To match the fault table (each fault swept alone from a baseline
where every controller is perfect), weather and sight are also swept at **V = 1.5 m/s**, the speed at which every
controller scored 20/20 in clear weather (E3). Fixed before any results:

- **E4b, weather at 1.5 m/s:** the six levels of 9.3, ordered by severity for the table: clear, fog, rain,
  dense_fog, night_lit, smoke (by sight range 8, 6, 6, 4, 3, 2.5 m; rain after fog for its dropout and latency).
- **E5b, sight at 1.5 m/s:** perfect(D) for D ∈ {0.5, 1, 2, 3, 4, 6, 8} m.
- 20 seeded runs per level, all six controllers (PPO = the fast policies), same seeds and openings as E3–E5.
- **Table rule (as for faults):** "100% success up to" = the last level at which all 20 runs succeeded, at that level
  and every milder one; speed from E3, weather from E4b, sight from E5b. The E4/E5 runs at 3.5 m/s are kept.
- Outputs: `results/course_b_weather_slow.json`, `results/course_b_preview_slow.json`, their plots, and
  `results/course_b.md`.
