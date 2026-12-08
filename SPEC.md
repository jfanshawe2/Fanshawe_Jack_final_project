# SPEC: When the Drone Is Wrong (stage 1: classical controllers)

Stage 1 builds the simulation, the test course and the two classical controllers (geometric and LQR).
MPPI, PPO and the general AI models come later. The tolerances below are fixed before any results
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
- O3 revised (student-approved, 2026-12-07): the vacuum oracle is checked with the air off; the air stays on in
  every other run (MuJoCo's wind needs it). The tolerance is unchanged. See DEV_LOG F1.
- LQR gets the same reference acceleration as the geometric controller (student: "whatever is best"), to keep the
  proposal's "same information" rule: `LQRController(params, Q=None, R=None, feedforward=True)`. With feedforward
  the reference state includes the tilt the path needs (pitch = a_x/g, roll = −a_y/g) and δf gets m·a_z.
