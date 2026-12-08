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

### Notes

- Writing an mp4 straight into the OneDrive folder truncated it to 48 bytes on the second run. `run_course.py` now
  encodes to a local temp file and copies it in.
