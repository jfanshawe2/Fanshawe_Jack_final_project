# Results: when the drone is wrong

Six controllers fly the same course: take off, climb to 1.5 m, drop to 1.2 m, fly through the 0.8 m opening in the
wall at x = 3.6 m, then hover beyond it. Then we make the real drone differ from the one each controller believes in,
and turn each fault up until the controller fails.

- **Breaking point** = the first fault level where fewer than half of the 10 seeded runs succeed. **Higher is better.**
- **Success** = no crash, no wall contact, and the drone stays within 1 m of the path.
- Every controller keeps the nominal model; only the simulated drone changes (SPEC 8.1).
- Fault results as of commit `7a2a580` (stage 4b); stage 5 section below. Raw data: `results/faults.json`. Plots: `results/fault_*.png`.

## Breaking points (current)

| Fault | Geometric | LQR | MPPI | PPO one drone | PPO many drones | PPO memory |
|---|---|---|---|---|---|---|
| Extra payload (fraction of mass) | 0.2 | 0.2 | 0.2 | 0.75 | 0.75 | 0.75 |
| Motor 1 thrust lost (fraction) | 0.5 | 0.5 | 0.3 | never (> 0.6) | 0.4 | never (> 0.6) |
| Motor lag (time constant) | 0.08 s | 0.08 s | 0.16 s | 0.06 s | 0.12 s | 0.16 s |
| Sensor delay | 0.06 s | 0.04 s | 0.12 s | 0.06 s | 0.06 s | 0.08 s |
| Crosswind (mean, with gusts) | 6 m/s | 6 m/s | 4 m/s | 6 m/s | 4 m/s | 6 m/s |

Levels tested:

- **Payload:** 0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0
- **Motor loss:** 0 to 0.6 in steps of 0.1
- **Lag:** 0, 0.02, 0.04, 0.06, 0.08, 0.12, 0.16 s
- **Delay:** 0, 0.01, 0.02, 0.04, 0.06, 0.08, 0.12 s
- **Wind:** 0, 1, 2, 3, 4, 6, 8 m/s

## What it says

- **PPO with memory is the most robust controller overall.** It is never the worst on any fault. It ties for best on
  motor loss, motor lag and wind, and is second only to MPPI on sensor delay. The 0.5 s of history lets it work out
  which fault it is in.
- **MPPI handles timing faults best** (lag 0.16 s, delay 0.12 s): it plans a second ahead with smooth plans. It is
  the weakest on motor loss and wind.
- **Geometric and LQR behave almost identically** (they were tuned to the same bandwidth). Without integral action
  they sag under payload and clip the bottom of the opening at only 20% extra mass.
- **Training on many faulty drones without memory is not a free win.** The many-drones policy is better than the
  one-drone policy on motor lag but worse on motor loss and wind. Holding its heading cost it path accuracy, because it cannot tell
  which fault it is in (DEV_LOG F10).

## The heading fix (stage 4b): PPO before → after

The first PPO reward had no heading term, so every policy flew the opening turned about 40°, which halved its side
clearance. Adding a heading penalty and retraining changed the results:

| Fault | PPO one drone | PPO many drones | PPO memory |
|---|---|---|---|
| Payload | 0.75 → 0.75 | 0.75 → 0.75 | 0.75 → 0.75 |
| Motor loss | never → never | 0.2 → **0.4** | 0.5 → **never** |
| Motor lag | 0.06 → 0.06 s | 0.16 → 0.12 s | 0.16 → 0.16 s |
| Sensor delay | 0.06 → 0.06 s | 0.06 → 0.06 s | 0.08 → 0.08 s |
| Wind | 3 → **6 m/s** | 6 → 4 m/s | 6 → 6 m/s |
| Mean heading error, random missions | 37° → 6.5° | 40° → 7.6° | 93° → 1.8° |

The old version is kept in `results/archive/breaking_points_no_yaw.md` and `models/archive/no_yaw/`.

## Caveats (read before quoting a number)

- **PPO's payload result is an action limit.** Its thrust is capped at 1.6·m·g, and hovering at 75% payload needs
  1.75·m·g. So the 0.75 breaking point reflects the cap, not what the policy learned.
- **Near-replicate runs (open).** Apart from wind gusts and MPPI's sampling, the 10 runs per level differ only by a
  start offset of up to 5 cm that dies out before the wall. Success rates are mostly exactly 0 or 1, so the Wilson
  bands overstate the evidence.
- **Many drones took four training attempts** (DEV_LOG F9, F10). It uses twice the heading weight of the other two
  PPOs (1.0 against 0.5), and its later attempts were prompted by a course result. Each attempt was judged on random
  missions before it flew the course.
- **The breaking-point rule hides partial results.** For example, many-drones PPO succeeds 9/10 at 3 m/s wind and
  2/10 at 4 m/s. See the success curves in `results/fault_*.png`.
- **One fault at a time**, wind from +y only.

## How far ahead it must see, and weather (stage 5)

Each run hides the opening somewhere new (up to ±0.5 m sideways, ±0.2 m in height). The drone only learns where it
is once a simulated stereo camera (RealSense-like) sees it, within a sight distance D. A shared re-planner then bends
every controller's path towards the estimate. Swerves are limited to 5 m/s² of sideways acceleration. 20 runs per
level. Full tables: `results/preview_weather.md`; plots: `results/preview.png` and `results/weather.png`.

### E1: sight distance with a perfect sensor (lower is better)

| Controller | Needed* | Warning at the wall | Every run succeeds from |
|---|---|---|---|
| LQR | 1 m | 0.72 s | 1.5 m |
| Geometric | 1.5 m | 1.09 s | 1.5 m |
| PPO one drone | 1.5 m (exactly 10/20) | 1.09 s | 2 m |
| MPPI | 2 m | 1.45 s | 2 m |
| PPO many drones | 2 m | 1.45 s | 3 m |
| PPO memory | 2 m | 1.45 s | 3 m |

\*Shortest distance from which at least half the runs succeed at every longer distance. I chose this rule after
seeing the results (like the stage 4 breaking point), so read it alongside the full success counts in
`results/preview_weather.md`.

- **Below about 1 m the planner, not the controller, sets the limit.** With the 5 m/s² swerve limit, the reference
  path itself misses the opening on 3 of 20 seeds at 0.75 m. At 1 m it never does. So E1 depends on that limit;
  under the first planner version, LQR needed 1.5 m.
- **LQR beats geometric here, despite matched bandwidth.** In late, hard swerves the rotors hit their limits, and
  the geometric controller lets the heading drift (up to 107° on one seed) while LQR holds it within about 2°. The
  mixer clips each rotor with no axis priority. Many of LQR's 1 m successes are marginal (8 of 16 miss by more than
  6 cm on one axis).
- **MPPI's look-ahead does not help.** The re-planned path only exists after the sighting, so planning ahead adds
  nothing. MPPI also tilts less (5–8° against geometric's 19–28°) and lags 16–27 cm sideways. This is a result of its
  tuning, not something inherent to MPPI.
- **Robustness to faults and agility trade off.** The two most fault-tolerant controllers (MPPI, PPO memory) need the
  most warning for a sudden swerve.

### E2: weather (camera noise, dropped frames, delay and range from `docs/weather_sensing_research.md`)

All six controllers succeed in all 20 runs at every level (clear, rain, fog, dense fog, smoke, night with onboard
light). This is consistent with E1: even smoke leaves 2.5 m of sight (about 1.8 s of warning), above every
controller's "needed" distance. Weather shows up in how far off-centre each controller passes sideways (about 9 cm
of clearance per side):

| Controller | Worst sideways miss, clear | Worst sideways miss, smoke |
|---|---|---|
| Geometric | 0.1 cm | 1.2 cm |
| LQR | 0.1 cm | 0.9 cm |
| PPO one drone | 1.0 cm | 2.7 cm |
| PPO many drones | 2.5 cm | 4.5 cm |
| MPPI | 2.4 cm | 5.8 cm |
| PPO memory | 0.8 cm | 5.8 cm |

Part of each miss is the controller's own bias, present in clear weather. Geometric isolates the estimator best:
0.1 cm in clear, 1.2 cm in smoke.

**Bottom line:** at these speeds, realistic weather does not remove enough sight to matter; sensor noise and each
controller's precision do. A faster course would be needed to make weather decisive.

**Simplifications (disclosed):**
- The camera looks straight ahead and ignores tilt and field of view.
- The sensor knows the drone's true position (perfect self-localisation).
- One shared planner for all controllers.

## Course B: faster and harder (stage 6)

Three walls at x = 4, 8 and 12 m, each with its own hidden opening (consecutive openings up to 1 m apart sideways),
flown at a constant cruise speed. The sensor and planner are as in stage 5, extended to several walls. 20 runs per
level; success = all three walls cleared. Full tables: `results/course_b.md`; plots: `results/course_b_*.png`.

| Controller | 1.5 m/s | 2.5 m/s | 3.5 m/s | 4.5 m/s | Smoke, 3.5 m/s | Night, 3.5 m/s | Sight needed, 3.5 m/s |
|---|---|---|---|---|---|---|---|
| Geometric | 20 | 20 | 20 | 20 | 11 | 12 | 3 m |
| LQR | 20 | 20 | 14 | 16 | 7 | 10 | 4 m |
| PPO one drone (fast) | 20 | 18 | 11 | 15 | 2 | 11 | 4 m |
| PPO memory (fast) | 20 | 17 | 13 | 0 | 1 | 3 | 4 m |
| MPPI | 20 | 20 | 9 | 1 | 0 | 0 | never |
| PPO many drones (fast) | 20 | 13 | 9 | 0 | 0 | 7 | never |

**What it shows:**

- **Speed matters.** Every controller succeeds at 1.5 m/s. By 3.5 m/s only geometric still clears all three walls
  every time. Failures cluster on the same hard layouts (seeds 0, 3, 7, 11, 13 and 18 fail for most controllers),
  where consecutive openings jump 0.7–0.8 m sideways.
- **Weather matters at speed.** Rain and fog barely change anything. Smoke (2.5 m of sight) and night (3 m) cut most
  controllers sharply, because their sight falls below the 3–4 m (about 1 s) needed at 3.5 m/s.
- **Geometric dominates, within scope.** Its feedforward is exact and nonlinear: at 4.5 m/s it reaches 53° of tilt
  with the motors far from saturation, and its worst miss is 9.4 cm sideways. This holds for the nominal drone with
  its true state known. Stage 4 showed it is less robust to model errors than PPO with memory.
- **Fault robustness costs agility.** The memory PPO, the most robust to faults, scores 0/20 at 4.5 m/s. Its thrust
  hits PPO's 1.6·m·g action cap on the hard start ramp (9.5 m/s² forward). It lags 0.3 m and drifts about 13 cm
  sideways into wall 1's side box. The one-drone PPO, with the same cap, gets through that ramp.
- **LQR sags at speed.** Its feedforward assumes small angles (no 1/cos thrust compensation), giving a mean height
  miss of −0.32 m at wall 1 at 4.5 m/s.
- **Non-monotone speed results** (LQR 14 → 16 and PPO one drone 11 → 15 from 3.5 to 4.5 m/s) are not significant on
  paired seeds (LQR: 3 seeds fail only at 3.5, 1 only at 4.5; McNemar p ≈ 0.6).

**Caveats:**

- **Sight saturates at 4 m by construction.** Wall 1 is in range from the start, and the planner only targets the
  next wall, which is always within 4 m. So seeing further than 4 m cannot help, and "sight needed" is capped at the
  wall spacing. Clear, rain, fog and dense fog (all ≥ 4 m) differ only in noise and dropout.
- **"Walls passed" in the plots is generous.** It counts walls whose x the centre crossed before the first contact,
  so a wall clipped by an arm just after the centre crossed still counts.
- **The fast PPO policies (up to 5 m/s) took four attempts each** (DEV_LOG stage 6). Only many drones met the pre-set
  acceptance rule. By the student's decision, one drone (attempt 2) and memory (attempt 3) ship as the best attempts
  by the pre-set random-mission numbers. They miss the old-mission precision bar by 0.56 cm and 0.02 mm (0.12 mm
  against the rounded 9.0 cm). Course B results never influenced the choice.
- **Many drones uses w_ψ = 1.0; the other two use 0.5.**
- **Planner detail:** after a switch to a wall that already had an estimate, the next frame is still treated as a
  first sighting. That is one extra forced re-plan per wall, harmless with a perfect sensor.

### Course B, 100% success up to (each condition pushed alone from 1.5 m/s, clear weather, full sight)

| Condition | Geometric | LQR | MPPI | PPO one drone | PPO many drones | PPO memory |
|---|---|---|---|---|---|---|
| Speed (clear weather) | 4.5 m/s | 2.5 m/s | 2.5 m/s | 1.5 m/s | 1.5 m/s | 1.5 m/s |
| Weather (at 1.5 m/s) | smoke | smoke | smoke | smoke | night | smoke |
| Sight, shortest (at 1.5 m/s) | 2 m | 2 m | 2 m | 2 m | 3 m | 3 m |

At 1.5 m/s weather barely matters (smoke is the worst level), and about 2 m of sight (1.3 s of warning) is enough
for most controllers. Speed separates them: only geometric stays perfect up to 4.5 m/s (SPEC 10.9, DEV_LOG 6b).
