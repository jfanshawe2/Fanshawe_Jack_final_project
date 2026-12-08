# Results: when the drone is wrong

Six controllers fly the same course: take off, climb to 1.5 m, drop to 1.2 m, fly through the 0.8 m opening in the
wall at x = 3.6 m, then hover beyond it. Then we make the real drone differ from the one each controller believes in,
and turn each fault up until the controller fails.

- **Breaking point** = the first fault level where fewer than half of the 10 seeded runs succeed. **Higher is better.**
- **Success** = no crash, no wall contact, and the drone stays within 1 m of the path.
- Every controller keeps the nominal model; only the simulated drone changes (SPEC 8.1).
- Results as of commit `7a2a580` (stage 4b). Raw data: `results/faults.json`. Plots: `results/fault_*.png`.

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

The old version is kept in `results/breaking_points_no_yaw.md` and `models/no_yaw/`.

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
