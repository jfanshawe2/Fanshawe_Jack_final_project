Breaking point = first level with success rate below 50%. Higher is better.

| fault | geometric | lqr | mppi | ppo | ppo_many | ppo_memory |
|---|---|---|---|---|---|---|
| payload | 0.2 | 0.2 | 0.2 | 0.75 | 0.75 | 0.75 |
| motor_loss | 0.5 | 0.5 | 0.3 | never (> 0.6) | 0.4 | never (> 0.6) |
| motor_lag | 0.08 | 0.08 | 0.16 | 0.06 | 0.12 | 0.16 |
| sensor_delay | 0.06 | 0.04 | 0.12 | 0.06 | 0.06 | 0.08 |
| wind | 6 | 6 | 4 | 6 | 4 | 6 |

Caveats (stage 4 review, DEV_LOG):
- PPO's action caps thrust at 1.6 m g, so its payload breaking point (needs 1.75 m g at 0.75) is action-limited, not learned.
- PPO reward v2 (SPEC 7.6) penalises heading error (w_psi = 0.5; 1.0 for many drones, attempt 4, DEV_LOG F10). The v1 policies flew the opening yawed ~40 deg; their results are in archive/breaking_points_no_yaw.md.
- The many-drones policy took four attempts (DEV_LOG F9, F10); attempts 3 and 4 were informed by a course result (attempt 2's wind sweep). Each was judged only on random missions before the course.
- Apart from wind (gusts) and MPPI (sampling), the 10 runs per level differ only by a +-5 cm start offset that decays before the wall, so they are near-replicates.
