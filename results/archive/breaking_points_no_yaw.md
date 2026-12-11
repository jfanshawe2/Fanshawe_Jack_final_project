Breaking point = first level with success rate below 50%. Higher is better.

| fault | geometric | lqr | mppi | ppo | ppo_many | ppo_memory |
|---|---|---|---|---|---|---|
| payload | 0.2 | 0.2 | 0.2 | 0.75 | 0.75 | 0.75 |
| motor_loss | 0.5 | 0.5 | 0.3 | never (> 0.6) | 0.2 | 0.5 |
| motor_lag | 0.08 | 0.08 | 0.16 | 0.06 | 0.16 | 0.16 |
| sensor_delay | 0.06 | 0.04 | 0.12 | 0.06 | 0.06 | 0.08 |
| wind | 6 | 6 | 4 | 3 | 6 | 6 |

Caveats (stage 4 review, DEV_LOG):
- PPO's action caps thrust at 1.6 m g, so its payload breaking point (needs 1.75 m g at 0.75) is action-limited, not learned.
- The PPO reward has no heading term: the policies fly the opening yawed ~40 deg, which halves their lateral clearance (about 9 cm to about 4.4 cm). Wind, motor-loss and motor-lag breaking points for PPO partly reflect this.
- Apart from wind (gusts) and MPPI (sampling), the 10 runs per level differ only by a +-5 cm start offset that decays before the wall, so they are near-replicates.
