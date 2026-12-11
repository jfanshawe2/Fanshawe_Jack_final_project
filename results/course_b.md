Course B (SPEC 10): three hidden openings at x = 4, 8, 12 m. Cells: successes / runs (mean walls passed). Higher is better. PPO entries are the fast policies (SPEC 10.6).

*Walls passed (SPEC 10.7) counts walls whose x the centre of mass crossed before the first wall contact, so a wall clipped by an arm just after the centre crossed still counts (53 failed runs report 3).

Preview beyond 4 m adds nothing here by construction: wall 1 is in range from the start and the planner only targets the next wall, which is always within 4 m. So E5 saturates at D = 4 m, and in E4 the levels with D >= 4 m (clear, rain, fog, dense fog) differ only in noise and dropout, not range.

### speed (cruise speed V [m/s] (clear weather))

| controller | 1.5 | 2.5 | 3.5 | 4.5 |
|---|---|---|---|---|
| geometric | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) |
| lqr | 20/20 (3.0) | 20/20 (3.0) | 14/20 (2.6) | 16/20 (2.9) |
| mppi | 20/20 (3.0) | 20/20 (3.0) | 9/20 (2.1) | 1/20 (1.4) |
| ppo_many | 20/20 (3.0) | 13/20 (2.5) | 9/20 (2.3) | 0/20 (1.1) |
| ppo | 20/20 (3.0) | 18/20 (2.9) | 11/20 (2.5) | 15/20 (2.8) |
| ppo_memory | 20/20 (3.0) | 17/20 (2.9) | 13/20 (2.9) | 0/20 (0.0) |

### weather (weather level (V = 3.5 m/s))

| controller | clear | rain | fog | dense_fog | smoke | night_lit |
|---|---|---|---|---|---|---|
| geometric | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 11/20 (1.9) | 12/20 (1.9) |
| lqr | 14/20 (2.6) | 17/20 (2.9) | 16/20 (2.9) | 18/20 (3.0) | 7/20 (1.8) | 10/20 (1.7) |
| mppi | 9/20 (2.1) | 9/20 (2.1) | 9/20 (2.1) | 9/20 (2.1) | 0/20 (0.1) | 0/20 (0.3) |
| ppo_many | 9/20 (2.3) | 9/20 (2.3) | 10/20 (2.4) | 10/20 (2.4) | 0/20 (0.8) | 7/20 (1.9) |
| ppo | 11/20 (2.5) | 12/20 (2.6) | 12/20 (2.6) | 12/20 (2.8) | 2/20 (1.1) | 11/20 (2.2) |
| ppo_memory | 13/20 (2.9) | 14/20 (2.6) | 15/20 (2.8) | 13/20 (2.6) | 1/20 (0.7) | 3/20 (1.1) |

### preview (preview distance D [m] (perfect sensor, V = 3.5 m/s))

| controller | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| geometric | 0/20 (0.3) | 6/20 (1.6) | 12/20 (1.9) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) |
| lqr | 0/20 (0.4) | 5/20 (1.8) | 7/20 (1.4) | 14/20 (2.6) | 14/20 (2.6) | 14/20 (2.6) |
| mppi | 0/20 (0.1) | 0/20 (0.1) | 0/20 (0.5) | 9/20 (2.1) | 9/20 (2.1) | 9/20 (2.1) |
| ppo_many | 0/20 (0.2) | 0/20 (0.6) | 3/20 (1.4) | 9/20 (2.3) | 9/20 (2.3) | 9/20 (2.3) |
| ppo | 0/20 (0.2) | 0/20 (0.6) | 4/20 (1.4) | 11/20 (2.5) | 11/20 (2.5) | 11/20 (2.5) |
| ppo_memory | 0/20 (0.2) | 1/20 (0.7) | 3/20 (1.1) | 13/20 (2.8) | 13/20 (2.8) | 13/20 (2.8) |

Needed preview (shortest D from which success stays >= 50% at every longer D; rule fixed before results, SPEC 10.4):

- geometric: 3 m (0.86 s)
- lqr: 4 m (1.14 s)
- mppi: never
- ppo_many: never
- ppo: 4 m (1.14 s)
- ppo_memory: 4 m (1.14 s)

### weather_slow (weather level (V = 1.5 m/s))

| controller | clear | fog | rain | dense_fog | night_lit | smoke |
|---|---|---|---|---|---|---|
| geometric | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) |
| lqr | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) |
| mppi | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) |
| ppo | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) |
| ppo_many | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 18/20 (2.9) |
| ppo_memory | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) |

### preview_slow (preview distance D [m] (perfect sensor, V = 1.5 m/s))

| controller | 0.5 | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|---|
| geometric | 0/20 (0.3) | 3/20 (1.4) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) |
| lqr | 0/20 (0.4) | 9/20 (2.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) |
| mppi | 0/20 (0.2) | 0/20 (0.2) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) |
| ppo | 0/20 (0.2) | 1/20 (0.7) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) |
| ppo_many | 0/20 (0.2) | 0/20 (0.7) | 12/20 (2.2) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) |
| ppo_memory | 0/20 (0.3) | 0/20 (0.8) | 17/20 (2.9) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) | 20/20 (3.0) |

Needed preview (shortest D from which success stays >= 50% at every longer D; rule fixed before results, SPEC 10.4):

- geometric: 2 m (1.33 s)
- lqr: 2 m (1.33 s)
- mppi: 2 m (1.33 s)
- ppo: 2 m (1.33 s)
- ppo_many: 2 m (1.33 s)
- ppo_memory: 2 m (1.33 s)

### 100% success up to (SPEC 10.9: last level with all runs succeeding, at it and every milder one)

| condition | geometric | lqr | mppi | ppo_many | ppo | ppo_memory |
|---|---|---|---|---|---|---|
| speed | 4.5 m/s | 2.5 m/s | 2.5 m/s | 1.5 m/s | 1.5 m/s | 1.5 m/s |
| weather_slow | smoke | smoke | smoke | night lit | smoke | smoke |
| preview_slow | 2 m | 2 m | 2 m | 3 m | 2 m | 3 m |