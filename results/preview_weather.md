Preview (perfect sensor). 'Needed' = shortest distance from which success stays >= 50% at every
longer distance (rule chosen after the results, like the stage 4 breaking point); 'all runs' =
shortest distance from which every run succeeds. Lower is better.

| controller | needed [m] | [s] at the wall | all runs from [m] | successes per distance (0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8 m) |
|---|---|---|---|---|
| geometric | 1.5 | 1.09 | 1.5 | 4, 1, 1, 1, 3, 20, 20, 20, 20, 20, 20 |
| lqr | 1 | 0.72 | 1.5 | 4, 4, 7, 9, 16, 20, 20, 20, 20, 20, 20 |
| mppi | 2 | 1.45 | 2 | 2, 2, 2, 2, 3, 9, 20, 20, 20, 20, 20 |
| ppo | 1.5 | 1.09 | 2 | 3, 3, 4, 3, 4, 10, 20, 20, 20, 20, 20 |
| ppo_many | 2 | 1.45 | 3 | 3, 3, 4, 7, 8, 9, 15, 20, 20, 20, 20 |
| ppo_memory | 2 | 1.45 | 3 | 4, 4, 5, 5, 5, 9, 18, 20, 20, 20, 20 |

Weather: successes out of runs per level. Higher is better.

| controller | clear | rain | fog | dense_fog | smoke | night_lit |
|---|---|---|---|---|---|---|
| geometric | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| lqr | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| mppi | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| ppo | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| ppo_many | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| ppo_memory | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |

Weather: sideways miss |y - y_o| where it crosses the wall, mean / max over the runs [cm].
Sideways clearance is about 9 cm per side (rotor span 0.62 m in a 0.8 m opening); vertical
clearance is about 35 cm when level, so vertical misses matter far less. Lower is better.

| controller | clear | rain | fog | dense_fog | smoke | night_lit |
|---|---|---|---|---|---|---|
| geometric | 0.0 / 0.1 | 0.1 / 0.1 | 0.0 / 0.1 | 0.1 / 0.3 | 0.4 / 1.2 | 0.5 / 0.9 |
| lqr | 0.0 / 0.1 | 0.1 / 0.1 | 0.0 / 0.1 | 0.1 / 0.3 | 0.3 / 0.9 | 0.3 / 0.8 |
| mppi | 0.7 / 2.4 | 0.7 / 2.3 | 0.7 / 2.3 | 0.6 / 2.3 | 1.6 / 5.8 | 0.9 / 2.7 |
| ppo | 0.9 / 1.0 | 0.9 / 1.0 | 0.9 / 1.0 | 0.9 / 1.1 | 0.8 / 2.7 | 0.8 / 2.6 |
| ppo_many | 2.4 / 2.5 | 2.4 / 2.5 | 2.4 / 2.5 | 2.4 / 2.6 | 3.0 / 4.5 | 2.6 / 3.3 |
| ppo_memory | 0.7 / 0.8 | 0.7 / 0.8 | 0.7 / 0.8 | 0.7 / 0.8 | 1.9 / 5.8 | 1.9 / 4.2 |
