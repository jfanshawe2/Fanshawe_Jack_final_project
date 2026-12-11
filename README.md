# When the Drone Is Wrong

MECE 4990 final project. Four ways of controlling a simulated Skydio X2 drone in MuJoCo (LQR, the geometric
controller, MPPI and PPO in three versions) are compared on two questions:

- **Course A, is the drone wrong?** One wall at about 1.4 m/s, with five faults the controllers are not told about:
  extra payload, lost motor thrust, motor lag, sensor delay and gusting wind.
- **Course B, is the job hard?** Three walls with randomly placed openings at 1.5-4.5 m/s, on the normal drone.

Both courses also test how far ahead the drone must see, with a simulated stereo camera and weather from clear to
smoke. The report is `docs/report.pdf`, the slides `docs/When_the_Drone_Is_Wrong_Final.pptx`, and every result
with its caveats is in `RESULTS.md`.

## Setup

The virtual environment lives outside OneDrive (OneDrive evicts files and makes every import slow):

```
uv venv --python 3.12 ~/.venvs/fanshawe_final && source ~/.venvs/fanshawe_final/bin/activate
uv pip install -r requirements.txt
pytest -q                       # 173 oracle tests, about 7 minutes
```

## Reproducing the report

The trained PPO policies are in `models/`, so nothing needs retraining. Each script writes into `results/`.

| Report item | Command | Output |
|---|---|---|
| Table 1, course A faults | `python run_faults.py` | `results/faults.json`, `fault_*.png`, `breaking_points.md` |
| Figure 2, course A sight distance (and weather) | `python run_preview.py` | `results/preview.png`, `preview_weather.md` |
| Table 2, course B speed, weather and sight | `python run_course_b.py` | `results/course_b_*.json`, `course_b.md` |
| Figure 1, the two courses | `docs/deck_build/render_b.py` (course B) | `results/course_b_render.png` |
| Course A flights and videos | `python run_course.py --video` | `results/course_*.png`, `*.mp4` |

To retrain a policy: `python train_ppo.py --help` (settings per policy in `SPEC.md` 7.6, 8.4 and 10.6).

## Layout

```
drone/                     the simulator and controllers (pure Python package)
  model.py, state.py       load the Skydio X2 model; read and set the drone's state
  mixer.py                 rotor thrusts <-> total thrust and body moment
  trajectory.py            minimum-jerk paths, course A and course B
  sim.py                   fly a controller through a mission, log and score it
  controllers/             geometric.py, lqr.py, mppi.py, ppo.py
  mppi_core.py             the generic MPPI update
  rl_env.py                Gymnasium environment for training PPO (random missions, never the courses)
  faults.py                the five faults (only the simulated drone changes)
  perception.py            hidden openings, stereo camera and filter, shared re-planner
  sweep.py                 seeded sweeps used by the run_* scripts
run_course.py              course A, all controllers, plots and videos
run_faults.py              course A fault sweeps
run_preview.py             course A sight distance and weather
run_course_b.py            course B speed, weather and sight
train_ppo.py, eval_ppo.py  train and judge the PPO policies
tests/                     oracle tests, written from SPEC.md by a separate agent; test_regression.py has one per bug
assets/                    Skydio X2 model (MuJoCo Menagerie, Apache-2.0) and the scenes
models/                    the six PPO policies used in the results; archive/ holds superseded and rejected ones
results/                   current results; archive/ holds superseded runs kept for the record
docs/                      report, final slides, weather research, deck build scripts, proposal/
SPEC.md                    what was built, with every oracle and tolerance fixed before the results
DEV_LOG.md                 every failure (symptom, hypotheses, root cause, fix) and decision, stage by stage
RESULTS.md                 all results with their caveats
CLAUDE.md                  the agent workflow rules used to build it
```
