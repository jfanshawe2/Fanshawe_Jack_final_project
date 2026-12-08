# When the Drone Is Wrong

MECE 4990 final project: which drone controller still flies when the drone isn't what the controller thinks it is?
Proposal and slides are in `docs/`. The specification, with every oracle and tolerance, is `SPEC.md`.

**Done:** MuJoCo simulation of a Skydio X2 quadrotor, the test course, the two classical controllers (geometric and
LQR), MPPI, PPO in three versions (one drone, many drones, memory), and the fault sweeps with breaking points.
**Next:** the general AI models, and the second simulator.

## Setup

The virtual environment lives outside OneDrive (OneDrive evicts files and makes every import slow):

```
uv venv --python 3.12 ~/.venvs/fanshawe_final && source ~/.venvs/fanshawe_final/bin/activate
uv pip install -r requirements.txt
```

## Run

```
python run_course.py            # all controllers through the course: scores + plots in results/
python run_course.py --video    # also results/<controller>.mp4
python train_ppo.py             # train the PPO policy (~15 min, 8 parallel environments)
python eval_ppo.py models/ppo_one_drone.zip   # judge a policy on random missions only: success, heading, RMS (SPEC 7.6)
python run_faults.py            # make the drone wrong: every fault x controller -> results/fault_*.png, breaking_points.md
python run_preview.py           # how far ahead must it see? hidden opening, preview distance + weather -> results/preview*.png
python run_course_b.py          # course B: three hidden openings at 1.5-4.5 m/s; speed, weather, preview -> results/course_b*
pytest -q                       # the oracle tests
# results summary: RESULTS.md
```

## The course

Start hovering at 0.3 m, climb to 1.5 m, come down to 1.2 m, fly forward through the 0.8 m square opening in the
wall at x = 3.6 m, then hold a hover at x = 5 m (about 17 s).

## Layout

```
assets/            Skydio X2 model (MuJoCo Menagerie, Apache-2.0) and the empty / course scenes
drone/model.py     build the model, read mass, inertia, rotor geometry
drone/state.py     read / set the drone state (centre-of-mass position and velocity, attitude, body rate)
drone/mixer.py     rotor thrusts <-> total thrust and body moment
drone/trajectory.py  minimum-jerk moves and the standard course
drone/controllers/geometric.py  geometric controller (Lee et al., 2010)
drone/controllers/lqr.py        hover LQR
drone/controllers/mppi.py       MPPI: samples thrust/body-rate plans with its own model, plus a rate loop
drone/mppi_core.py              generic MPPI update (knows nothing about drones)
drone/rl_env.py                 Gymnasium environment for training PPO (random missions, never the course)
drone/controllers/ppo.py        PPO: trained policy flying thrust and body rates through the same rate loop
train_ppo.py                    train PPO (Stable-Baselines3) and plot its learning curve
eval_ppo.py                     judge a PPO policy on the 10 random evaluation missions (course held out)
models/                         trained policies (one drone, many drones, memory)
drone/faults.py                 the five faults (payload, motor loss, motor lag, sensor delay, wind)
drone/sweep.py                  seeded fault sweeps and breaking points
run_faults.py                   run every controller through every fault level and plot
drone/perception.py             hidden opening, stereo sensor + filter, shared re-planner (stage 5)
run_preview.py                  preview-distance and weather experiments
run_course_b.py                 course B experiments (fast PPO policies, SPEC 10)
drone/sim.py       run a controller through a mission, log and score it
run_course.py      fly the course, print scores, save plots and videos
tests/             oracle tests, written from SPEC.md by a separate agent
docs/              proposal and presentation decks
```
