# When the Drone Is Wrong

MECE 4990 final project: which drone controller still flies when the drone isn't what the controller thinks it is?
Proposal and slides are in `docs/`. The specification, with every oracle and tolerance, is `SPEC.md`.

**Done:** MuJoCo simulation of a Skydio X2 quadrotor, the test course, the two classical controllers (geometric and
LQR) and MPPI. **Next:** PPO, the general AI models, and the faults.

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
pytest -q                       # the oracle tests (SPEC section 4)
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
drone/sim.py       run a controller through a mission, log and score it
run_course.py      fly the course, print scores, save plots and videos
tests/             oracle tests, written from SPEC.md by a separate agent
docs/              proposal and presentation decks
```
