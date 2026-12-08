# CLAUDE.md: When the Drone Is Wrong (MECE 4990 final project)

Compare drone controllers (geometric, LQR, MPPI, PPO, general AI models) when the drone is not what the controller
thinks it is. Proposal and decks: `docs/`. Specification, oracles and tolerances: `SPEC.md` (authoritative).

## Workflow (from the proposal)
- SPEC first: every check and tolerance is written down before results and is never loosened to pass a test.
  A SPEC change after a result needs the student's approval and goes in DEV_LOG.md.
- Tests in `tests/` are written from SPEC.md by a separate agent that does not read `drone/`.
- A fresh agent reviews each stage before it is committed. Commit only after that review; push only when asked.
- Every failure goes in DEV_LOG.md with evidence first: Symptom / Hypotheses / Root cause / Prevention.

## Conventions
- SI units; world x forward, y left, z up; R body -> world; body angular velocity; centre-of-mass position.
- `drone/` imports numpy, scipy and mujoco only. Controllers expose `compute(state, ref) -> (f, M)`.
- The virtual environment lives outside OneDrive: `~/.venvs/fanshawe_final`. Videos are encoded to a temp file
  and copied in (writing an mp4 straight into OneDrive truncated it).

## Run
```
source ~/.venvs/fanshawe_final/bin/activate
pytest -q
python run_course.py --video
```
