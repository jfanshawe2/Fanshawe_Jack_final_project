"""Fault sweeps: fly a controller through the course at increasing fault levels, many seeded runs (SPEC 8.3)."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .faults import Faults
from .model import build_model, params_from_model
from .sim import metrics, run
from .trajectory import course_mission

START_OFFSET = 0.05  # m, uniform per axis, seeded per run


def _one(args):
    make_controller, fault, level, seed = args
    model = build_model("course")
    params = params_from_model(model)  # nominal: the controller never learns about the fault
    mission = course_mission()
    rng = np.random.default_rng(seed)
    p0 = mission.sample(0.0).p + rng.uniform(-START_OFFSET, START_OFFSET, 3)
    log = run(make_controller(params, mission, seed), mission, model=model, p0=p0,
              faults=Faults(**{fault: level}), seed=seed)
    m = metrics(log)
    m.pop("rms_by_phase", None)
    return {"level": float(level), "seed": int(seed), **m}


def run_sweep(make_controller, fault, levels, n_runs, processes=1):
    """Fly n_runs seeded runs (seed i = run i) at every level of one fault; returns one dict per run.

    `make_controller(params, mission, seed)` must be a module-level function (it is sent to worker processes).
    """
    jobs = [(make_controller, fault, lv, s) for lv in levels for s in range(n_runs)]
    if processes <= 1:
        return [_one(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=processes) as ex:
        return list(ex.map(_one, jobs))


def breaking_point(success_rates):
    """Index of the first level whose success rate is below 50%, or None if it never drops (SPEC 8.3)."""
    for i, r in enumerate(success_rates):
        if r < 0.5:
            return i
    return None


def wilson(k, n, z=1.96):
    """Wilson score 95% interval for k successes out of n."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return max(0.0, c - h), min(1.0, c + h)
