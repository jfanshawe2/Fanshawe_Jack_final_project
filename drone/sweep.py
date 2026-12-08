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


def _one_preview(args):
    make_controller, label, spec, seed = args
    from .perception import sample_opening
    model = build_model("course")
    params = params_from_model(model)
    mission = course_mission()
    opening = sample_opening(seed)
    log = run(make_controller(params, mission, seed), mission, model=model, perception=(spec, opening), seed=seed)
    m = metrics(log, opening)
    m.pop("rms_by_phase", None)
    return {"label": label, "seed": int(seed), "y_o": opening.y, "z_o": opening.z, **m}


def run_preview_sweep(make_controller, specs, n_runs, processes=1):
    """Fly n_runs runs per sensor spec (run i: opening sample_opening(i), seed i, exact course start; SPEC 9.8).

    `specs` maps a label to a SensorSpec. Returns one dict per run with label, seed, y_o, z_o and the metrics.
    """
    jobs = [(make_controller, label, spec, s) for label, spec in specs.items() for s in range(n_runs)]
    if processes <= 1:
        return [_one_preview(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=processes) as ex:
        return list(ex.map(_one_preview, jobs))


def _one_course_b(args):
    make_controller, label, V, spec, seed = args
    from .perception import sample_openings
    from .trajectory import course_b_mission
    model = build_model("course_b")
    params = params_from_model(model)
    mission = course_b_mission(V)
    openings = sample_openings(seed)
    log = run(make_controller(params, mission, seed), mission, model=model, perception=(spec, openings), seed=seed)
    m = metrics(log, openings)
    m.pop("rms_by_phase", None)
    return {"label": label, "V": float(V), "seed": int(seed), "openings": [[o.y, o.z] for o in openings], **m}


def run_course_b_sweep(make_controller, cases, n_runs, processes=1):
    """Course B (SPEC 10.7): `cases` maps a label to (V, SensorSpec); run i uses sample_openings(i) and seed i."""
    jobs = [(make_controller, label, V, spec, s) for label, (V, spec) in cases.items() for s in range(n_runs)]
    if processes <= 1:
        return [_one_course_b(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=processes) as ex:
        return list(ex.map(_one_course_b, jobs))
