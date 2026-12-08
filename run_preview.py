"""How far ahead does each controller need to see? Preview-distance (E1) and weather (E2) experiments (SPEC 9.5).

    python run_preview.py                                    # both experiments, 6 controllers, 20 runs per level
    python run_preview.py --experiment preview --controllers geometric lqr --runs 5
    python run_preview.py --plot-only
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from drone.perception import WALL_X, WEATHER, perfect
from drone.sweep import run_preview_sweep, wilson
from drone.trajectory import course_mission
from run_faults import COLOURS, FACTORIES, STYLES

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
DISTANCES = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8]
EXPERIMENTS = {
    "preview": {f"{d:g}": perfect(d) for d in DISTANCES},
    "weather": dict(WEATHER),
}


def wall_speed():
    """Reference speed [m/s] where the nominal course crosses the wall (converts preview metres to seconds)."""
    m = course_mission()
    ts = np.linspace(0, m.total_time, 20001)
    xs = np.array([m.sample(t).p[0] for t in ts])
    return float(np.linalg.norm(m.sample(ts[np.argmax(xs >= WALL_X)]).v))


def success_by_label(rows, labels):
    out = []
    for lb in labels:
        r = [x["success"] for x in rows if x["label"] == lb]
        out.append((sum(r), len(r)))
    return out


def needed_preview(rows):
    """Smallest preview distance from which success stays at or above 50% for every longer distance, or None."""
    rates = [k / n for k, n in success_by_label(rows, list(EXPERIMENTS["preview"]))]
    need = None
    for d, r in zip(reversed(DISTANCES), reversed(rates)):
        if r < 0.5:
            break
        need = d
    return need


def plot_preview(store):
    v = wall_speed()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for name, rows in store.items():
        ks = success_by_label(rows, list(EXPERIMENTS["preview"]))
        rate = [k / n for k, n in ks]
        lo, hi = zip(*[wilson(k, n) for k, n in ks])
        ls, mk = STYLES[name]
        ax.plot(DISTANCES, rate, ls=ls, marker=mk, color=COLOURS[name], label=name, lw=2, ms=6, alpha=0.9)
        ax.fill_between(DISTANCES, lo, hi, color=COLOURS[name], alpha=0.10)
    n = len(next(iter(store.values()))) // len(DISTANCES)
    ax.axhline(0.5, color="k", ls="--", lw=1)
    ax.set(xlabel="preview distance D [m] (perfect sensor)", ylabel="success rate", ylim=(-0.05, 1.05),
           title=f"How far ahead must it see? Hidden opening, {n} runs per distance (Wilson 95% band)")
    sec = ax.secondary_xaxis("top", functions=(lambda d: d / v, lambda s: s * v))
    sec.set_xlabel(f"preview time at the wall [s] (reference speed {v:.2f} m/s)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "preview.png", dpi=150); plt.close(fig)


def plot_weather(store):
    labels = list(EXPERIMENTS["weather"])
    names = list(store)
    fig, ax = plt.subplots(figsize=(10, 4.4))
    w = 0.8 / len(names)
    x = np.arange(len(labels))
    for i, name in enumerate(names):
        ks = success_by_label(store[name], labels)
        rate = np.array([k / n for k, n in ks])
        lo, hi = map(np.array, zip(*[wilson(k, n) for k, n in ks]))
        ax.bar(x + (i - (len(names) - 1) / 2) * w, rate, w, color=COLOURS[name], label=name,
               yerr=[rate - lo, hi - rate], capsize=2, error_kw=dict(lw=0.8))
    ticks = [f"{lb}\nD={WEATHER[lb].D:g} m, {WEATHER[lb].sigma_d:g} px\n"
             f"drop {WEATHER[lb].p_drop:.0%}, {1000 * WEATHER[lb].latency:.0f} ms" for lb in labels]
    ax.set_xticks(x, ticks, fontsize=7)
    n = len(store[names[0]]) // len(labels)
    ax.set(ylabel="success rate", ylim=(0, 1.08), title=f"Weather: success rate per level ({n} runs, Wilson 95%)")
    ax.legend(fontsize=7, ncol=3, loc="lower left")
    fig.tight_layout(); fig.savefig(OUT / "weather.png", dpi=150); plt.close(fig)


def summary(stores):
    lines = []
    if "preview" in stores:
        v = wall_speed()
        lines += ["Preview (perfect sensor). 'Needed' = shortest distance from which success stays >= 50% at every",
                  "longer distance (rule chosen after the results, like the stage 4 breaking point); 'all runs' =",
                  "shortest distance from which every run succeeds. Lower is better.", "",
                  "| controller | needed [m] | [s] at the wall | all runs from [m] | successes per distance "
                  + "(" + ", ".join(EXPERIMENTS["preview"]) + " m) |", "|---|---|---|---|---|"]
        for name, rows in stores["preview"].items():
            d = needed_preview(rows)
            ks = success_by_label(rows, list(EXPERIMENTS["preview"]))
            full = None
            for dist, (k, n) in zip(reversed(DISTANCES), reversed(ks)):
                if k < n:
                    break
                full = dist
            lines.append(f"| {name} | {'never' if d is None else f'{d:g}'} | "
                         f"{'–' if d is None else f'{d / v:.2f}'} | {'never' if full is None else f'{full:g}'} | "
                         + ", ".join(str(k) for k, _ in ks) + " |")
        lines.append("")
    if "weather" in stores:
        labels = list(EXPERIMENTS["weather"])
        lines += ["Weather: successes out of runs per level. Higher is better.", "",
                  "| controller | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
        for name, rows in stores["weather"].items():
            lines.append(f"| {name} | " + " | ".join(f"{k}/{n}" for k, n in success_by_label(rows, labels)) + " |")
        lines += ["", "Weather: sideways miss |y - y_o| where it crosses the wall, mean / max over the runs [cm].",
                  "Sideways clearance is about 9 cm per side (rotor span 0.62 m in a 0.8 m opening); vertical",
                  "clearance is about 35 cm when level, so vertical misses matter far less. Lower is better.", "",
                  "| controller | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
        for name, rows in stores["weather"].items():
            cells = []
            for lb in labels:
                m = [100 * abs(r["miss_y"]) for r in rows if r["label"] == lb]
                cells.append(f"{np.nanmean(m):.1f} / {np.nanmax(m):.1f}")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", choices=["preview", "weather", "both"], default="both")
    ap.add_argument("--controllers", nargs="+", default=list(FACTORIES), choices=list(FACTORIES))
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--processes", type=int, default=9)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    exps = ["preview", "weather"] if args.experiment == "both" else [args.experiment]
    stores = {}
    for exp in ["preview", "weather"]:
        path = OUT / f"{exp}.json"
        stores[exp] = json.loads(path.read_text()) if path.exists() else {}
    for exp in exps:
        if not args.plot_only:
            for name in args.controllers:
                rows = run_preview_sweep(FACTORIES[name], EXPERIMENTS[exp], args.runs, processes=args.processes)
                stores[exp][name] = rows
                labels = list(EXPERIMENTS[exp])
                print(f"{exp:<8} {name:<11} " + " ".join(f"{lb}:{k}/{n}" for lb, (k, n) in
                                                          zip(labels, success_by_label(rows, labels))), flush=True)
                (OUT / f"{exp}.json").write_text(json.dumps(stores[exp], indent=1))
        if stores[exp]:
            (plot_preview if exp == "preview" else plot_weather)(stores[exp])
    stores = {k: v for k, v in stores.items() if v}
    text = summary(stores)
    (OUT / "preview_weather.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
