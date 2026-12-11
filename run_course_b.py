"""Course B: three hidden openings at speed. Speed (E3), weather at speed (E4), preview at speed (E5) (SPEC 10.4).

    python run_course_b.py                                   # all three experiments, 6 controllers, 20 runs per level
    python run_course_b.py --experiment speed --controllers geometric lqr --runs 5
    python run_course_b.py --plot-only
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from drone.controllers.ppo import PPOController
from drone.perception import WEATHER, perfect
from drone.sweep import run_course_b_sweep, wilson
from run_faults import COLOURS, STYLES, make_geometric, make_lqr, make_mppi

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
MODELS = ROOT / "models"
SPEEDS = [1.5, 2.5, 3.5, 4.5]
V_FIXED = 3.5                      # E4 and E5 speed, fixed before results (SPEC 10.4)
DISTANCES = [1, 2, 3, 4, 6, 8]
V_SLOW = 1.5                       # baseline sweeps at the speed every controller passed (SPEC 10.9)
DISTANCES_SLOW = [0.5, 1, 2, 3, 4, 6, 8]
SEVERITY = ["clear", "fog", "rain", "dense_fog", "night_lit", "smoke"]   # mildest to worst (SPEC 10.9)
EXPERIMENTS = {
    "speed": {f"{v:g}": (v, WEATHER["clear"]) for v in SPEEDS},
    "weather": {lb: (V_FIXED, spec) for lb, spec in WEATHER.items()},
    "preview": {f"{d:g}": (V_FIXED, perfect(d)) for d in DISTANCES},
    "weather_slow": {lb: (V_SLOW, WEATHER[lb]) for lb in SEVERITY},
    "preview_slow": {f"{d:g}": (V_SLOW, perfect(d)) for d in DISTANCES_SLOW},
}
XLABEL = {"speed": "cruise speed V [m/s] (clear weather)", "preview": f"preview distance D [m] (perfect sensor, "
          f"V = {V_FIXED} m/s)", "weather": f"weather level (V = {V_FIXED} m/s)",
          "weather_slow": f"weather level (V = {V_SLOW} m/s)",
          "preview_slow": f"preview distance D [m] (perfect sensor, V = {V_SLOW} m/s)"}


# fast PPO policies (SPEC 10.6); module level so worker processes can receive them
def make_ppo_fast(params, mission, seed):
    return PPOController(params, MODELS / "ppo_one_drone_fast.zip")


def make_ppo_many_fast(params, mission, seed):
    return PPOController(params, MODELS / "ppo_many_drones_fast.zip")


def make_ppo_memory_fast(params, mission, seed):
    return PPOController(params, MODELS / "ppo_memory_fast.zip", history=25)


FACTORIES = {"geometric": make_geometric, "lqr": make_lqr, "mppi": make_mppi, "ppo": make_ppo_fast,
             "ppo_many": make_ppo_many_fast, "ppo_memory": make_ppo_memory_fast}


def counts(rows, labels, key="success"):
    out = []
    for lb in labels:
        r = [x[key] for x in rows if x["label"] == lb]
        out.append((sum(r), len(r)))
    return out


def plot(exp, store):
    labels = list(EXPERIMENTS[exp])
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
    xs = [float(lb) for lb in labels] if not exp.startswith("weather") else list(range(len(labels)))
    for name, rows in store.items():
        ks = counts(rows, labels)
        rate = [k / n for k, n in ks]
        lo, hi = zip(*[wilson(k, n) for k, n in ks])
        walls = [np.mean([x["walls_passed"] for x in rows if x["label"] == lb]) for lb in labels]
        ls, mk = STYLES[name]
        axs[0].plot(xs, rate, ls=ls, marker=mk, color=COLOURS[name], label=name, lw=2, ms=6, alpha=0.9)
        axs[0].fill_between(xs, lo, hi, color=COLOURS[name], alpha=0.10)
        axs[1].plot(xs, walls, ls=ls, marker=mk, color=COLOURS[name], label=name, lw=2, ms=6, alpha=0.9)
    n = len(next(iter(store.values()))) // len(labels)
    axs[0].axhline(0.5, color="k", ls="--", lw=1)
    axs[0].set(xlabel=XLABEL[exp], ylabel="success rate (all three walls)", ylim=(-0.05, 1.05),
               title=f"Course B, {exp}: success ({n} runs, Wilson 95%)")
    axs[1].set(xlabel=XLABEL[exp], ylabel="walls passed (mean of 0-3)*", ylim=(-0.1, 3.1),
               title=f"Course B, {exp}: walls whose x the drone crossed before its first contact")
    if exp.startswith("weather"):
        for ax in axs:
            ax.set_xticks(xs, labels, fontsize=8)
    axs[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(OUT / f"course_b_{exp}.png", dpi=150); plt.close(fig)


def summary(stores):
    lines = ["Course B (SPEC 10): three hidden openings at x = 4, 8, 12 m. Cells: successes / runs (mean walls passed)."
             " Higher is better. PPO entries are the fast policies (SPEC 10.6).", "",
             "*Walls passed (SPEC 10.7) counts walls whose x the centre of mass crossed before the first wall contact, so a"
             " wall clipped by an arm just after the centre crossed still counts (53 failed runs report 3).", "",
             "Preview beyond 4 m adds nothing here by construction: wall 1 is in range from the start and the planner"
             " only targets the next wall, which is always within 4 m. So E5 saturates at D = 4 m, and in E4 the levels"
             " with D >= 4 m (clear, rain, fog, dense fog) differ only in noise and dropout, not range.", ""]
    for exp, store in stores.items():
        labels = list(EXPERIMENTS[exp])
        lines += [f"### {exp} ({XLABEL[exp]})", "", "| controller | " + " | ".join(labels) + " |",
                  "|---|" + "---|" * len(labels)]
        for name, rows in store.items():
            cells = []
            for lb, (k, n) in zip(labels, counts(rows, labels)):
                w = np.mean([x["walls_passed"] for x in rows if x["label"] == lb])
                cells.append(f"{k}/{n} ({w:.1f})")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        if exp.startswith("preview"):
            dists = DISTANCES if exp == "preview" else DISTANCES_SLOW
            vv = V_FIXED if exp == "preview" else V_SLOW
            lines += ["", "Needed preview (shortest D from which success stays >= 50% at every longer D; rule fixed "
                      "before results, SPEC 10.4):", ""]
            for name, rows in store.items():
                need = None
                for d, (k, n) in zip(reversed(dists), reversed(counts(rows, labels))):
                    if k / n < 0.5:
                        break
                    need = d
                lines.append(f"- {name}: {'never' if need is None else f'{need:g} m ({need / vv:.2f} s)'}")
        lines.append("")
    if all(e in stores for e in ("speed", "weather_slow", "preview_slow")):
        lines += ["### 100% success up to (SPEC 10.9: last level with all runs succeeding, at it and every milder one)",
                  "", "| condition | " + " | ".join(stores["speed"]) + " |", "|---|" + "---|" * len(stores["speed"])]
        for exp, order, fmt in (("speed", list(EXPERIMENTS["speed"]), lambda v: f"{v} m/s"),
                                ("weather_slow", SEVERITY, lambda v: v.replace("_", " ")),
                                ("preview_slow", [f"{d:g}" for d in reversed(DISTANCES_SLOW)], lambda v: f"{v} m")):
            cells = []
            for name in stores["speed"]:
                last = None
                for lb, (k, n) in zip(order, counts(stores[exp].get(name, []), order)):
                    if n == 0 or k < n:
                        break
                    last = lb
                cells.append("none" if last is None else fmt(last))
            lines.append(f"| {exp} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", choices=list(EXPERIMENTS) + ["all"], default="all")
    ap.add_argument("--controllers", nargs="+", default=list(FACTORIES), choices=list(FACTORIES))
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--processes", type=int, default=9)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    exps = list(EXPERIMENTS) if args.experiment == "all" else [args.experiment]
    stores = {}
    for exp in EXPERIMENTS:
        path = OUT / f"course_b_{exp}.json"
        stores[exp] = json.loads(path.read_text()) if path.exists() else {}
    for exp in exps:
        if not args.plot_only:
            for name in args.controllers:
                rows = run_course_b_sweep(FACTORIES[name], EXPERIMENTS[exp], args.runs, processes=args.processes)
                stores[exp][name] = rows
                labels = list(EXPERIMENTS[exp])
                print(f"{exp:<8} {name:<11} " + " ".join(f"{lb}:{k}/{n}" for lb, (k, n) in
                                                          zip(labels, counts(rows, labels))), flush=True)
                (OUT / f"course_b_{exp}.json").write_text(json.dumps(stores[exp], indent=1))
        if stores[exp]:
            plot(exp, stores[exp])
    stores = {k: v for k, v in stores.items() if v}
    text = summary(stores)
    (OUT / "course_b.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
