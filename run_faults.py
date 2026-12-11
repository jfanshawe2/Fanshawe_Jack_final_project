"""Make the drone wrong: sweep every fault for every controller, find breaking points, plot (SPEC 8.3).

    python run_faults.py                          # everything: 5 faults x 7 levels x 10 runs x 6 controllers
    python run_faults.py --faults payload wind --controllers geometric lqr --runs 3
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from drone.controllers.geometric import GeometricController
from drone.controllers.lqr import LQRController
from drone.controllers.mppi import MPPIController
from drone.controllers.ppo import PPOController
from drone.sweep import breaking_point, run_sweep, wilson

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
MODELS = ROOT / "models"
LEVELS = {
    "payload": [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0],
    "motor_loss": [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    "motor_lag": [0, 0.02, 0.04, 0.06, 0.08, 0.12, 0.16],
    "sensor_delay": [0, 0.01, 0.02, 0.04, 0.06, 0.08, 0.12],
    "wind": [0, 1, 2, 3, 4, 6, 8],
}
UNITS = {"payload": "extra mass (fraction)", "motor_loss": "motor 1 thrust lost (fraction)",
         "motor_lag": "motor lag time constant [s]", "sensor_delay": "sensor delay [s]", "wind": "mean crosswind [m/s]"}
COLOURS = {"geometric": "#2E75B6", "lqr": "#C55A11", "mppi": "#1B998B", "ppo": "#7B2CBF",
           "ppo_many": "#C9184A", "ppo_memory": "#E9A23B"}
# distinct line styles and markers so controllers with identical results stay visible
STYLES = {"geometric": ("-", "o"), "lqr": ("--", "s"), "mppi": (":", "^"), "ppo": ("-", "D"),
          "ppo_many": ("--", "v"), "ppo_memory": (":", "P")}


# module-level factories so worker processes can receive them
def make_geometric(params, mission, seed):
    return GeometricController(params)


def make_lqr(params, mission, seed):
    return LQRController(params)


def make_mppi(params, mission, seed):
    return MPPIController(params, mission, seed=seed)


def make_ppo(params, mission, seed):
    return PPOController(params, MODELS / "ppo_one_drone.zip")


def make_ppo_many(params, mission, seed):
    return PPOController(params, MODELS / "ppo_many_drones.zip")


def make_ppo_memory(params, mission, seed):
    return PPOController(params, MODELS / "ppo_memory.zip", history=25)


FACTORIES = {"geometric": make_geometric, "lqr": make_lqr, "mppi": make_mppi, "ppo": make_ppo,
             "ppo_many": make_ppo_many, "ppo_memory": make_ppo_memory}


def summarise(rows, levels):
    succ, merr, msd = [], [], []
    for lv in levels:
        r = [x for x in rows if abs(x["level"] - lv) < 1e-12]
        succ.append(np.mean([x["success"] for x in r]))
        e = [min(x["max_error"], 1.0) for x in r]  # capped at the 1 m failure bar so crashes don't dominate
        merr.append(np.mean(e)); msd.append(np.std(e))
    return np.array(succ), np.array(merr), np.array(msd)


def plot_fault(fault, results, n_runs):
    levels = LEVELS[fault]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for name, rows in results.items():
        succ, merr, msd = summarise(rows, levels)
        lo, hi = zip(*[wilson(round(s * n_runs), n_runs) for s in succ])
        ls, mk = STYLES[name]
        axs[0].plot(levels, succ, ls=ls, marker=mk, color=COLOURS[name], label=name, lw=2, ms=6, alpha=0.9)
        axs[0].fill_between(levels, lo, hi, color=COLOURS[name], alpha=0.12)
        axs[1].errorbar(levels, 100 * merr, yerr=100 * msd, ls=ls, marker=mk, color=COLOURS[name], label=name, lw=2,
                        capsize=3, ms=6, alpha=0.9)
    axs[0].axhline(0.5, color="k", ls="--", lw=1, label="breaking point (50%)")
    axs[0].set(xlabel=UNITS[fault], ylabel="success rate", ylim=(-0.05, 1.05),
               title=f"{fault}: success rate ({n_runs} runs, Wilson 95% band)")
    axs[1].set(xlabel=UNITS[fault], ylabel="max tracking error [cm] (capped at 100)",
               title=f"{fault}: worst tracking error (mean ± sd)")
    axs[0].legend(fontsize=8, loc="lower left"); axs[1].legend(fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / f"fault_{fault}.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--faults", nargs="+", default=list(LEVELS), choices=list(LEVELS))
    ap.add_argument("--controllers", nargs="+", default=list(FACTORIES), choices=list(FACTORIES))
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--processes", type=int, default=9)
    ap.add_argument("--plot-only", action="store_true", help="redraw plots and the table from results/faults.json")
    args = ap.parse_args()
    path = OUT / "faults.json"
    store = json.loads(path.read_text()) if path.exists() else {}
    for fault in args.faults:
        if args.plot_only:
            if fault in store:
                n_stored = len({r["seed"] for rows in store[fault].values() for r in rows})
                plot_fault(fault, store[fault], n_stored)  # Wilson n from the stored runs (review nit 10)
            continue
        store.setdefault(fault, {})
        for name in args.controllers:
            rows = run_sweep(FACTORIES[name], fault, LEVELS[fault], args.runs, processes=args.processes)
            store[fault][name] = rows
            succ, merr, _ = summarise(rows, LEVELS[fault])
            bp = breaking_point(succ)
            print(f"{fault:<13} {name:<11} success {np.round(succ, 1).tolist()}  breaking point: "
                  f"{'never' if bp is None else LEVELS[fault][bp]}", flush=True)
            path.write_text(json.dumps(store, indent=1))
        plot_fault(fault, store[fault], args.runs)
    # breaking-point table over everything stored
    names = list(FACTORIES)
    lines = ["| fault | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for fault, by in store.items():
        cells = []
        for n in names:
            if n not in by:
                cells.append("–")
                continue
            bp = breaking_point(summarise(by[n], LEVELS[fault])[0])
            cells.append("never (> {})".format(LEVELS[fault][-1]) if bp is None else str(LEVELS[fault][bp]))
        lines.append(f"| {fault} | " + " | ".join(cells) + " |")
    notes = ("\n\nCaveats (stage 4 review, DEV_LOG):\n"
             "- PPO's action caps thrust at 1.6 m g, so its payload breaking point (needs 1.75 m g at 0.75) is"
             " action-limited, not learned.\n"
             "- PPO reward v2 (SPEC 7.6) penalises heading error (w_psi = 0.5; 1.0 for many drones, attempt 4, DEV_LOG"
             " F10). The v1 policies flew the opening yawed ~40 deg; their results are in archive/breaking_points_no_yaw.md.\n"
             "- The many-drones policy took four attempts (DEV_LOG F9, F10); attempts 3 and 4 were informed by a"
             " course result (attempt 2's wind sweep). Each was judged only on random missions before the course.\n"
             "- Apart from wind (gusts) and MPPI (sampling), the 10 runs per level differ only by a +-5 cm start"
             " offset that decays before the wall, so they are near-replicates.\n")
    (OUT / "breaking_points.md").write_text("Breaking point = first level with success rate below 50%. Higher is"
                                            " better.\n\n" + "\n".join(lines) + notes)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
