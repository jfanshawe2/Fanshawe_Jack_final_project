"""Fly the controllers (geometric, LQR, MPPI, PPO) through the course; print scores and save plots (and videos with --video).

    python run_course.py                 # both controllers, scores + plots in results/
    python run_course.py --video         # also an mp4 per controller
    python run_course.py --controller mppi
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from drone.controllers.geometric import GeometricController
from drone.controllers.lqr import LQRController
from drone.controllers.mppi import MPPIController
from drone.controllers.ppo import PPOController
from drone.model import build_model, params_from_model
from drone.sim import metrics, run
from drone.trajectory import course_mission

OUT = Path(__file__).resolve().parent / "results"
COLOURS = {"geometric": "#2E75B6", "lqr": "#C55A11", "mppi": "#1B998B", "ppo": "#7B2CBF"}
PPO_MODEL = Path(__file__).resolve().parent / "models" / "ppo_one_drone.zip"


class VideoRecorder:
    """Collects frames from the 'side' camera at a fixed frame rate."""

    def __init__(self, model, fps=30, camera="side"):
        self.renderer = mujoco.Renderer(model, height=720, width=1280)
        self.every, self.camera, self.frames, self.n = max(1, round(1 / (fps * model.opt.timestep))), camera, [], 0

    def __call__(self, model, data):
        if self.n % self.every == 0:
            self.renderer.update_scene(data, camera=self.camera)
            self.frames.append(self.renderer.render())
        self.n += 1


def save_video(frames, path):
    """Encode to a local temp file, then move it: writing straight into a OneDrive folder can truncate the mp4."""
    import shutil
    import tempfile

    import imageio.v2 as imageio
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / path.name
        imageio.mimsave(local, frames, fps=30, macro_block_size=8)
        shutil.copyfile(local, path)


def plot(logs):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for name, log in logs.items():
        ax.plot(log.p[:, 0], log.p[:, 2], color=COLOURS[name], lw=2, label=name)
    any_log = next(iter(logs.values()))
    ax.plot(any_log.p_ref[:, 0], any_log.p_ref[:, 2], "k--", lw=1, label="reference")
    for z0, z1 in [(0, 0.8), (1.6, 2.4)]:
        ax.add_patch(plt.Rectangle((3.54, z0), 0.12, z1 - z0, color="0.6"))
    ax.set(xlabel="x [m]", ylabel="z [m]", title="Course flown, side view (wall at x = 3.6 m, opening 0.8 to 1.6 m)",
           xlim=(-0.3, 5.4), ylim=(0, 2.0))
    ax.set_aspect("equal"); ax.legend(loc="upper right"); fig.tight_layout()
    fig.savefig(OUT / "course_path.png", dpi=150); plt.close(fig)

    fig, axs = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for name, log in logs.items():
        axs[0].plot(log.t, 100 * np.linalg.norm(log.p - log.p_ref, axis=1), color=COLOURS[name], label=name)
        axs[1].plot(log.t, log.T.sum(axis=1), color=COLOURS[name], label=name)
    starts = course_mission().starts
    for a in axs:
        for s in starts[1:-1]:
            a.axvline(s, color="0.85", lw=0.8)
    axs[0].set(ylabel="tracking error [cm]", title="Tracking error and total thrust (grey lines: phase changes)")
    axs[1].axhline(params_from_model(build_model()).mass * 9.81, color="k", ls="--", lw=1, label="weight m g")
    axs[1].set(xlabel="time [s]", ylabel="total thrust [N]")
    for a in axs:
        a.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(OUT / "course_error.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controller", choices=["geometric", "lqr", "mppi", "ppo", "all"], default="all")
    ap.add_argument("--video", action="store_true", help="also save results/<controller>.mp4")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    model = build_model("course")
    params = params_from_model(model)
    mission = course_mission()
    controllers = {"geometric": GeometricController(params), "lqr": LQRController(params),
                   "mppi": MPPIController(params, mission)}
    if PPO_MODEL.exists():
        controllers["ppo"] = PPOController(params, PPO_MODEL)
    elif args.controller == "ppo":
        raise SystemExit(f"no trained model at {PPO_MODEL}: run python train_ppo.py first")
    names = list(controllers) if args.controller == "all" else [args.controller]
    logs, scores = {}, {}
    for name in names:
        rec = VideoRecorder(model) if args.video else None
        logs[name] = run(controllers[name], mission, model=model, callback=rec)
        scores[name] = metrics(logs[name])
        if rec:
            save_video(rec.frames, OUT / f"{name}.mp4")
    print(f"{'controller':<10} {'success':>7} {'rms cm':>7} {'max cm':>7} {'final cm':>8} {'tilt deg':>8} {'wall':>5}")
    for name, m in scores.items():
        print(f"{name:<10} {str(m['success']):>7} {100*m['rms_error']:7.2f} {100*m['max_error']:7.2f} "
              f"{100*m['final_error']:8.2f} {m['max_tilt_deg']:8.2f} {m['wall_contacts']:5d}")
    # merge with earlier results so a single-controller run does not erase the others (stage 2 review N3)
    path = OUT / "course_metrics.json"
    merged = json.loads(path.read_text()) if path.exists() else {}
    merged.update(scores)
    path.write_text(json.dumps(merged, indent=2))
    plot(logs)
    print(f"saved plots{' and videos' if args.video else ''} in {OUT}")


if __name__ == "__main__":
    main()
