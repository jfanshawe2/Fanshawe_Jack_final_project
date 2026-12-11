"""Side-by-side video: all six controllers on the same course B layout (seed 6) at 3.5 m/s, clear weather.

    PYTHONPATH=. python docs/deck_build/make_course_b_video.py      # -> results/course_b_side_by_side.mp4
"""
import shutil
import tempfile
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from drone.model import build_model, params_from_model
from drone.perception import WEATHER, sample_openings
from drone.sim import metrics, run
from drone.trajectory import course_b_mission
from run_course_b import FACTORIES

SEED, V = 6, 3.5
W, H = 640, 330                    # one tile
EVERY = 17                         # simulation steps per frame (2 ms steps -> about 30 fps)
NAMES = {"geometric": "Geometric", "lqr": "LQR", "mppi": "MPPI", "ppo": "PPO one drone",
         "ppo_many": "PPO many drones", "ppo_memory": "PPO memory"}
OUT = Path(__file__).resolve().parents[2] / "results" / "course_b_side_by_side.mp4"


def fly(name):
    """Fly one controller and return its frames (with its flown path drawn in orange) and its metrics."""
    model = build_model("course_b")
    model.vis.global_.offwidth, model.vis.global_.offheight = W, H
    params = params_from_model(model)
    mission = course_b_mission(V)
    openings = sample_openings(SEED)
    frames, trail, state = [], [], {"k": 0, "r": None}
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [7.0, 0.3, 0.9]
    cam.distance, cam.azimuth, cam.elevation = 10.5, 62, -30

    def grab(m, d):                # sim.run passes its own (copied, opening-placed) model
        state["k"] += 1
        if state["k"] % EVERY:
            return
        if state["r"] is None:
            state["r"] = mujoco.Renderer(m, height=H, width=W)
        trail.append(d.qpos[:3].copy())
        r = state["r"]
        r.update_scene(d, camera=cam)
        for q in trail[::2]:
            if r.scene.ngeom >= r.scene.maxgeom:
                break
            mujoco.mjv_initGeom(r.scene.geoms[r.scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.04, 0, 0]),
                                q, np.eye(3).flatten(), np.array([0.93, 0.49, 0.19, 1.0], np.float32))
            r.scene.ngeom += 1
        frames.append(r.render().copy())

    log = run(FACTORIES[name](params, mission, SEED), mission, model=model,
              perception=(WEATHER["clear"], openings), seed=SEED, callback=grab)
    return frames, metrics(log, openings)


def label(frame, title, result, ok):
    img = Image.fromarray(frame)
    d = ImageDraw.Draw(img)
    try:
        big = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 26)
        small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 20)
    except OSError:
        big = small = ImageFont.load_default()
    d.rectangle([0, 0, W, 64], fill=(31, 56, 100))
    d.text((14, 6), title, font=big, fill=(255, 255, 255))
    d.text((14, 38), result, font=small, fill=(157, 195, 230) if ok else (244, 177, 131))
    return np.asarray(img)


def main():
    tiles = {}
    for name in NAMES:
        frames, m = fly(name)
        ok = bool(m["success"])
        result = "through all 3 walls" if ok else f"hit wall {min(m['walls_passed'] + 1, 3)}"
        tiles[name] = [label(f, NAMES[name], result, ok) for f in frames]
        print(f"{name:<11} {result}  ({len(frames)} frames)", flush=True)
    n = min(len(v) for v in tiles.values())
    order = list(NAMES)
    video = []
    for i in range(n):
        rows = [np.concatenate([tiles[k][i] for k in order[j:j + 3]], axis=1) for j in (0, 3)]
        video.append(np.concatenate(rows, axis=0))
    with tempfile.TemporaryDirectory() as tmp:   # OneDrive can truncate an mp4 written in place
        local = Path(tmp) / OUT.name
        imageio.mimsave(local, video, fps=30, macro_block_size=8)
        shutil.copyfile(local, OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()
