import copy, sys, numpy as np, mujoco
from PIL import Image
from scipy.spatial.transform import Rotation as Rot
from drone.model import build_model, params_from_model
from drone.sim import run
from drone.trajectory import course_b_mission
from drone.perception import perfect, sample_openings, place_openings
from drone.controllers.geometric import GeometricController
from drone.state import set_state
seed = 3
m = build_model("course_b"); m.vis.global_.offwidth = 1800; m.vis.global_.offheight = 900
p = params_from_model(m)
ops = sample_openings(seed); mis = course_b_mission(3.5)
log = run(GeometricController(p), mis, model=m, perception=(perfect(8), ops), seed=seed)
mm = copy.deepcopy(m); place_openings(mm, ops); d = mujoco.MjData(mm)
i = int(np.argmax(log.p[:, 0] >= 9.6))
R = Rot.from_euler("ZYX", log.rpy[i][::-1]).as_matrix()
set_state(mm, d, log.p[i], R=R); mujoco.mj_forward(mm, d)
r = mujoco.Renderer(mm, height=900, width=1800)
cam = mujoco.MjvCamera(); cam.lookat[:] = [7.0, 0.3, 0.9]; cam.distance = 10.5; cam.azimuth = 62; cam.elevation = -30
r.update_scene(d, camera=cam)
sc = r.scene
for k, q in enumerate(log.p):
    if k % 25 or q[0] < 0.05: continue
    col = [0.93, 0.49, 0.19, 1.0] if q[0] < log.p[i, 0] - 0.3 else [0.55, 0.65, 0.8, 0.55]
    if sc.ngeom >= sc.maxgeom: break
    mujoco.mjv_initGeom(sc.geoms[sc.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.035, 0, 0]), q, np.eye(3).flatten(), np.array(col, np.float32))
    sc.ngeom += 1
Image.fromarray(r.render()).save(sys.argv[1])
print("drone at", log.p[i].round(2), "rpy", np.degrees(log.rpy[i]).round(1), "openings", [(round(o.y, 2), round(o.z, 2)) for o in ops])
