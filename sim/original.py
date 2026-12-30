"""Trusted scene construction and endpoint evaluation for the five tasks."""

import importlib, math, pathlib, sys
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as R

HERE = pathlib.Path(__file__).resolve().parent
CANON = HERE / "canonical"
GOALS = {
    k: np.array([0.56, y, 0.005]) for k, y in zip("JEPA", [-0.18, -0.06, 0.06, 0.18])
}
HOME = np.r_[np.array([0, -0.35, 0, -2.2, 0, 1.85, 0.78]), 0.04, 0.04]
MODE_FIELDS = ["actuator_gainprm", "actuator_biasprm", "actuator_ctrlrange"]


def body_names(task):
    return (
        list("JEPA")
        if task in ("letter", "perturb")
        else (
            ["object", "socket"]
            if task in ("marker", "earbud")
            else ["cube_base", "face"]
        )
    )


def pose(d, names):
    return {
        n: dict(xyz_m=d.body(n).xpos.tolist(), quat_wxyz=d.body(n).xquat.tolist())
        for n in names
    }


def set_free(m, n, xy, yaw):
    a = int(m.jnt_qposadr[m.body(n).jntadr[0]])
    m.qpos0[a : a + 2] = xy
    m.qpos0[a + 3 : a + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]


def make_model(row):
    task, dist, seed = row["task"], row["distribution"], row["seed"]
    rng = np.random.default_rng(seed ^ 0x6742AB19)
    sys.path.insert(0, str(CANON))
    try:
        if task in ("letter", "perturb"):
            S = importlib.import_module("shaped_letters")
            m = S.build(seed)
            if dist == "broad":
                for k, y in zip("JEPA", rng.permutation([-0.18, -0.06, 0.06, 0.18])):
                    set_free(
                        m,
                        k,
                        [rng.uniform(0.29, 0.44), y + rng.uniform(-0.025, 0.025)],
                        rng.uniform(-np.pi, np.pi),
                    )
        elif task in ("marker", "earbud"):
            S = importlib.import_module("shaped_props")
            m = S.build(seed, task)
            if dist == "broad":
                p = [rng.uniform(0.365, 0.465), rng.uniform(-0.145, -0.045)]
                q = [rng.uniform(0.49, 0.62), rng.uniform(0.045, 0.15)]
                set_free(m, "object", p, rng.uniform(-np.pi, np.pi))
                m.body_pos[m.body("socket").id, :2] = q
        elif task == "cube":
            S = importlib.import_module("shaped_cube")
            m = S.model(seed)
            if dist == "broad":
                p = [rng.uniform(0.49, 0.57), rng.uniform(-0.04, 0.04)]
                set_free(m, "cube_base", p, rng.uniform(-np.pi / 12, np.pi / 12))
                m.geom_pos[m.geom("pedestal").id, :2] = p
        else:
            raise ValueError(task)
        if dist == "broad":
            mj.mj_setConst(m, mj.MjData(m))
        d0 = mj.MjData(m)
        mj.mj_forward(m, d0)
        return m, pose(d0, body_names(task))
    finally:
        sys.path.remove(str(CANON))
        for k in ("benchmark", "shaped_letters", "shaped_props", "shaped_cube"):
            sys.modules.pop(k, None)


def independent(task, m, d):
    # Recompute true derived poses and contacts from the physical state, rather
    # than accepting stored/mutable controller telemetry or stale xpos values.
    mj.mj_forward(m, d)
    if task in ("letter", "perturb"):
        out = {}
        for k, g in GOALS.items():
            b = d.body(k)
            p = b.xpos
            up = float(b.xmat.reshape(3, 3)[2, 2])
            yaw = float(R.from_quat(np.roll(b.xquat, -1)).as_euler("xyz")[2])
            xy = float(np.linalg.norm(p[:2] - g[:2]))
            ze = float(abs(p[2] - g[2]))
            out[k] = dict(
                xy_error_m=xy,
                z_error_m=ze,
                yaw_rad=yaw,
                up=up,
                success=bool(
                    xy < 0.008 and ze < 0.004 and abs(yaw) < 0.16 and up > 0.96
                ),
            )
        return dict(success=all(x["success"] for x in out.values()), letters=out)
    if task in ("marker", "earbud"):
        b = d.body("object")
        p = b.xpos
        g = d.body("socket").xpos
        up = float(b.xmat.reshape(3, 3)[2, 2])
        xy = float(np.linalg.norm(p[:2] - g[:2]))
        ze = float(abs(p[2] - (0.0595 if task == "marker" else 0.010)))
        contacts = set()
        for c in d.contact:
            ns = {m.body(m.geom_bodyid[j]).name for j in c.geom}
            if "object" in ns:
                contacts |= ns & {"left_finger", "right_finger"}
        return dict(
            success=bool(
                xy < (0.007 if task == "marker" else 0.004)
                and ze < 0.0045
                and up > 0.95
                and not contacts
            ),
            pose_success=bool(
                xy < (0.007 if task == "marker" else 0.004)
                and ze < 0.0045
                and up > 0.95
            ),
            release_clear=not contacts,
            xy_error_m=xy,
            z_error_m=ze,
            up=up,
            grip_contacts=sorted(contacts),
        )
    angle = float(d.joint("face_turn").qpos[0])
    h = float(d.body("cube_base").xpos[2])
    fingers = set()
    for c in d.contact:
        ns = {m.body(m.geom_bodyid[j]).name for j in c.geom}
        if "cube_base" in ns:
            fingers |= ns & {"b_left_finger", "b_right_finger"}
    return dict(
        success=bool(
            h > 0.18 and len(fingers) == 2 and abs(angle - np.pi / 2) < np.deg2rad(8)
        ),
        angle_deg=float(np.degrees(angle)),
        base_height_m=h,
        support_contacts=sorted(fingers),
    )
