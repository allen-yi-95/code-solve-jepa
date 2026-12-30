"""Collidable letter strokes and narrow gripper pads."""

import math
from xml.etree import ElementTree as ET
import numpy as np
import mujoco as mj
import benchmark as B
from benchmark import add as A, camera, HERE

Z = 0.005
W = 0.0035
COL = B.COLORS


# Coordinates are metres; each path sweeps a real narrow rectangular stroke.
# J/P have curved sections sampled into small convex colliders. E and A retain
# the open regions visible in the public demo.
def arc(cx, cy, rx, ry, a, b, n=8):
    return [(cx + rx * np.cos(t), cy + ry * np.sin(t)) for t in np.linspace(a, b, n)]


PATHS = {
    "J": [
        [(0.014, 0.023), (0.014, -0.012)]
        + arc(0.000, -0.012, 0.014, 0.011, 0, -np.pi, 11)[1:]
    ],
    "E": [
        [(-0.015, -0.023), (-0.015, 0.023)],
        [(-0.015, 0.023), (0.015, 0.023)],
        [(-0.015, 0), (0.010, 0)],
        [(-0.015, -0.023), (0.015, -0.023)],
    ],
    "P": [
        [(-0.014, -0.023), (-0.014, 0.023)],
        [(-0.014, 0.023), (0.002, 0.023)]
        + arc(0.002, 0.010, 0.013, 0.013, np.pi / 2, -np.pi / 2, 11)[1:]
        + [(-0.014, -0.003)],
    ],
    "A": [
        [(-0.017, -0.023), (0, 0.023), (0.017, -0.023)],
        [(-0.009, -0.002), (0.009, -0.002)],
    ],
}
GOAL = {k: np.array([0.56, y, Z]) for k, y in zip("JEPA", [-0.18, -0.06, 0.06, 0.18])}


def letter(w, k, xy, yaw):
    b = A(
        w,
        "body",
        name=k,
        pos=[*xy, Z + 0.001],
        quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)],
    )
    A(b, "freejoint", name=k + "_free")
    for path in PATHS[k]:
        for a, q in zip(path, path[1:]):
            a, q = np.array(a), np.array(q)
            d = q - a
            n = np.linalg.norm(d)
            mid = (a + q) / 2
            # Every visible stroke is a collider; no hidden enclosing box.
            A(
                b,
                "geom",
                type="box",
                size=[n / 2 + 0.0005, W, Z],
                pos=[*mid, 0],
                euler=[0, 0, np.arctan2(d[1], d[0])],
                mass=n * 0.13,
                rgba=COL[k],
                friction="2 .025 .002",
                condim=6,
            )
        for p in path:
            A(
                b,
                "geom",
                type="cylinder",
                size=[W, Z],
                pos=[*p, 0],
                mass=0.0001,
                rgba=COL[k],
                friction="2 .025 .002",
                condim=6,
            )


def build(seed, task="letter"):
    rng = np.random.default_rng(seed)
    root = ET.parse(HERE / "robot-stock/panda.xml").getroot()
    root.find("compiler").set("meshdir", str(HERE / "robot-stock/assets"))
    root.remove(root.find("keyframe"))
    root.find("option").set("timestep", ".002")
    # Use narrow parallel jaws matched to the thin-stroke objects. Change BOTH
    # visual and collision geometry, not invisible larger collision boxes.
    for side in ["left_finger", "right_finger"]:
        finger = root.find(f".//body[@name='{side}']")
        for g in list(finger.findall("geom")):
            finger.remove(g)
        A(
            finger,
            "geom",
            type="box",
            size=[0.007, 0.003, 0.021],
            pos=[0, 0.006, 0.022],
            rgba=".20 .21 .22 1",
            mass=0.022,
            friction="2 .025 .002",
            condim=6,
        )
        A(
            finger,
            "geom",
            type="box",
            size=[0.007, 0.0025, 0.007],
            pos=[0, 0.0035, 0.046],
            rgba=".08 .09 .10 1",
            mass=0.008,
            friction="2 .035 .003",
            condim=6,
        )
    motor = root.find(".//general[@name='actuator8']")
    motor.set("gainprm", "0.0941176471 0 0")
    motor.set("biasprm", "0 -600 -30")
    motor.set("forcerange", "-35 35")
    w = root.find("worldbody")
    A(w, "light", pos="1 -.6 1.8", dir="-.3 .2 -1", diffuse=".8 .8 .8")
    A(
        w,
        "geom",
        name="table",
        type="plane",
        size="2 2 .01",
        rgba=".91 .91 .90 1",
        friction="1.0 .005 .0001",
    )
    A(
        root.find(".//body[@name='hand']"),
        "site",
        name="tcp",
        pos="0 0 .103",
        size=".002",
        rgba="0 0 0 0",
    )
    camera(w, "overview", [0.89, -0.63, 0.75], [0.47, 0, 0.09], 39)
    camera(w, "top", [0.48, 0, 1.05], [0.48, 0.00001, 0], 34)
    ys = rng.permutation([-0.18, -0.06, 0.06, 0.18])
    for k, y in zip("JEPA", ys):
        xy = np.array([0.37, y]) + rng.uniform(-0.014, 0.014, 2)
        letter(w, k, xy, rng.uniform(-0.55, 0.55))
        # Subtle goal area, non-colliding visual outline; not a surrogate object.
        for j in [-1, 1]:
            A(
                w,
                "geom",
                type="box",
                pos=[GOAL[k][0] + j * 0.025, GOAL[k][1], 0.0002],
                size=[0.0008, 0.031, 0.0002],
                rgba=".65 .65 .66 .35",
                contype=0,
                conaffinity=0,
            )
            A(
                w,
                "geom",
                type="box",
                pos=[GOAL[k][0], GOAL[k][1] + j * 0.031, 0.0002],
                size=[0.025, 0.0008, 0.0002],
                rgba=".65 .65 .66 .35",
                contype=0,
                conaffinity=0,
            )
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
