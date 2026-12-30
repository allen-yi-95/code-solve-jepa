"""Optional physically held bimanual cube variant, two Panda arms; no fixture."""

import copy
from xml.etree import ElementTree as ET
import numpy as np
import mujoco as mj
from benchmark import HERE, add as A, camera


def model(seed):
    rng = np.random.default_rng(seed)
    root = ET.parse(HERE / "robot-stock/panda.xml").getroot()
    root.find("compiler").set("meshdir", str(HERE / "robot-stock/assets"))
    root.remove(root.find("keyframe"))
    root.find("option").set("timestep", ".002")
    w = root.find("worldbody")
    base = w.find("body")
    A(
        base.find(".//body[@name='hand']"),
        "site",
        name="tcp",
        pos="0 0 .103",
        size=".002",
        rgba="0 0 0 0",
    )

    def prefix(node):
        n = copy.deepcopy(node)
        for x in n.iter():
            for k in [
                "name",
                "joint",
                "joint1",
                "joint2",
                "body1",
                "body2",
                "tendon",
                "site",
                "geom1",
                "geom2",
            ]:
                if k in x.attrib:
                    x.attrib[k] = "b_" + x.attrib[k]
        return n

    b = prefix(base)
    b.set("pos", "1.06 0 0")
    b.set("quat", "0 0 0 1")
    w.append(b)
    for section in ["tendon", "equality", "actuator", "contact"]:
        root.find(section).extend([prefix(x) for x in list(root.find(section))])
    A(w, "light", pos="1 -.6 1.8", dir="-.3 .2 -1", diffuse=".8 .8 .8")
    A(
        w,
        "geom",
        name="table",
        type="plane",
        size="2 2 .01",
        rgba=".83 .84 .82 1",
        friction="1 .005 .0001",
    )
    camera(w, "overview", [0.65, -1.15, 0.75], [0.53, 0, 0.20], 43)
    p = np.array([0.53, 0]) + rng.uniform(-0.012, 0.012, 2)
    A(
        w,
        "geom",
        name="pedestal",
        type="box",
        size=[0.022, 0.022, 0.05],
        pos=[*p, 0.05],
        rgba=".45 .45 .46 1",
    )
    b = A(w, "body", name="cube_base", pos=[*p, 0.1005])
    A(b, "freejoint")
    # 27 individually visible and collidable cubies; gaps between pieces,
    # two lower layers on the rigid core, top 9 on the passive face hinge.
    # 3 x 3 x 3 of approximately 18 mm pitch, rather than one box with decals.
    pitch = 0.018
    half = 0.0087

    def cubie(parent, i, j, k, z):
        x, y = i * pitch, j * pitch
        A(
            parent,
            "geom",
            name=f"cubie_{i+1}_{j+1}_{k}",
            type="box",
            size=[half] * 3,
            pos=[x, y, z],
            mass=0.0045,
            rgba=".045 .048 .05 1",
            friction="2.5 .025 .003",
            condim=6,
        )

        def sticker(pos, size, col):
            A(
                parent,
                "geom",
                type="box",
                size=size,
                pos=pos,
                rgba=col,
                mass=0,
                contype=0,
                conaffinity=0,
            )

        if i == 1:
            sticker(
                [x + half + 0.0002, y, z], [0.00025, 0.0078, 0.0078], ".77 .10 .13 1"
            )
        if i == -1:
            sticker(
                [x - half - 0.0002, y, z], [0.00025, 0.0078, 0.0078], ".96 .48 .06 1"
            )
        if j == 1:
            sticker(
                [x, y + half + 0.0002, z], [0.0078, 0.00025, 0.0078], ".10 .56 .27 1"
            )
        if j == -1:
            sticker(
                [x, y - half - 0.0002, z], [0.0078, 0.00025, 0.0078], ".12 .39 .83 1"
            )
        if k == 2:
            sticker(
                [x, y, z + half + 0.0002], [0.0078, 0.0078, 0.00025], ".93 .83 .15 1"
            )
        if k == 0:
            sticker(
                [x, y, z - half - 0.0002], [0.0078, 0.0078, 0.00025], ".91 .91 .91 1"
            )

    for k in range(2):
        for i in [-1, 0, 1]:
            for j in [-1, 0, 1]:
                cubie(b, i, j, k, 0.009 + k * pitch)
    c = A(b, "body", name="face", pos="0 0 .0365")
    A(
        c,
        "joint",
        name="face_turn",
        type="hinge",
        axis="0 0 1",
        limited="false",
        damping=".025",
        frictionloss=".006",
        armature=".00003",
    )
    for i in [-1, 0, 1]:
        for j in [-1, 0, 1]:
            cubie(c, i, j, 2, 0.009)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
