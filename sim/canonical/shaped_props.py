"""Reference-shaped marker/pod case prototypes. Estimated dimensions, no source CAD."""

from xml.etree import ElementTree as ET
import numpy as np
import mujoco as mj
from benchmark import add as A, camera, HERE


def geom(b, typ, **kw):
    return A(b, "geom", type=typ, **kw)


def jaws(root):
    for side in ["left_finger", "right_finger"]:
        f = root.find(f".//body[@name='{side}']")
        for g in list(f.findall("geom")):
            f.remove(g)
        geom(
            f,
            "box",
            size=[0.007, 0.003, 0.021],
            pos=[0, 0.006, 0.022],
            rgba=".20 .21 .22 1",
            mass=0.022,
            friction="2 .025 .002",
            condim=6,
            group=2,
        )
        geom(
            f,
            "box",
            size=[0.007, 0.0025, 0.007],
            pos=[0, 0.0035, 0.046],
            rgba=".08 .09 .10 1",
            mass=0.008,
            friction="2 .035 .003",
            condim=6,
            group=2,
        )
    motor = root.find(".//general[@name='actuator8']")
    motor.set("gainprm", "0.0941176471 0 0")
    motor.set("biasprm", "0 -600 -30")
    motor.set("forcerange", "-35 35")


def ring(b, x, y, rad, base, height, color, n=24):
    geom(
        b, "cylinder", size=[rad + 0.0028, 0.002], pos=[x, y, base + 0.002], rgba=color
    )
    for th in np.linspace(0, 2 * np.pi, n, endpoint=False):
        rr = rad + 0.0018
        geom(
            b,
            "box",
            size=[0.0018, rr * np.tan(np.pi / n) + 0.0004, height / 2],
            pos=[x + rr * np.cos(th), y + rr * np.sin(th), base + 0.004 + height / 2],
            euler=[0, 0, th],
            rgba=color,
        )


def marker(w, p, q):
    b = A(w, "body", name="object", pos=[*p, 0.057])
    A(b, "freejoint", name="marker_free")
    geom(
        b,
        "cylinder",
        size=[0.009, 0.038],
        pos=[0, 0, -0.0175],
        mass=0.016,
        rgba=".90 .90 .85 1",
        friction="2 .025 .002",
        condim=6,
    )
    geom(
        b,
        "capsule",
        size=[0.0097, 0.017],
        pos=[0, 0, 0.030],
        mass=0.008,
        rgba=".035 .04 .045 1",
        friction="2 .025 .002",
        condim=6,
    )
    h = A(w, "body", name="socket", pos=[*q, 0])
    ring(h, 0, 0, 0.0132, 0, 0.054, ".45 .64 .54 1")


def earbud(w, p, q):
    # The asymmetric rounded speaker bulb, curved neck and capsule stem are
    # separate actual colliders. Estimated size close to a stem-type earbud.
    b = A(w, "body", name="object", pos=[*p, 0.001])
    A(b, "freejoint", name="pod_free")
    geom(
        b,
        "cylinder",
        size=[0.0048, 0.014],
        pos=[0, 0, 0.014],
        mass=0.006,
        rgba=".98 .97 .96 1",
        friction="2 .025 .002",
        condim=6,
    )
    geom(
        b,
        "ellipsoid",
        size=[0.0095, 0.009, 0.0075],
        pos=[0.0065, 0, 0.033],
        mass=0.008,
        rgba=".98 .97 .96 1",
        friction="2 .025 .002",
        condim=6,
    )
    geom(
        b,
        "ellipsoid",
        size=[0.006, 0.006, 0.006],
        pos=[-0.0008, 0, 0.029],
        mass=0.002,
        rgba=".98 .97 .96 1",
        friction="2 .025 .002",
        condim=6,
    )
    # Small dark acoustic vent, visual only, not a hidden bounding proxy.
    geom(
        b,
        "ellipsoid",
        size=[0.0005, 0.003, 0.003],
        pos=[0.0156, 0, 0.033],
        mass=0,
        rgba=".16 .17 .18 1",
        contype=0,
        conaffinity=0,
    )
    c = A(w, "body", name="socket", pos=[*q, 0])
    # Rounded rectangular case shell, two recessed socket bores. Each
    # opening remains physically hollow; outer sidewalls are colliders.
    col = ".94 .95 .96 1"
    geom(c, "box", size=[0.025, 0.017, 0.003], pos=[0.012, 0, 0.003], rgba=col)
    for x in [0, 0.024]:
        ring(c, x, 0, 0.0076, 0.006, 0.017, col, 24)
    # side walls along y with rounded corners
    for y in [-0.016, 0.016]:
        geom(c, "box", size=[0.025, 0.003, 0.011], pos=[0.012, y, 0.014], rgba=col)
    for x in [-0.013, 0.037]:
        geom(c, "box", size=[0.003, 0.014, 0.011], pos=[x, 0, 0.014], rgba=col)
        for y in [-0.014, 0.014]:
            geom(c, "cylinder", size=[0.003, 0.011], pos=[x, y, 0.014], rgba=col)
    geom(c, "box", size=[0.003, 0.013, 0.010], pos=[0.012, 0, 0.015], rgba=col)
    # Molded top surface surrounding the circular holes, with the openings
    # unoccupied. An outward-swept wall segment provides rounded profiles.
    for y in [-0.012, 0.012]:
        geom(c, "box", size=[0.021, 0.004, 0.002], pos=[0.012, y, 0.025], rgba=col)
    # Open lid, actual rounded ellipsoidal collision shape.
    geom(
        c,
        "ellipsoid",
        size=[0.027, 0.0035, 0.019],
        pos=[0.012, 0.019, 0.040],
        euler=[-0.25, 0, 0],
        rgba=col,
    )


def build(seed, task="marker"):
    rng = np.random.default_rng(seed)
    root = ET.parse(HERE / "robot-stock/panda.xml").getroot()
    root.find("compiler").set("meshdir", str(HERE / "robot-stock/assets"))
    root.remove(root.find("keyframe"))
    root.find("option").set("timestep", ".002")
    jaws(root)
    w = root.find("worldbody")
    A(w, "light", pos="1 -.6 1.8", dir="-.3 .2 -1", diffuse=".8 .8 .8")
    A(
        w,
        "geom",
        name="table",
        type="plane",
        size="2 2 .01",
        rgba=".91 .91 .90 1" if task == "marker" else ".07 .28 .83 1",
        friction="1 .005 .0001",
    )
    A(
        root.find(".//body[@name='hand']"),
        "site",
        name="tcp",
        pos="0 0 .103",
        size=".002",
        rgba="0 0 0 0",
    )
    camera(w, "overview", [0.85, -0.40, 0.50], [0.48, 0.02, 0.055], 34)
    p = np.array([0.42, -0.08]) + rng.uniform(-0.014, 0.014, 2)
    q = np.array([0.53, 0.09]) + rng.uniform(-0.01, 0.01, 2)
    (marker if task == "marker" else earbud)(w, p, q)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
