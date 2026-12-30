"""Static scene helpers for the trusted simulator."""

from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np

HERE = Path(__file__).resolve().parent
COLORS = {
    "J": ".08 .5 .85 1",
    "E": ".13 .72 .39 1",
    "P": ".82 .19 .31 1",
    "A": ".94 .68 .1 1",
}


def v(x):
    return " ".join(map(str, x))


def add(parent, tag, **kw):
    return ET.SubElement(
        parent,
        tag,
        {
            k: v(x) if isinstance(x, (tuple, list, np.ndarray)) else str(x)
            for k, x in kw.items()
        },
    )


def camera(w, name, eye, target, fov):
    z = np.array(eye) - target
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    add(w, "camera", name=name, pos=eye, xyaxes=np.r_[x, np.cross(z, x)], fovy=fov)
