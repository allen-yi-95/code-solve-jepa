"""Triangulate vertical axes from two ordinary calibrated RGB images."""
import numpy as np
from scipy import ndimage


def center_rows(image, cup):
    r, g, b = np.moveaxis(image.astype(np.int16), 2, 0)
    if cup:
        mask = (g*100 > r*115) & (g*100 > b*106) & (g > 14)
    else:
        mask = (r < 38) & (g < 38) & (b < 38)
    labels, _ = ndimage.label(mask)
    choices = []
    for k, (rows, cols) in enumerate(ndimage.find_objects(labels), 1):
        w = cols.stop - cols.start
        h = rows.stop - rows.start
        if not (16 < w < 80 and 42 < h < 240 and rows.start > 0):
            continue
        body = labels[rows,cols] == k
        # Densely filled black cap, or green rim with a shaded wall.
        spans = body.shape[1] - body.argmax(1) - body[:,::-1].argmax(1)
        score = np.count_nonzero(body[:45])
        if not cup and w > 45:
            continue
        choices.append((score, rows.start, cols.start, body, spans))
    if not choices:
        raise ValueError("no visible cup" if cup else "no visible cap")
    _, y, x, body, spans = max(choices, key=lambda item:item[0])
    # Rows near the top of each silhouette avoid the barrel/table shadow.
    indices = np.arange(len(spans))
    width = np.percentile(spans[:32],90)
    selected = (spans >= width*.94) & (indices < width*(.56 if cup else 1.5))
    v = y + indices[selected]
    u = x + body.argmax(1)[selected] + (spans[selected]-1)*.5
    if len(u) < 3:
        raise ValueError("occluded silhouette")
    return np.array([np.median(u), np.median(v), 1.])


def axis_xy(obs, cup):
    lines, offsets = [], []
    for view in ("front", "side"):
        c = obs["cameras"][view]
        uv = center_rows(obs["rgb"][view], cup)
        ray = c["R"].T @ np.linalg.solve(c["K"], uv)
        normal = np.array([-ray[1], ray[0]])
        lines.append(normal)
        offsets.append(normal @ c["eye"][:2])
    return np.linalg.solve(lines, offsets)

