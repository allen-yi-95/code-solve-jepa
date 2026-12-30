"""Panda serial chain from published link and flange dimensions (SI)."""
import numpy as np
from scipy.spatial.transform import Rotation

LINKS = np.array([[0,0,.333],[0,0,0],[0,-.316,0],[.0825,0,0],
                  [-.0825,.384,0],[0,0,0],[.088,0,0]])
TWIST = Rotation.from_euler('x',np.array([0,-1,1,1,-1,1,1])[:,None]*np.pi/2).as_matrix()
FLANGE = Rotation.from_euler('z',-np.pi/4).as_matrix()
LIMITS = np.array([[-2.8973,2.8973],[-1.7628,1.7628],[-2.8973,2.8973],
                   [-3.0718,-.0698],[-2.8973,2.8973],[-.0175,3.7525],[-2.8973,2.8973]]).T


def fk(q):
    point = np.zeros(3)
    frame = np.eye(3)
    origins = np.empty((7,3))
    axes = np.empty((7,3))
    for i, rot in enumerate(Rotation.from_euler('z',q[:7,None]).as_matrix()):
        point += frame @ LINKS[i]
        frame = frame @ TWIST[i] @ rot
        axes[i] = frame[:,2]
        origins[i] = point
    point += .210 * frame[:,2]
    jac = np.hstack((np.cross(axes,point-origins), axes)).T
    return point, Rotation.from_matrix(frame @ FLANGE), jac


def ik(q, xyz, rot):
    q = q.copy()
    for _ in range(25):
        pos, current, j = fk(q)
        error = np.concatenate((xyz-pos, (rot*current.inv()).as_rotvec()))
        if np.linalg.norm(error) < .00004:
            break
        step = j.T @ np.linalg.solve(j@j.T + .0002*np.eye(6), error)
        q = np.clip(q + np.clip(step,-.1,.1), *LIMITS)
    return q

