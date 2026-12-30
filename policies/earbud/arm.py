"""Panda FK and DLS IK built from the public dimensions, no simulator."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

BOUNDS = np.array([[-2.8973,2.8973],[-1.7628,1.7628],[-2.8973,2.8973],
                   [-3.0718,-.0698],[-2.8973,2.8973],[-.0175,3.7525],[-2.8973,2.8973]])
LINKS=np.array([[0,0,.333],[0,0,0],[0,-.316,0],[.0825,0,0],[-.0825,.384,0],[0,0,0],[.088,0,0]])
FIXED=Rot.from_euler('x',np.array([0,-90,90,90,-90,90,90])[:,None],degrees=True).as_matrix()
HAND=Rot.from_euler('z',-np.pi/4).as_matrix()

def bound(q):
    return np.clip(q,*BOUNDS.T)

def forward(q):
    axes=np.empty((7,3))
    pivots=np.empty((7,3))
    x=np.zeros(3)
    r=np.eye(3)
    for i,j in enumerate(Rot.from_euler("z",q[:7,None]).as_matrix()):
        x=x+r@LINKS[i]
        pivots[i]=x
        r=r@FIXED[i]@j
        axes[i]=r[:,2]
    x=x+.210*r[:,2]
    jac=np.column_stack((np.cross(axes,x-pivots),axes)).T
    return x,Rot.from_matrix(r@HAND),jac

def inverse(q,x,r):
    a=q[:7].copy()
    for _ in range(16):
        pos,b,j=forward(a)
        error=np.concatenate((x-pos,(r*b.inv()).as_rotvec()))
        if np.linalg.norm(error)<1e-7:
            break
        delta=j.T@np.linalg.solve(j@j.T+.0001*np.eye(6),error)
        a=bound(a+np.clip(delta,-.12,.12))
    return a

def down(yaw):
    return Rot.from_euler("z",yaw)*Rot.from_euler("x",np.pi)
