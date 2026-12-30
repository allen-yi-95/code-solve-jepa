"""Panda kinematics from the public link dimensions. All lengths in metres."""
import numpy as np
from scipy.spatial.transform import Rotation as R

HOME=np.array([0.,-.35,0.,-2.2,0.,1.85,.78])
LO=np.array([-2.8973,-1.7628,-2.8973,-3.0718,-2.8973,-.0175,-2.8973])
HI=np.array([2.8973,1.7628,2.8973,-.0698,2.8973,3.7525,2.8973])
D=np.array([[0,0,.333],[0,0,0],[0,-.316,0],[.0825,0,0],[-.0825,.384,0],[0,0,0],[.088,0,0]])
TWIST=R.from_euler("x",np.array([0,-90,90,90,-90,90,90])[:,None],degrees=True).as_matrix()
Z=R.from_euler("z",-np.pi/4).as_matrix()
def wrap(a):return (a+np.pi)%(2*np.pi)-np.pi
def top(a):return R.from_euler("z",a)*R.from_euler("x",np.pi)
def fk(q,side=0,jac=False):
    t=np.array([1.06*side,0.,0.])
    r=np.diag([-1.,-1.,1.]) if side else np.eye(3)
    origins=[];axes=[]
    for d,twist,joint in zip(D,TWIST,R.from_euler("z",np.array(q[:7])[:,None]).as_matrix()):
        t=t+r@d
        r=r@twist@joint
        origins.append(t)
        axes.append(r[:,2])
    t=t+.210*r[:,2]
    a=R.from_matrix(r@Z)
    if not jac:return t,a
    return t,a,np.hstack((np.cross(axes,t-origins),np.asarray(axes))).T

def solve(q,side,target,rot):
    q=np.array(q[:7],float)
    for _ in range(55):
        p,a,J=fk(q,side,True)
        err=np.r_[target-p,(rot*a.inv()).as_rotvec()]
        if np.linalg.norm(err)<.00012:break
        step=J.T@np.linalg.solve(J@J.T+.00018*np.eye(6),err)
        q=np.clip(q+np.clip(step,-.105,.105),LO,HI)
    return q
