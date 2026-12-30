"""Nominal Panda gravity torque from the encoders, expressed as position offsets."""
import numpy as np
from scipy.spatial.transform import Rotation as R

# Public link-frame data: origin translations, twists, link masses and COM offsets (SI).
D=np.array([[0,0,.333],[0,0,0],[0,-.316,0],[.0825,0,0],[-.0825,.384,0],[0,0,0],[.088,0,0]])
TWIST=R.from_euler('x',np.array([0,-90,90,90,-90,90,90])[:,None],degrees=True).as_matrix()
M=np.array([4.970684,.646926,3.228604,3.587895,1.225946,1.666555,.735522])
COM=np.array([[.003875,.002081,-.04762],[-.003141,-.02872,.003495],
              [.027518,.039252,-.066502],[-.05317,.104419,.027454],
              [-.011953,.041065,-.038437],[.060149,-.014117,-.010517],
              [.010517,-.004252,.061597]])
KP=np.array([4500.,4500.,3500.,3500.,2000.,2000.,2000.])
LOW=np.array([-2.8973,-1.7628,-2.8973,-3.0718,-2.8973,-.0175,-2.8973])
HIGH=np.array([2.8973,1.7628,2.8973,-.0698,2.8973,3.7525,2.8973])


def offset(q):
    p=np.zeros(3)
    r=np.eye(3)
    origins,axes,weighted=[],[],[]
    for d,twist,yaw,m,com in zip(D,TWIST,R.from_euler('z',q[:7,None]).as_matrix(),M,COM):
        p=p+r@d
        r=r@twist@yaw
        origins.append(p)
        axes.append(r[:,2])
        weighted.append(m*(p+r@com))
    # Hand and two identical, symmetrically opening stock fingers. No payload assumed.
    weighted[-1]+=.73*(p+r@[-.00707107,.00707107,.137])+.03*(p+r@[0,0,.1654])
    masses=M.copy()
    masses[-1]+=.76
    moments=np.cumsum(weighted[::-1],axis=0)[::-1]-np.cumsum(masses[::-1])[::-1,None]*origins
    torque=9.81*np.cross(axes,moments)[:,2]
    return torque/KP


def correct(command,q):
    if 'ctrl' in command:
        u=np.asarray(command['ctrl'],dtype=float).copy()
        u[...,:7]=np.clip(u[...,:7]+offset(q),LOW,HIGH)
        command['ctrl']=u
    return command
