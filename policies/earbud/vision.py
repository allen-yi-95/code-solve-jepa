"""Calibrated RGB silhouette fitting. Distances use public part dimensions in metres."""
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

theta=np.arange(64)*(2*np.pi/64)
directions=np.array([np.cos(theta),np.sin(theta)])

def pixel(camera,x):
    z=(np.asarray(x)-camera['eye'])@camera['R'].T@camera['K'].T
    return z[..., :2]/z[...,2:]

def components(rgb):
    red=rgb[:,:,0].astype(float)
    blue=rgb[:,:,2].astype(float)
    grey=(red>42)&(blue<1.24*red+16)
    labels,n=ndi.label(grey)
    found=[]
    for i,(sy,sx) in enumerate(ndi.find_objects(labels)):
        w,h=sx.stop-sx.start,sy.stop-sy.start
        if not 13<=min(h,w)<=110 or max(h,w)>125:continue
        y,x=np.nonzero(labels[sy,sx]==i+1)
        if len(y)<150:continue
        found.append(np.column_stack([x+sx.start,y+sy.start]))
    return found

def planes(cam,xy):
    offsets=(xy@directions).max(axis=0)
    # Correct finite pixel-center sampling for a binary contour.
    offsets+=.16
    normal=np.column_stack((directions.T,-offsets))@cam["K"]@cam["R"]
    normal/=np.linalg.norm(normal,axis=1)[:,None]
    return normal,normal@cam["eye"]

def ear_shape(u):
    # Support of the stem and two eccentric ellipsoids in the earbud frame.
    x,y,z=np.moveaxis(u,-1,0)
    rod=.0048*np.hypot(x,y)+np.maximum(.028*z,0.)
    bulb=.0065*x+.033*z+np.sqrt((.0095*x)**2+(.009*y)**2+(.0075*z)**2)
    joint=-.0008*x+.029*z+.006
    return np.maximum.reduce([rod,bulb,joint])

def case_shape(n):
    x,y,z=n.T
    base=.012*x+.025*abs(x)+.017*abs(y)+np.maximum(0,.006*z)
    wall=.012*x+.025*abs(x)+.014*abs(y)+.003*np.hypot(x,y)+.014*z+.011*abs(z)
    rim=.012*x+.021*abs(x)+.016*abs(y)+.025*z+.002*abs(z)
    lid=n@np.array([.012,.019,.04])+np.linalg.norm(
        n@R.from_euler("x",-.25).as_matrix()*[.027,.0035,.019],axis=1)
    return np.maximum.reduce([base,wall,rim,lid])

def initial(rgb,cameras):
    obj,box=[],[]
    for key in ("front","side"):
        blobs=sorted(components(rgb[key]),key=len)
        if len(blobs)<2:raise ValueError("unresolved silhouettes")
        obj.append(planes(cameras[key],blobs[-2]))
        box.append(planes(cameras[key],blobs[-1]))
    n,h=(np.concatenate(v) for v in zip(*box))
    b=least_squares(lambda p:(n[:,:2]@p+case_shape(n)-h)*1000,
                    np.linalg.lstsq(n[:,:2],h,rcond=None)[0],loss="soft_l1",f_scale=.35)
    goal=np.r_[b.x,.010]
    n,h=(np.concatenate(v) for v in zip(*obj))
    n=np.vstack([n,[0,0,-1.]])
    h=np.r_[h,0.]
    proj=np.linalg.pinv(n)
    def residual(rot):
        extent=ear_shape(n@rot)
        origin=proj@(h-extent)
        err=n@origin+extent-h
        err[-1]*=5
        return err*1000,origin
    candidates=[]
    for yaw in np.arange(-np.pi,np.pi,np.pi/12):
        for pitch,roll in [(1.24,0.),(1.52,np.pi/2),(1.52,-np.pi/2)]:
            a=R.from_euler("ZYZ",[yaw,pitch,roll])
            error,_=residual(a.as_matrix())
            candidates.append((np.linalg.norm(error),a))
    _,start=min(candidates,key=lambda k:k[0])
    result=least_squares(lambda v:residual(R.from_rotvec(v).as_matrix())[0],
                         start.as_rotvec(),loss="soft_l1",f_scale=.4)
    orient=R.from_rotvec(result.x)
    err,origin=residual(orient.as_matrix())
    if np.sqrt(np.mean(err**2))>1.3:raise ValueError("poor ear fit")
    return origin,orient,goal

def held(rgb,cameras,tcp):
    """Triangulate the exposed lower stem, allowing for circular end-cap projection."""
    blocks=[]
    hint=tcp-[0,0,.024]
    for k in ("front","side"):
        cam=cameras[k]
        x,y=np.rint(pixel(cam,hint)).astype(int)
        crop=rgb[k][y-30:y+20,x-25:x+26].astype(float)
        mask=(crop[:,:,0]>26)&(crop[:,:,2]<crop[:,:,0]*1.34+10)
        rows,cols=np.nonzero(mask)
        if len(rows)<30:return None
        # Find the lower stem above blue air, avoiding the case below.
        counts=np.bincount(rows,minlength=50)
        ends=[i for i in range(15,46) if counts[i-2:i+1].min()>=3 and counts[i+1:i+5].max()<=2]
        if not ends:return None
        last=ends[-1]
        include=(rows<=last)&(rows>=last-10)
        body=np.column_stack((cols[include]+x-25,rows[include]+y-30))
        t=np.linspace(0,np.pi,30)
        d=np.array([np.cos(t),np.sin(t)])
        offsets=(body@d).max(axis=0)+.21
        norm=np.column_stack([d.T,-offsets])@cam["K"]@cam["R"]
        norm/=np.linalg.norm(norm,axis=1)[:,None]
        blocks.append((norm,norm@cam["eye"]))
    n,h=(np.concatenate(v) for v in zip(*blocks))
    def unpack(a):
        v=np.r_[a[3:],1.]
        return a[:3],v/np.linalg.norm(v)
    def error(a):
        x,u=unpack(a)
        dot=n@u
        ext=.0048*np.sqrt(np.maximum(0,1-dot**2))+np.maximum(0,.007*dot)
        return np.r_[(n@x+ext-h)*1000,a[3:]*.75]
    fit=least_squares(error,np.r_[hint,0.,0.],loss="soft_l1",f_scale=.4)
    p,u=unpack(fit.x)
    if np.linalg.norm(p-hint)>.020 or u[2]<.7:return None
    return p,u
