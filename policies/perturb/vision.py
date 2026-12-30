"""Estimate shape pose from visible RGB silhouettes and calibrated rays only."""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from scipy.optimize import minimize
from scipy.optimize import linear_sum_assignment
from arm import wrap

def rot(a):
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,-s],[s,c]])

# Body-frame design drawings in mm. Nominal dimensions, not sampled scene poses.
def arc(x,y,r,h,lo,hi):
    t=np.linspace(lo,hi,15)
    return list(zip(x+r*np.cos(t),y+h*np.sin(t)))
OUTLINES={
 'J':[[(14,23)]+arc(0,-12,14,11,0,-np.pi)],
 'E':[[(-15,-23),(-15,23),(15,23)],[(-15,0),(10,0)],[(-15,-23),(15,-23)]],
 'P':[[(-14,-23),(-14,23)]+arc(2,10,13,13,np.pi/2,-np.pi/2)+[(-14,-3)]],
 'A':[[(-17,-23),(0,23),(17,-23)],[(-9,-2),(9,-2)]]}

def template(paths):
    line=[]
    for path in paths:
        for a,b in zip(path,path[1:]):
            line.extend(np.linspace(a,b,2+int(2*np.linalg.norm(np.subtract(a,b)))))
    grid=np.mgrid[-28:29,-31:32].reshape(2,-1).T
    tree=cKDTree(line)
    points=grid[tree.query(grid)[0]<3.6]
    return points.mean(0),tree,points
SHAPES={k:template(v) for k,v in OUTLINES.items()}

def estimate(cloud,k):
    ctr,tree,points=SHAPES[k]
    mu=cloud.mean(0)
    small=cloud[::max(1,len(cloud)//110)]
    def err(a):
        sample=(small-mu)@rot(a)+ctr
        d=tree.query(sample)[0]
        return np.mean(np.maximum(d-3,0)**2)
    a=min(np.arange(-np.pi,np.pi,np.pi/18),key=err)
    t=mu-rot(a)@ctr
    return err(a),np.r_[t,a]

def refine(cloud,k,x):
    ctr,tree,points=SHAPES[k]
    actual=cKDTree(cloud)
    # Symmetric registration keeps a single long stroke from dominating the fit.
    def cost(z):
        R=rot(z[2])
        sample=(cloud-z[:2])@R
        d=np.maximum(tree.query(sample)[0]-3.4,0)
        reverse=actual.query(points@R.T+z[:2])[0]
        return np.mean(np.minimum(9,d)**2)+np.mean(np.minimum(9,reverse)**2)
    simplex=np.vstack((x,x+np.diag([1.,1.,.05])))
    res=minimize(cost,x,method="Nelder-Mead",options=dict(initial_simplex=simplex,maxiter=55,xatol=.008,fatol=.0001))
    return res.x[:2]/1000,wrap(res.x[2]),res.fun

def letters(rgb,plane):
    rgb=rgb.astype(float)
    sat=rgb.max(2)-rgb.min(2)
    mask=(sat>28)&(sat>rgb.max(2)*.23)
    labels,_=nd.label(nd.binary_closing(mask,iterations=1))
    clouds=[]
    for n,s in enumerate(nd.find_objects(labels),1):
        if s is None:continue
        i,j=s
        if min(i.stop-i.start,j.stop-j.start)<6:continue
        v,u=np.where(labels[s]==n)
        if len(u)<60:continue
        cloud=plane(u+j.start,v+i.start,.009)*1000
        if 29<np.max(np.ptp(cloud,axis=0))<79:clouds.append(cloud)
    if not clouds:return {}
    keys=list(SHAPES)
    options=[[estimate(c,k) for k in keys] for c in clouds]
    pairs=linear_sum_assignment([[v[0] for v in row] for row in options])
    return {keys[j]:refine(clouds[i],keys[j],options[i][j][1]) for i,j in zip(*pairs)}
