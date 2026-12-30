"""Camera/encoder-only manipulation. The public JEPA instruction defines the targets."""
import numpy as np
from arm import fk,solve,wrap,top,HOME,R
from vision import rot,letters

GOALS={k:np.array([.56,y]) for k,y in zip('JEPA',[-.18,-.06,.06,.18])}
PINCH={'J':(.014,-.004,np.pi/2),'E':(.001,0,0),'P':(-.006,.023,0),'A':(-.014,-.015,np.arctan2(.046,.017))}
PARK=HOME.copy()
PARK[0]=1.18

class Policy:
    def __init__(self,task):
        self.task=task
        self.flow=None
        self.force=False

    def act(self,obs):
        self.obs=obs
        if self.flow is None:
            self.u=np.column_stack((obs['q'][:,:7],np.full(len(obs['q']),255.)))
            self.flow=self.cube() if self.task=='cube' else self.word()
        return next(self.flow,{'done':True})

    def hold(self,n,views=(),**extra):
        command=dict(ctrl=self.u.flatten().tolist(),steps=int(n),views=list(views),**extra)
        if self.force:command['force']=[1]
        yield command

    def joint(self,target,seconds=1.45,side=0):
        start=self.obs['q'][side,:7].copy()
        n=int(25*seconds)
        for t in np.linspace(1/n,1,n):
            self.u[side,:7]=start+t*t*(3-2*t)*(target-start)
            yield from self.hold(20)
        yield from self.hold(110)

    def move(self,xyz,r,seconds=None,side=0):
        q=self.obs['q'][side,:7];p,a=fk(q,side)
        dr=(r*a.inv()).as_rotvec()
        duration=seconds or max(.55,np.linalg.norm(xyz-p)/.23,np.linalg.norm(dr)/1.8)
        n=max(9,round(25*duration))
        for t in np.linspace(1/n,1,n):
            s=t*t*(3-2*t)
            self.u[side,:7]=solve(self.u[side,:7],side,p+s*(xyz-p),R.from_rotvec(s*dr)*a)
            yield from self.hold(20)
        yield from self.hold(100)

    def grip(self,value,side=0):
        self.u[side,7]=value
        yield from self.hold(250)

    def plane(self,u,v,z):
        c=self.obs['cameras']['top']
        rays=np.stack((u,v,np.ones_like(u)),axis=1)@np.linalg.inv(c['K']).T@c['R']
        return c['eye'][:2]+rays[:,:2]*((z-c['eye'][2])/rays[:,2:])

    def observe(self):
        return letters(self.obs['rgb']['top'],self.plane)

    def transfer(self,k,pose):
        pos,yaw,_=pose
        x,y,ang=PINCH[k]
        start=pos+rot(yaw)@[x,y]
        target=GOALS[k]+[x,y]
        a=wrap(yaw+ang)
        if abs(a)>np.pi/2:a-=np.sign(a)*np.pi
        # Choose a half-turn-equivalent grasp that permits unwinding to zero.
        if abs(a-yaw)>2.7:a-=np.sign(a-yaw)*np.pi
        yield from self.move([*start,.10],top(a))
        if k in 'EA':yield from self.grip(76 if k=='A' else 57)
        yield from self.move([*start,.0105],top(a),.66)
        yield from self.grip(0)
        if sum(self.obs['q'][0,7:])>.001:
            via=[]
            if abs(pos[1]-GOALS[k][1])>.042 and pos[0]<.46:
                via=[np.array([.468,pos[1]]),np.array([.468,GOALS[k][1]])]
            for pt in via:
                p,_=fk(self.obs['q'][0])
                yield from self.move([*(pt+start-pos),.0105],top(a),max(.65,np.linalg.norm(pt-p[:2])/.095))
            p,_=fk(self.obs['q'][0])
            yield from self.move([*target,.0105],top(a-yaw),max(.75,np.linalg.norm(target-p[:2])/.09,abs(yaw)/1.2))
        yield from self.grip((76 if k=='A' else 57) if k in 'EA' else 255)
        p,r=fk(self.obs['q'][0])
        yield from self.move([*p[:2],.13],r,.63)
        if k in 'EA':yield from self.grip(255)
        yield from self.joint(PARK,1.7)

    def word(self):
        yield from self.joint(PARK)
        monitored=False
        attempts={k:0 for k in GOALS}
        for _ in range(16):
            yield from self.hold(75,['top'])
            seen=self.observe()
            if len(seen)!=4:return
            pending=[k for k,(xy,yaw,err) in seen.items() if np.linalg.norm(xy-GOALS[k])>.0066 or abs(yaw)>.135]
            if not pending:
                if self.task!='perturb' or monitored:return
                monitored=True
                yield from self.hold(90,monitor=True)
                for t in range(35):
                    yield from self.hold(175,['top'])
                    now=self.observe()
                    if any(np.linalg.norm(xy-GOALS[k])>.016 for k,(xy,_,_) in now.items()):
                        yield from self.hold(300)
                        break
                else:return
                continue
            k=min(pending,key=lambda k:attempts[k]+abs(seen[k][0][1]-GOALS[k][1]))
            attempts[k]+=1
            yield from self.transfer(k,seen[k])

    def face(self,z):
        # Top stickers are ordinary visible yellow paint. Their grid gives
        # orientation modulo 90 degrees, unlike a hidden hinge reading.
        r,g,b=self.obs['rgb']['top'].astype(float).transpose(2,0,1)
        v,u=np.where((r>b+40)&(g>b+35)&(r>85))
        if len(u)<250:return None
        pts=self.plane(u,v,z)
        center=np.median(pts,axis=0)
        pts=pts[np.linalg.norm(pts-center,axis=1)<.046]
        center=pts.mean(0)
        x,y=(pts-center).T
        yaw=np.angle(-np.mean((x+1j*y)**4))/4
        return center,yaw

    def cube(self):
        yield from self.joint(PARK)
        yield from self.hold(20,['top'])
        estimate=self.face(.154)
        if estimate is None:return
        center,a=estimate
        aim=np.r_[center,.110]
        ax=np.r_[np.cos(a),np.sin(a),0.]
        side=R.from_euler('z',a)*R.from_matrix([[0,0,-1],[0,-1,0],[-1,0,0]])
        yield from self.move(aim+ax*.16+[0,0,.10],side,1.5,1)
        yield from self.move(aim+ax*.10,side,1.1,1)
        yield from self.move(aim,side,1.2,1)
        yield from self.grip(0,1)
        if sum(self.obs['q'][1,7:])<.034:return
        self.force=True
        for f in np.linspace(2.7,16,20):
            self.u[1,7]=-f
            yield from self.hold(15)
        old,_=fk(self.obs['q'][1],1)
        yield from self.move(aim+[0,0,.135],side,3.,1)
        if sum(self.obs['q'][1,7:])<.034:return
        yield from self.hold(60,['top'])
        raised,_=fk(self.obs['q'][1],1)
        z=.154+raised[2]-old[2]
        estimate=self.face(z)
        if estimate is None:return
        xy,yaw=estimate
        yield from self.joint(HOME,1.5)
        grasp=np.r_[xy,z-.002]
        yield from self.move(grasp+[0,0,.119],top(yaw),1.3)
        yield from self.move(grasp,top(yaw),1.2)
        yield from self.grip(0)
        # The face can slip down in the carrying hand. On an empty pinch,
        # release first, then probe lower, within one layer pitch, by encoder.
        for _ in range(2):
            if sum(self.obs['q'][0,7:])>.034:break
            yield from self.grip(255)
            grasp[2]-=.006
            yield from self.move(grasp,top(yaw),.4)
            yield from self.grip(0)
        for _ in range(14):
            p,r=fk(self.obs['q'][0])
            opening=sum(self.obs['q'][0,7:])
            if opening<.025:break
            current=np.arctan2(r.as_matrix()[1,0],r.as_matrix()[0,0])
            remaining=wrap(yaw+np.pi/2-current)
            if abs(remaining)<.025:break
            yield from self.move(grasp,top(current+np.clip(remaining,-.17,.17)),.50)
        yield from self.grip(255)
        p,r=fk(self.obs['q'][0])
        yield from self.move(p+[0,0,.13],r,1.2)
        yield from self.hold(200)
