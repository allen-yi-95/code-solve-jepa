"""Online RGB feedback for a stem earbud. All motion uses joint feedback."""
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.interpolate import CubicSpline
from arm import inverse,forward,down,bound
from vision import initial,held


class Policy:
    def __init__(self,task):
        self.trim=np.zeros(7)
        self.runner=self.perform()

    def act(self,obs):
        self.q=obs["q"][0]
        self.speed=obs["dq"][0]
        self.images=obs["rgb"]
        self.cal=obs["cameras"]
        try:
            return next(self.runner)
        except StopIteration:
            return {"done":True}

    def hold(self,n,views=()):
        while n:
            steps=min(n,12)
            n-=steps
            # Encoder-only integral trim. Remove first-order tracking lag so
            # the integral mostly sees settled error instead of commanded motion.
            error=self.target-self.q[:7]-.1*self.speed[:7]
            self.trim=np.clip(self.trim+.32*np.clip(error,-.002,.002),-.014,.014)
            yield {"steps":steps,"ctrl":np.r_[bound(self.target+self.trim),self.opening],
                   "views":[] if n else list(views)}

    def path(self,fn,duration,lead=.09,rate=1):
        steps=round(duration/(.002*rate))
        times=np.linspace(0.,1.,round(duration/.02)+1)
        q=self.q[:7].copy()
        nodes=[q]
        for u in times[1:]:
            q=inverse(q,*fn(u))
            nodes.append(q)
        profile=CubicSpline(times,nodes,bc_type="clamped")(np.linspace(0,1,steps+1))
        commands=bound(self.trim+profile[1:]+lead*np.diff(profile,axis=0)/(.002*rate))
        ctrl=np.repeat(np.column_stack((commands,np.full(steps,self.opening))),rate,axis=0)
        for i in range(0,len(ctrl),500):
            window=ctrl[i:i+500]
            yield {"ctrl":window,"steps":len(window),"views":[]}
        self.target=nodes[-1]

    def move(self,x,r,duration):
        p,a,_=forward(self.q)
        delta=(r*a.inv()).as_rotvec()
        def line(u):
            w=u*u*(3-2*u)
            return p+w*(x-p),R.from_rotvec(w*delta)*a
        yield from self.path(line,duration)

    def squeeze(self):
        for i in range(220):
            gap=np.mean(self.q[7:])
            velocity=np.mean(self.speed[7:])
            self.opening=float(np.clip(255*(gap-.003+.04*velocity)/.04,0.,255.))
            yield from self.hold(1)
            if i>10 and self.q[7]<.009 and np.mean(self.speed[7:])>-.002:
                break
        self.opening=0.
        yield from self.hold(12)

    def perform(self):
        self.opening=255.
        self.target=self.q[:7]
        yield from self.hold(500)
        yield from self.hold(150,("front","side"))
        p,b,self.goal=initial(self.images,self.cal)
        axis=b.as_matrix()[:,2]
        yaw=np.arctan2(axis[1],axis[0])
        r=down(yaw)*R.from_euler("y",-1.09)
        g=p+.023*axis
        g[2]=0.0109
        self.opening=255.
        yield from self.move(g+[0.,0.,.09],r,.6)
        yield from self.hold(50)
        yield from self.move(g,r,.4)
        yield from self.hold(80)
        yield from self.squeeze()
        if self.q[7]<.0002:
            return
        end=self.goal+[0,0,.122]
        tilt=np.arccos(np.clip(axis[2],-1,1))
        upright=r*R.from_euler('y',tilt)
        bulb=(upright*r.inv()*b).as_matrix()[:,0]
        turn=np.arctan2(bulb[0],bulb[1])
        def swing(u):
            w=u*u*(3-2*u)
            v=min(u*1.18,1)
            branch=g+(end-g)*w
            branch[2]+=.055*np.sin(np.pi*u)**2
            return branch,r*R.from_euler('y',tilt*v*v*(3-2*v))
        yield from self.path(swing,.62,.04,3)
        yield from self.hold(35,("front","side"))
        wrist,rot,_=forward(self.q)
        stem=held(self.images,self.cal,wrist)
        if stem is None:return
        root,u=stem
        # If the wrist projects onto the stem end cap, translate to register
        # the tip without applying lateral torque to the already centered grip.
        # Outside that footprint, also bring the estimated axis upright.
        over_cap=np.linalg.norm((wrist-root)[:2])<=.0048
        adjust=R.identity() if over_cap else R.from_rotvec(np.cross(u,[0.,0.,1.]))
        goal_rot=adjust*rot
        offset=adjust.apply(wrist-root)
        for clearance,seconds in [(.020,0.34),(.005,.25)]:
            target=self.goal+offset+[0,0,clearance]
            yield from self.move(target,goal_rot,seconds)
            yield from self.hold(20)
            if self.q[7]<.0003:break
        if self.q[7]>.0003:
            self.opening=16.
            pos,rot,_=forward(self.q)
            def twist(u):
                w=u*u*(3-2*u)
                spin=R.from_euler('z',0.9*turn*w)
                disp=spin.apply(pos-self.goal)
                disp[1]-=0.008*w
                return self.goal+disp,spin*rot
            yield from self.path(twist,.53)
            yield from self.hold(30)
        self.opening=128.
        yield from self.hold(45)
        origin,rot,_=forward(self.q)
        yield from self.move(origin+[0,0,.115],rot,.6)
        yield from self.hold(500,("front","side"))
