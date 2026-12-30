"""Camera/encoder-only manipulation. The public JEPA instruction defines the targets."""
from servo import correct
import numpy as np
from arm import fk,solve,wrap,top,HOME,R
from vision import rot,letters

GOALS={k:np.array([.56,y]) for k,y in zip('JEPA',[-.18,-.06,.06,.18])}
PINCH={'J':(.014,.006,np.pi/2),'E':(.001,0,0),'P':(-.014,-.016,np.pi/2),'A':(-.014,-.015,np.arctan2(.046,.017))}
PARK=HOME.copy()
PARK[0]=1.18

class Policy:
    def __init__(self,task):
        self.task=task
        self.flow=None
        self.stationary=None

    def act(self,obs):
        self.obs=obs
        if self.flow is None:
            self.u=np.column_stack((obs['q'][:,:7],np.full(len(obs['q']),255.)))
            self.flow=self.word()
        command=next(self.flow,{"done":True})
        if command.get("monitor"):
            self.stationary=(command["ctrl"][:],obs["q"][0].copy())
        if self.stationary is not None:
            target,at_rest=self.stationary
            if command.get("ctrl")==target:
                # The arm remains parked with one fixed command until a new visual target.
                return correct(command,at_rest)
            self.stationary=None
        return correct(command,obs["q"][0])

    def hold(self,n,views=(),**extra):
        command=dict(ctrl=self.u.flatten().tolist(),steps=int(n),views=list(views),**extra)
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
        if k in 'EAPJ':yield from self.grip(76 if k=='A' else 57)
        yield from self.move([*start,.0105],top(a),.66)
        if k in 'PJ':
            # Nominal 7 mm stroke. Pads add 1 mm clearance per jaw.
            # Approach a straight section, with both jaws outside the stem.
            for value in np.linspace(self.u[0,7],4.,14):
                self.u[0,7]=value
                yield from self.hold(14)
                if sum(self.obs['q'][0,7:])<.004:break
            yield from self.hold(100)
        else:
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
        yield from self.grip((76 if k=='A' else 57) if k in 'EAPJ' else 255)
        p,r=fk(self.obs['q'][0])
        yield from self.move([*p[:2],.13],r,.63)
        if k in 'EAPJ':yield from self.grip(255)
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

