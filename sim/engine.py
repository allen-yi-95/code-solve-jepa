"""Trusted model and sensor boundary. Never import into a policy."""
import mujoco as mj
import numpy as np
import original
from calibration import W,H,cameras

TASKS = ('cube','letter','perturb','marker','earbud')

def make_model(meta):
    if meta['task'] not in TASKS or meta['distribution'] not in ('iid','broad'):
        raise ValueError('unknown scenario')
    return original.make_model(meta)[0]


class Sensor:
    def __init__(self, m):
        self.model = m
        self.view = mj.MjData(m)
        self.cal = cameras()
        m.vis.global_.offwidth = max(W,m.vis.global_.offwidth)
        m.vis.global_.offheight = max(H,m.vis.global_.offheight)
        self.renderer = mj.Renderer(m,height=H,width=W)

    def rgb(self, d, names):
        if not names:
            return {}
        # Only a normal opaque RGB render crosses the boundary. No segmentation or depth.
        self.view.qpos[:] = d.qpos
        mj.mj_forward(self.model,self.view)
        r = self.renderer
        r.update_scene(self.view,camera='overview')
        out = {}
        for name in names:
            c = self.cal[name]
            for camera in r.scene.camera:
                camera.pos[:] = c['eye']
                camera.forward[:] = c['R'][2]
                camera.up[:] = -c['R'][1]
                camera.frustum_center = 0
                camera.frustum_top = camera.frustum_near*H/(2*c['K'][1,1])
                camera.frustum_bottom = -camera.frustum_top
            out[name] = r.render().copy()
        return out

    def close(self):
        self.renderer.close()

from bridge import require

DT=.002
MAX_STEPS=150000


def action(a,task,m):
    require(type(a) is dict,'expected action dict')
    if a.get('done') is True:
        require(set(a)=={'done'},'terminal action must stand alone')
        return None
    require({'steps','ctrl'}<=a.keys()<= {'steps','ctrl','views','force','monitor'},'unknown action keys')
    n=a['steps']
    require(type(n) is int and 1<=n<=500,'bad hold length')
    v=a.get('views',[])
    require(type(v) is list and len(v)==len(set(v)) and set(v)<=set(cameras()),'unknown camera')
    f=a.get('force',[])
    require(type(f) is list and all(type(i) is int for i in f) and
            (not f or f=={'cube':[1],'earbud':[0]}.get(task)),'unsupported gripper mode')
    require(type(a.get('monitor',False)) is bool and (task=='perturb' or 'monitor' not in a),'bad monitor')
    ctrl=np.asarray(a['ctrl'])
    require(ctrl.dtype.kind in 'iuf' and np.isfinite(ctrl).all(),'bad controls')
    if ctrl.shape==(m.nu,):
        ctrl=np.tile(ctrl,(n,1))
    require(ctrl.shape==(n,m.nu),'control dimensions')
    return ctrl.astype(float), f, v


class World:
    def __init__(self,meta):
        self.meta=meta
        self.task=meta['task']
        self.n=2 if self.task=='cube' else 1
        self.m=m=make_model(meta)
        self.d=d=mj.MjData(m)
        self.stock={k:getattr(m,k).copy() for k in original.MODE_FIELDS}
        d.qpos[:9*self.n]=np.tile(original.HOME,self.n)
        d.ctrl[:]=np.tile(np.r_[original.HOME[:7],255.],self.n)
        mj.mj_forward(m,d)
        self.i=0
        self.mode=[]
        self.scheduled=None
        self.pre=self.perturb=None
        self.traces={k:[] for k in ('time','qpos','qvel','ctrl','mode','wrench')}
        self.state()
        self.advance(np.tile(d.ctrl,(200,1)),[])

    def state(self):
        self.traces['time'].append(self.d.time)
        for key in ('qpos','qvel'):
            self.traces[key].append(getattr(self.d,key).copy())

    def encoders(self):
        return [x[:9*self.n].copy().reshape(self.n,9) for x in (self.d.qpos,self.d.qvel)]

    def schedule(self,delay):
        require(self.task=='perturb' and self.scheduled is None,'second monitoring request')
        require(type(delay) is int and 300<=delay<=700,'bad disturbance delay')
        self.scheduled=self.i+delay

    def boundary(self):
        if self.scheduled is None:
            return
        age=self.i-self.scheduled
        m,d=self.m,self.d
        if age==0:
            self.pre=original.independent(self.task,m,d)
            if not self.pre['success']:
                self.perturb=dict(initial_valid=False,valid=False,shift_m=0.)
                return
            self.before=d.body('J').xpos.copy()
            b=m.body('J').id
            rng=np.random.default_rng(self.meta['seed'])
            f=m.body_mass[b]*rng.uniform(40,48)
            self.w=np.array([-f,f*rng.uniform(-.12,.12),0,0,0,0])
            d.xfrc_applied[b]=self.w
        if age in (35,235) and self.pre['success']:
            if age==35:
                d.xfrc_applied[m.body('J').id]=0
            else:
                mj.mj_forward(m,d)
                after=d.body('J').xpos.copy()
                shift=float(np.linalg.norm(self.before[:2]-after[:2]))
                self.perturb=dict(initial_valid=True,valid=shift>=.02,shift_m=shift,
                                  applied_wrench=self.w.tolist(),before_xyz_m=self.before.tolist(),
                                  after_xyz_m=after.tolist())

    def advance(self,rows,force):
        m,d=self.m,self.d
        require(self.i+len(rows)<=MAX_STEPS,'episode timeout')
        if force!=self.mode:
            for key,data in self.stock.items():
                getattr(m,key)[:]=data
            for arm in force:
                k=8*arm+7
                m.actuator_gainprm[k]=0
                m.actuator_gainprm[k,0]=1
                m.actuator_biasprm[k]=0
                m.actuator_ctrlrange[k]=m.actuator_forcerange[k]
            self.mode=list(force)
        lo,hi=m.actuator_ctrlrange.T
        require(np.all((lo<=rows)&(rows<=hi)),'out of range request')
        modes=[int(i in force) for i in range(self.n)]
        jid=m.body('J').id if self.task=='perturb' else None
        for ctrl in rows:
            d.ctrl[:]=ctrl
            self.traces['ctrl'].append(ctrl.copy())
            self.traces['mode'].append(modes)
            self.traces['wrench'].append(d.xfrc_applied[jid].copy() if jid is not None else np.zeros(6))
            mj.mj_step(m,d)
            self.i+=1
            require(np.isfinite(d.actuator_force).all() and np.isfinite(d.qpos).all() and
                    abs(d.time-DT*self.i)<1e-7,'integration failure')
            self.state()
            self.boundary()

    def score(self):
        metric=original.independent(self.task,self.m,self.d)
        ok=metric['success'] and (self.task!='perturb' or bool(self.perturb and self.perturb['valid']))
        return dict(success=bool(ok),independent=metric,pre_disturbance=self.pre,perturbation=self.perturb)
