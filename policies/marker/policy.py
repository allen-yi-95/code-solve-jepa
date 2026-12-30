"""Encoder servo and stereo pick-and-insert. No simulator imports."""
import numpy as np
from scipy.spatial.transform import Rotation
from kinematics import fk, ik, LIMITS
from vision import axis_xy

DOWN = Rotation.from_euler("x", np.pi)


class Policy:
    def __init__(self, task):
        self.flow = None

    def act(self, obs):
        if self.flow is None:
            self.flow = self.execute(obs)
            return next(self.flow)
        return self.flow.send(obs)

    def drive(self, q, steps=10, views=()):
        path = np.linspace(self.ref, q, steps+1)[1:]
        self.ref = q.copy()
        for row in path:
            self.filtered += .02*(row-self.filtered)
        ctrl = np.empty((steps,8))
        ctrl[:,:7] = np.clip(path + self.trim, *LIMITS)
        ctrl[:,7] = self.gripper
        self.obs = yield dict(ctrl=ctrl, steps=steps, views=list(views))
        self.encoder = self.obs["q"][0].copy()
        # Integrate residual joint tracking error, using a low-pass reference
        # so normal servo lag during motion does not build a false offset.
        err = self.filtered - self.encoder[:7]
        self.trim = np.clip(self.trim + .09 * err, -.018, .018)

    def hold(self, frames):
        for _ in range(frames):
            yield from self.drive(self.ref)

    def move(self, target, seconds):
        p, r, _ = fk(self.encoder)
        angle = (DOWN*r.inv()).as_rotvec()
        count = round(seconds*50)
        for i in range(1,count+1):
            t = i/count
            s = t*t*(3-2*t)
            point = p + s*(target-p)
            yield from self.drive(ik(self.ref, point, Rotation.from_rotvec(s*angle)*r))
        yield from self.hold(12)

    def grasped(self):
        return .010 < self.encoder[7:9].sum() < .025

    def execute(self, obs):
        self.encoder = obs['q'][0].copy()
        self.filtered = self.ref = self.encoder[:7].copy()
        self.trim = np.zeros(7)
        self.gripper = 255
        yield from self.drive(self.ref, views=("front","side"))
        pen = axis_xy(self.obs, False)
        receiver = axis_xy(self.obs, True)
        hover = np.array([*pen,.177])
        yield from self.move(hover,1.4)
        yield from self.move(np.array([*pen,.0815]),.8)
        self.gripper = 0
        yield from self.hold(22)
        yield from self.move(hover,1.05)
        if self.grasped():
            distance = np.linalg.norm(receiver-pen)
            yield from self.move(np.array([*receiver,.173]), max(1.35,distance/.19))
        if self.grasped():
            bottom = np.array([*receiver,.104])
            yield from self.move(bottom,1.05)
            for _ in range(12):
                tcp = fk(self.encoder)[0]
                if np.linalg.norm(tcp-bottom) < .001:
                    break
                yield from self.hold(1)
        self.gripper = 255
        yield from self.hold(22)
        yield from self.move(fk(self.encoder)[0]+[0,0,.10],.8)
        yield from self.hold(50)
        yield dict(done=True)

