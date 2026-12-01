"""Off-the-shelf PyKDL velocity IK (ROS 2 Humble python_orocos_kdl_vendor) driven as a servo.
mode='wdls' -> ChainIkSolverVel_wdls (fixed lambda, task weights), 'givens' -> ChainIkSolverVel_pinv_givens.
Only additions: uniform scaling to vmax and position clamp (what a minimal ROS node would do)."""
import numpy as np, PyKDL as K

class KdlServo:
    def __init__(self, kin, dt, mode='wdls', lam=0.05, L=0.25, eps=1e-5):
        self.kin, self.dt = kin, dt
        ch = K.Chain()
        for T, a in zip(kin.origins, kin.axes):
            R = K.Rotation(*[float(x) for x in T[:3, :3].reshape(-1)])
            ch.addSegment(K.Segment(K.Joint(K.Joint.Fixed), K.Frame(R, K.Vector(*map(float, T[:3, 3])))))
            ch.addSegment(K.Segment(K.Joint(K.Vector(0, 0, 0), K.Vector(*map(float, a)), K.Joint.RotAxis), K.Frame()))
        self.ch = ch
        if mode == 'wdls':
            self.s = K.ChainIkSolverVel_wdls(ch, eps, 150)
            self.s.setLambda(lam)
            Wx = np.diag([1, 1, 1, L, L, L]); self.s.setWeightTS([list(r) for r in Wx])
        else:
            self.s = K.ChainIkSolverVel_pinv_givens(ch)
        self.qa, self.qd = K.JntArray(6), K.JntArray(6)
    def reset(self, q0): pass
    def step(self, q, tw):
        for i in range(6): self.qa[i] = float(q[i])
        t = K.Twist(K.Vector(*map(float, tw[:3])), K.Vector(*map(float, tw[3:])))
        self.s.CartToJnt(self.qa, t, self.qd)
        qd = np.array([self.qd[i] for i in range(6)])
        if not np.all(np.isfinite(qd)): qd[:] = 0
        s = np.max(np.abs(qd) / self.kin.vmax)
        if s > 1: qd /= s
        return np.clip(q + qd * self.dt, self.kin.lower, self.kin.upper)

def make_solver(kin, dt, **p): return KdlServo(kin, dt, **p)
