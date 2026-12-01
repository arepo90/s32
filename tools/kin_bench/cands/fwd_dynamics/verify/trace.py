"""Per-tick trace of a scenario: along/off per tick, q, which joints at limits."""
import sys, os, json, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
sys.path.insert(0, os.path.join(ROOT, 'bench')); sys.path.insert(0, os.path.join(ROOT, 'holdout'))
from kin import ArmKin, rot_log
import run, scenarios
kin = ArmKin()
def trace(solver_path, sc, every=10, t0=0, t1=1e9, dt=0.01, params={}):
    mod = run.load_solver(solver_path)
    s = mod.make_solver(kin, dt, **params)
    q = np.asarray(sc['q0'], float).copy(); s.reset(q.copy())
    Rw = kin.R_world_base; WT = np.diag([1,1,1,.25,.25,.25])
    cmd = np.zeros(6); t = 0; rows=[]
    for si,(dur,vw,ww) in enumerate(sc['segs']):
        tgt = np.concatenate([Rw.T@vw, Rw.T@ww])
        for k in range(int(round(dur/dt))):
            cmd = np.concatenate([run.ramp(cmd[:3],tgt[:3],1.5*dt/0.01) if False else run.ramp(cmd[:3],tgt[:3],1.5), run.ramp(cmd[3:],tgt[3:],5.0)])
            qn = s.step(q.copy(), cmd.copy())
            Ta,Tb = kin.fk(q),kin.fk(qn)
            xa = np.concatenate([(Tb[:3,3]-Ta[:3,3])/dt, rot_log(Tb[:3,:3]@Ta[:3,:3].T)/dt])
            wa,wc = WT@xa, WT@cmd; nc=np.linalg.norm(wc)
            al = wa@wc/nc if nc>1e-9 else 0; of = np.linalg.norm(wa-al*wc/nc) if nc>1e-9 else np.linalg.norm(wa)
            sv = np.linalg.svd(WT@kin.jacobian(qn),compute_uv=False)[-1]
            if t0<=t<=t1 and k%every==0:
                atl = ''.join('L' if qn[i]-kin.lower[i]<1e-3 else ('U' if kin.upper[i]-qn[i]<1e-3 else '.') for i in range(6))
                print(f't={t:6.2f} s{si} along={al/max(nc,1e-9):+.2f} off={of/max(nc,1e-9):.2f} |c|={nc:.3f} smin={sv:.4f} lim={atl} q={np.round(qn,3)} qd={np.round((qn-q)/dt,2)} {getattr(s,"dbg","")}')
            q = qn; t += dt
    return q
if __name__ == '__main__':
    import importlib.util
    f = sys.argv[1]; name = sys.argv[2]; every=int(sys.argv[3]) if len(sys.argv)>3 else 10
    t0 = float(sys.argv[4]) if len(sys.argv)>4 else 0; t1 = float(sys.argv[5]) if len(sys.argv)>5 else 1e9
    if name.startswith('H:'):
        spec = importlib.util.spec_from_file_location('h', os.path.join(ROOT,'holdout/holdout_scenarios.py')); h=importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
        sc = h.build(kin)[name[2:]]
    else: sc = scenarios.build(kin)[name]
    trace(f, sc, every, t0, t1)
