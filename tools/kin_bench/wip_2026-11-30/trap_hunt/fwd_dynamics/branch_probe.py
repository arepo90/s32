"""Print the wrist-potential branch decision (phi, both candidate swings, costs) along a case."""
import json, math, sys
import numpy as np
S = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, S + '/bench')
from kin import ArmKin
import run as benchrun
solver_path, cid = sys.argv[1], int(sys.argv[2])
db = json.load(open(S + '/trap/cases.json')); c = db['cases'][cid]; q = np.array(db['configs'][c['cfg']]['q0'])
kin = ArmKin(); mod = benchrun.load_solver(solver_path); sv = mod.make_solver(kin, 0.01)
Rw = kin.R_world_base
tgt = np.concatenate([Rw.T @ np.array(c['v_world']), Rw.T @ np.array(c['w_world'])])
orig = sv._wrist_torque
def wt(qq, qd, z, e_rot):
    z4, z5, z6 = z[3], z[4], z[5]
    ep = e_rot - (e_rot @ z4) * z4; n = np.linalg.norm(ep)
    if n > 1e-9:
        eh = ep / n
        phi = math.atan2(float(z4 @ np.cross(z5, eh)), float(z5 @ eh))
        s46 = float(z4 @ z6); nv = np.zeros(6); nv[3], nv[5] = 1, -s46
        sv._probe = f'phi={phi:+.2f} alt={phi - math.copysign(math.pi, phi):+.2f} lost={abs(math.sin(phi)):.2f} s_null={nv @ qd / math.sqrt(2):+.2f} wsg={sv._wsg}'
    return orig(qq, qd, z, e_rot)
sv._wrist_torque = wt
sv.reset(q); cmd = np.zeros(6)
for k in range(100):
    cmd = np.concatenate([benchrun.ramp(cmd[:3], tgt[:3], benchrun.A_LIN), benchrun.ramp(cmd[3:], tgt[3:], benchrun.A_ANG)])
    sv._probe = ''
    q = sv.step(q.copy(), cmd.copy())
    if k % 8 == 0:
        print(k, np.round(q, 3).tolist(), sv.dbg, sv._probe)
