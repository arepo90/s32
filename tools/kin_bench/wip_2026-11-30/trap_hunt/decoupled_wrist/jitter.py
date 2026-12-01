"""Clean-stop check on the spec BLOCKED_* cases: 1 s of the ramped command; measures
jerky ticks (>30 rad/s^2), velocity sign reversals (|qd|>0.05 both sides) per joint,
residual speed in the last 0.3 s, and off-direction motion after the arm has stopped progressing.
usage: jitter.py <solver.py> [params]"""
import json, sys
import numpy as np
S = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, S + '/bench'); sys.path.insert(0, S + '/trap')
import run as br, trapfind as tf
from kin import ArmKin, rot_log
def task(c):
    kin = tf._kin(); mod = tf._RUN.setdefault('mod', br.load_solver(tf._RUN['path']))
    s = mod.make_solver(kin, br.DT, **tf._RUN['params_in'])
    q = np.array(c['q0'], float); s.reset(q.copy())
    Rw = kin.R_world_base; tgt = np.concatenate([Rw.T @ np.array(c['v_world']), Rw.T @ np.array(c['w_world'])])
    cmd = np.zeros(6); qds = []; al = []; of = []
    for t in range(100):
        cmd = np.concatenate([br.ramp(cmd[:3], tgt[:3], br.A_LIN), br.ramp(cmd[3:], tgt[3:], br.A_ANG)])
        qn = np.asarray(s.step(q.copy(), cmd.copy()), float)
        Ta, Tb = kin.fk(q), kin.fk(qn)
        xa = tf.WT @ np.concatenate([(Tb[:3, 3] - Ta[:3, 3]), rot_log(Tb[:3, :3] @ Ta[:3, :3].T)]) / br.DT
        wc = tf.WT @ cmd; ch = wc / np.linalg.norm(wc)
        a = float(xa @ ch); al.append(a); of.append(float(np.linalg.norm(xa - a * ch)))
        qds.append((qn - q) / br.DT); q = qn
    qd = np.array(qds); qdd = np.abs(np.diff(qd, axis=0)).max(axis=1) / br.DT
    flips = 0
    for j in range(6):
        v = qd[30:, j]; sgn = np.sign(np.where(np.abs(v) > 0.05, v, 0)); sgn = sgn[sgn != 0]
        flips += int(np.sum(sgn[1:] != sgn[:-1]))
    tail = slice(70, 100)
    return dict(id=c['id'], jerky=int((qdd > 30).sum()), qdd_pk=float(qdd.max()), flips=flips,
                tail_speed=float(np.abs(qd[tail]).max()), tail_along=float(np.mean(al[70:]) / 0.15),
                tail_off=float(np.mean(of[70:]) / 0.15))
if __name__ == '__main__':
    path = sys.argv[1]; params = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    tf._RUN['path'], tf._RUN['params_in'] = path, params
    db = json.load(open(tf.CASES_PATH)); cf = db['configs']
    cs = [c for c in db['cases'] if c['label'] in ('BLOCKED_LIMIT', 'BLOCKED_WORKSPACE')]
    for c in cs: c['q0'] = cf[c['cfg']]['q0']
    res = tf.pmap(task, cs, 2)
    lab = {c['id']: c['label'] for c in cs}
    for L in ('BLOCKED_LIMIT', 'BLOCKED_WORKSPACE'):
        r = [x for x in res if lab[x['id']] == L]
        stopped = [x for x in r if x['tail_along'] < 0.15]
        print(f"{L}: n={len(r)} jerky_cases={sum(x['jerky'] > 0 for x in r)} max_qdd={max(x['qdd_pk'] for x in r):.1f} "
              f"flip_cases(>=3)={sum(x['flips'] >= 3 for x in r)} | stopped(tail along<0.15)={len(stopped)}: "
              f"tail_off mean={np.mean([x['tail_off'] for x in stopped]):.3f} max={max(x['tail_off'] for x in stopped):.3f} "
              f"tail_off>0.1: {sum(x['tail_off'] > 0.1 for x in stopped)} tail_speed>0.05: {sum(x['tail_speed'] > 0.05 for x in stopped)}")
        bad = sorted(r, key=lambda x: -(x['flips'] + 10 * x['jerky']))[:6]
        print('   worst', [(x['id'], x['flips'], x['jerky'], round(x['tail_off'], 3), round(x['tail_along'], 3)) for x in bad])
        mv = sorted([x for x in stopped if x['tail_off'] > 0.1], key=lambda x: -x['tail_off'])[:6]
        print('   stopped-but-sliding', [(x['id'], round(x['tail_off'], 3), round(x['tail_speed'], 3)) for x in mv])
