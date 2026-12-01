"""Stop quality on BLOCKED_* (strict) cases where the solver is stuck (progress < 0.15):
off motion, jitter (joint velocity sign reversals), late creep, and which limits block.
usage: python3 stopq.py res.json solver.py [workers]"""
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SP = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(SP, 'bench'))
sys.path.insert(0, os.path.join(SP, 'trap'))
from kin import ArmKin, rot_log  # noqa: E402
import run as benchrun  # noqa: E402
import trapfind as tf  # noqa: E402

res = json.load(open(sys.argv[1]))['results']
SOLVER = sys.argv[2]
workers = int(sys.argv[3]) if len(sys.argv) > 3 else 2
db = json.load(open(os.path.join(SP, 'trap', 'cases.json')))
cases = {c['id']: c for c in db['cases']}
cfgs = db['configs']
sel = [r for r in res if r['label_strict'].startswith('BLOCKED') and r['progress'] < 0.15]


def task(rid):
    kin = ArmKin()
    mod = benchrun.load_solver(SOLVER)
    c = cases[rid]
    q = np.array(cfgs[c['cfg']]['q0'], float)
    q0 = q.copy()
    Rw = kin.R_world_base
    tgt = np.concatenate([Rw.T @ np.array(c['v_world']), Rw.T @ np.array(c['w_world'])])
    s = mod.make_solver(kin, 0.01)
    s.reset(q.copy())
    cmd = np.zeros(6)
    vs, offs, als, ncs = [], [], [], []
    for k in range(100):
        cmd = np.concatenate([benchrun.ramp(cmd[:3], tgt[:3], benchrun.A_LIN), benchrun.ramp(cmd[3:], tgt[3:], benchrun.A_ANG)])
        qn = np.asarray(s.step(q.copy(), cmd.copy()), float)
        Ta, Tb = kin.fk(q), kin.fk(qn)
        xa = tf.WT @ np.concatenate([Tb[:3, 3] - Ta[:3, 3], rot_log(Tb[:3, :3] @ Ta[:3, :3].T)])
        wc = tf.WT @ cmd * 0.01
        nc = np.linalg.norm(wc)
        al = float(xa @ wc) / nc
        offs.append(float(np.linalg.norm(xa - al * wc / nc)))
        als.append(al)
        ncs.append(nc)
        vs.append((qn - q) / 0.01)
        q = qn
    V = np.array(vs)
    rev = 0
    for j in range(6):
        v = V[:, j]
        sg = np.sign(np.where(np.abs(v) > 0.01, v, 0.0))
        nz = sg[sg != 0]
        rev += int(np.sum(nz[1:] != nz[:-1]))
    path = float(np.sum(np.abs(V)) * 0.01)
    T0, Tf = kin.fk(q0), kin.fk(q)
    net = float(np.linalg.norm(tf.WT @ np.concatenate([Tf[:3, 3] - T0[:3, 3], rot_log(Tf[:3, :3] @ T0[:3, :3].T)])))
    late = float(np.sum(np.abs(V[70:])) * 0.01)
    qdd = float(np.max(np.abs(np.diff(V, axis=0))) / 0.01)
    return dict(id=rid, rev=rev, path=path, net=net, off_sum=float(np.sum(offs)), cmd_sum=float(np.sum(ncs)),
                late=late, qdd=qdd, q_final=q.tolist())


if __name__ == '__main__':
    out = tf.pmap(task, [r['id'] for r in sel], workers)
    byid = {o['id']: o for o in out}
    print(f'{len(sel)} stuck BLOCKED_* cases')
    rev = np.array([o['rev'] for o in out])
    offr = np.array([o['off_sum'] / o['cmd_sum'] for o in out])
    late = np.array([o['late'] for o in out])
    path = np.array([o['path'] for o in out])
    print('joint-velocity reversals (|v|>0.01): mean %.2f, cases with >=3: %d, max %d' % (rev.mean(), (rev >= 3).sum(), rev.max()))
    print('off/cmd: mean %.3f p90 %.3f max %.3f' % (offr.mean(), np.percentile(offr, 90), offr.max()))
    print('joint path (rad, sum over joints, 1 s): mean %.3f p90 %.3f max %.3f' % (path.mean(), np.percentile(path, 90), path.max()))
    print('late creep (rad, last 0.3 s): mean %.4f p90 %.4f max %.4f' % (late.mean(), np.percentile(late, 90), late.max()))
    print('qdd peak max %.1f' % max(o['qdd'] for o in out))
    # what blocks it
    blk = Counter()
    for r in sel:
        c = cases[r['id']]
        pl = c['reach_rel']['past_limits'] if r['label_strict'] == 'BLOCKED_LIMIT' else ['workspace']
        blk[(r['label_strict'][8:], ','.join(pl) or '?')] += 1
    print('blocking limits (oracle relaxed IK goes past):', blk.most_common(25))
    lim = Counter()
    for r in sel:
        for j in cases[r['id']]['reach_rel']['past_limits']:
            lim[j] += 1
    print('per-limit counts:', lim.most_common())
    bad = sorted(out, key=lambda o: -o['rev'])[:8]
    for o in bad:
        r = next(x for x in sel if x['id'] == o['id'])
        print(f"  id={o['id']} {r['cat']} {r['cmd']} {r['label_strict']} rev={o['rev']} path={o['path']:.3f} off/cmd={o['off_sum'] / o['cmd_sum']:.3f} late={o['late']:.4f} near={r['near_limit']}")
    json.dump(out, open(os.path.join(HERE, 'stopq_' + os.path.basename(SOLVER).replace('.py', '') + '.json'), 'w'))
