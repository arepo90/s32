"""Stop quality on BLOCKED_* cases: off motion and jitter once the arm stalls.
usage: blocked.py solver.py out.json [--label spec|strict]"""
import collections, json, sys
import numpy as np
S = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, S + '/bench'); sys.path.insert(0, S + '/trap')
from kin import ArmKin, rot_log
import run as benchrun
WT = np.diag([1, 1, 1, .25, .25, .25])
NAMES = ['J1', 'J2', 'J3', 'J4', 'J5', 'J6']
sp, outp = sys.argv[1], sys.argv[2]
key = 'label' if '--label' not in sys.argv or sys.argv[sys.argv.index('--label') + 1] == 'spec' else 'label_strict'
db = json.load(open(S + '/trap/cases.json')); kin = ArmKin(); mod = benchrun.load_solver(sp)
Rw = kin.R_world_base
res = []
for c in db['cases']:
    if not c[key].startswith('BLOCKED'):
        continue
    q = np.array(db['configs'][c['cfg']]['q0']); sv = mod.make_solver(kin, 0.01, **json.loads(__import__("os").environ.get("FDPARAMS", "{}"))); sv.reset(q.copy())
    tgt = np.concatenate([Rw.T @ np.array(c['v_world']), Rw.T @ np.array(c['w_world'])])
    cmd = np.zeros(6); qd_prev = np.zeros(6); al_t, of_t, qds = [], [], []
    for k in range(150):
        cmd = np.concatenate([benchrun.ramp(cmd[:3], tgt[:3], benchrun.A_LIN), benchrun.ramp(cmd[3:], tgt[3:], benchrun.A_ANG)])
        qn = np.asarray(sv.step(q.copy(), cmd.copy()), float)
        Ta, Tb = kin.fk(q), kin.fk(qn)
        wa = WT @ np.concatenate([(Tb[:3, 3] - Ta[:3, 3]) / .01, rot_log(Tb[:3, :3] @ Ta[:3, :3].T) / .01])
        wc = WT @ cmd; ch = wc / np.linalg.norm(wc); a = float(wa @ ch)
        al_t.append(a * .01); of_t.append(float(np.linalg.norm(wa - a * ch)) * .01); qds.append((qn - q) / .01)
        q = qn
    qds = np.array(qds); al_t = np.array(al_t); of_t = np.array(of_t)
    late = slice(100, 150)            # last 0.5 s of a 1.5 s push
    # jitter: joint velocity sign reversals with |qd| > 0.05 rad/s on both sides, in the late window
    Q = qds[late]; rev = int(np.sum((Q[1:] * Q[:-1] < 0) & (np.abs(Q[1:]) > .05) & (np.abs(Q[:-1]) > .05)))
    qdd = np.max(np.abs(np.diff(Q, axis=0))) / .01
    atlim = [NAMES[i] + ('lo' if q[i] - kin.lower[i] < .01 else 'hi') for i in range(6)
             if min(q[i] - kin.lower[i], kin.upper[i] - q[i]) < .01]
    nc = float(np.linalg.norm(WT @ tgt))
    res.append(dict(id=c['id'], cat=c['cat'], cmd=c['cmd'], label=c[key], along_all=float(al_t.sum()), off_all=float(of_t.sum()),
                    along_late=float(al_t[late].sum()), off_late=float(of_t[late].sum()), cmd_late=nc * .5,
                    vmax_late=float(np.max(np.abs(Q))), vend=float(np.max(np.abs(qds[-1]))), rev_late=rev, qdd_late=float(qdd),
                    atlim=atlim, q_end=np.round(q, 3).tolist()))
json.dump(res, open(outp, 'w'), indent=0)
R = res
def agg(sel, tag):
    if not sel: return
    f = lambda k: np.array([r[k] for r in sel])
    print(f"{tag:28s} n={len(sel):3d} along_late/cmd={np.mean(f('along_late') / f('cmd_late')):+.3f} off_late/cmd={np.mean(f('off_late') / f('cmd_late')):.3f} "
          f"(p90 {np.percentile(f('off_late') / f('cmd_late'), 90):.3f}) off_late_m={np.mean(f('off_late')) * 1000:.1f}mm-eq "
          f"vend p50/p90={np.median(f('vend')):.3f}/{np.percentile(f('vend'), 90):.3f} rad/s rev_late={np.mean(f('rev_late')):.2f} (cases>0: {np.sum(f('rev_late') > 0)}) "
          f"qdd_late p90={np.percentile(f('qdd_late'), 90):.2f}")
agg(R, 'ALL')
for lab in ('BLOCKED_LIMIT', 'BLOCKED_WORKSPACE'):
    agg([r for r in R if r['label'] == lab], lab)
print('joints at a limit at the end:', collections.Counter(','.join(r['atlim']) or '-' for r in R).most_common(15))
print('per-joint at limit:', collections.Counter(j for r in R for j in r['atlim']).most_common())
