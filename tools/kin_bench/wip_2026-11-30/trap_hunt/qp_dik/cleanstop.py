"""Clean-stop check on legitimately BLOCKED cases (spec label BLOCKED_LIMIT / BLOCKED_WORKSPACE).

For each case: 1.0 s of the ramped command from a fresh reset; over the last 0.5 s measure
  speed  = mean |W x_actual| / |W cmd|      (residual tool motion; 0 = fully stopped)
  offr   = mean off-direction component / |W cmd|
  back   = mean along-component if negative (moving against the stick)
  flips  = qd sign changes (|qd| > 0.02 rad/s) summed over joints  (jitter)
  qddmax = peak |qdd| over the last 0.5 s
plus which limit blocks (oracle reach_rel past_limits) and which joints end at a limit.
usage: cleanstop.py <solver.py> <out.json> [--stride k] (single process)
"""
import json, os, sys, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
TRAP = os.path.dirname(HERE)
sys.path.insert(0, TRAP)
import trapfind as tf  # noqa
import run as benchrun  # noqa
from kin import ArmKin, rot_log  # noqa

solver, out = sys.argv[1], sys.argv[2]
stride = int(sys.argv[sys.argv.index('--stride') + 1]) if '--stride' in sys.argv else 1
db = json.load(open(os.path.join(TRAP, 'cases.json')))
cfgs = db['configs']
cases = [c for c in db['cases'] if c['label'] in ('BLOCKED_LIMIT', 'BLOCKED_WORKSPACE')][::stride]
kin = ArmKin()
mod = benchrun.load_solver(solver)
WT = np.diag([1, 1, 1, .25, .25, .25])
Rw = kin.R_world_base
res = []
for c in cases:
    q = np.array(cfgs[c['cfg']]['q0'])
    S = mod.make_solver(kin, 0.01)
    S.reset(q.copy())
    tgt = np.concatenate([Rw.T @ np.array(c['v_world']), Rw.T @ np.array(c['w_world'])])
    cmd = np.zeros(6)
    qd_prev = np.zeros(6)
    sp, of, bk, al_l, flips, qddm = [], [], [], [], 0, 0.0
    last_sign = np.zeros(6)
    tot_c = tot_a = 0.0
    for k in range(100):
        cmd = np.concatenate([benchrun.ramp(cmd[:3], tgt[:3], benchrun.A_LIN), benchrun.ramp(cmd[3:], tgt[3:], benchrun.A_ANG)])
        qn = np.asarray(S.step(q.copy(), cmd.copy()), float)
        Ta, Tb = kin.fk(q), kin.fk(qn)
        xa = np.concatenate([(Tb[:3, 3] - Ta[:3, 3]) / .01, rot_log(Tb[:3, :3] @ Ta[:3, :3].T) / .01])
        wa, wc = WT @ xa, WT @ cmd
        nc = np.linalg.norm(wc)
        a = float(wa @ wc) / nc
        tot_c += nc; tot_a += a
        qd = (qn - q) / .01
        if k >= 50:
            sp.append(np.linalg.norm(wa) / nc)
            of.append(np.linalg.norm(wa - a * wc / nc) / nc)
            bk.append(max(0.0, -a / nc))
            qddm = max(qddm, float(np.max(np.abs(qd - qd_prev))) / .01)
            sg = np.where(np.abs(qd) > 0.02, np.sign(qd), 0.0)
            flips += int(np.sum((sg != 0) & (last_sign != 0) & (sg != last_sign)))
        last_sign = np.where(np.abs(qd) > 0.02, np.sign(qd), last_sign)
        qd_prev = qd
        q = qn
    at = [f'J{i+1}{"lo" if q[i] - kin.lower[i] < 0.01 else "hi"}' for i in range(6)
          if q[i] - kin.lower[i] < 0.01 or kin.upper[i] - q[i] < 0.01]
    if abs(q[2] - 2.8727) < 2e-3 or abs(q[2] - 3.0727) < 2e-3:
        at.append('ELB')
    res.append(dict(id=c['id'], cmd=c['cmd'], label=c['label'], past=c['reach_rel'].get('past_limits'),
                    near0=c['near_limit'], prog=tot_a / tot_c, speed=float(np.mean(sp)), offr=float(np.mean(of)),
                    back=float(np.mean(bk)), flips=flips, qddmax=qddm, at_end=at, q_end=np.round(q, 4).tolist()))
json.dump(res, open(out, 'w'), indent=0)
R = res
st = [r for r in R if r['prog'] < 0.15]
print(f'{len(R)} blocked cases, {len(st)} stuck (prog<0.15)')
for name, sub in (('all', R), ('stuck', st)):
    if not sub:
        continue
    print(f'[{name}] late speed mean {np.mean([r["speed"] for r in sub]):.3f} p90 {np.percentile([r["speed"] for r in sub], 90):.3f} | '
          f'late off mean {np.mean([r["offr"] for r in sub]):.3f} p90 {np.percentile([r["offr"] for r in sub], 90):.3f} max {max(r["offr"] for r in sub):.3f} | '
          f'backwards>0.05: {sum(r["back"] > 0.05 for r in sub)} | flips>2: {sum(r["flips"] > 2 for r in sub)} | qdd>30: {sum(r["qddmax"] > 30 for r in sub)}')
print('blocking limit (oracle past_limits):', dict(collections.Counter(j for r in R for j in (r['past'] or ['WS'])).most_common()))
print('joints at limit at end:', dict(collections.Counter(j for r in R for j in (r['at_end'] or ['-'])).most_common()))
print('label x cmd-type:', dict(collections.Counter((r['label'][8:], 'lin' if r['cmd'][1:] in 'xyz' else ('tool' if 'tool' in r['cmd'] else 'ang')) for r in R).most_common()))
worst = sorted(R, key=lambda r: -(r['offr'] + r['back'] + 0.05 * r['flips']))[:10]
for r in worst:
    print(f"  worst id={r['id']} {r['cmd']:8s} {r['label'][8:]:9s} prog={r['prog']:+.3f} speed={r['speed']:.3f} off={r['offr']:.3f} back={r['back']:.3f} flips={r['flips']} qdd={r['qddmax']:.1f} past={r['past']} end={r['at_end']}")
